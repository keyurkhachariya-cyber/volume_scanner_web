"""
Isolated Paper / Forward Simulation & MIS Squareoff Engine for the v2 Intraday Stock Screener.

Completely independent from `core/orb_forward.py` and `forward_test_logs/`:
- Writes persistent state into `intraday_screener_logs/`.
- Monitors 1m/5m intraday bars during ACTIVE_MONITORING (09:35–14:30 IST).
- Manages open positions through MANAGE_ONLY (14:30–15:10 IST).
- Enforces automated paper MIS_SQUAREOFF at 15:10–15:20 IST.
- Applies 6-bps round-trip statutory friction (Section 4) for realistic net P&L tracking.
"""

from __future__ import annotations

from datetime import date, datetime, time
import json
import os
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from core.intraday_screener import STATUTORY_ROUND_TRIP_FRICTION_RATE
from core.utils import IST, PROJECT_ROOT, ist_epoch_sec
from providers.base import ArrayBundle

DEFAULT_PAPER_DIR = PROJECT_ROOT / "intraday_screener_logs"
PAPER_TRADES_FILENAME = "screener_paper_trades.csv"
PAPER_EVENTS_FILENAME = "screener_paper_events.csv"

PAPER_TRADE_COLUMNS: List[str] = [
    "Trade_Key",
    "Date",
    "Ticker",
    "Sector",
    "Rank",
    "Direction",
    "Source",
    "Radar_Time",
    "Active_From",
    "Quantity",
    "Status",
    "Entry_Trigger",
    "Stop_Loss",
    "Target_Price",
    "Entry_Time",
    "Entry_Price",
    "Exit_Time",
    "Exit_Price",
    "Exit_Reason",
    "Live_LTP",
    "Gross_PnL_INR",
    "Costs_INR",
    "Net_PnL_INR",
    "Live_MTM_INR",
    "Updated_At",
]

PAPER_EVENT_COLUMNS: List[str] = [
    "Event_At",
    "Event_Type",
    "Trade_Key",
    "Date",
    "Ticker",
    "Direction",
    "Bar_Time",
    "Price",
    "Quantity",
    "Reason",
    "Net_PnL_INR",
]

_ACTIVE_ENTRY_START = time(9, 35)
_ACTIVE_ENTRY_CUTOFF = time(14, 30)
_MIS_SQUAREOFF_TIME = time(15, 10)
_RADAR_IO_LOCK = threading.RLock()

WATCHLIST_ACTION_COLUMNS: List[str] = [
    "Action_At",
    "Date",
    "Event_Type",
    "Ticker",
    "Direction",
    "Sector",
    "Price",
    "Pct_Chg",
    "VWAP",
    "Excess_RS",
    "Vol_Surge_15m",
    "Score",
    "Entry_Trigger",
    "Stop_Loss",
    "Target_Price",
    "Reason_Or_Notes",
    "Source",
]


def _strip_ns(sym: str) -> str:
    return (sym or "").strip().upper().removesuffix(".NS").removesuffix(".BO")


def _compute_pnl_components(
    direction: str,
    entry_px: float,
    mark_px: float,
    qty: int,
) -> Tuple[float, float, float]:
    """Return `(gross_inr, round_trip_costs_inr, net_inr)` with exact `gross - costs == net` at 2 decimals."""
    dir_u = (direction or "").strip().upper()
    gross_r = round(((mark_px - entry_px) if dir_u == "LONG" else (entry_px - mark_px)) * float(qty), 2)
    costs_r = round(0.5 * STATUTORY_ROUND_TRIP_FRICTION_RATE * (entry_px + mark_px) * float(qty), 2)
    net_r = round(gross_r - costs_r, 2)
    return gross_r, costs_r, net_r


def _parse_active_from(val: Any) -> time:
    """Parse `Active_From` ('HH:MM' or `time`), clamped to >= 09:35 IST."""
    if isinstance(val, time):
        t_val = val
    else:
        raw = str(val or "").strip()
        t_val = _ACTIVE_ENTRY_START
        if raw and raw.lower() not in ("nan", "none"):
            try:
                parts = raw.split(":")
                t_val = time(int(parts[0]), int(parts[1]))
            except Exception:
                t_val = _ACTIVE_ENTRY_START
    return t_val if t_val >= _ACTIVE_ENTRY_START else _ACTIVE_ENTRY_START


def _normalize_paper_trades_df(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure schema completeness and reconcile legacy `OPEN` rows where `Costs_INR`/`Net_PnL_INR` were left 0."""
    if df is None or df.empty:
        return pd.DataFrame(columns=PAPER_TRADE_COLUMNS)
    out = df.copy()
    for col in PAPER_TRADE_COLUMNS:
        if col not in out.columns:
            out[col] = None
    out = out[PAPER_TRADE_COLUMNS]

    out["Source"] = out["Source"].fillna("PRIMARY_0935").replace({"": "PRIMARY_0935", "nan": "PRIMARY_0935", "None": "PRIMARY_0935"})
    out["Active_From"] = (
        out["Active_From"]
        .fillna("09:35")
        .replace({"": "09:35", "nan": "09:35", "None": "09:35"})
    )
    out["Radar_Time"] = (
        out["Radar_Time"]
        .fillna(out["Active_From"])
        .replace({"": None, "nan": None, "None": None})
        .fillna(out["Active_From"])
    )

    num_cols = ["Gross_PnL_INR", "Costs_INR", "Net_PnL_INR", "Live_MTM_INR", "Entry_Price", "Exit_Price", "Live_LTP", "Quantity"]
    for col in num_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
    if "Target_Price" in out.columns:
        out["Target_Price"] = pd.to_numeric(out["Target_Price"], errors="coerce")

    for idx in out.index:
        status = str(out.at[idx, "Status"] or "").strip().upper()
        if status == "OPEN":
            costs_val = float(out.at[idx, "Costs_INR"])
            net_val = float(out.at[idx, "Net_PnL_INR"])
            entry_px = float(out.at[idx, "Entry_Price"])
            live_ltp = float(out.at[idx, "Live_LTP"]) or entry_px
            qty = int(round(float(out.at[idx, "Quantity"])))
            if costs_val == 0.0 and entry_px > 0.0 and live_ltp > 0.0 and qty > 0:
                gross_r, costs_r, net_r = _compute_pnl_components(
                    str(out.at[idx, "Direction"] or ""),
                    entry_px,
                    live_ltp,
                    qty,
                )
                out.at[idx, "Gross_PnL_INR"] = gross_r
                out.at[idx, "Costs_INR"] = costs_r
                out.at[idx, "Net_PnL_INR"] = net_r
                out.at[idx, "Live_MTM_INR"] = net_r
            elif net_val == 0.0 and (float(out.at[idx, "Gross_PnL_INR"]) != 0.0 or costs_val != 0.0):
                reconciled_net = round(float(out.at[idx, "Gross_PnL_INR"]) - costs_val, 2)
                out.at[idx, "Net_PnL_INR"] = reconciled_net
                out.at[idx, "Live_MTM_INR"] = reconciled_net
        elif status in ("PENDING_TRIGGER", "SKIPPED"):
            out.at[idx, "Gross_PnL_INR"] = 0.0
            out.at[idx, "Costs_INR"] = 0.0
            out.at[idx, "Net_PnL_INR"] = 0.0
            out.at[idx, "Live_MTM_INR"] = 0.0
    return out


def make_paper_trade_key(target_day: date, ticker: str, direction: str) -> str:
    return f"{target_day.isoformat()}__{_strip_ns(ticker)}__{(direction or '').strip().upper()}"


def save_watchlist_json_snapshot(
    payload: Dict[str, Any],
    target_day: date,
    log_dir: Path = DEFAULT_PAPER_DIR,
) -> Path:
    """Persist the daily Section 8 JSON contract artifact under `intraday_screener_logs/`."""
    log_dir.mkdir(parents=True, exist_ok=True)
    out_path = log_dir / f"watchlist_{target_day.isoformat()}.json"
    out_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return out_path


def save_primary_session_lock(
    target_day: date,
    screener_out: Dict[str, Any],
    feed_meta: Dict[str, Any],
    log_dir: Path = DEFAULT_PAPER_DIR,
) -> Path:
    """Persist the locked daily primary screener output & metadata (`session_lock_YYYY-MM-DD.json`)."""
    log_dir.mkdir(parents=True, exist_ok=True)
    lock_path = log_dir / f"session_lock_{target_day.isoformat()}.json"
    record = {
        "target_day": target_day.isoformat(),
        "locked_at": datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST"),
        "screener_out": screener_out,
        "feed_meta": feed_meta,
    }
    lock_path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    return lock_path


def load_primary_session_lock(
    target_day: date,
    log_dir: Path = DEFAULT_PAPER_DIR,
) -> Optional[Dict[str, Any]]:
    """Load the locked daily primary screener output if it exists and is valid."""
    lock_path = log_dir / f"session_lock_{target_day.isoformat()}.json"
    if not lock_path.exists():
        return None
    try:
        data = json.loads(lock_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("screener_out"), dict) and isinstance(data.get("feed_meta"), dict):
            return data
    except Exception:
        return None
    return None


def clear_primary_session_lock(target_day: date, log_dir: Path = DEFAULT_PAPER_DIR) -> None:
    """Remove the locked daily session state so the primary 09:35 watchlist can be regenerated."""
    for fname in (f"session_lock_{target_day.isoformat()}.json", f"watchlist_{target_day.isoformat()}.json"):
        p = log_dir / fname
        if p.exists():
            p.unlink()


def load_radar_history(
    target_day: date,
    log_dir: Path = DEFAULT_PAPER_DIR,
    store_name: str = "radar_history",
) -> Dict[str, Dict[str, Any]]:
    """Load persisted daily sighting timestamps (`<store_name>_YYYY-MM-DD.json`) thread-safely."""
    p = log_dir / f"{store_name}_{target_day.isoformat()}.json"
    with _RADAR_IO_LOCK:
        if not p.exists():
            return {}
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}


def clear_radar_history(
    target_day: date,
    log_dir: Path = DEFAULT_PAPER_DIR,
    store_name: str = "radar_history",
) -> None:
    """Clear the persisted daily sighting timeline for `target_day`."""
    p = log_dir / f"{store_name}_{target_day.isoformat()}.json"
    with _RADAR_IO_LOCK:
        if p.exists():
            p.unlink()


def save_radar_history(
    target_day: date,
    history: Dict[str, Dict[str, Any]],
    log_dir: Path = DEFAULT_PAPER_DIR,
    store_name: str = "radar_history",
) -> None:
    """Atomically persist daily sighting/watchlist history (`<store_name>_YYYY-MM-DD.json`)."""
    with _RADAR_IO_LOCK:
        log_dir.mkdir(parents=True, exist_ok=True)
        out_path = log_dir / f"{store_name}_{target_day.isoformat()}.json"
        tmp_path = out_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(history, indent=2, default=str), encoding="utf-8")
        os.replace(tmp_path, out_path)


_EXTRA_RADAR_FIELDS: Tuple[str, ...] = (
    "prev_close",
    "day_open",
    "sector_index_chg_pct",
    "avg_15m_vol_20d",
    "live_vol_pace_ratio",
    "avg_15m_vol_by_bucket",
)


def _merge_radar_extra_fields(rec: Dict[str, Any], extra: Dict[str, Any]) -> None:
    """Merge non-null candidate metadata and non-empty bucket maps onto a history record."""
    for ext_k in _EXTRA_RADAR_FIELDS:
        val = extra.get(ext_k)
        if val is not None and (not isinstance(val, dict) or len(val) > 0):
            rec[ext_k] = val


def record_radar_sightings(
    target_day: date,
    watchlist: List[Dict[str, Any]],
    seen_at: datetime,
    log_dir: Path = DEFAULT_PAPER_DIR,
    store_name: str = "radar_history",
    candidate_extras: Optional[Dict[str, Dict[str, Any]]] = None,
    audit_reasons_by_ticker: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Record/update first-seen & active-streak IST timestamps for qualifying picks.
    Preserves `first_seen_at` & `first_seen_ltp` from the earliest time a stock qualified
    on `target_day`, tracks continuous streaks and baseline/progression metadata, and
    persists into `<store_name>_YYYY-MM-DD.json`.
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    history = load_radar_history(target_day=target_day, log_dir=log_dir, store_name=store_name)
    extras_norm = {
        _strip_ns(str(k)): v for k, v in (candidate_extras or {}).items() if isinstance(v, dict)
    }
    audit_norm = (
        {_strip_ns(str(k)): list(v) for k, v in audit_reasons_by_ticker.items()}
        if isinstance(audit_reasons_by_ticker, dict)
        else None
    )

    seen_ist = seen_at.astimezone(IST) if seen_at.tzinfo is not None else seen_at
    time_full = f"{seen_ist.strftime('%H:%M:%S')} IST"
    time_hhmm = seen_ist.strftime("%H:%M")

    seen_keys: Set[str] = set()
    for item in (watchlist or []):
        tkr = _strip_ns(str(item.get("ticker") or ""))
        direction = str(item.get("direction") or "").strip().upper()
        if not tkr or not direction:
            continue
        k = f"{tkr}__{direction}"
        seen_keys.add(k)

        dg = item.get("diagnostics") or {}
        ep = item.get("execution_parameters") or {}
        extra = extras_norm.get(tkr, {})
        ltp_now = float(dg.get("ltp") or 0.0)
        trig = float(ep.get("entry_trigger_price") or 0.0)
        sl_px = float(ep.get("stop_loss_price") or 0.0)
        tp_px = float(ep.get("target_price") or 0.0)

        prev = history.get(k)
        if not isinstance(prev, dict):
            history[k] = {
                "ticker": tkr,
                "direction": direction,
                "sector": str(item.get("sector") or "UNKNOWN"),
                "first_seen_at": time_full,
                "first_seen_hhmm": time_hhmm,
                "first_seen_ltp": round(ltp_now, 2) if ltp_now > 0 else None,
                "streak_start_at": time_full,
                "streak_start_hhmm": time_hhmm,
                "last_seen_at": time_full,
                "last_seen_hhmm": time_hhmm,
                "last_ltp": round(ltp_now, 2) if ltp_now > 0 else None,
                "entry_trigger": round(trig, 2) if trig > 0 else None,
                "stop_loss": round(sl_px, 2) if sl_px > 0 else None,
                "target_price": round(tp_px, 2) if tp_px > 0 else None,
                "prev_close": extra.get("prev_close"),
                "day_open": extra.get("day_open"),
                "sector_index_chg_pct": extra.get("sector_index_chg_pct"),
                "avg_15m_vol_20d": extra.get("avg_15m_vol_20d"),
                "avg_15m_vol_by_bucket": extra.get("avg_15m_vol_by_bucket") or None,
                "live_vol_pace_ratio": extra.get("live_vol_pace_ratio"),
                "last_rejection_reasons": [],
                "triggered": False,
                "triggered_at": None,
                "triggered_ltp": None,
                "target_hit": False,
                "target_hit_at": None,
                "target_hit_ltp": None,
                "sl_breached": False,
                "sl_breached_at": None,
                "peak_fav_ltp": round(ltp_now, 2) if ltp_now > 0 else None,
                "vwap": dg.get("vwap"),
                "or_high": dg.get("or_high"),
                "or_low": dg.get("or_low"),
                "vol_surge_15m": dg.get("vol_surge_15m"),
                "excess_rs_pct": dg.get("excess_rs_pct"),
                "rel_atr_pct": dg.get("rel_atr_pct"),
                "catalyst_tag": dg.get("catalyst_tag"),
                "score": round(float(item.get("composite_score") or 0.0), 2),
                "active_now": True,
                "seen_scans": 1,
            }
        else:
            if not prev.get("active_now"):
                prev["streak_start_at"] = time_full
                prev["streak_start_hhmm"] = time_hhmm
            prev["last_seen_at"] = time_full
            prev["last_seen_hhmm"] = time_hhmm
            if ltp_now > 0:
                prev["last_ltp"] = round(ltp_now, 2)
            # Lock original setup levels once the entry trigger has fired on the day
            if not prev.get("triggered"):
                if trig > 0:
                    prev["entry_trigger"] = round(trig, 2)
                if sl_px > 0:
                    prev["stop_loss"] = round(sl_px, 2)
                if tp_px > 0:
                    prev["target_price"] = round(tp_px, 2)
            _merge_radar_extra_fields(prev, extra)
            prev["last_rejection_reasons"] = []
            prev.setdefault("triggered", False)
            prev.setdefault("target_hit", False)
            prev.setdefault("sl_breached", False)
            for src_k in ("vwap", "or_high", "or_low", "vol_surge_15m", "excess_rs_pct", "rel_atr_pct", "catalyst_tag"):
                if dg.get(src_k) is not None:
                    prev[src_k] = dg.get(src_k)
            prev["score"] = round(float(item.get("composite_score") or prev.get("score") or 0.0), 2)
            prev["active_now"] = True
            prev["seen_scans"] = int(prev.get("seen_scans") or 0) + 1

    for k, rec in history.items():
        if k not in seen_keys and isinstance(rec, dict):
            rec["active_now"] = False
            t_u = _strip_ns(str(rec.get("ticker") or k.split("__", 1)[0]))
            extra = extras_norm.get(t_u, {})
            _merge_radar_extra_fields(rec, extra)
            if audit_norm is not None:
                if t_u in audit_norm:
                    rec["last_rejection_reasons"] = audit_norm[t_u]
                else:
                    rec["last_rejection_reasons"] = ["ROTATED_OUT_OF_SCAN_POOL"]

    with _RADAR_IO_LOCK:
        save_radar_history(target_day=target_day, history=history, log_dir=log_dir, store_name=store_name)
    return history


def watchlist_actions_path(target_day: date, log_dir: Optional[Path] = None) -> Path:
    """Path to human-readable daily Watchlist action journal CSV (`watchlist_actions_YYYY-MM-DD.csv`)."""
    base = log_dir if log_dir is not None else DEFAULT_PAPER_DIR
    return base / f"watchlist_actions_{target_day.isoformat()}.csv"


def watchlist_decisions_path(target_day: date, log_dir: Optional[Path] = None) -> Path:
    """Path to full audit Watchlist decision & event log JSONL (`watchlist_decisions_YYYY-MM-DD.jsonl`)."""
    base = log_dir if log_dir is not None else DEFAULT_PAPER_DIR
    return base / f"watchlist_decisions_{target_day.isoformat()}.jsonl"


def load_watchlist_actions(target_day: date, log_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load `watchlist_actions_YYYY-MM-DD.csv` thread-safely."""
    p = watchlist_actions_path(target_day, log_dir=log_dir)
    with _RADAR_IO_LOCK:
        if not p.exists():
            return pd.DataFrame(columns=WATCHLIST_ACTION_COLUMNS)
        try:
            df = pd.read_csv(p)
        except Exception:
            return pd.DataFrame(columns=WATCHLIST_ACTION_COLUMNS)
    for col in WATCHLIST_ACTION_COLUMNS:
        if col not in df.columns:
            df[col] = None
    return df[WATCHLIST_ACTION_COLUMNS]


def append_watchlist_actions(
    target_day: date,
    actions: Sequence[Dict[str, Any]],
    log_dir: Optional[Path] = None,
) -> int:
    """Thread-safely append structured watchlist action rows into `watchlist_actions_YYYY-MM-DD.csv`."""
    if not actions:
        return 0
    base = log_dir if log_dir is not None else DEFAULT_PAPER_DIR
    p = watchlist_actions_path(target_day, log_dir=base)
    day_iso = target_day.isoformat()
    norm_rows: List[Dict[str, Any]] = []
    for raw in actions:
        row = {col: raw.get(col) for col in WATCHLIST_ACTION_COLUMNS}
        if not row.get("Date"):
            row["Date"] = day_iso
        norm_rows.append(row)

    new_df = pd.DataFrame(norm_rows, columns=WATCHLIST_ACTION_COLUMNS)
    with _RADAR_IO_LOCK:
        base.mkdir(parents=True, exist_ok=True)
        cur_df = load_watchlist_actions(target_day, log_dir=base)
        combined = pd.concat([cur_df, new_df], ignore_index=True) if not cur_df.empty else new_df
        tmp_p = p.with_suffix(".csv.tmp")
        combined.to_csv(tmp_p, index=False)
        os.replace(tmp_p, p)
    return len(norm_rows)


def append_watchlist_decision(
    target_day: date,
    record: Dict[str, Any],
    log_dir: Optional[Path] = None,
) -> None:
    """Thread-safely append one JSON decision/event record into `watchlist_decisions_YYYY-MM-DD.jsonl`."""
    base = log_dir if log_dir is not None else DEFAULT_PAPER_DIR
    p = watchlist_decisions_path(target_day, log_dir=base)
    payload = json.dumps(record, default=str, separators=(",", ":"))
    with _RADAR_IO_LOCK:
        base.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8") as fh:
            fh.write(payload + "\n")


def load_watchlist_decisions(target_day: date, log_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Read all recorded JSONL decision/event objects for `target_day`."""
    p = watchlist_decisions_path(target_day, log_dir=log_dir)
    out: List[Dict[str, Any]] = []
    with _RADAR_IO_LOCK:
        if not p.exists():
            return out
        try:
            lines = p.read_text(encoding="utf-8").splitlines()
        except Exception:
            return out
    for line in lines:
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                out.append(obj)
        except Exception:
            continue
    return out


def clear_watchlist_journal(target_day: date, log_dir: Optional[Path] = None) -> None:
    """Delete both `watchlist_actions_YYYY-MM-DD.csv` and `watchlist_decisions_YYYY-MM-DD.jsonl`."""
    with _RADAR_IO_LOCK:
        for p in (watchlist_actions_path(target_day, log_dir=log_dir), watchlist_decisions_path(target_day, log_dir=log_dir)):
            if p.exists():
                p.unlink()


def radar_history_to_df(
    history: Optional[Dict[str, Any]],
    locked_tickers: Optional[Set[str]] = None,
    book_tickers: Optional[Set[str]] = None,
) -> pd.DataFrame:
    """Format daily mid-day radar sighting history ordered by newest `First Seen` first."""
    cols = [
        "Ticker",
        "Direction",
        "Sector",
        "First Seen",
        "Streak Since",
        "Last Seen",
        "First LTP",
        "Last LTP",
        "Entry Trigger",
        "Scans",
        "Active Now",
        "Status",
    ]
    if not history:
        return pd.DataFrame(columns=cols)
    rows: List[Dict[str, Any]] = []
    for rec in history.values():
        if not isinstance(rec, dict):
            continue
        tkr = str(rec.get("ticker") or "").upper()
        if book_tickers and tkr in book_tickers:
            stat = "In Paper Book"
        elif locked_tickers and tkr in locked_tickers:
            stat = "In 09:35 Lock"
        elif rec.get("active_now"):
            stat = "Passing Now"
        else:
            stat = "Cooled Off"
        rows.append(
            {
                "Ticker": tkr,
                "Direction": str(rec.get("direction") or ""),
                "Sector": str(rec.get("sector") or "UNKNOWN"),
                "First Seen": str(rec.get("first_seen_at") or "—"),
                "Streak Since": str(rec.get("streak_start_at") or rec.get("first_seen_at") or "—"),
                "Last Seen": str(rec.get("last_seen_at") or "—"),
                "First LTP": rec.get("first_seen_ltp"),
                "Last LTP": rec.get("last_ltp"),
                "Entry Trigger": rec.get("entry_trigger"),
                "Scans": int(rec.get("seen_scans") or 1),
                "Active Now": bool(rec.get("active_now")),
                "Status": stat,
            }
        )
    df = pd.DataFrame(rows, columns=cols)
    if not df.empty:
        df = df.sort_values(["Active Now", "First Seen", "Ticker"], ascending=[False, False, True]).reset_index(drop=True)
    return df


def load_paper_trades(log_dir: Path = DEFAULT_PAPER_DIR) -> pd.DataFrame:
    path = log_dir / PAPER_TRADES_FILENAME
    if not path.exists():
        return pd.DataFrame(columns=PAPER_TRADE_COLUMNS)
    df = pd.read_csv(path)
    return _normalize_paper_trades_df(df)


def load_paper_events(log_dir: Path = DEFAULT_PAPER_DIR) -> pd.DataFrame:
    path = log_dir / PAPER_EVENTS_FILENAME
    if not path.exists():
        return pd.DataFrame(columns=PAPER_EVENT_COLUMNS)
    df = pd.read_csv(path)
    for col in PAPER_EVENT_COLUMNS:
        if col not in df.columns:
            df[col] = None
    return df[PAPER_EVENT_COLUMNS]


def clear_paper_logs(log_dir: Path = DEFAULT_PAPER_DIR, date_filter: Optional[date] = None) -> None:
    """Clear all paper trade/event logs, or only entries matching `date_filter` when supplied."""
    if date_filter is None:
        for fname in (PAPER_TRADES_FILENAME, PAPER_EVENTS_FILENAME):
            p = log_dir / fname
            if p.exists():
                p.unlink()
        return

    day_str = date_filter.isoformat()
    for fname, loader, cols in (
        (PAPER_TRADES_FILENAME, load_paper_trades, PAPER_TRADE_COLUMNS),
        (PAPER_EVENTS_FILENAME, load_paper_events, PAPER_EVENT_COLUMNS),
    ):
        p = log_dir / fname
        if not p.exists():
            continue
        df = loader(log_dir=log_dir)
        kept = df[df["Date"].astype(str) != day_str][cols] if not df.empty else pd.DataFrame(columns=cols)
        if kept.empty:
            p.unlink()
        else:
            kept.to_csv(p, index=False)


def _simulate_single_watchlist_item(
    item: Dict[str, Any],
    bundle: Optional[ArrayBundle],
    target_day: date,
    cutoff_time: time,
    active_from: Optional[time] = None,
    source: Optional[str] = None,
    radar_time: Optional[str] = None,
    max_entry_chase_pct: Optional[float] = 0.15,
    take_profit_r_mult: Optional[float] = 2.0,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Simulate one watchlist pick chronologically across completed bars on `target_day`,
    honoring `active_from` (>= 09:35 IST), No-Chase protection on `PRIMARY_0935` triggers,
    and optional R-multiple Take Profit targets before 15:10 MIS squareoff.
    """
    ticker = _strip_ns(str(item.get("ticker") or ""))
    direction = str(item.get("direction") or "").strip().upper()
    exec_p = item.get("execution_parameters") or {}
    entry_trig = float(exec_p.get("entry_trigger_price") or 0.0)
    sl_price = float(exec_p.get("stop_loss_price") or 0.0)
    raw_tp = exec_p.get("target_price")
    risk_pts = abs(entry_trig - sl_price)
    if raw_tp is not None and float(raw_tp or 0.0) > 0.0:
        tp_price = float(raw_tp)
    elif take_profit_r_mult is not None and take_profit_r_mult > 0.0 and entry_trig > 0.0 and risk_pts > 0.0:
        tp_price = round(
            (entry_trig + take_profit_r_mult * risk_pts)
            if direction == "LONG"
            else max(0.05, entry_trig - take_profit_r_mult * risk_pts),
            2,
        )
    else:
        tp_price = 0.0
    qty = int(exec_p.get("calculated_quantity") or 0)
    rank = int(item.get("rank") or 0)
    sector = str(item.get("sector") or "UNKNOWN")
    eff_source = str(source or item.get("source") or "PRIMARY_0935").strip() or "PRIMARY_0935"
    eff_start = _parse_active_from(active_from if active_from is not None else item.get("active_from"))
    eff_radar_time = str(radar_time or item.get("radar_time") or eff_start.strftime("%H:%M")).strip()

    tkey = make_paper_trade_key(target_day, ticker, direction)
    now_str = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")

    row: Dict[str, Any] = {
        "Trade_Key": tkey,
        "Date": target_day.isoformat(),
        "Ticker": ticker,
        "Sector": sector,
        "Rank": rank,
        "Direction": direction,
        "Source": eff_source,
        "Radar_Time": eff_radar_time,
        "Active_From": eff_start.strftime("%H:%M"),
        "Quantity": qty,
        "Status": "PENDING_TRIGGER",
        "Entry_Trigger": entry_trig,
        "Stop_Loss": sl_price,
        "Target_Price": round(tp_price, 2) if tp_price > 0.0 else None,
        "Entry_Time": "",
        "Entry_Price": None,
        "Exit_Time": "",
        "Exit_Price": None,
        "Exit_Reason": "",
        "Live_LTP": None,
        "Gross_PnL_INR": 0.0,
        "Costs_INR": 0.0,
        "Net_PnL_INR": 0.0,
        "Live_MTM_INR": 0.0,
        "Updated_At": now_str,
    }
    events: List[Dict[str, Any]] = []

    if qty <= 0 or entry_trig <= 0.0 or sl_price <= 0.0 or direction not in ("LONG", "SHORT"):
        row["Status"] = "SKIPPED"
        row["Exit_Reason"] = "INVALID_PARAMETERS"
        return row, events

    if not bundle or bundle.get("ts_sec") is None or bundle.get("close") is None:
        if cutoff_time >= _ACTIVE_ENTRY_CUTOFF:
            row["Status"] = "SKIPPED"
            row["Exit_Reason"] = "NO_INTRADAY_BARS"
        return row, events

    ts = bundle["ts_sec"]
    o = bundle.get("open")
    h = bundle.get("high")
    l = bundle.get("low")
    c = bundle["close"]

    day_start = ist_epoch_sec(target_day, time(0, 0))
    start_sec = day_start + eff_start.hour * 3600 + eff_start.minute * 60
    cutoff_sec = day_start + cutoff_time.hour * 3600 + cutoff_time.minute * 60 + cutoff_time.second

    pre_mask = (ts >= day_start) & (ts <= cutoff_sec) & np.isfinite(c) & (c > 0)
    if pre_mask.any():
        row["Live_LTP"] = round(float(c[pre_mask][-1]), 2)

    mask = (ts >= start_sec) & (ts <= cutoff_sec) & np.isfinite(c) & (c > 0)
    if not mask.any():
        if cutoff_time >= _ACTIVE_ENTRY_CUTOFF:
            row["Status"] = "SKIPPED"
            row["Exit_Reason"] = "NO_TRIGGER_BEFORE_1430"
        return row, events

    t_s = ts[mask]
    c_s = c[mask]
    o_s = o[mask] if o is not None else c_s
    h_s = h[mask] if h is not None else c_s
    l_s = l[mask] if l is not None else c_s
    order = np.argsort(t_s, kind="mergesort")
    t_s, o_s, h_s, l_s, c_s = t_s[order], o_s[order], h_s[order], l_s[order], c_s[order]

    entered = False
    closed = False
    entry_px = 0.0
    checked_initial_chase = False
    eff_chase_cap = max_entry_chase_pct if eff_source != "LIVE_RADAR" else None

    for t_sec, open_px, hi_px, lo_px, close_px in zip(t_s, o_s, h_s, l_s, c_s):
        bar_dt = datetime.fromtimestamp(int(t_sec), IST)
        bar_t = bar_dt.time()
        bar_label = bar_t.strftime("%H:%M")

        row["Live_LTP"] = round(float(close_px), 2)

        if not entered:
            if bar_t >= _ACTIVE_ENTRY_CUTOFF:
                row["Status"] = "SKIPPED"
                row["Exit_Reason"] = "NO_TRIGGER_BEFORE_1430"
                events.append(
                    {
                        "Event_At": now_str,
                        "Event_Type": "EXPIRED_NO_TRIGGER",
                        "Trade_Key": tkey,
                        "Date": target_day.isoformat(),
                        "Ticker": ticker,
                        "Direction": direction,
                        "Bar_Time": bar_label,
                        "Price": round(float(close_px), 2),
                        "Quantity": qty,
                        "Reason": "NO_TRIGGER_BEFORE_1430",
                        "Net_PnL_INR": 0.0,
                    }
                )
                closed = True
                break

            if bar_t < eff_start:
                continue

            if not checked_initial_chase:
                checked_initial_chase = True
                if eff_chase_cap is not None and eff_chase_cap >= 0.0 and entry_trig > 0.0:
                    extended = (
                        (direction == "LONG" and float(open_px) > entry_trig * (1.0 + eff_chase_cap / 100.0))
                        or (direction == "SHORT" and float(open_px) < entry_trig * (1.0 - eff_chase_cap / 100.0))
                    )
                    if extended:
                        row["Status"] = "SKIPPED"
                        row["Exit_Reason"] = "SKIPPED_EXTENDED_PAST_TRIGGER"
                        events.append(
                            {
                                "Event_At": now_str,
                                "Event_Type": "SKIPPED_EXTENDED",
                                "Trade_Key": tkey,
                                "Date": target_day.isoformat(),
                                "Ticker": ticker,
                                "Direction": direction,
                                "Bar_Time": bar_label,
                                "Price": round(float(open_px), 2),
                                "Quantity": qty,
                                "Reason": "SKIPPED_EXTENDED_PAST_TRIGGER",
                                "Net_PnL_INR": 0.0,
                            }
                        )
                        closed = True
                        break

            triggered = (
                (direction == "LONG" and float(hi_px) >= entry_trig)
                or (direction == "SHORT" and float(lo_px) <= entry_trig)
            )
            if triggered:
                entered = True
                entry_px = (
                    max(entry_trig, float(open_px))
                    if direction == "LONG"
                    else min(entry_trig, float(open_px))
                )
                row["Status"] = "OPEN"
                row["Entry_Time"] = bar_label
                row["Entry_Price"] = round(entry_px, 2)
                if raw_tp is None and take_profit_r_mult is not None and take_profit_r_mult > 0.0 and risk_pts > 0.0:
                    tp_price = round(
                        (entry_px + take_profit_r_mult * risk_pts)
                        if direction == "LONG"
                        else max(0.05, entry_px - take_profit_r_mult * risk_pts),
                        2,
                    )
                    row["Target_Price"] = tp_price
                events.append(
                    {
                        "Event_At": now_str,
                        "Event_Type": "ENTRY",
                        "Trade_Key": tkey,
                        "Date": target_day.isoformat(),
                        "Ticker": ticker,
                        "Direction": direction,
                        "Bar_Time": bar_label,
                        "Price": round(entry_px, 2),
                        "Quantity": qty,
                        "Reason": "ORB_VWAP_TRIGGER",
                        "Net_PnL_INR": 0.0,
                    }
                )
                # Conservative check: if entry bar also breached SL after open, close immediately
                sl_same_bar = (
                    (direction == "LONG" and float(lo_px) <= sl_price and float(open_px) > sl_price)
                    or (direction == "SHORT" and float(hi_px) >= sl_price and float(open_px) < sl_price)
                )
                if not sl_same_bar:
                    continue

        if entered and not closed:
            # 15:10+ MIS Squareoff priority, then conservative SL BEFORE Take Profit
            if bar_t >= _MIS_SQUAREOFF_TIME:
                exit_px = float(close_px)
                exit_reason = "MIS_SQUAREOFF"
            elif direction == "LONG" and float(lo_px) <= sl_price:
                exit_px = min(sl_price, float(open_px))
                exit_reason = "STOP_LOSS"
            elif direction == "SHORT" and float(hi_px) >= sl_price:
                exit_px = max(sl_price, float(open_px))
                exit_reason = "STOP_LOSS"
            elif tp_price > 0.0 and direction == "LONG" and float(hi_px) >= tp_price:
                exit_px = max(tp_price, float(open_px))
                exit_reason = "TAKE_PROFIT"
            elif tp_price > 0.0 and direction == "SHORT" and float(lo_px) <= tp_price:
                exit_px = min(tp_price, float(open_px))
                exit_reason = "TAKE_PROFIT"
            else:
                continue

            gross_r, costs_r, net_r = _compute_pnl_components(direction, entry_px, exit_px, qty)
            row["Status"] = "CLOSED"
            row["Exit_Time"] = bar_label
            row["Exit_Price"] = round(exit_px, 2)
            row["Exit_Reason"] = exit_reason
            row["Gross_PnL_INR"] = gross_r
            row["Costs_INR"] = costs_r
            row["Net_PnL_INR"] = net_r
            row["Live_MTM_INR"] = net_r
            events.append(
                {
                    "Event_At": now_str,
                    "Event_Type": "EXIT",
                    "Trade_Key": tkey,
                    "Date": target_day.isoformat(),
                    "Ticker": ticker,
                    "Direction": direction,
                    "Bar_Time": bar_label,
                    "Price": round(exit_px, 2),
                    "Quantity": qty,
                    "Reason": exit_reason,
                    "Net_PnL_INR": net_r,
                }
            )
            closed = True
            break

    if entered and not closed:
        ltp = float(row["Live_LTP"] or entry_px)
        gross_mtm, est_cost, net_mtm = _compute_pnl_components(direction, entry_px, ltp, qty)
        row["Gross_PnL_INR"] = gross_mtm
        row["Costs_INR"] = est_cost
        row["Net_PnL_INR"] = net_mtm
        row["Live_MTM_INR"] = net_mtm
    elif not entered and not closed and cutoff_time >= _ACTIVE_ENTRY_CUTOFF:
        row["Status"] = "SKIPPED"
        row["Exit_Reason"] = "NO_TRIGGER_BEFORE_1430"

    return row, events


def _item_from_trade_record(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Reconstruct a watchlist-compatible dict from an existing CSV trade record."""
    tp_val = pd.to_numeric(rec.get("Target_Price"), errors="coerce")
    target_px = float(tp_val) if pd.notna(tp_val) and float(tp_val) > 0.0 else None
    return {
        "rank": int(float(rec.get("Rank") or 0)),
        "ticker": _strip_ns(str(rec.get("Ticker") or "")),
        "sector": str(rec.get("Sector") or "UNKNOWN"),
        "direction": str(rec.get("Direction") or "").upper(),
        "source": str(rec.get("Source") or "PRIMARY_0935"),
        "radar_time": str(rec.get("Radar_Time") or rec.get("Active_From") or "09:35"),
        "active_from": str(rec.get("Active_From") or "09:35"),
        "execution_parameters": {
            "entry_trigger_price": float(rec.get("Entry_Trigger") or 0.0),
            "stop_loss_price": float(rec.get("Stop_Loss") or 0.0),
            "target_price": target_px,
            "calculated_quantity": int(round(float(rec.get("Quantity") or 0))),
        },
    }


def evaluate_and_record_paper_watchlist(
    payload: Dict[str, Any],
    intra_bundles: Dict[str, ArrayBundle],
    target_day: date,
    cutoff_time: time,
    log_dir: Path = DEFAULT_PAPER_DIR,
    replace_date: bool = False,
    save_snapshot: bool = True,
    source_tag: str = "PRIMARY_0935",
    default_active_from: Optional[time] = None,
    only_add_new: bool = False,
    include_existing_active: bool = True,
    max_entry_chase_pct: Optional[float] = 0.15,
    take_profit_r_mult: Optional[float] = 2.0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evaluate watchlist items against intraday bars and persist idempotently to CSV/JSON logs.
    - When `replace_date=True` (Replay or explicit Unlock & Relock), prior trades/events for
      `target_day` are replaced while all other logged dates remain intact.
    - When `replace_date=False` (default), CLOSED/SKIPPED rows are preserved unchanged, active
      OPEN/PENDING rows retain their original `Source` & `Active_From`, and any active trades
      already on disk for `target_day` (e.g. promoted from Live Radar) continue updating when their
      bars are supplied in `intra_bundles`.
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    if save_snapshot:
        save_watchlist_json_snapshot(payload, target_day=target_day, log_dir=log_dir)

    existing_trades = load_paper_trades(log_dir=log_dir)
    existing_events = load_paper_events(log_dir=log_dir)

    day_str = target_day.isoformat()
    if replace_date:
        if not existing_trades.empty:
            existing_trades = existing_trades[existing_trades["Date"].astype(str) != day_str]
        if not existing_events.empty:
            existing_events = existing_events[existing_events["Date"].astype(str) != day_str]

    trades_by_key: Dict[str, Dict[str, Any]] = {}
    for rec in existing_trades.to_dict("records"):
        k = str(rec.get("Trade_Key") or "")
        if k:
            trades_by_key[k] = rec

    seen_event_sigs = {
        (str(e.get("Trade_Key") or ""), str(e.get("Event_Type") or ""), str(e.get("Bar_Time") or ""))
        for e in existing_events.to_dict("records")
    }
    new_events: List[Dict[str, Any]] = []
    processed_keys: Set[str] = set()

    watchlist = payload.get("watchlist") or []
    for item in watchlist:
        ticker = _strip_ns(str(item.get("ticker") or ""))
        direction = str(item.get("direction") or "").upper()
        tkey = make_paper_trade_key(target_day, ticker, direction)
        processed_keys.add(tkey)

        prev_rec = trades_by_key.get(tkey)
        if prev_rec is not None:
            prev_status = str(prev_rec.get("Status") or "")
            if prev_status in ("CLOSED", "SKIPPED") or only_add_new:
                continue

        eff_source = (
            str(prev_rec.get("Source") or source_tag or item.get("source") or "PRIMARY_0935")
            if prev_rec is not None
            else str(item.get("source") or source_tag or "PRIMARY_0935")
        )
        eff_active_from = (
            _parse_active_from(prev_rec.get("Active_From"))
            if (prev_rec is not None and str(prev_rec.get("Active_From") or "").strip())
            else _parse_active_from(default_active_from if default_active_from is not None else item.get("active_from"))
        )
        eff_radar_time = (
            str(prev_rec.get("Radar_Time") or "").strip()
            if (prev_rec is not None and str(prev_rec.get("Radar_Time") or "").strip())
            else str(item.get("radar_time") or eff_active_from.strftime("%H:%M")).strip()
        )

        bundle = intra_bundles.get(f"{ticker}.NS") or intra_bundles.get(ticker)
        sim_row, sim_events = _simulate_single_watchlist_item(
            item=item,
            bundle=bundle,
            target_day=target_day,
            cutoff_time=cutoff_time,
            active_from=eff_active_from,
            source=eff_source,
            radar_time=eff_radar_time,
            max_entry_chase_pct=max_entry_chase_pct,
            take_profit_r_mult=take_profit_r_mult,
        )
        trades_by_key[tkey] = sim_row
        for ev in sim_events:
            sig = (str(ev["Trade_Key"]), str(ev["Event_Type"]), str(ev["Bar_Time"]))
            if sig not in seen_event_sigs:
                seen_event_sigs.add(sig)
                new_events.append(ev)

    if include_existing_active and not replace_date:
        for tkey, prev_rec in list(trades_by_key.items()):
            if tkey in processed_keys or str(prev_rec.get("Date") or "") != day_str:
                continue
            if str(prev_rec.get("Status") or "") not in ("OPEN", "PENDING_TRIGGER"):
                continue
            ticker = _strip_ns(str(prev_rec.get("Ticker") or ""))
            bundle = intra_bundles.get(f"{ticker}.NS") or intra_bundles.get(ticker)
            if bundle is None:
                continue
            syn_item = _item_from_trade_record(prev_rec)
            sim_row, sim_events = _simulate_single_watchlist_item(
                item=syn_item,
                bundle=bundle,
                target_day=target_day,
                cutoff_time=cutoff_time,
                active_from=_parse_active_from(prev_rec.get("Active_From")),
                source=str(prev_rec.get("Source") or "PRIMARY_0935"),
                radar_time=str(prev_rec.get("Radar_Time") or prev_rec.get("Active_From") or "09:35"),
                max_entry_chase_pct=max_entry_chase_pct,
                take_profit_r_mult=take_profit_r_mult,
            )
            trades_by_key[tkey] = sim_row
            for ev in sim_events:
                sig = (str(ev["Trade_Key"]), str(ev["Event_Type"]), str(ev["Bar_Time"]))
                if sig not in seen_event_sigs:
                    seen_event_sigs.add(sig)
                    new_events.append(ev)

    trades_df = pd.DataFrame(list(trades_by_key.values()), columns=PAPER_TRADE_COLUMNS)
    if not trades_df.empty:
        trades_df = trades_df.sort_values(["Date", "Rank", "Ticker"], ascending=[False, True, True]).reset_index(drop=True)
    trades_df = _normalize_paper_trades_df(trades_df)
    trades_df.to_csv(log_dir / PAPER_TRADES_FILENAME, index=False)

    if new_events:
        add_df = pd.DataFrame(new_events, columns=PAPER_EVENT_COLUMNS)
        events_df = pd.concat([existing_events, add_df], ignore_index=True) if not existing_events.empty else add_df
    else:
        events_df = existing_events
    events_df = events_df[PAPER_EVENT_COLUMNS] if not events_df.empty else pd.DataFrame(columns=PAPER_EVENT_COLUMNS)
    events_df.to_csv(log_dir / PAPER_EVENTS_FILENAME, index=False)

    return trades_df, events_df


def append_radar_picks_to_paper(
    radar_items: List[Dict[str, Any]],
    intra_bundles: Dict[str, ArrayBundle],
    target_day: date,
    discovery_time: time,
    eval_cutoff: Optional[time] = None,
    log_dir: Path = DEFAULT_PAPER_DIR,
    take_profit_r_mult: Optional[float] = 2.0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Non-destructively promote selected mid-day radar candidates into the paper book.
    - Existing `OPEN`, `CLOSED`, `SKIPPED`, or `PENDING_TRIGGER` positions for `target_day` are preserved untouched.
    - Newly added picks set `Source="LIVE_RADAR"` and `Active_From` >= `discovery_time` (zero 09:35 backfilling).
    - Leaves the daily primary `watchlist_YYYY-MM-DD.json` snapshot untouched.
    """
    hist = load_radar_history(target_day=target_day, log_dir=log_dir)
    enriched: List[Dict[str, Any]] = []
    for raw_it in (radar_items or []):
        it = dict(raw_it)
        if not it.get("radar_time"):
            tkr = _strip_ns(str(it.get("ticker") or ""))
            dir_u = str(it.get("direction") or "").strip().upper()
            h_rec = hist.get(f"{tkr}__{dir_u}")
            if isinstance(h_rec, dict) and h_rec.get("first_seen_hhmm"):
                it["radar_time"] = str(h_rec["first_seen_hhmm"])
        enriched.append(it)

    mini_payload = {"screener_metadata": {}, "watchlist": enriched}
    return evaluate_and_record_paper_watchlist(
        payload=mini_payload,
        intra_bundles=intra_bundles,
        target_day=target_day,
        cutoff_time=eval_cutoff or discovery_time,
        log_dir=log_dir,
        replace_date=False,
        save_snapshot=False,
        source_tag="LIVE_RADAR",
        default_active_from=_parse_active_from(discovery_time),
        only_add_new=True,
        include_existing_active=True,
        max_entry_chase_pct=None,
        take_profit_r_mult=take_profit_r_mult,
    )


def get_monitor_tickers_for_day(
    payload: Optional[Dict[str, Any]],
    trades_df: Optional[pd.DataFrame],
    target_day: date,
) -> List[str]:
    """Return deduplicated tickers across `payload['watchlist']` and active paper rows for `target_day`."""
    seen: Set[str] = set()
    out: List[str] = []
    for w in ((payload or {}).get("watchlist") or []):
        tkr = _strip_ns(str(w.get("ticker") or ""))
        if tkr and tkr not in seen:
            seen.add(tkr)
            out.append(tkr)
    if trades_df is not None and not trades_df.empty:
        day_str = target_day.isoformat()
        sub = trades_df[
            (trades_df["Date"].astype(str) == day_str)
            & (trades_df["Status"].astype(str).isin(["OPEN", "PENDING_TRIGGER"]))
        ]
        for t in sub["Ticker"].tolist():
            tkr = _strip_ns(str(t or ""))
            if tkr and tkr not in seen:
                seen.add(tkr)
                out.append(tkr)
    return out


def summarize_paper_pnl(
    trades_df: Optional[pd.DataFrame],
    date_filter: Optional[date] = None,
) -> Dict[str, Any]:
    """
    Compute realized (CLOSED), unrealized MTM (OPEN), and combined Net P&L metrics.
    Guarantees `total_gross_inr - total_costs_inr == total_net_inr` across active/closed positions.
    """
    norm = _normalize_paper_trades_df(trades_df) if trades_df is not None else pd.DataFrame(columns=PAPER_TRADE_COLUMNS)
    if date_filter is not None and not norm.empty:
        norm = norm[norm["Date"].astype(str) == date_filter.isoformat()].copy()

    if norm.empty:
        return {
            "total_trades": 0,
            "closed_count": 0,
            "open_count": 0,
            "pending_count": 0,
            "skipped_count": 0,
            "wins": 0,
            "losses": 0,
            "breakeven": 0,
            "win_rate_pct": 0.0,
            "realized_gross_inr": 0.0,
            "realized_costs_inr": 0.0,
            "realized_net_inr": 0.0,
            "unrealized_gross_inr": 0.0,
            "unrealized_costs_inr": 0.0,
            "unrealized_net_inr": 0.0,
            "total_gross_inr": 0.0,
            "total_costs_inr": 0.0,
            "total_net_inr": 0.0,
        }

    status_u = norm["Status"].astype(str).str.strip().str.upper()
    closed_df = norm[status_u == "CLOSED"]
    open_df = norm[status_u == "OPEN"]
    pending_df = norm[status_u == "PENDING_TRIGGER"]
    skipped_df = norm[status_u == "SKIPPED"]

    realized_gross = round(float(closed_df["Gross_PnL_INR"].sum()), 2)
    realized_costs = round(float(closed_df["Costs_INR"].sum()), 2)
    realized_net = round(float(closed_df["Net_PnL_INR"].sum()), 2)

    unrealized_gross = round(float(open_df["Gross_PnL_INR"].sum()), 2)
    unrealized_costs = round(float(open_df["Costs_INR"].sum()), 2)
    unrealized_net = round(float(open_df["Net_PnL_INR"].sum()), 2)

    closed_count = int(len(closed_df))
    wins = int((closed_df["Net_PnL_INR"] > 0).sum()) if closed_count else 0
    losses = int((closed_df["Net_PnL_INR"] < 0).sum()) if closed_count else 0
    breakeven = closed_count - wins - losses

    return {
        "total_trades": int(len(norm)),
        "closed_count": closed_count,
        "open_count": int(len(open_df)),
        "pending_count": int(len(pending_df)),
        "skipped_count": int(len(skipped_df)),
        "wins": wins,
        "losses": losses,
        "breakeven": breakeven,
        "win_rate_pct": round((wins / closed_count) * 100.0, 1) if closed_count else 0.0,
        "realized_gross_inr": realized_gross,
        "realized_costs_inr": realized_costs,
        "realized_net_inr": realized_net,
        "unrealized_gross_inr": unrealized_gross,
        "unrealized_costs_inr": unrealized_costs,
        "unrealized_net_inr": unrealized_net,
        "total_gross_inr": round(realized_gross + unrealized_gross, 2),
        "total_costs_inr": round(realized_costs + unrealized_costs, 2),
        "total_net_inr": round(realized_net + unrealized_net, 2),
    }


def summarize_paper_by_date(trades_df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Return per-session daily breakdown sorted descending by `Date`."""
    cols = [
        "Date",
        "Trades",
        "Closed",
        "Open",
        "Pending",
        "Skipped",
        "Wins",
        "Realized_Net_INR",
        "Open_MTM_INR",
        "Costs_INR",
        "Combined_Net_INR",
    ]
    norm = _normalize_paper_trades_df(trades_df) if trades_df is not None else pd.DataFrame(columns=PAPER_TRADE_COLUMNS)
    if norm.empty:
        return pd.DataFrame(columns=cols)

    rows: List[Dict[str, Any]] = []
    unique_days = sorted({str(d) for d in norm["Date"].tolist() if str(d).strip()}, reverse=True)
    for d_str in unique_days:
        sub = norm[norm["Date"].astype(str) == d_str]
        s = summarize_paper_pnl(sub)
        rows.append(
            {
                "Date": d_str,
                "Trades": s["total_trades"],
                "Closed": s["closed_count"],
                "Open": s["open_count"],
                "Pending": s["pending_count"],
                "Skipped": s["skipped_count"],
                "Wins": s["wins"],
                "Realized_Net_INR": s["realized_net_inr"],
                "Open_MTM_INR": s["unrealized_net_inr"],
                "Costs_INR": s["total_costs_inr"],
                "Combined_Net_INR": s["total_net_inr"],
            }
        )
    return pd.DataFrame(rows, columns=cols)
