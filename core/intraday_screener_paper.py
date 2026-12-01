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
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
    "Quantity",
    "Status",
    "Entry_Trigger",
    "Stop_Loss",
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


def _normalize_paper_trades_df(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure schema completeness and reconcile legacy `OPEN` rows where `Costs_INR`/`Net_PnL_INR` were left 0."""
    if df is None or df.empty:
        return pd.DataFrame(columns=PAPER_TRADE_COLUMNS)
    out = df.copy()
    for col in PAPER_TRADE_COLUMNS:
        if col not in out.columns:
            out[col] = None
    out = out[PAPER_TRADE_COLUMNS]

    num_cols = ["Gross_PnL_INR", "Costs_INR", "Net_PnL_INR", "Live_MTM_INR", "Entry_Price", "Exit_Price", "Live_LTP", "Quantity"]
    for col in num_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)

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
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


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
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Simulate one watchlist pick chronologically across completed bars on `target_day`.
    """
    ticker = _strip_ns(str(item.get("ticker") or ""))
    direction = str(item.get("direction") or "").strip().upper()
    exec_p = item.get("execution_parameters") or {}
    entry_trig = float(exec_p.get("entry_trigger_price") or 0.0)
    sl_price = float(exec_p.get("stop_loss_price") or 0.0)
    qty = int(exec_p.get("calculated_quantity") or 0)
    rank = int(item.get("rank") or 0)
    sector = str(item.get("sector") or "UNKNOWN")

    tkey = make_paper_trade_key(target_day, ticker, direction)
    now_str = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")

    row: Dict[str, Any] = {
        "Trade_Key": tkey,
        "Date": target_day.isoformat(),
        "Ticker": ticker,
        "Sector": sector,
        "Rank": rank,
        "Direction": direction,
        "Quantity": qty,
        "Status": "PENDING_TRIGGER",
        "Entry_Trigger": entry_trig,
        "Stop_Loss": sl_price,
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
    start_sec = day_start + 9 * 3600 + 35 * 60
    cutoff_sec = day_start + cutoff_time.hour * 3600 + cutoff_time.minute * 60 + cutoff_time.second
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

            if bar_t < _ACTIVE_ENTRY_START:
                continue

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
            # 15:10+ MIS Squareoff priority
            if bar_t >= _MIS_SQUAREOFF_TIME:
                exit_px = float(close_px)
                exit_reason = "MIS_SQUAREOFF"
            elif direction == "LONG" and float(lo_px) <= sl_price:
                exit_px = min(sl_price, float(open_px))
                exit_reason = "STOP_LOSS"
            elif direction == "SHORT" and float(hi_px) >= sl_price:
                exit_px = max(sl_price, float(open_px))
                exit_reason = "STOP_LOSS"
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


def evaluate_and_record_paper_watchlist(
    payload: Dict[str, Any],
    intra_bundles: Dict[str, ArrayBundle],
    target_day: date,
    cutoff_time: time,
    log_dir: Path = DEFAULT_PAPER_DIR,
    replace_date: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evaluate all watchlist items against intraday bars and persist idempotently to CSV/JSON logs.
    - When `replace_date=True` (fresh screener run), prior trades/events for `target_day` are replaced
      while all other logged dates remain intact.
    - When `replace_date=False` (live monitor refresh), CLOSED/SKIPPED rows are preserved unchanged.
    """
    log_dir.mkdir(parents=True, exist_ok=True)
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

    watchlist = payload.get("watchlist") or []
    for item in watchlist:
        ticker = _strip_ns(str(item.get("ticker") or ""))
        direction = str(item.get("direction") or "").upper()
        tkey = make_paper_trade_key(target_day, ticker, direction)

        prev_rec = trades_by_key.get(tkey)
        if prev_rec is not None and str(prev_rec.get("Status") or "") in ("CLOSED", "SKIPPED"):
            continue

        bundle = intra_bundles.get(f"{ticker}.NS") or intra_bundles.get(ticker)
        sim_row, sim_events = _simulate_single_watchlist_item(
            item=item,
            bundle=bundle,
            target_day=target_day,
            cutoff_time=cutoff_time,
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
