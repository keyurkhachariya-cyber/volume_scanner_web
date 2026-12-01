"""
Live Forward-Testing (Paper Trading) Engine & Persistent Entry/Exit Logger for Mode A ORB Strategies.

Evaluates 1-minute ORB setups strictly on completed 1-minute candles without executing any broker orders:
- Whenever an ENTRY rule triggers, immediately records the entry row (`Status = OPEN`) to `orb_forward_trades.csv`
  and appends an `ENTRY` audit event to `orb_forward_events.csv`.
- Tracks open positions bar-by-bar against exact SL / EOD Exit rules and live MTM, without premature EOD close.
- Whenever Stop Loss or EOD Exit triggers on a closed candle, updates the trade to `Status = CLOSED` in
  `orb_forward_trades.csv` and appends an `EXIT` audit event to `orb_forward_events.csv`.
- Strictly idempotent: repeated polls across auto-refresh ticks or restarts never duplicate entries or exits,
  and never overwrite an already-locked entry price or SL level.
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, time
import io
import json
import os
from pathlib import Path
import threading
import time as pytime
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
from urllib.parse import quote as _url_quote
import uuid

import numpy as np
import pandas as pd
import requests

from core.holidays import get_holidays, is_market_open, is_wss_active_window
from core.orb_backtest import (
    DEFAULT_EXIT_MINUTE,
    DEFAULT_GAP_SLIPPAGE_PTS,
    FIRST_HOUR_OPEN_MAX_MIN,
    MARKET_OPEN_MIN,
    MECH_BREAKOUT,
    MECH_RETEST,
    MECH_REVERSAL,
    RANGE_ALL,
    RANGE_GT,
    RANGE_LTE,
    SL_FIXED_PCT,
    SL_OPPOSITE_BOUNDARY,
    SL_RANGE_MIDPOINT,
    OrbConfig,
    SetupSpec,
    _check_gap_slippage_entry,
    _eval_setup_spec,
    _find_dual_cross_rel_pos,
    _fmt_minute,
    _passes_range_filter,
    get_expiry_and_dte,
)
from core.orb_data import (
    NIFTY_INSTRUMENT_KEY,
    NIFTY_SYMBOL,
    _bundles_to_df,
    _finalize_ohlcv_df,
    empty_ohlcv_df,
    fetch_upstox_1m_range,
    resolve_orb_instrument_key,
)
from core.utils import IST, PROJECT_ROOT, decode_json_response, localize_ist
from providers.upstox.provider import _UPSTOX_API_BASE, _parse_upstox_candles
from providers.upstox.stream import get_active_upstox_stream, get_or_start_upstox_stream
from providers.yahoo.provider import YahooProvider

DEFAULT_FORWARD_DIR = PROJECT_ROOT / "forward_test_logs"
TRADES_FILENAME = "orb_forward_trades.csv"
EVENTS_FILENAME = "orb_forward_events.csv"
SIGNALS_FILENAME = "orb_forward_signals.jsonl"
CONFIG_FILENAME = "orb_forward_config.json"

FORWARD_TRADE_COLUMNS: List[str] = [
    "Trade_Key",
    "Date",
    "Year",
    "Weekday",
    "Expiry",
    "DTE",
    "Strategy",
    "Symbol",
    "Setup",
    "Direction",
    "Status",
    "OR_High",
    "OR_Low",
    "OR_Pct",
    "Entry_Time",
    "Entry_Price",
    "SL_Level",
    "Exit_Time",
    "Exit_Price",
    "Exit_Reason",
    "Gross_Points",
    "Net_Points",
    "Gross_Pct",
    "Net_Pct",
    "Cost_Bps",
    "SL_Mode",
    "Exit_Rule_Time",
    "Entry_Logged_At",
    "Exit_Logged_At",
    "Warning",
    "Data_Source",
]

FORWARD_EVENT_COLUMNS: List[str] = [
    "Event_Logged_At",
    "Event_Type",
    "Trade_Key",
    "Date",
    "Strategy",
    "Symbol",
    "Setup",
    "Direction",
    "Bar_Time",
    "Price",
    "SL_Level",
    "OR_High",
    "OR_Low",
    "OR_Pct",
    "Reason",
    "Gross_Points",
    "Net_Points",
    "Gross_Pct",
    "Net_Pct",
    "Warning",
    "Data_Source",
]

_TRADE_FLOAT_COLS = (
    "OR_High",
    "OR_Low",
    "OR_Pct",
    "Entry_Price",
    "SL_Level",
    "Exit_Price",
    "Gross_Points",
    "Net_Points",
    "Gross_Pct",
    "Net_Pct",
    "Cost_Bps",
)
_EVENT_FLOAT_COLS = (
    "Price",
    "SL_Level",
    "OR_High",
    "OR_Low",
    "OR_Pct",
    "Gross_Points",
    "Net_Points",
    "Gross_Pct",
    "Net_Pct",
)

_FILE_LOCK = threading.Lock()
_SEED_COOLDOWN_LOCK = threading.Lock()
_SEED_COOLDOWN_UNTIL: Dict[Tuple[str, date], Tuple[float, Optional[str]]] = {}
_SEED_RETRY_COOLDOWN_SEC = 15.0


def default_nifty_forward_recipes() -> List[Dict[str, Any]]:
    """Return the 3 canonical NIFTY 50 ORB recipes as starter forward-test strategies."""
    return [
        {
            "id": "nifty_60m_breakout",
            "label": "NIFTY · 60m Breakout (> 0.50%)",
            "include": True,
            "symbol": NIFTY_SYMBOL,
            "is_nifty": True,
            "spec": SetupSpec("60m Breakout", MECH_BREAKOUT, 60, RANGE_GT, 0.5, cutoff_minute=12 * 60),
            "exit_minute": DEFAULT_EXIT_MINUTE,
            "sl_mode": SL_OPPOSITE_BOUNDARY,
            "fixed_sl_pct": 0.5,
            "cost_bps": 0.0,
            "allow_directions": ("Long", "Short"),
            "exclude_dtes": (),
        },
        {
            "id": "nifty_30m_retest",
            "label": "NIFTY · 30m Retest (<= 0.50%)",
            "include": True,
            "symbol": NIFTY_SYMBOL,
            "is_nifty": True,
            "spec": SetupSpec("30m Retest", MECH_RETEST, 30, RANGE_LTE, 0.5, cutoff_minute=None, retest_window_mins=60),
            "exit_minute": DEFAULT_EXIT_MINUTE,
            "sl_mode": SL_OPPOSITE_BOUNDARY,
            "fixed_sl_pct": 0.5,
            "cost_bps": 0.0,
            "allow_directions": ("Long", "Short"),
            "exclude_dtes": (),
        },
        {
            "id": "nifty_5m_reversal",
            "label": "NIFTY · 5m Reversal (All)",
            "include": True,
            "symbol": NIFTY_SYMBOL,
            "is_nifty": True,
            "spec": SetupSpec("5m Reversal", MECH_REVERSAL, 5, RANGE_ALL, 0.5, cutoff_minute=12 * 60),
            "exit_minute": DEFAULT_EXIT_MINUTE,
            "sl_mode": SL_OPPOSITE_BOUNDARY,
            "fixed_sl_pct": 0.5,
            "cost_bps": 0.0,
            "allow_directions": ("Long", "Short"),
            "exclude_dtes": (),
        },
    ]


def serialize_forward_recipes(recipes: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert recipe dicts (including SetupSpec dataclass) into plain JSON-serializable payloads."""
    out: List[Dict[str, Any]] = []
    for r in recipes:
        spec = r.get("spec")
        spec_dict = (
            {
                "name": spec.name,
                "mechanism": spec.mechanism,
                "or_minutes": int(spec.or_minutes),
                "range_op": spec.range_op,
                "range_threshold_pct": float(spec.range_threshold_pct),
                "cutoff_minute": int(spec.cutoff_minute) if spec.cutoff_minute is not None else None,
                "retest_window_mins": int(spec.retest_window_mins),
            }
            if isinstance(spec, SetupSpec)
            else dict(spec or {})
        )
        out.append(
            {
                "id": str(r.get("id") or "strategy"),
                "label": str(r.get("label") or spec_dict.get("name") or "ORB Strategy"),
                "include": bool(r.get("include", True)),
                "symbol": str(r.get("symbol") or NIFTY_SYMBOL),
                "is_nifty": bool(r.get("is_nifty", True)),
                "spec": spec_dict,
                "exit_minute": int(r.get("exit_minute", DEFAULT_EXIT_MINUTE)),
                "sl_mode": str(r.get("sl_mode", SL_OPPOSITE_BOUNDARY)),
                "fixed_sl_pct": float(r.get("fixed_sl_pct", 0.5)),
                "cost_bps": float(r.get("cost_bps", 0.0)),
                "allow_directions": list(r.get("allow_directions") or ["Long", "Short"]),
                "exclude_dtes": [int(d) for d in (r.get("exclude_dtes") or [])],
            }
        )
    return out


def deserialize_forward_recipes(raw_items: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Rehydrate serialized JSON recipe dicts back into runtime recipes with SetupSpec objects."""
    out: List[Dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        raw_spec = item.get("spec")
        if isinstance(raw_spec, SetupSpec):
            spec = raw_spec
        elif isinstance(raw_spec, dict):
            spec = SetupSpec(
                name=str(raw_spec.get("name") or item.get("label") or "ORB Setup"),
                mechanism=str(raw_spec.get("mechanism") or MECH_BREAKOUT),
                or_minutes=int(raw_spec.get("or_minutes", 60)),
                range_op=str(raw_spec.get("range_op", RANGE_ALL)),
                range_threshold_pct=float(raw_spec.get("range_threshold_pct", 0.5)),
                cutoff_minute=int(raw_spec["cutoff_minute"]) if raw_spec.get("cutoff_minute") is not None else None,
                retest_window_mins=int(raw_spec.get("retest_window_mins", 60)),
            )
        else:
            continue
        out.append(
            {
                "id": str(item.get("id") or "strategy"),
                "label": str(item.get("label") or spec.name),
                "include": bool(item.get("include", True)),
                "symbol": str(item.get("symbol") or NIFTY_SYMBOL),
                "is_nifty": bool(item.get("is_nifty", True)),
                "spec": spec,
                "exit_minute": int(item.get("exit_minute", DEFAULT_EXIT_MINUTE)),
                "sl_mode": str(item.get("sl_mode", SL_OPPOSITE_BOUNDARY)),
                "fixed_sl_pct": float(item.get("fixed_sl_pct", 0.5)),
                "cost_bps": float(item.get("cost_bps", 0.0)),
                "allow_directions": tuple(item.get("allow_directions") or ("Long", "Short")),
                "exclude_dtes": tuple(int(d) for d in (item.get("exclude_dtes") or ())),
            }
        )
    return out


def save_forward_config(
    recipes: Iterable[Dict[str, Any]],
    log_dir: Path = DEFAULT_FORWARD_DIR,
) -> Path:
    """Persist monitored forward-test recipes to JSON so headless runner stays in sync with UI."""
    cfg_path = Path(log_dir) / CONFIG_FILENAME
    payload = {"recipes": serialize_forward_recipes(recipes)}
    with _FILE_LOCK:
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cfg_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_path, cfg_path)
    return cfg_path


def load_forward_config(log_dir: Path = DEFAULT_FORWARD_DIR) -> Optional[List[Dict[str, Any]]]:
    """Load persisted forward-test strategy config if present and valid."""
    cfg_path = Path(log_dir) / CONFIG_FILENAME
    if not cfg_path.exists():
        return None
    try:
        payload = json.loads(cfg_path.read_text(encoding="utf-8"))
        recipes = deserialize_forward_recipes(payload.get("recipes") or [])
        return recipes or None
    except Exception:
        return None


def _empty_df(columns: List[str]) -> pd.DataFrame:
    return pd.DataFrame({col: pd.Series(dtype="object") for col in columns})


def _normalize_journal_df(
    df: Optional[pd.DataFrame],
    columns: List[str],
    float_cols: Tuple[str, ...],
) -> pd.DataFrame:
    if df is None or df.empty:
        return _empty_df(columns)
    work = df.copy()
    for col in columns:
        if col not in work.columns:
            work[col] = np.nan if col in float_cols else ""
    work = work[columns]
    for col in float_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    for int_col in ("Year", "DTE"):
        if int_col in work.columns:
            work[int_col] = pd.to_numeric(work[int_col], errors="coerce").fillna(0).astype(int)
    for col in columns:
        if col not in float_cols and col not in ("Year", "DTE"):
            work[col] = work[col].fillna("").astype(str)
    return work.reset_index(drop=True)


def _atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".csv.tmp")
    df.to_csv(tmp_path, index=False, encoding="utf-8")
    os.replace(tmp_path, path)


def _load_csv_normalized(
    path: Path,
    columns: List[str],
    float_cols: Tuple[str, ...],
) -> pd.DataFrame:
    if not path.exists():
        return _empty_df(columns)
    try:
        raw = pd.read_csv(path, dtype=str)
    except Exception:
        return _empty_df(columns)
    return _normalize_journal_df(raw, columns, float_cols)


def load_forward_trades(log_dir: Path = DEFAULT_FORWARD_DIR) -> pd.DataFrame:
    """Load persisted forward-test trade journal (`orb_forward_trades.csv`)."""
    with _FILE_LOCK:
        return _load_csv_normalized(Path(log_dir) / TRADES_FILENAME, FORWARD_TRADE_COLUMNS, _TRADE_FLOAT_COLS)


def load_forward_events(log_dir: Path = DEFAULT_FORWARD_DIR) -> pd.DataFrame:
    """Load persisted forward-test entry/exit event ledger (`orb_forward_events.csv`)."""
    with _FILE_LOCK:
        return _load_csv_normalized(Path(log_dir) / EVENTS_FILENAME, FORWARD_EVENT_COLUMNS, _EVENT_FLOAT_COLS)


def load_forward_signals(log_dir: Path = DEFAULT_FORWARD_DIR) -> List[Dict[str, Any]]:
    """Load structured JSON signal payloads logged in `orb_forward_signals.jsonl`."""
    sig_path = Path(log_dir) / SIGNALS_FILENAME
    with _FILE_LOCK:
        if not sig_path.exists():
            return []
        rows: List[Dict[str, Any]] = []
        try:
            for line in sig_path.read_text(encoding="utf-8").splitlines():
                txt = line.strip()
                if not txt:
                    continue
                obj = json.loads(txt)
                if isinstance(obj, dict):
                    rows.append(obj)
        except Exception:
            return []
        return rows


def clear_forward_logs(
    log_dir: Path = DEFAULT_FORWARD_DIR,
    date_filter: Optional[date] = None,
) -> None:
    """Clear all forward-test logs or remove entries only for `date_filter`."""
    base = Path(log_dir)
    trades_path = base / TRADES_FILENAME
    events_path = base / EVENTS_FILENAME
    signals_path = base / SIGNALS_FILENAME
    with _FILE_LOCK:
        if date_filter is None:
            for p in (trades_path, events_path, signals_path):
                if p.exists():
                    p.unlink()
            return
        d_str = date_filter.isoformat()
        tdf = _load_csv_normalized(trades_path, FORWARD_TRADE_COLUMNS, _TRADE_FLOAT_COLS)
        edf = _load_csv_normalized(events_path, FORWARD_EVENT_COLUMNS, _EVENT_FLOAT_COLS)
        if not tdf.empty:
            _atomic_write_csv(tdf[tdf["Date"] != d_str].reset_index(drop=True), trades_path)
        if not edf.empty:
            _atomic_write_csv(edf[edf["Date"] != d_str].reset_index(drop=True), events_path)
        if signals_path.exists():
            try:
                kept = [
                    line for line in signals_path.read_text(encoding="utf-8").splitlines()
                    if line.strip() and not str(json.loads(line).get("tradeKey", "")).startswith(f"{d_str}::")
                ]
                tmp_sig = signals_path.with_suffix(".jsonl.tmp")
                tmp_sig.write_text(("\n".join(kept) + "\n") if kept else "", encoding="utf-8")
                os.replace(tmp_sig, signals_path)
            except Exception:
                pass


def import_forward_logs(
    trades_bytes: Optional[bytes] = None,
    events_bytes: Optional[bytes] = None,
    log_dir: Path = DEFAULT_FORWARD_DIR,
) -> Tuple[int, int]:
    """Merge backed-up CSV bytes into local forward-test logs (deduped by Trade_Key / Event)."""
    base = Path(log_dir)
    trades_path = base / TRADES_FILENAME
    events_path = base / EVENTS_FILENAME
    added_trades = 0
    added_events = 0

    with _FILE_LOCK:
        if trades_bytes:
            inc_t = _normalize_journal_df(
                pd.read_csv(io.BytesIO(trades_bytes), dtype=str),
                FORWARD_TRADE_COLUMNS,
                _TRADE_FLOAT_COLS,
            )
            if not inc_t.empty:
                cur_t = _load_csv_normalized(trades_path, FORWARD_TRADE_COLUMNS, _TRADE_FLOAT_COLS)
                before_n = len(cur_t)
                merged_t = pd.concat([cur_t, inc_t], ignore_index=True)
                # Prefer CLOSED over OPEN for identical Trade_Key
                merged_t["_closed_rank"] = (merged_t["Status"].str.upper() == "CLOSED").astype(int)
                merged_t = (
                    merged_t.sort_values(["Date", "Entry_Time", "_closed_rank"], kind="mergesort")
                    .drop_duplicates(subset=["Trade_Key"], keep="last")
                    .drop(columns=["_closed_rank"])
                    .reset_index(drop=True)
                )
                added_trades = max(0, len(merged_t) - before_n)
                _atomic_write_csv(merged_t, trades_path)

        if events_bytes:
            inc_e = _normalize_journal_df(
                pd.read_csv(io.BytesIO(events_bytes), dtype=str),
                FORWARD_EVENT_COLUMNS,
                _EVENT_FLOAT_COLS,
            )
            if not inc_e.empty:
                cur_e = _load_csv_normalized(events_path, FORWARD_EVENT_COLUMNS, _EVENT_FLOAT_COLS)
                before_e = len(cur_e)
                merged_e = (
                    pd.concat([cur_e, inc_e], ignore_index=True)
                    .drop_duplicates(subset=["Trade_Key", "Event_Type"], keep="first")
                    .reset_index(drop=True)
                )
                added_events = max(0, len(merged_e) - before_e)
                _atomic_write_csv(merged_e, events_path)

    return added_trades, added_events


def _is_nifty_symbol(symbol: str) -> bool:
    up = (symbol or "").strip().upper()
    return up in ("NIFTY 50", "NIFTY", "^NSEI", NIFTY_INSTRUMENT_KEY.upper())


def _yahoo_ticker(symbol: str) -> str:
    if _is_nifty_symbol(symbol):
        return "^NSEI"
    cleaned = (symbol or "").strip().upper()
    return cleaned if cleaned.endswith((".NS", ".BO")) else f"{cleaned}.NS"


def _canonical_stream_symbol(symbol: str) -> str:
    if _is_nifty_symbol(symbol):
        return NIFTY_SYMBOL
    return _yahoo_ticker(symbol)


def _fetch_upstox_intraday_bundle(
    instrument_key: str,
    access_token: str,
    timeout: int = 8,
) -> Tuple[Optional[Dict[str, np.ndarray]], Optional[str]]:
    """Fetch today's 1-minute intraday candle bundle from Upstox v3."""
    clean_tok = (access_token or "").strip()
    if not clean_tok or not instrument_key:
        return None, "Missing Upstox token or instrument key."
    enc_key = _url_quote(instrument_key, safe="")
    url = f"{_UPSTOX_API_BASE}/v3/historical-candle/intraday/{enc_key}/minutes/1"
    try:
        resp = requests.get(
            url,
            headers={
                "Accept": "application/json",
                "Authorization": f"Bearer {clean_tok}",
            },
            timeout=timeout,
        )
    except Exception as exc:
        return None, f"Upstox intraday request error: {exc}"

    if resp.status_code in (401, 403):
        return None, f"Upstox rejected token (HTTP {resp.status_code})."
    if resp.status_code == 429:
        return None, "Upstox intraday rate limit hit (HTTP 429)."
    if resp.status_code != 200:
        return None, f"Upstox intraday HTTP {resp.status_code}."

    try:
        payload = decode_json_response(resp)
    except Exception as exc:
        return None, f"Upstox intraday decode error: {exc}"

    bundle, ok = _parse_upstox_candles(payload)
    if not ok:
        return None, "Upstox intraday returned error status."
    return bundle, None


def _fetch_upstox_intraday_1m(
    instrument_key: str,
    access_token: str,
    timeout: int = 8,
) -> Tuple[pd.DataFrame, Optional[str]]:
    """Fetch today's 1-minute intraday candles from Upstox v3."""
    bundle, err = _fetch_upstox_intraday_bundle(instrument_key, access_token, timeout=timeout)
    if bundle is None:
        return empty_ohlcv_df(), err
    return _bundles_to_df([bundle]), None


def fetch_intraday_1m_bars(
    symbol: str,
    target_date: Optional[date] = None,
    access_token: str = "",
    timeout: int = 8,
    use_live_ws: bool = False,
    now_ist: Optional[datetime] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Fetch `target_date` 1-minute OHLCV bars using broker-first adapter semantics:
    1. Live Upstox v3 WebSocket (`UpstoxMarketStream`) 1m OHLC + morning REST backfill when `use_live_ws=True` during WSS window.
    2. Upstox v3 Intraday/Historical 1m REST when token is present.
    3. Yahoo Finance Open API (^NSEI / <SYM>.NS, 1m) when unauthenticated or when broker fails.
    """
    cur_ist = now_ist if now_ist is not None else datetime.now(IST)
    if cur_ist.tzinfo is None:
        cur_ist = localize_ist(cur_ist)
    else:
        cur_ist = cur_ist.astimezone(IST)

    today_ist = cur_ist.date()
    eff_date = target_date or today_ist
    clean_tok = (access_token or "").strip()

    meta: Dict[str, Any] = {
        "symbol": symbol,
        "target_date": eff_date,
        "data_source": "Yahoo Finance (Open API)",
        "fallback_reason": None,
        "live_ltp": None,
        "live_ts_sec": None,
        "ws_connected": False,
        "ws_blocked": False,
        "ws_ticks": 0,
        "error": None,
    }

    df_out = empty_ohlcv_df()
    upstox_err: Optional[str] = None
    wss_window_now = is_wss_active_window(cur_ist, background_refresh=True)

    if clean_tok:
        ikey = NIFTY_INSTRUMENT_KEY if _is_nifty_symbol(symbol) else resolve_orb_instrument_key(symbol)
        q_sym = _canonical_stream_symbol(symbol)
        if not ikey:
            upstox_err = f"Could not resolve Upstox key for {symbol}."
        else:
            stream = None
            rest_bundle: Optional[Dict[str, Any]] = None

            if eff_date == today_ist and use_live_ws:
                stream = get_or_start_upstox_stream(clean_tok, {ikey: q_sym}, auto_start=wss_window_now)
                if stream is not None:
                    st_info = stream.get_status()
                    meta["ws_connected"] = bool(st_info.get("ws_connected"))
                    meta["ws_blocked"] = bool(st_info.get("ws_blocked"))
                    meta["ws_ticks"] = int(st_info.get("ticks") or 0)
                    meta["last_tick_age_s"] = st_info.get("last_tick_age_s")

                    # Seed morning 1m bars once per WS connection (and backfill gaps on reconnect)
                    seed_cd_err: Optional[str] = None
                    if stream.needs_symbol_ohlc_seed(today_ist, q_sym):
                        cd_key = (q_sym, today_ist)
                        in_cd = False
                        with _SEED_COOLDOWN_LOCK:
                            cd_rec = _SEED_COOLDOWN_UNTIL.get(cd_key)
                            if cd_rec is not None and pytime.monotonic() < cd_rec[0]:
                                in_cd = True
                                seed_cd_err = cd_rec[1]
                        if not in_cd:
                            rest_bundle, upstox_err = _fetch_upstox_intraday_bundle(ikey, clean_tok, timeout=timeout)
                            if rest_bundle is not None:
                                stream.seed_symbol_intraday_ohlc(today_ist, q_sym, rest_bundle)
                                with _SEED_COOLDOWN_LOCK:
                                    _SEED_COOLDOWN_UNTIL.pop(cd_key, None)
                            else:
                                with _SEED_COOLDOWN_LOCK:
                                    _SEED_COOLDOWN_UNTIL[cd_key] = (
                                        pytime.monotonic() + _SEED_RETRY_COOLDOWN_SEC,
                                        upstox_err,
                                    )
                        elif seed_cd_err:
                            upstox_err = seed_cd_err

                    q = stream.get_live_quote(q_sym)
                    if q and q.get("feed_date") == today_ist and q.get("ltp") is not None:
                        meta["live_ltp"] = float(q["ltp"])
                        meta["live_ts_sec"] = q.get("tick_sec")

                    if meta["ws_connected"] and not meta["ws_blocked"]:
                        ws_bundle = stream.get_minute_ohlc_bundle(q_sym, today_ist)
                        if ws_bundle is not None:
                            ws_df = _bundles_to_df([ws_bundle])
                            day_df = ws_df[ws_df["date"] == today_ist].reset_index(drop=True)
                            if not day_df.empty:
                                meta["data_source"] = "Upstox v3 WSS"
                                if meta["live_ltp"] is None:
                                    meta["live_ltp"] = float(day_df["close"].iloc[-1])
                                    meta["live_ts_sec"] = int(day_df["ts_sec"].iloc[-1])
                                return day_df, meta

            # Fallback to Upstox REST intraday/historical when WS is off, warming up, or blocked
            if eff_date >= today_ist:
                if rest_bundle is not None:
                    up_df = _bundles_to_df([rest_bundle])
                elif not (use_live_ws and stream is not None and upstox_err):
                    up_df, upstox_err = _fetch_upstox_intraday_1m(ikey, clean_tok, timeout=timeout)
                else:
                    up_df = empty_ohlcv_df()

                active_stream = stream if stream is not None else get_active_upstox_stream(clean_tok)
                if active_stream is not None and eff_date == today_ist and meta["live_ltp"] is None:
                    q = active_stream.get_live_quote(q_sym)
                    if q and q.get("feed_date") == today_ist and q.get("ltp") is not None:
                        meta["live_ltp"] = float(q["ltp"])
                        meta["live_ts_sec"] = q.get("tick_sec")
            else:
                up_df, _, upstox_err = fetch_upstox_1m_range(
                    ikey, eff_date, eff_date, access_token=clean_tok, timeout=timeout
                )

            if not up_df.empty:
                day_df = up_df[up_df["date"] == eff_date].reset_index(drop=True)
                if not day_df.empty:
                    df_out = day_df
                    meta["data_source"] = "Upstox v3 Intraday" if eff_date == today_ist else "Upstox v3"
                    if stream is not None and use_live_ws and wss_window_now:
                        st_err = stream.get_status().get("error")
                        if st_err:
                            meta["fallback_reason"] = f"WSS -> Intraday REST ({st_err})"
                    if meta["live_ltp"] is None:
                        meta["live_ltp"] = float(day_df["close"].iloc[-1])
                        meta["live_ts_sec"] = int(day_df["ts_sec"].iloc[-1])
                    return df_out, meta

    # Open API fallback (or primary when no broker token is set)
    y_sym = _yahoo_ticker(symbol)
    try:
        bundles, failed = YahooProvider().fetch_bars([(y_sym, "5d")], interval="1m")
        y_bundle = bundles.get(y_sym)
        if y_bundle is not None:
            y_df = _bundles_to_df([y_bundle])
            day_df = y_df[y_df["date"] == eff_date].reset_index(drop=True)
            if not day_df.empty:
                df_out = day_df
                if clean_tok and upstox_err:
                    meta["data_source"] = "Upstox → Yahoo Open API"
                    meta["fallback_reason"] = upstox_err
                elif clean_tok:
                    meta["data_source"] = "Upstox → Yahoo Open API"
                    meta["fallback_reason"] = "Upstox intraday returned no bars yet"
                else:
                    meta["data_source"] = "Yahoo Finance (Open API)"
                if meta["live_ltp"] is None:
                    meta["live_ltp"] = float(day_df["close"].iloc[-1])
                    meta["live_ts_sec"] = int(day_df["ts_sec"].iloc[-1])
                return df_out, meta
        if failed and not upstox_err:
            meta["error"] = f"Yahoo Finance failed to return 1m bars for {y_sym}."
    except Exception as exc:
        meta["error"] = f"Yahoo Open API error: {exc}"

    if upstox_err:
        meta["fallback_reason"] = upstox_err
        if not meta["error"]:
            meta["error"] = upstox_err
    return df_out, meta


def _parse_hhmm(hhmm: str) -> Optional[int]:
    txt = (hhmm or "").strip()
    if ":" not in txt:
        return None
    try:
        hh, mm = txt.split(":", 1)
        return int(hh) * 60 + int(mm)
    except (TypeError, ValueError):
        return None


def _split_completed_and_forming(
    bars_df: Optional[pd.DataFrame],
    target_date: date,
    as_of_ist: datetime,
) -> Tuple[pd.DataFrame, Optional[Dict[str, Any]], bool]:
    """
    Split `bars_df` for `target_date` into strictly completed regular 1m candles (09:15..15:29)
    and an optional currently-forming minute candle (for live LTP/MTM preview only).
    """
    if bars_df is None or bars_df.empty:
        session_finished = (
            as_of_ist.date() > target_date
            or (as_of_ist.date() == target_date and as_of_ist.time() >= time(15, 30))
        )
        return empty_ohlcv_df(), None, session_finished

    work = bars_df[
        (bars_df["date"] == target_date)
        & (bars_df["minute_of_day"] >= MARKET_OPEN_MIN)
        & (bars_df["minute_of_day"] <= 15 * 60 + 29)
    ].copy()
    if work.empty:
        session_finished = (
            as_of_ist.date() > target_date
            or (as_of_ist.date() == target_date and as_of_ist.time() >= time(15, 30))
        )
        return empty_ohlcv_df(), None, session_finished

    work = work.sort_values("ts_sec", kind="mergesort").reset_index(drop=True)
    as_of_date = as_of_ist.date()
    session_finished = (
        as_of_date > target_date
        or (as_of_date == target_date and as_of_ist.time() >= time(15, 30))
    )
    if as_of_date < target_date:
        return empty_ohlcv_df(), None, False

    cutoff_clock_min = (15 * 60 + 30) if session_finished else (as_of_ist.hour * 60 + as_of_ist.minute)
    completed = work[work["minute_of_day"] < cutoff_clock_min].reset_index(drop=True)

    forming_bar: Optional[Dict[str, Any]] = None
    if not session_finished:
        forming_rows = work[work["minute_of_day"] == cutoff_clock_min]
        if not forming_rows.empty:
            r = forming_rows.iloc[-1]
            forming_bar = {
                "minute_of_day": int(r["minute_of_day"]),
                "open": float(r["open"]),
                "high": float(r["high"]),
                "low": float(r["low"]),
                "close": float(r["close"]),
            }

    return completed, forming_bar, session_finished


def _compute_sl_level(
    entry_px: float,
    direction: int,
    or_high: float,
    or_low: float,
    sl_mode: str,
    fixed_sl_pct: float,
) -> float:
    if sl_mode == SL_RANGE_MIDPOINT:
        return 0.5 * (or_high + or_low)
    if sl_mode == SL_FIXED_PCT:
        frac = float(fixed_sl_pct) / 100.0
        return entry_px * (1.0 - frac if direction > 0 else 1.0 + frac)
    return or_low if direction > 0 else or_high


def _eval_exit_incremental(
    entry_min: int,
    direction: int,
    sl_lvl: float,
    sl_mode: str,
    exit_minute: int,
    mins: np.ndarray,
    closes: np.ndarray,
    session_finished: bool,
) -> Optional[Tuple[str, float, str]]:
    """
    Evaluate completed 1m bars after `entry_min` up to `exit_minute` for SL hit or EOD square-off.
    At exact `exit_minute`, Time_Square_Off (EOD Close) has priority over Stop Loss.
    Returns `(exit_time, exit_px, exit_reason)` if exited, else `None` (trade remains OPEN).
    """
    strict_cmp = (sl_mode == SL_OPPOSITE_BOUNDARY)
    post_idx = np.flatnonzero((mins > entry_min) & (mins < exit_minute))

    if len(post_idx) > 0:
        post_c = closes[post_idx]
        if direction > 0:
            hit_mask = (post_c < sl_lvl) if strict_cmp else (post_c <= sl_lvl)
        else:
            hit_mask = (post_c > sl_lvl) if strict_cmp else (post_c >= sl_lvl)
        if hit_mask.any():
            rel_j = int(np.argmax(hit_mask))
            ex_idx = int(post_idx[rel_j])
            return _fmt_minute(int(mins[ex_idx])), float(closes[ex_idx]), "Stop Loss"

    # EOD close triggers ONLY when exit_minute bar is completed or session has ended
    completed_max_min = int(mins[-1]) if len(mins) else -1
    eod_reached = session_finished or (completed_max_min >= exit_minute)
    if eod_reached and len(mins) > 0:
        eod_candidates = np.flatnonzero((mins >= entry_min) & (mins <= exit_minute))
        if len(eod_candidates) > 0:
            eod_idx = int(eod_candidates[-1])
            return _fmt_minute(int(mins[eod_idx])), float(closes[eod_idx]), "EOD Close"

    return None


def _describe_waiting_detail(
    mins: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    or_high: float,
    or_low: float,
    spec: SetupSpec,
    or_end_min: int,
    scan_end: int,
    invalidate_dual_cross: bool = True,
) -> Tuple[str, str]:
    """Describe live setup state/detail (including DEAD invalidations) while awaiting entry."""
    scan_idx = np.flatnonzero((mins >= or_end_min) & (mins < scan_end))
    cut_txt = _fmt_minute(scan_end)
    if len(scan_idx) == 0:
        return "WAITING_SIGNAL", f"OR [{or_low:.2f}–{or_high:.2f}] locked · Watching outside range until {cut_txt}"

    dual_pos = (
        _find_dual_cross_rel_pos(highs, lows, or_high, or_low, scan_idx)
        if invalidate_dual_cross
        else None
    )

    sub_c = closes[scan_idx]
    bo_mask = (sub_c > or_high) | (sub_c < or_low)
    if not bo_mask.any():
        if dual_pos is not None:
            d_t = _fmt_minute(int(mins[scan_idx[dual_pos]]))
            return "DEAD", f"DEAD: Dual-boundary cross @ {d_t} invalidated setup"
        if spec.mechanism == MECH_BREAKOUT:
            return "WAITING_SIGNAL", f"Watching 1m close > {or_high:.2f} or < {or_low:.2f} before {cut_txt}"
        return "WAITING_SIGNAL", f"OR [{or_low:.2f}–{or_high:.2f}] locked · Waiting for 1st breakout before {cut_txt}"

    first_pos = int(np.argmax(bo_mask))
    if dual_pos is not None and dual_pos <= first_pos:
        d_t = _fmt_minute(int(mins[scan_idx[dual_pos]]))
        return "DEAD", f"DEAD: Dual-boundary cross @ {d_t} invalidated setup"

    first_idx = int(scan_idx[first_pos])
    init_dir = 1 if closes[first_idx] > or_high else -1
    first_t = _fmt_minute(int(mins[first_idx]))
    dir_txt = "Long" if init_dir > 0 else "Short"

    if spec.mechanism == MECH_RETEST:
        deadline_min = min(int(mins[first_idx]) + int(spec.retest_window_mins), scan_end)
        dl_txt = _fmt_minute(deadline_min)
        reentered = False
        expired = False
        for rel_pos, idx in enumerate(scan_idx[first_pos + 1 :], start=first_pos + 1):
            if dual_pos is not None and dual_pos <= rel_pos:
                d_t = _fmt_minute(int(mins[idx]))
                return "DEAD", f"DEAD: Dual-boundary cross @ {d_t} invalidated setup"
            m_val = int(mins[idx])
            if m_val > deadline_min:
                expired = True
                break
            px = float(closes[idx])
            if not reentered:
                if (init_dir > 0 and px < or_low) or (init_dir < 0 and px > or_high):
                    m_t = _fmt_minute(m_val)
                    return "DEAD", f"DEAD: Crossed opposite boundary @ {m_t} before pullback"
                if or_low <= px <= or_high:
                    reentered = True
        if expired or int(mins[scan_idx[-1]]) >= deadline_min:
            return "DEAD", f"DEAD: Retest window expired at {dl_txt}"
        if reentered:
            trig_px = or_high if init_dir > 0 else or_low
            cmp_sym = ">" if init_dir > 0 else "<"
            return "WAITING_SIGNAL", f"Pullback confirmed · Watching 2nd {dir_txt} close {cmp_sym} {trig_px:.2f} by {dl_txt}"
        return "WAITING_SIGNAL", f"1st breakout {dir_txt} @ {first_t} · Waiting pullback into [{or_low:.2f}–{or_high:.2f}] by {dl_txt}"

    if spec.mechanism == MECH_REVERSAL:
        if dual_pos is not None:
            d_t = _fmt_minute(int(mins[scan_idx[dual_pos]]))
            return "DEAD", f"DEAD: Dual-boundary cross @ {d_t} invalidated setup"
        opp_sym = f"< {or_low:.2f}" if init_dir > 0 else f"> {or_high:.2f}"
        return "WAITING_SIGNAL", f"Initial {dir_txt} breakout @ {first_t} · Watching reversal close {opp_sym} before {cut_txt}"

    return "WAITING_SIGNAL", f"Watching signal before {cut_txt}"


def _strategy_mode_code(spec: SetupSpec) -> str:
    if spec.mechanism == MECH_BREAKOUT and spec.or_minutes == 60:
        return "ORB_60_MOMENTUM"
    if spec.mechanism == MECH_RETEST and spec.or_minutes == 30:
        return "ORB_30_RETEST"
    if spec.mechanism == MECH_REVERSAL and spec.or_minutes == 5:
        return "ORB_05_REVERSAL_TRAP"
    return f"ORB_{int(spec.or_minutes):02d}_{spec.mechanism.upper()}"


def _build_signal_payload(
    trade_key: str,
    trade_date: date,
    entry_min: int,
    symbol: str,
    spec: SetupSpec,
    dir_label: str,
    entry_px: float,
    sl_lvl: float,
    day_open: float,
    or_high: float,
    or_low: float,
    or_pct: float,
    exit_minute: int,
    warning_str: str,
) -> Dict[str, Any]:
    sig_dt = localize_ist(datetime.combine(trade_date, time(entry_min // 60, entry_min % 60)))
    inst_id = "NSE:NIFTY50" if _is_nifty_symbol(symbol) else f"NSE:{symbol.removesuffix('.NS').removesuffix('.BO').upper()}"
    return {
        "signalId": str(uuid.uuid4()),
        "tradeKey": trade_key,
        "timestamp": sig_dt.isoformat(),
        "timestampEpoch": int(sig_dt.timestamp() * 1000),
        "instrumentId": inst_id,
        "symbol": symbol,
        "strategyMode": _strategy_mode_code(spec),
        "action": "BUY" if dir_label == "Long" else "SELL",
        "triggerPrice": round(entry_px, 2),
        "stopLossPrice": round(sl_lvl, 2),
        "riskPoints": round(abs(entry_px - sl_lvl), 2),
        "metrics": {
            "dayOpen": round(day_open, 2),
            "rangeHigh": round(or_high, 2),
            "rangeLow": round(or_low, 2),
            "rangePercent": round(or_pct, 3),
        },
        "squareOffTime": f"{_fmt_minute(exit_minute)}:00",
        "warnings": [warning_str] if warning_str else [],
        "fsmState": "LONG_POSITION" if dir_label == "Long" else "SHORT_POSITION",
    }


def _build_pnl_fields(
    direction: int,
    entry_px: float,
    exit_px: float,
    cost_bps: float,
) -> Tuple[float, float, float, float]:
    gross_pts = float(direction) * (exit_px - entry_px)
    gross_pct = (gross_pts / entry_px) * 100.0 if entry_px > 0 else 0.0
    cost_pts = entry_px * (float(cost_bps) / 10000.0)
    net_pts = gross_pts - cost_pts
    net_pct = (net_pts / entry_px) * 100.0 if entry_px > 0 else 0.0
    return round(gross_pts, 2), round(net_pts, 2), round(gross_pct, 4), round(net_pct, 4)


def _evaluate_single_recipe(
    recipe: Dict[str, Any],
    target_date: date,
    bars_df: Optional[pd.DataFrame],
    as_of_ist: datetime,
    holidays_set: Set[date],
    existing_trade: Optional[Dict[str, Any]],
    has_entry_event: bool,
    has_exit_event: bool,
    data_source: str,
    live_ltp: Optional[float],
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Evaluate one ORB recipe on `target_date` completed bars against existing persisted state.
    Returns `(live_status_dict, trade_row_upsert_or_none, new_events_list)`.
    """
    strat_id = str(recipe.get("id") or "strategy")
    label = str(recipe.get("label") or strat_id)
    symbol = str(recipe.get("symbol") or NIFTY_SYMBOL)
    is_nifty = bool(recipe.get("is_nifty", _is_nifty_symbol(symbol)))
    spec: SetupSpec = recipe["spec"]
    exit_minute = int(recipe.get("exit_minute", DEFAULT_EXIT_MINUTE))
    sl_mode = str(recipe.get("sl_mode", SL_OPPOSITE_BOUNDARY))
    fixed_sl_pct = float(recipe.get("fixed_sl_pct", 0.5))
    cost_bps = float(recipe.get("cost_bps", 0.0))
    allow_directions = tuple(recipe.get("allow_directions") or ("Long", "Short"))
    exclude_dtes = {int(d) for d in (recipe.get("exclude_dtes") or ())}
    gap_slippage_pts = float(recipe.get("gap_slippage_pts", DEFAULT_GAP_SLIPPAGE_PTS))
    invalidate_dual_cross = bool(recipe.get("invalidate_dual_cross", True))

    trade_key = f"{target_date.isoformat()}::{strat_id}"
    exp_date, dte = get_expiry_and_dte(target_date, holidays_set, is_index=is_nifty)
    as_of_stamp = as_of_ist.strftime("%Y-%m-%d %H:%M:%S IST")

    completed_df, forming_bar, session_finished = _split_completed_and_forming(bars_df, target_date, as_of_ist)
    ref_ltp = live_ltp
    if ref_ltp is None and forming_bar is not None:
        ref_ltp = forming_bar["close"]
    elif ref_ltp is None and not completed_df.empty:
        ref_ltp = float(completed_df["close"].iloc[-1])

    base_status: Dict[str, Any] = {
        "Trade_Key": trade_key,
        "Strategy": label,
        "Symbol": symbol,
        "Setup": spec.name,
        "DTE": int(dte),
        "Expiry": exp_date.isoformat(),
        "State": "UNKNOWN",
        "Direction": "",
        "OR_Low": None,
        "OR_High": None,
        "OR_Pct": None,
        "Entry_Time": "",
        "Entry_Price": None,
        "SL_Level": None,
        "Exit_Time": "",
        "Exit_Price": None,
        "Exit_Reason": "",
        "Points": None,
        "Warning": "",
        "Detail": "",
        "Data_Source": data_source,
    }

    # 1. If already CLOSED on disk, preserve immutable record and skip re-triggering
    if existing_trade is not None and str(existing_trade.get("Status", "")).upper() == "CLOSED":
        base_status.update(
            {
                "State": "CLOSED",
                "Direction": existing_trade.get("Direction", ""),
                "OR_Low": existing_trade.get("OR_Low"),
                "OR_High": existing_trade.get("OR_High"),
                "OR_Pct": existing_trade.get("OR_Pct"),
                "Entry_Time": existing_trade.get("Entry_Time", ""),
                "Entry_Price": existing_trade.get("Entry_Price"),
                "SL_Level": existing_trade.get("SL_Level"),
                "Exit_Time": existing_trade.get("Exit_Time", ""),
                "Exit_Price": existing_trade.get("Exit_Price"),
                "Exit_Reason": existing_trade.get("Exit_Reason", ""),
                "Points": existing_trade.get("Net_Points"),
                "Warning": existing_trade.get("Warning", ""),
                "Detail": f"Closed ({existing_trade.get('Exit_Reason', 'Exit')}) @ {existing_trade.get('Exit_Time', '')}",
            }
        )
        return base_status, None, [], None

    # 2. If already OPEN on disk, watch completed bars after logged Entry_Time for SL / EOD Exit
    if existing_trade is not None and str(existing_trade.get("Status", "")).upper() == "OPEN":
        dir_label = str(existing_trade.get("Direction") or "Long")
        direction = 1 if dir_label == "Long" else -1
        entry_time = str(existing_trade.get("Entry_Time") or "")
        entry_min = _parse_hhmm(entry_time)
        entry_px = float(existing_trade["Entry_Price"])
        sl_lvl = float(existing_trade["SL_Level"])
        or_high = float(existing_trade["OR_High"])
        or_low = float(existing_trade["OR_Low"])
        or_pct = float(existing_trade["OR_Pct"])
        eff_sl_mode = str(existing_trade.get("SL_Mode") or sl_mode)
        existing_warn = str(existing_trade.get("Warning") or "")

        base_status.update(
            {
                "State": "OPEN",
                "Direction": dir_label,
                "OR_Low": or_low,
                "OR_High": or_high,
                "OR_Pct": or_pct,
                "Entry_Time": entry_time,
                "Entry_Price": entry_px,
                "SL_Level": sl_lvl,
                "Warning": existing_warn,
            }
        )

        exit_res = None
        if entry_min is not None and not completed_df.empty:
            mins = completed_df["minute_of_day"].to_numpy(dtype=np.int32, copy=False)
            closes = completed_df["close"].to_numpy(dtype=np.float64, copy=False)
            exit_res = _eval_exit_incremental(
                entry_min=entry_min,
                direction=direction,
                sl_lvl=sl_lvl,
                sl_mode=eff_sl_mode,
                exit_minute=exit_minute,
                mins=mins,
                closes=closes,
                session_finished=session_finished,
            )

        if exit_res is not None:
            ex_time, ex_px, ex_reason = exit_res
            g_pts, n_pts, g_pct, n_pct = _build_pnl_fields(direction, entry_px, ex_px, cost_bps)
            updated_trade = dict(existing_trade)
            updated_trade.update(
                {
                    "Status": "CLOSED",
                    "Exit_Time": ex_time,
                    "Exit_Price": round(ex_px, 2),
                    "Exit_Reason": ex_reason,
                    "Gross_Points": g_pts,
                    "Net_Points": n_pts,
                    "Gross_Pct": g_pct,
                    "Net_Pct": n_pct,
                    "Exit_Logged_At": as_of_stamp,
                }
            )
            new_events: List[Dict[str, Any]] = []
            if not has_exit_event:
                new_events.append(
                    {
                        "Event_Logged_At": as_of_stamp,
                        "Event_Type": "EXIT",
                        "Trade_Key": trade_key,
                        "Date": target_date.isoformat(),
                        "Strategy": label,
                        "Symbol": symbol,
                        "Setup": spec.name,
                        "Direction": dir_label,
                        "Bar_Time": ex_time,
                        "Price": round(ex_px, 2),
                        "SL_Level": round(sl_lvl, 2),
                        "OR_High": round(or_high, 2),
                        "OR_Low": round(or_low, 2),
                        "OR_Pct": round(or_pct, 3),
                        "Reason": ex_reason,
                        "Gross_Points": g_pts,
                        "Net_Points": n_pts,
                        "Gross_Pct": g_pct,
                        "Net_Pct": n_pct,
                        "Warning": existing_warn,
                        "Data_Source": data_source,
                    }
                )
            base_status.update(
                {
                    "State": "CLOSED",
                    "Exit_Time": ex_time,
                    "Exit_Price": round(ex_px, 2),
                    "Exit_Reason": ex_reason,
                    "Points": n_pts,
                    "Detail": f"{ex_reason} @ {ex_time} ({n_pts:+.2f} pts)",
                }
            )
            return base_status, updated_trade, new_events, None

        mtm_pts = round(float(direction) * (float(ref_ltp) - entry_px), 2) if ref_ltp is not None else None
        base_status["Points"] = mtm_pts
        base_status["Detail"] = f"Open since {entry_time} · SL {sl_lvl:.2f} · EOD {_fmt_minute(exit_minute)}"
        return base_status, None, [], None

    # 3. No recorded trade yet today: evaluate session rules from completed 1m bars
    if dte in exclude_dtes:
        base_status["State"] = "EXCLUDED_DTE"
        base_status["Detail"] = f"Skipped: {dte} DTE is excluded"
        return base_status, None, [], None

    or_mins = max(1, int(spec.or_minutes))
    or_end_min = MARKET_OPEN_MIN + or_mins
    clock_min_or_eod = (15 * 60 + 30) if session_finished else (as_of_ist.hour * 60 + as_of_ist.minute)

    if completed_df.empty:
        if forming_bar is not None and not session_finished:
            f_open = float(forming_bar["open"])
            f_hi = float(forming_bar["high"])
            f_lo = float(forming_bar["low"])
            prov_pct = ((f_hi - f_lo) / f_open) * 100.0 if f_open > 0 else 0.0
            base_status.update(
                {
                    "State": "OR_FORMING",
                    "OR_Low": round(f_lo, 2),
                    "OR_High": round(f_hi, 2),
                    "OR_Pct": round(prov_pct, 3),
                    "Detail": f"First 1m candle forming (OR ends {_fmt_minute(or_end_min)})",
                }
            )
            return base_status, None, [], None

        if target_date.weekday() >= 5 or target_date in holidays_set:
            base_status["State"] = "MARKET_CLOSED"
            base_status["Detail"] = "Weekend / NSE holiday"
        else:
            base_status["State"] = "NO_SESSION_DATA"
            base_status["Detail"] = "Waiting for completed 09:15+ 1m candles"
        return base_status, None, [], None

    mins = completed_df["minute_of_day"].to_numpy(dtype=np.int32, copy=False)
    opens = completed_df["open"].to_numpy(dtype=np.float64, copy=False)
    highs = completed_df["high"].to_numpy(dtype=np.float64, copy=False)
    lows = completed_df["low"].to_numpy(dtype=np.float64, copy=False)
    closes = completed_df["close"].to_numpy(dtype=np.float64, copy=False)

    if int(mins[0]) > FIRST_HOUR_OPEN_MAX_MIN or float(opens[0]) <= 0.0:
        base_status["State"] = "NO_SESSION_DATA"
        base_status["Detail"] = "Incomplete opening bars (opened after 09:20)"
        return base_status, None, [], None

    day_open = float(opens[0])

    # Wait until Opening Range window [09:15, or_end_min) is completely closed
    if clock_min_or_eod < or_end_min:
        prov_mask = (mins >= MARKET_OPEN_MIN) & (mins < or_end_min)
        p_hi = float(np.max(highs[prov_mask])) if prov_mask.any() else float(highs[0])
        p_lo = float(np.min(lows[prov_mask])) if prov_mask.any() else float(lows[0])
        if forming_bar is not None and MARKET_OPEN_MIN <= forming_bar["minute_of_day"] < or_end_min:
            p_hi = max(p_hi, float(forming_bar["high"]))
            p_lo = min(p_lo, float(forming_bar["low"]))
        p_pct = ((p_hi - p_lo) / day_open) * 100.0 if day_open > 0 else 0.0
        rem = max(1, or_end_min - clock_min_or_eod)
        base_status.update(
            {
                "State": "OR_FORMING",
                "OR_Low": round(p_lo, 2),
                "OR_High": round(p_hi, 2),
                "OR_Pct": round(p_pct, 3),
                "Detail": f"Opening range forming ({rem}m left until {_fmt_minute(or_end_min)})",
            }
        )
        return base_status, None, [], None

    or_mask = (mins >= MARKET_OPEN_MIN) & (mins < or_end_min)
    min_or_bars = max(4 if or_mins >= 5 else 1, int(or_mins * 0.65))
    if int(or_mask.sum()) < min_or_bars:
        base_status["State"] = "NO_SESSION_DATA"
        base_status["Detail"] = f"Insufficient OR bars ({int(or_mask.sum())}/{or_mins})"
        return base_status, None, [], None

    or_high = float(np.max(highs[or_mask]))
    or_low = float(np.min(lows[or_mask]))
    or_pct = ((or_high - or_low) / day_open) * 100.0
    base_status["OR_Low"] = round(or_low, 2)
    base_status["OR_High"] = round(or_high, 2)
    base_status["OR_Pct"] = round(or_pct, 3)

    if not _passes_range_filter(or_pct, spec.range_op, float(spec.range_threshold_pct)):
        op_txt = ">" if spec.range_op == RANGE_GT else "<="
        base_status["State"] = "FILTERED"
        base_status["Detail"] = f"OR {or_pct:.2f}% did not pass {op_txt} {spec.range_threshold_pct:.2f}%"
        return base_status, None, [], None

    scan_end = exit_minute if spec.cutoff_minute is None else min(int(spec.cutoff_minute), exit_minute)
    if scan_end <= or_end_min:
        base_status["State"] = "NO_TRIGGER"
        base_status["Detail"] = "Entry cutoff precedes OR completion"
        return base_status, None, [], None

    cfg = OrbConfig(
        setups=(spec.name,),
        exit_minute=exit_minute,
        sl_mode=sl_mode,
        fixed_sl_pct=fixed_sl_pct,
        cost_bps_roundtrip=cost_bps,
        allow_directions=allow_directions,
        is_index=is_nifty,
        min_session_bars=180,
        setup_specs=(spec,),
        gap_slippage_pts=gap_slippage_pts,
        invalidate_dual_cross=invalidate_dual_cross,
    )
    trig = _eval_setup_spec(mins, opens, highs, lows, closes, spec, cfg)

    if trig is None:
        w_state, w_detail = _describe_waiting_detail(
            mins, highs, lows, closes, or_high, or_low, spec, or_end_min, scan_end, invalidate_dual_cross
        )
        if w_state == "DEAD":
            base_status["State"] = "DEAD"
            base_status["Detail"] = w_detail
        elif not session_finished and clock_min_or_eod < scan_end:
            base_status["State"] = "WAITING_SIGNAL"
            base_status["Detail"] = w_detail
        else:
            base_status["State"] = "NO_TRIGGER"
            base_status["Detail"] = f"No trigger before {_fmt_minute(scan_end)}"
        return base_status, None, [], None

    ent_idx, direction, or_high, or_low, or_pct = trig
    dir_label = "Long" if direction > 0 else "Short"
    raw_entry_min = int(mins[ent_idx])
    raw_entry_time = _fmt_minute(raw_entry_min)

    if dir_label not in allow_directions:
        base_status["State"] = "DIRECTION_SKIPPED"
        base_status["Direction"] = dir_label
        base_status["Detail"] = f"{dir_label} @ {raw_entry_time} skipped (direction filter)"
        return base_status, None, [], None

    exec_idx, entry_px, entry_warn, waiting_next_open = _check_gap_slippage_entry(
        ent_idx, direction, or_high, or_low, opens, closes, mins, cfg
    )
    entry_min = int(mins[exec_idx])
    entry_time = _fmt_minute(entry_min)

    if waiting_next_open:
        if (
            forming_bar is not None
            and forming_bar["minute_of_day"] > raw_entry_min
            and forming_bar["minute_of_day"] <= exit_minute
        ):
            entry_min = int(forming_bar["minute_of_day"])
            entry_time = _fmt_minute(entry_min)
            entry_px = float(forming_bar["open"])
        elif session_finished:
            base_status["State"] = "NO_TRIGGER"
            base_status["Detail"] = "Gap-over breakout occurred at final bar with no next tick before square-off"
            return base_status, None, [], None
        else:
            base_status.update(
                {
                    "State": "WAITING_SIGNAL",
                    "Direction": dir_label,
                    "Warning": entry_warn,
                    "Detail": f"{dir_label} gap-over ({entry_warn}) @ {raw_entry_time} — awaiting next bar open",
                }
            )
            return base_status, None, [], None

    sl_lvl = _compute_sl_level(entry_px, direction, or_high, or_low, sl_mode, fixed_sl_pct)

    # New ENTRY triggered! Build ENTRY event, JSON signal payload, and initial OPEN trade row
    new_events: List[Dict[str, Any]] = []
    if not has_entry_event:
        new_events.append(
            {
                "Event_Logged_At": as_of_stamp,
                "Event_Type": "ENTRY",
                "Trade_Key": trade_key,
                "Date": target_date.isoformat(),
                "Strategy": label,
                "Symbol": symbol,
                "Setup": spec.name,
                "Direction": dir_label,
                "Bar_Time": entry_time,
                "Price": round(entry_px, 2),
                "SL_Level": round(sl_lvl, 2),
                "OR_High": round(or_high, 2),
                "OR_Low": round(or_low, 2),
                "OR_Pct": round(or_pct, 3),
                "Reason": entry_warn or "Signal Entry",
                "Gross_Points": np.nan,
                "Net_Points": np.nan,
                "Gross_Pct": np.nan,
                "Net_Pct": np.nan,
                "Warning": entry_warn,
                "Data_Source": data_source,
            }
        )

    signal_payload = _build_signal_payload(
        trade_key=trade_key,
        trade_date=target_date,
        entry_min=entry_min,
        symbol=symbol,
        spec=spec,
        dir_label=dir_label,
        entry_px=entry_px,
        sl_lvl=sl_lvl,
        day_open=day_open,
        or_high=or_high,
        or_low=or_low,
        or_pct=or_pct,
        exit_minute=exit_minute,
        warning_str=entry_warn,
    )

    trade_row: Dict[str, Any] = {
        "Trade_Key": trade_key,
        "Date": target_date.isoformat(),
        "Year": target_date.year,
        "Weekday": target_date.strftime("%a"),
        "Expiry": exp_date.isoformat(),
        "DTE": int(dte),
        "Strategy": label,
        "Symbol": symbol,
        "Setup": spec.name,
        "Direction": dir_label,
        "Status": "OPEN",
        "OR_High": round(or_high, 2),
        "OR_Low": round(or_low, 2),
        "OR_Pct": round(or_pct, 3),
        "Entry_Time": entry_time,
        "Entry_Price": round(entry_px, 2),
        "SL_Level": round(sl_lvl, 2),
        "Exit_Time": "",
        "Exit_Price": np.nan,
        "Exit_Reason": "",
        "Gross_Points": np.nan,
        "Net_Points": np.nan,
        "Gross_Pct": np.nan,
        "Net_Pct": np.nan,
        "Cost_Bps": round(cost_bps, 2),
        "SL_Mode": sl_mode,
        "Exit_Rule_Time": _fmt_minute(exit_minute),
        "Entry_Logged_At": as_of_stamp,
        "Exit_Logged_At": "",
        "Warning": entry_warn,
        "Data_Source": data_source,
    }

    base_status.update(
        {
            "State": "OPEN",
            "Direction": dir_label,
            "Entry_Time": entry_time,
            "Entry_Price": round(entry_px, 2),
            "SL_Level": round(sl_lvl, 2),
            "Warning": entry_warn,
        }
    )

    # Check if exit also already occurred on completed bars strictly after entry_min
    exit_res = _eval_exit_incremental(
        entry_min=entry_min,
        direction=direction,
        sl_lvl=sl_lvl,
        sl_mode=sl_mode,
        exit_minute=exit_minute,
        mins=mins,
        closes=closes,
        session_finished=session_finished,
    )
    if exit_res is not None:
        ex_time, ex_px, ex_reason = exit_res
        g_pts, n_pts, g_pct, n_pct = _build_pnl_fields(direction, entry_px, ex_px, cost_bps)
        trade_row.update(
            {
                "Status": "CLOSED",
                "Exit_Time": ex_time,
                "Exit_Price": round(ex_px, 2),
                "Exit_Reason": ex_reason,
                "Gross_Points": g_pts,
                "Net_Points": n_pts,
                "Gross_Pct": g_pct,
                "Net_Pct": n_pct,
                "Exit_Logged_At": as_of_stamp,
            }
        )
        if not has_exit_event:
            new_events.append(
                {
                    "Event_Logged_At": as_of_stamp,
                    "Event_Type": "EXIT",
                    "Trade_Key": trade_key,
                    "Date": target_date.isoformat(),
                    "Strategy": label,
                    "Symbol": symbol,
                    "Setup": spec.name,
                    "Direction": dir_label,
                    "Bar_Time": ex_time,
                    "Price": round(ex_px, 2),
                    "SL_Level": round(sl_lvl, 2),
                    "OR_High": round(or_high, 2),
                    "OR_Low": round(or_low, 2),
                    "OR_Pct": round(or_pct, 3),
                    "Reason": ex_reason,
                    "Gross_Points": g_pts,
                    "Net_Points": n_pts,
                    "Gross_Pct": g_pct,
                    "Net_Pct": n_pct,
                    "Warning": entry_warn,
                    "Data_Source": data_source,
                }
            )
        base_status.update(
            {
                "State": "CLOSED",
                "Exit_Time": ex_time,
                "Exit_Price": round(ex_px, 2),
                "Exit_Reason": ex_reason,
                "Points": n_pts,
                "Detail": f"{ex_reason} @ {ex_time} ({n_pts:+.2f} pts)",
            }
        )
        return base_status, trade_row, new_events, signal_payload

    mtm_pts = round(float(direction) * (float(ref_ltp) - entry_px), 2) if ref_ltp is not None else None
    base_status["Points"] = mtm_pts
    warn_sfx = f" · {entry_warn}" if entry_warn else ""
    base_status["Detail"] = f"Open since {entry_time} · SL {sl_lvl:.2f} · EOD {_fmt_minute(exit_minute)}{warn_sfx}"
    return base_status, trade_row, new_events, signal_payload


def evaluate_and_record_forward_session(
    recipes: Iterable[Dict[str, Any]],
    target_date: Optional[date] = None,
    as_of_ist: Optional[datetime] = None,
    access_token: str = "",
    log_dir: Path = DEFAULT_FORWARD_DIR,
    holidays_set: Optional[Set[date]] = None,
    bars_by_symbol: Optional[Dict[str, Tuple[pd.DataFrame, Dict[str, Any]]]] = None,
    use_live_ws: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate all active forward-test recipes for `target_date` and atomically persist any
    newly triggered ENTRY or EXIT points into `orb_forward_trades.csv` and `orb_forward_events.csv`.
    """
    now_ist = as_of_ist if as_of_ist is not None else datetime.now(IST)
    if now_ist.tzinfo is None:
        now_ist = localize_ist(now_ist)
    else:
        now_ist = now_ist.astimezone(IST)

    eff_date = target_date or now_ist.date()
    hols = get_holidays(background_refresh=True) if holidays_set is None else holidays_set
    active_recipes = [r for r in recipes if r.get("include", True)]

    base = Path(log_dir)
    trades_path = base / TRADES_FILENAME
    events_path = base / EVENTS_FILENAME
    signals_path = base / SIGNALS_FILENAME

    # Deduplicate market fetches per unique symbol before acquiring disk write lock
    fetched: Dict[str, Tuple[pd.DataFrame, Dict[str, Any]]] = {}
    unique_symbols = list(dict.fromkeys(str(r.get("symbol") or NIFTY_SYMBOL) for r in active_recipes))
    for sym in unique_symbols:
        if bars_by_symbol is not None and sym in bars_by_symbol:
            b_df, b_meta = bars_by_symbol[sym]
            fetched[sym] = (b_df, dict(b_meta or {}))
        else:
            fetched[sym] = fetch_intraday_1m_bars(
                sym,
                target_date=eff_date,
                access_token=access_token,
                use_live_ws=use_live_ws,
                now_ist=now_ist,
            )

    newly_logged_entries: List[Dict[str, Any]] = []
    newly_logged_exits: List[Dict[str, Any]] = []
    newly_logged_signals: List[Dict[str, Any]] = []
    statuses: List[Dict[str, Any]] = []

    with _FILE_LOCK:
        trades_df = _load_csv_normalized(trades_path, FORWARD_TRADE_COLUMNS, _TRADE_FLOAT_COLS)
        events_df = _load_csv_normalized(events_path, FORWARD_EVENT_COLUMNS, _EVENT_FLOAT_COLS)

        existing_signals: List[Dict[str, Any]] = []
        seen_signal_keys: Set[str] = set()
        if signals_path.exists():
            try:
                for line in signals_path.read_text(encoding="utf-8").splitlines():
                    txt = line.strip()
                    if not txt:
                        continue
                    obj = json.loads(txt)
                    if isinstance(obj, dict):
                        existing_signals.append(obj)
                        if obj.get("tradeKey"):
                            seen_signal_keys.add(str(obj["tradeKey"]))
            except Exception:
                existing_signals = []

        existing_by_key: Dict[str, Dict[str, Any]] = {
            str(row["Trade_Key"]): dict(row)
            for _, row in trades_df.iterrows()
            if str(row.get("Trade_Key") or "")
        }
        seen_events: Set[Tuple[str, str]] = {
            (str(row["Trade_Key"]), str(row["Event_Type"]))
            for _, row in events_df.iterrows()
        }

        trades_dirty = False
        events_dirty = False
        signals_dirty = False
        appended_events: List[Dict[str, Any]] = []

        for recipe in active_recipes:
            sym = str(recipe.get("symbol") or NIFTY_SYMBOL)
            sym_df, sym_meta = fetched.get(sym, (empty_ohlcv_df(), {}))
            data_source = str(sym_meta.get("data_source") or "Yahoo Finance (Open API)")
            live_ltp = sym_meta.get("live_ltp")
            t_key = f"{eff_date.isoformat()}::{str(recipe.get('id') or 'strategy')}"

            status_row, trade_upsert, new_events, signal_payload = _evaluate_single_recipe(
                recipe=recipe,
                target_date=eff_date,
                bars_df=sym_df,
                as_of_ist=now_ist,
                holidays_set=hols,
                existing_trade=existing_by_key.get(t_key),
                has_entry_event=(t_key, "ENTRY") in seen_events,
                has_exit_event=(t_key, "EXIT") in seen_events,
                data_source=data_source,
                live_ltp=live_ltp,
            )
            statuses.append(status_row)

            if trade_upsert is not None:
                existing_by_key[t_key] = trade_upsert
                trades_dirty = True

            if signal_payload is not None and t_key not in seen_signal_keys:
                seen_signal_keys.add(t_key)
                existing_signals.append(signal_payload)
                newly_logged_signals.append(signal_payload)
                signals_dirty = True

            for ev in new_events:
                ev_sig = (str(ev["Trade_Key"]), str(ev["Event_Type"]))
                if ev_sig in seen_events:
                    continue
                seen_events.add(ev_sig)
                appended_events.append(ev)
                events_dirty = True
                if ev["Event_Type"] == "ENTRY":
                    newly_logged_entries.append(ev)
                elif ev["Event_Type"] == "EXIT":
                    newly_logged_exits.append(ev)

        if trades_dirty:
            next_trades = _normalize_journal_df(
                pd.DataFrame(list(existing_by_key.values())),
                FORWARD_TRADE_COLUMNS,
                _TRADE_FLOAT_COLS,
            )
            next_trades = next_trades.sort_values(
                ["Date", "Entry_Time", "Strategy"], ascending=[False, False, True], kind="mergesort"
            ).reset_index(drop=True)
            _atomic_write_csv(next_trades, trades_path)
            trades_df = next_trades

        if events_dirty:
            new_ev_df = _normalize_journal_df(pd.DataFrame(appended_events), FORWARD_EVENT_COLUMNS, _EVENT_FLOAT_COLS)
            next_events = (
                pd.concat([events_df, new_ev_df], ignore_index=True)
                if not events_df.empty
                else new_ev_df
            )
            next_events = next_events.drop_duplicates(subset=["Trade_Key", "Event_Type"], keep="first").reset_index(drop=True)
            _atomic_write_csv(next_events, events_path)
            events_df = next_events

        if signals_dirty:
            signals_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_sig = signals_path.with_suffix(".jsonl.tmp")
            tmp_sig.write_text(
                "\n".join(json.dumps(s, separators=(",", ":")) for s in existing_signals) + "\n",
                encoding="utf-8",
            )
            os.replace(tmp_sig, signals_path)

    return {
        "as_of_ist": now_ist,
        "target_date": eff_date,
        "market_open": is_market_open(now_ist, background_refresh=True),
        "statuses": statuses,
        "newly_logged_entries": newly_logged_entries,
        "newly_logged_exits": newly_logged_exits,
        "newly_logged_signals": newly_logged_signals,
        "trades_df": trades_df,
        "events_df": events_df,
        "signals": existing_signals,
        "trades_file": str(trades_path),
        "events_file": str(events_path),
        "signals_file": str(signals_path),
        "symbol_meta": {sym: meta for sym, (_, meta) in fetched.items()},
    }


def main(argv: Optional[List[str]] = None) -> int:
    """Optional headless paper-trading CLI runner (`--once` or `--watch`)."""
    parser = argparse.ArgumentParser(description="NIFTY ORB Paper-Trade Forward Tester (no order execution)")
    parser.add_argument("--watch", action="store_true", help="Continuously poll during market hours (09:15-15:30 IST).")
    parser.add_argument("--interval", type=int, default=15, help="Polling interval in seconds when --watch is active.")
    parser.add_argument("--date", type=str, default="", help="Optional YYYY-MM-DD session date (defaults to today IST).")
    parser.add_argument("--log-dir", type=str, default=str(DEFAULT_FORWARD_DIR), help="Directory for CSV trade/event logs.")
    parser.add_argument("--upstox-token", type=str, default=os.environ.get("UPSTOX_ACCESS_TOKEN", ""), help="Optional Upstox Bearer token.")
    parser.add_argument("--no-ws", action="store_true", help="Disable Upstox WebSocket streaming and poll REST only.")
    args = parser.parse_args(argv)

    log_dir = Path(args.log_dir)
    recipes = load_forward_config(log_dir) or default_nifty_forward_recipes()
    tgt_date = date.fromisoformat(args.date) if args.date.strip() else None
    use_ws = bool(args.watch and args.upstox_token.strip() and not args.no_ws)
    interval_sec = max(1 if use_ws else 5, int(args.interval))

    while True:
        res = evaluate_and_record_forward_session(
            recipes=recipes,
            target_date=tgt_date,
            access_token=args.upstox_token,
            log_dir=log_dir,
            use_live_ws=use_ws,
        )
        as_of_txt = res["as_of_ist"].strftime("%Y-%m-%d %H:%M:%S IST")
        print(f"[{as_of_txt}] Checked {len(res['statuses'])} strategy(ies) | Entries logged: {len(res['newly_logged_entries'])} | Exits logged: {len(res['newly_logged_exits'])}")
        for ev in res["newly_logged_entries"] + res["newly_logged_exits"]:
            print(f"  -> {ev['Event_Type']} | {ev['Strategy']} | {ev['Direction']} @ {ev['Bar_Time']} ({ev['Price']}) [{ev['Reason']}]")
        if not args.watch:
            break
        if not res["market_open"] and res["as_of_ist"].time() > time(15, 35):
            print("Market closed for today; stopping --watch cleanly.")
            break
        pytime.sleep(interval_sec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
