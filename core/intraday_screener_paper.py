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
    for col in PAPER_TRADE_COLUMNS:
        if col not in df.columns:
            df[col] = None
    return df[PAPER_TRADE_COLUMNS]


def load_paper_events(log_dir: Path = DEFAULT_PAPER_DIR) -> pd.DataFrame:
    path = log_dir / PAPER_EVENTS_FILENAME
    if not path.exists():
        return pd.DataFrame(columns=PAPER_EVENT_COLUMNS)
    df = pd.read_csv(path)
    for col in PAPER_EVENT_COLUMNS:
        if col not in df.columns:
            df[col] = None
    return df[PAPER_EVENT_COLUMNS]


def clear_paper_logs(log_dir: Path = DEFAULT_PAPER_DIR) -> None:
    for fname in (PAPER_TRADES_FILENAME, PAPER_EVENTS_FILENAME):
        p = log_dir / fname
        if p.exists():
            p.unlink()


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

            gross = ((exit_px - entry_px) if direction == "LONG" else (entry_px - exit_px)) * float(qty)
            costs = 0.5 * STATUTORY_ROUND_TRIP_FRICTION_RATE * (entry_px + exit_px) * float(qty)
            net = gross - costs
            row["Status"] = "CLOSED"
            row["Exit_Time"] = bar_label
            row["Exit_Price"] = round(exit_px, 2)
            row["Exit_Reason"] = exit_reason
            row["Gross_PnL_INR"] = round(gross, 2)
            row["Costs_INR"] = round(costs, 2)
            row["Net_PnL_INR"] = round(net, 2)
            row["Live_MTM_INR"] = round(net, 2)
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
                    "Net_PnL_INR": round(net, 2),
                }
            )
            closed = True
            break

    if entered and not closed:
        ltp = float(row["Live_LTP"] or entry_px)
        gross_mtm = ((ltp - entry_px) if direction == "LONG" else (entry_px - ltp)) * float(qty)
        est_cost = STATUTORY_ROUND_TRIP_FRICTION_RATE * ltp * float(qty)
        row["Live_MTM_INR"] = round(gross_mtm - est_cost, 2)
        row["Gross_PnL_INR"] = round(gross_mtm, 2)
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
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evaluate all watchlist items against intraday bars and persist idempotently to CSV/JSON logs.
    Already CLOSED/SKIPPED trades from prior ticks on the same `Trade_Key` are preserved unchanged.
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    save_watchlist_json_snapshot(payload, target_day=target_day, log_dir=log_dir)

    existing_trades = load_paper_trades(log_dir=log_dir)
    existing_events = load_paper_events(log_dir=log_dir)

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
    trades_df.to_csv(log_dir / PAPER_TRADES_FILENAME, index=False)

    if new_events:
        add_df = pd.DataFrame(new_events, columns=PAPER_EVENT_COLUMNS)
        events_df = pd.concat([existing_events, add_df], ignore_index=True) if not existing_events.empty else add_df
    else:
        events_df = existing_events
    events_df = events_df[PAPER_EVENT_COLUMNS] if not events_df.empty else pd.DataFrame(columns=PAPER_EVENT_COLUMNS)
    events_df.to_csv(log_dir / PAPER_EVENTS_FILENAME, index=False)

    return trades_df, events_df
