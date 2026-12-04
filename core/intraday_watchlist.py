"""
All-Day Intraday Watchlist Monitor Engine (v2 Filters).

Dedicated helper layer for `app_pages/intraday_watchlist.py` that stays strictly decoupled
from `core/scanner.py` and `core/orb_backtest.py`:
- Evaluates candidates using the full v2 Stage 1–5 filter pipeline (Hybrid day_open + stock_chg_pct,
  Sector Headwind guard, Active ORB Side post-10:00, VWAP Stretch cap, Live 15m Volume Pace,
  No-Chase 0.15%, and 2.0R Target calculation) without the 5-stock Paper Book cap.
- Persists first-seen & streak timestamps separately in `live_watchlist_YYYY-MM-DD.json`.
- Overlays real-time WSS / 1m bars onto tracked rows between full scans so LTP, %Chg, vs Open %,
  VWAP distance, Excess RS %, and Signal Status update live throughout the trading day.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime, time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from core.intraday_screener import (
    ScreenerConfig,
    StockCandidate,
    VOL_WINDOW_FIXED,
    VOL_WINDOW_SLIDING,
    compute_entry_and_sl,
    round_to_tick,
    run_intraday_screener,
)
import core.intraday_screener_feeds as screener_feeds
import core.intraday_screener_paper as screener_paper
from core.utils import IST, ist_epoch_sec
import providers
from providers import FivePaisaProvider, UpstoxProvider, YahooProvider
from providers.base import ArrayBundle, MarketDataProvider

WATCHLIST_STORE_NAME = "live_watchlist"


def build_screener_provider(
    source_label: str,
    *,
    upstox_token: str = "",
    fivepaisa_token: str = "",
    fivepaisa_client_code: str = "",
    fivepaisa_user_key: str = "",
    use_live_ws: bool = False,
) -> MarketDataProvider:
    """Resolve MarketDataProvider from shared session credentials."""
    if source_label == "Upstox v3" and (upstox_token or "").strip():
        return UpstoxProvider(access_token=upstox_token.strip(), use_live_ws=bool(use_live_ws))
    if source_label == "5paisa Xstream" and (fivepaisa_token or "").strip():
        return FivePaisaProvider(
            access_token=fivepaisa_token.strip(),
            client_code=(fivepaisa_client_code or "").strip(),
            user_key=(fivepaisa_user_key or "").strip(),
            use_live_ws=bool(use_live_ws),
        )
    return YahooProvider()


def get_screener_ws_status(
    source_label: str,
    *,
    upstox_token: str = "",
    fivepaisa_token: str = "",
    fivepaisa_client_code: str = "",
    use_live_ws: bool = False,
) -> Optional[Dict[str, Any]]:
    """Inspect active WebSocket stream status without triggering network calls."""
    if not use_live_ws:
        return None
    if source_label == "Upstox v3" and (upstox_token or "").strip():
        return providers.get_upstox_stream_status(upstox_token.strip())
    if source_label == "5paisa Xstream" and (fivepaisa_token or "").strip():
        return providers.get_fivepaisa_stream_status(fivepaisa_token.strip(), (fivepaisa_client_code or "").strip())
    return None


def resolve_default_data_source(
    *,
    shared_choice: Any = None,
    upstox_token: str = "",
    fivepaisa_token: str = "",
) -> str:
    """Resolve initial Watchlist data source from shared Scanner choice or active broker tokens."""
    choice = str(shared_choice or "").strip()
    up_tok = str(upstox_token or "").strip()
    fp_tok = str(fivepaisa_token or "").strip()
    if choice == "Upstox v3" and up_tok:
        return "Upstox v3"
    if choice == "5paisa Xstream" and fp_tok:
        return "5paisa Xstream"
    if up_tok:
        return "Upstox v3"
    if fp_tok:
        return "5paisa Xstream"
    if choice in ("Yahoo Finance", "Upstox v3", "5paisa Xstream"):
        return choice
    return "Yahoo Finance"


def parse_ticker_csv(raw_text: str) -> List[str]:
    """Parse comma/whitespace/newline-separated NSE ticker symbols into deduplicated uppercase tickers."""
    seen: Set[str] = set()
    out: List[str] = []
    for chunk in (raw_text or "").replace("\n", ",").replace(" ", ",").split(","):
        sym = chunk.strip().upper().removesuffix(".NS").removesuffix(".BO")
        if sym and sym not in seen:
            seen.add(sym)
            out.append(sym)
    return out


def _parse_hhmm_time(raw: Any) -> Optional[time]:
    """Parse 'HH:MM' or 'HH:MM:SS IST' timestamp prefix into a `datetime.time`."""
    txt = str(raw or "").strip()
    if len(txt) < 5 or ":" not in txt[:5]:
        return None
    try:
        parts = txt.split()[0].split(":")
        hh = int(parts[0])
        mm = int(parts[1])
        ss = int(parts[2]) if len(parts) > 2 else 0
        return time(hh, mm, ss)
    except (ValueError, IndexError):
        return None


def update_signal_progression_from_bars(
    *,
    history_rec: Optional[Dict[str, Any]],
    direction: Optional[str],
    entry_trigger: Optional[float],
    stop_loss: Optional[float],
    target_price: Optional[float],
    bundle: Optional[ArrayBundle],
    target_day: date,
    eval_time: time,
    live_ltp: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Chronologically advance triggered / 2R-target / SL execution state strictly on bars
    at/after qualification time (zero-lookahead) and detect pre-trigger SL invalidations.
    """
    rec = history_rec or {}
    dir_u = (direction or "").strip().upper()
    trig = float(entry_trigger or 0.0)
    sl = float(stop_loss or 0.0)
    tp = float(target_price or 0.0)

    triggered = bool(rec.get("triggered"))
    triggered_at: Optional[str] = rec.get("triggered_at")
    triggered_ltp: Optional[float] = round(float(rec["triggered_ltp"]), 2) if rec.get("triggered_ltp") is not None else None
    target_hit = bool(rec.get("target_hit"))
    target_hit_at: Optional[str] = rec.get("target_hit_at")
    target_hit_ltp: Optional[float] = round(float(rec["target_hit_ltp"]), 2) if rec.get("target_hit_ltp") is not None else None
    sl_breached = bool(rec.get("sl_breached"))
    sl_breached_at: Optional[str] = rec.get("sl_breached_at")
    pre_trigger_invalidated = bool(rec.get("pre_trigger_invalidated"))
    peak_fav_ltp: Optional[float] = float(rec["peak_fav_ltp"]) if rec.get("peak_fav_ltp") else None

    if history_rec is None or dir_u not in ("LONG", "SHORT") or trig <= 0.0:
        return {
            "triggered": triggered,
            "triggered_at": triggered_at,
            "triggered_ltp": triggered_ltp,
            "target_hit": target_hit,
            "target_hit_at": target_hit_at,
            "target_hit_ltp": target_hit_ltp,
            "sl_breached": sl_breached,
            "sl_breached_at": sl_breached_at,
            "pre_trigger_invalidated": pre_trigger_invalidated,
            "peak_fav_ltp": peak_fav_ltp,
        }

    # Note: if a 10:00+ qualification snapshot was already at/past entry_trigger when first recorded
    if not triggered and rec.get("first_seen_ltp"):
        fs_ltp = float(rec["first_seen_ltp"])
        if (dir_u == "LONG" and fs_ltp >= trig) or (dir_u == "SHORT" and fs_ltp <= trig):
            triggered = True
            triggered_at = triggered_at or str(rec.get("first_seen_hhmm") or rec.get("first_seen_at") or "")
            if triggered_ltp is None:
                triggered_ltp = round(fs_ltp, 2)

    start_parsed = _parse_hhmm_time(rec.get("first_seen_hhmm") or rec.get("first_seen_at"))
    start_t = max(time(9, 30), time(start_parsed.hour, start_parsed.minute)) if start_parsed else time(9, 30)
    start_sec = ist_epoch_sec(target_day, start_t)
    cutoff_sec = ist_epoch_sec(target_day, eval_time)
    is_long = dir_u == "LONG"

    if bundle and bundle.get("ts_sec") is not None and cutoff_sec >= start_sec:
        ts_arr = bundle["ts_sec"]
        mask = (ts_arr >= start_sec) & (ts_arr <= cutoff_sec)
        if mask.any():
            o_arr = bundle.get("open")
            h_arr = bundle.get("high")
            l_arr = bundle.get("low")
            c_arr = bundle.get("close")
            idxs = np.where(mask)[0]
            idxs = idxs[np.argsort(ts_arr[idxs], kind="mergesort")]
            for idx in idxs:
                bar_ts = int(ts_arr[idx])
                c_val = float(c_arr[idx]) if (c_arr is not None and np.isfinite(c_arr[idx])) else 0.0
                if c_val <= 0.0:
                    continue
                o_val = float(o_arr[idx]) if (o_arr is not None and np.isfinite(o_arr[idx])) else c_val
                h_val = float(h_arr[idx]) if (h_arr is not None and np.isfinite(h_arr[idx])) else max(o_val, c_val)
                l_val = float(l_arr[idx]) if (l_arr is not None and np.isfinite(l_arr[idx])) else min(o_val, c_val)
                bar_hhmm = datetime.fromtimestamp(bar_ts, IST).strftime("%H:%M")

                if is_long:
                    peak_fav_ltp = round(max(peak_fav_ltp or h_val, h_val), 2)
                else:
                    peak_fav_ltp = round(min(peak_fav_ltp or l_val, l_val), 2)

                if target_hit or sl_breached:
                    continue

                just_triggered = False
                if not triggered:
                    hit_trig = (h_val >= trig) if is_long else (l_val <= trig)
                    hit_sl_pre = sl > 0.0 and ((l_val <= sl) if is_long else (h_val >= sl))
                    opened_past_trig = (o_val >= trig) if is_long else (o_val <= trig)
                    opened_past_sl = sl > 0.0 and ((o_val <= sl) if is_long else (o_val >= sl))
                    if opened_past_sl or (hit_sl_pre and not opened_past_trig):
                        # Breached SL before breaking Entry Trigger -> invalidated setup, never triggered
                        pre_trigger_invalidated = True
                        continue
                    if hit_trig:
                        triggered = True
                        triggered_at = triggered_at or bar_hhmm
                        if triggered_ltp is None:
                            triggered_ltp = round(o_val, 2) if opened_past_trig else round(trig, 2)
                        just_triggered = True

                if triggered:
                    hit_sl = sl > 0.0 and ((l_val <= sl) if is_long else (h_val >= sl))
                    hit_tp = tp > 0.0 and ((h_val >= tp) if is_long else (l_val <= tp))
                    opened_past_tp = tp > 0.0 and ((o_val >= tp) if is_long else (o_val <= tp))
                    if hit_sl and not opened_past_tp and not (just_triggered and ((o_val >= trig and l_val > sl) if is_long else (o_val <= trig and h_val < sl))):
                        sl_breached = True
                        sl_breached_at = sl_breached_at or bar_hhmm
                    elif hit_tp:
                        target_hit = True
                        target_hit_at = target_hit_at or bar_hhmm
                        if target_hit_ltp is None:
                            target_hit_ltp = round(o_val, 2) if opened_past_tp else round(tp, 2)
                    elif hit_sl:
                        sl_breached = True
                        sl_breached_at = sl_breached_at or bar_hhmm

    # Snapshot fallback if intermediate 1m bars were absent yet history/live LTP already crossed levels
    cur_eval_hhmm = eval_time.strftime("%H:%M")
    snap_px = float(live_ltp or rec.get("last_ltp") or 0.0)
    if not triggered and snap_px > 0.0:
        if sl > 0.0 and ((is_long and snap_px <= sl) or ((not is_long) and snap_px >= sl)):
            pre_trigger_invalidated = True
        elif (is_long and snap_px >= trig) or ((not is_long) and snap_px <= trig):
            triggered = True
            triggered_at = triggered_at or cur_eval_hhmm
            if triggered_ltp is None:
                triggered_ltp = round(snap_px, 2)
    if triggered and not target_hit and not sl_breached and snap_px > 0.0:
        if sl > 0.0 and ((is_long and snap_px <= sl) or ((not is_long) and snap_px >= sl)):
            sl_breached = True
            sl_breached_at = sl_breached_at or cur_eval_hhmm
        elif tp > 0.0 and ((is_long and snap_px >= tp) or ((not is_long) and snap_px <= tp)):
            target_hit = True
            target_hit_at = target_hit_at or cur_eval_hhmm
            if target_hit_ltp is None:
                target_hit_ltp = round(snap_px, 2)

    return {
        "triggered": triggered,
        "triggered_at": triggered_at,
        "triggered_ltp": triggered_ltp,
        "target_hit": target_hit,
        "target_hit_at": target_hit_at,
        "target_hit_ltp": target_hit_ltp,
        "sl_breached": sl_breached,
        "sl_breached_at": sl_breached_at,
        "pre_trigger_invalidated": pre_trigger_invalidated,
        "peak_fav_ltp": peak_fav_ltp,
    }


def resolve_live_signal_status(
    direction: Optional[str],
    live_ltp: Optional[float],
    entry_trigger: Optional[float],
    stop_loss: Optional[float],
    target_price: Optional[float],
    active_now: bool,
    is_pinned: bool,
    *,
    qualified_today: bool = True,
    vwap: Optional[float] = None,
    vwap_tolerance_pct: float = 0.25,
    triggered: Optional[bool] = None,
    target_hit: bool = False,
    sl_breached: bool = False,
) -> str:
    """Classify real-time price position cleanly across trigger, VWAP health, 2R target, and pin status."""
    dir_u = (direction or "").strip().upper()
    ltp = float(live_ltp or 0.0)
    trig = float(entry_trigger or 0.0)
    sl = float(stop_loss or 0.0)
    tp = float(target_price or 0.0)

    if is_pinned and not qualified_today:
        if ltp > 0.0 and dir_u in ("LONG", "SHORT"):
            if sl > 0.0 and ((dir_u == "LONG" and ltp <= sl) or (dir_u == "SHORT" and ltp >= sl)):
                return "Pinned · Below SL"
            if trig > 0.0 and ((dir_u == "LONG" and ltp >= trig) or (dir_u == "SHORT" and ltp <= trig)):
                return "Pinned · Above Trigger"
        return "Pinned Watch"

    if target_hit:
        return "Hit Target (2R)"
    if ltp > 0.0 and dir_u in ("LONG", "SHORT") and tp > 0.0 and triggered is not False:
        if (dir_u == "LONG" and ltp >= tp) or (dir_u == "SHORT" and ltp <= tp):
            return "Hit Target (2R)"

    if sl_breached:
        return "SL Breached"

    if ltp > 0.0 and dir_u in ("LONG", "SHORT"):
        if sl > 0.0 and ((dir_u == "LONG" and ltp <= sl) or (dir_u == "SHORT" and ltp >= sl)):
            return "Setup Invalidated" if triggered is False else "SL Breached"
        if trig > 0.0:
            if (dir_u == "LONG" and ltp >= trig) or (dir_u == "SHORT" and ltp <= trig):
                if vwap is not None and vwap > 0.0:
                    tol = max(0.0, float(vwap_tolerance_pct)) / 100.0
                    if (dir_u == "LONG" and ltp < float(vwap) * (1.0 - tol)) or (
                        dir_u == "SHORT" and ltp > float(vwap) * (1.0 + tol)
                    ):
                        return "Breakout Faded"
                return "Active Breakout"
            dist_pct = abs(trig - ltp) / trig * 100.0
            if active_now and dist_pct <= 0.35:
                return "Near Trigger"

    if active_now:
        return "Passing Now"
    if is_pinned:
        return "Pinned Watch"
    return "Cooled Off"


def build_watchlist_screener_config(
    *,
    base_cfg: Optional[ScreenerConfig] = None,
    max_display_items: int = 40,
    max_per_sector: int = 8,
    halt_after_1430: bool = False,
    block_opening_range: bool = True,
    block_mis_squareoff: bool = True,
    block_market_closed: bool = False,
    entry_cutoff_time: Optional[time] = time(15, 0),
) -> ScreenerConfig:
    """Create a watchlist-mode ScreenerConfig enforcing all v2 filters without the 5-trade paper cap."""
    src = base_cfg or ScreenerConfig()
    return ScreenerConfig(
        capital_inr=src.capital_inr,
        max_risk_pct=src.max_risk_pct,
        max_notional_pct=src.max_notional_pct,
        mis_margin_rate=src.mis_margin_rate,
        tick_size=src.tick_size,
        min_watchlist_size=1,
        target_min_watchlist=1,
        max_watchlist_size=max(5, int(max_display_items)),
        max_per_sector=max(1, int(max_per_sector)),
        min_rel_atr_pct=src.min_rel_atr_pct,
        max_rel_atr_pct=src.max_rel_atr_pct,
        enforce_max_atr_hard=src.enforce_max_atr_hard,
        block_sector_headwind=src.block_sector_headwind,
        sector_headwind_max_pct=src.sector_headwind_max_pct,
        min_vol_surge_15m=src.min_vol_surge_15m,
        vol_window_mode=src.vol_window_mode,
        min_excess_rs_pct=src.min_excess_rs_pct,
        min_open_body_pct=src.min_open_body_pct,
        min_abs_stock_chg_pct=src.min_abs_stock_chg_pct,
        gap_counter_min_pct=src.gap_counter_min_pct,
        min_gap_reversal_open_chg_pct=src.min_gap_reversal_open_chg_pct,
        require_active_or_after=src.require_active_or_after,
        max_vwap_stretch_atr_mult=src.max_vwap_stretch_atr_mult,
        max_vwap_stretch_pct=src.max_vwap_stretch_pct,
        min_live_vol_pace_ratio=src.min_live_vol_pace_ratio,
        min_nifty_range_pct=src.min_nifty_range_pct,
        max_vix_spike_pct=src.max_vix_spike_pct,
        block_new_entries_in_opening_range=bool(block_opening_range),
        block_new_entries_in_manage_only=bool(halt_after_1430),
        block_new_entries_in_mis_squareoff=bool(block_mis_squareoff),
        block_new_entries_when_market_closed=bool(block_market_closed),
        new_entry_cutoff_time=entry_cutoff_time,
        max_entry_chase_pct=src.max_entry_chase_pct,
        take_profit_r_mult=src.take_profit_r_mult,
        enforce_portfolio_mis_cap=False,
    )


def _make_action_row(
    *,
    action_at: str,
    target_day: date,
    event_type: str,
    ticker: str = "",
    direction: str = "",
    sector: str = "",
    price: Optional[float] = None,
    pct_chg: Optional[float] = None,
    vwap: Optional[float] = None,
    excess_rs: Optional[float] = None,
    vol_surge_15m: Optional[float] = None,
    score: Optional[float] = None,
    entry_trigger: Optional[float] = None,
    stop_loss: Optional[float] = None,
    target_price: Optional[float] = None,
    reason_or_notes: str = "",
    source: str = "UI",
) -> Dict[str, Any]:
    return {
        "Action_At": action_at,
        "Date": target_day.isoformat(),
        "Event_Type": event_type,
        "Ticker": ticker,
        "Direction": direction,
        "Sector": sector,
        "Price": round(float(price), 2) if price is not None and price > 0 else None,
        "Pct_Chg": round(float(pct_chg), 2) if pct_chg is not None else None,
        "VWAP": round(float(vwap), 2) if vwap is not None and vwap > 0 else None,
        "Excess_RS": round(float(excess_rs), 2) if excess_rs is not None else None,
        "Vol_Surge_15m": round(float(vol_surge_15m), 2) if vol_surge_15m is not None else None,
        "Score": round(float(score), 2) if score is not None else None,
        "Entry_Trigger": round(float(entry_trigger), 2) if entry_trigger is not None else None,
        "Stop_Loss": round(float(stop_loss), 2) if stop_loss is not None else None,
        "Target_Price": round(float(target_price), 2) if target_price is not None else None,
        "Reason_Or_Notes": reason_or_notes,
        "Source": source,
    }


def _record_watchlist_scan_journal(
    *,
    scan_day: date,
    seen_dt: datetime,
    universe_mode: str,
    screener_out: Dict[str, Any],
    prev_history: Dict[str, Dict[str, Any]],
    new_history: Dict[str, Dict[str, Any]],
    log_dir: Path,
    source: str = "UI",
) -> int:
    """Persist full scan decisions JSONL plus scan-level and qualification transitions CSV."""
    payload = screener_out.get("payload") or {}
    sm = payload.get("screener_metadata") or {}
    audit_rows = screener_out.get("audit_rows") or []
    macro = screener_out.get("macro") or {}
    action_at = f"{seen_dt.strftime('%H:%M:%S')} IST"

    decision_entry = {
        "event_type": "SCAN_DECISION",
        "action_at": action_at,
        "date": scan_day.isoformat(),
        "source": source,
        "universe_mode": universe_mode,
        "session_state": sm.get("session_state"),
        "trade_regime": sm.get("trade_regime"),
        "no_trade_reasons": sm.get("no_trade_reasons") or [],
        "macro_bias": macro.get("macro_bias"),
        "nifty_chg_pct": macro.get("nifty_chg_pct"),
        "india_vix": macro.get("india_vix"),
        "candidates_evaluated": sm.get("candidates_evaluated", len(audit_rows)),
        "passing_count": sm.get("watchlist_count", 0),
        "qualified_tickers": [w.get("ticker") for w in (payload.get("watchlist") or []) if w.get("ticker")],
        "decisions": [
            {
                "ticker": a.get("ticker"),
                "direction": a.get("direction"),
                "sector": a.get("sector"),
                "passed": bool(a.get("passed")),
                "composite_score": a.get("composite_score"),
                "ltp": a.get("ltp"),
                "vwap": a.get("vwap"),
                "or_high": a.get("or_high"),
                "or_low": a.get("or_low"),
                "vol_surge_15m": a.get("vol_surge_15m"),
                "excess_rs_pct": a.get("excess_rs_pct"),
                "rel_atr_pct": a.get("rel_atr_pct"),
                "rejection_reasons": list(a.get("rejection_reasons") or []),
            }
            for a in audit_rows
        ],
    }
    screener_paper.append_watchlist_decision(scan_day, decision_entry, log_dir=log_dir)

    actions: List[Dict[str, Any]] = []
    regime = str(sm.get("trade_regime") or "")
    nt_reasons = ", ".join(str(r) for r in (sm.get("no_trade_reasons") or []))
    if regime == "NO_TRADE" and nt_reasons:
        existing_df = screener_paper.load_watchlist_actions(scan_day, log_dir=log_dir)
        same_last_hold = bool(
            not existing_df.empty
            and str(existing_df.iloc[-1]["Event_Type"]) == "SESSION_HOLD"
            and str(existing_df.iloc[-1]["Reason_Or_Notes"]) == nt_reasons
        )
        if not same_last_hold:
            actions.append(
                _make_action_row(
                    action_at=action_at,
                    target_day=scan_day,
                    event_type="SESSION_HOLD",
                    reason_or_notes=nt_reasons,
                    source=source,
                )
            )
    else:
        passing_cnt = int(sm.get("watchlist_count") or 0)
        eval_cnt = int(sm.get("candidates_evaluated") or len(audit_rows))
        actions.append(
            _make_action_row(
                action_at=action_at,
                target_day=scan_day,
                event_type="SCAN_SUMMARY",
                reason_or_notes=f"{universe_mode}: {passing_cnt}/{eval_cnt} passed (Nifty {sm.get('nifty_chg_pct')}%)",
                source=source,
            )
        )

    for k, rec in (new_history or {}).items():
        if not isinstance(rec, dict):
            continue
        prev = prev_history.get(k)
        was_active = bool(prev.get("active_now")) if isinstance(prev, dict) else False
        now_active = bool(rec.get("active_now"))
        ev_type: Optional[str] = None
        note_txt = ""
        if prev is None and now_active:
            ev_type = "QUALIFIED"
            note_txt = "All v2 gates passed (first qualification today)"
        elif (not was_active) and now_active:
            ev_type = "RE_QUALIFIED"
            note_txt = "Re-entered passing watchlist"
        elif was_active and (not now_active):
            ev_type = "COOLED_OFF"
            reasons = rec.get("last_rejection_reasons") or []
            note_txt = ", ".join(str(r) for r in reasons) if reasons else "Dropped from active pool"
        if ev_type is None:
            continue

        prev_close = float(rec.get("prev_close") or 0.0)
        last_ltp = float(rec.get("last_ltp") or 0.0)
        pct_chg = ((last_ltp - prev_close) / prev_close) * 100.0 if (last_ltp > 0 and prev_close > 0) else None
        actions.append(
            _make_action_row(
                action_at=action_at,
                target_day=scan_day,
                event_type=ev_type,
                ticker=str(rec.get("ticker") or ""),
                direction=str(rec.get("direction") or ""),
                sector=str(rec.get("sector") or ""),
                price=last_ltp if last_ltp > 0 else None,
                pct_chg=pct_chg,
                vwap=rec.get("vwap"),
                excess_rs=rec.get("excess_rs_pct"),
                vol_surge_15m=rec.get("vol_surge_15m"),
                score=rec.get("score"),
                entry_trigger=rec.get("entry_trigger"),
                stop_loss=rec.get("stop_loss"),
                target_price=rec.get("target_price"),
                reason_or_notes=note_txt,
                source=source,
            )
        )

    return screener_paper.append_watchlist_actions(scan_day, actions, log_dir=log_dir)


def run_watchlist_scan(
    *,
    provider: Optional[MarketDataProvider],
    universe_mode: str,
    custom_tickers: Optional[Sequence[str]] = None,
    pinned_tickers: Optional[Sequence[str]] = None,
    upstox_access_token: str = "",
    max_candidates: int = 50,
    target_day: Optional[date] = None,
    cutoff_time: Optional[time] = None,
    is_replay_mode: Optional[bool] = None,
    cfg: Optional[ScreenerConfig] = None,
    now_ist: Optional[datetime] = None,
    holidays_set: Optional[Set[date]] = None,
    session_cache: Optional[Dict[str, Any]] = None,
    log_dir: Path = screener_paper.DEFAULT_PAPER_DIR,
    action_source: str = "UI",
    log_actions: Optional[bool] = None,
    vol_window_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Execute a full all-day watchlist scan with v2 filters and update `live_watchlist_YYYY-MM-DD.json`.
    Missing user-pinned tickers are evaluated alongside the pool so pinned names stay current.
    """
    now_dt = now_ist or datetime.now(IST)
    eff_cfg = cfg or build_watchlist_screener_config(max_display_items=max(40, int(max_candidates)))
    eff_vol_mode = (
        VOL_WINDOW_FIXED
        if str(vol_window_mode or getattr(eff_cfg, "vol_window_mode", VOL_WINDOW_SLIDING)).strip().lower() == VOL_WINDOW_FIXED
        else VOL_WINDOW_SLIDING
    )
    inputs = screener_feeds.collect_live_screener_inputs(
        target_day=target_day,
        cutoff_time=cutoff_time,
        provider=provider,
        universe_mode=universe_mode,
        custom_tickers=custom_tickers,
        upstox_access_token=upstox_access_token,
        max_candidates=int(max_candidates),
        is_replay_mode=is_replay_mode,
        session_cache=session_cache,
        vol_window_mode=eff_vol_mode,
    )

    candidates: List[StockCandidate] = list(inputs.get("candidates") or [])
    intra_bundles: Dict[str, ArrayBundle] = dict(inputs.get("intra_bundles") or {})
    avg_15m_buckets_now: Dict[str, Dict[str, float]] = dict(inputs.get("avg_15m_vol_by_bucket") or {})
    present = {c.ticker.upper() for c in candidates}
    missing_pinned = [
        t for t in parse_ticker_csv(",".join(pinned_tickers or []))
        if t not in present
    ][:15]
    if missing_pinned and not custom_tickers:
        pin_inputs = screener_feeds.collect_live_screener_inputs(
            target_day=inputs["target_day"],
            cutoff_time=inputs["cutoff_time"],
            provider=provider,
            custom_tickers=missing_pinned,
            upstox_access_token=upstox_access_token,
            max_candidates=len(missing_pinned),
            is_replay_mode=inputs["is_replay"],
            session_cache=session_cache,
            vol_window_mode=eff_vol_mode,
        )
        for cand in pin_inputs.get("candidates") or []:
            if cand.ticker.upper() not in present:
                candidates.append(cand)
                present.add(cand.ticker.upper())
        intra_bundles.update(pin_inputs.get("intra_bundles") or {})
        avg_15m_buckets_now.update(pin_inputs.get("avg_15m_vol_by_bucket") or {})

    eval_dt = (
        datetime.combine(inputs["target_day"], inputs["cutoff_time"])
        if (inputs.get("is_replay") or cutoff_time is not None)
        else now_dt
    )
    run_cfg = (
        replace(eff_cfg, block_new_entries_when_market_closed=True)
        if ((not bool(inputs.get("is_replay"))) and cutoff_time is None and eval_dt.time() >= time(15, 0) and not eff_cfg.block_new_entries_when_market_closed)
        else eff_cfg
    )
    screener_out = run_intraday_screener(
        candidates=candidates,
        macro=inputs["macro"],
        config=run_cfg,
        now_ist=eval_dt,
        holidays_set=holidays_set,
    )

    cand_map: Dict[str, StockCandidate] = {c.ticker.upper(): c for c in candidates}
    audit_map: Dict[str, Dict[str, Any]] = {
        str(a.get("ticker") or "").upper(): a for a in (screener_out.get("audit_rows") or [])
    }
    scan_day: date = inputs["target_day"]
    if session_cache is not None and session_cache.get("_watchlist_day") != scan_day.isoformat():
        session_cache["_watchlist_day"] = scan_day.isoformat()
        session_cache["daily_prev_close_map"] = {}
        session_cache["avg_15m_vol_by_bucket"] = {}

    daily_prev_close_map: Dict[str, float] = (
        dict(session_cache.get("daily_prev_close_map") or {}) if session_cache is not None else {}
    )
    for sym_u, c in cand_map.items():
        if c.prev_close > 0:
            daily_prev_close_map[sym_u] = round(float(c.prev_close), 4)

    bucket_vol_map: Dict[str, Dict[str, float]] = (
        dict(session_cache.get("avg_15m_vol_by_bucket") or {}) if session_cache is not None else {}
    )
    for sym_u, b_dict in avg_15m_buckets_now.items():
        if isinstance(b_dict, dict) and b_dict:
            bucket_vol_map[sym_u.upper()] = dict(b_dict)

    if session_cache is not None:
        session_cache["daily_prev_close_map"] = dict(daily_prev_close_map)
        session_cache["avg_15m_vol_by_bucket"] = dict(bucket_vol_map)

    candidate_extras: Dict[str, Dict[str, Any]] = {
        sym_u: {
            "prev_close": round(float(c.prev_close), 4) if c.prev_close > 0 else None,
            "day_open": round(float(c.day_open), 4) if c.day_open > 0 else None,
            "sector_index_chg_pct": c.sector_index_chg_pct,
            "avg_15m_vol_20d": round(float(c.avg_15m_vol_20d), 2) if c.avg_15m_vol_20d > 0 else None,
            "avg_15m_vol_by_bucket": bucket_vol_map.get(sym_u) or None,
            "live_vol_pace_ratio": c.live_vol_pace_ratio,
        }
        for sym_u, c in cand_map.items()
    }
    audit_reasons_by_ticker: Dict[str, List[str]] = {
        sym_u: ([] if bool(a.get("passed")) else list(a.get("rejection_reasons") or []))
        for sym_u, a in audit_map.items()
    }

    watchlist_items = screener_out["payload"].get("watchlist") or []
    seen_dt = eval_dt if inputs.get("is_replay") else now_dt
    eff_log_actions = (not bool(inputs.get("is_replay"))) if log_actions is None else bool(log_actions)
    prev_history = (
        screener_paper.load_radar_history(target_day=scan_day, log_dir=log_dir, store_name=WATCHLIST_STORE_NAME)
        if eff_log_actions
        else {}
    )
    history = screener_paper.record_radar_sightings(
        target_day=scan_day,
        watchlist=watchlist_items,
        seen_at=seen_dt,
        log_dir=log_dir,
        store_name=WATCHLIST_STORE_NAME,
        candidate_extras=candidate_extras,
        audit_reasons_by_ticker=audit_reasons_by_ticker,
    )
    scan_actions_n = 0
    if eff_log_actions:
        scan_actions_n = _record_watchlist_scan_journal(
            scan_day=scan_day,
            seen_dt=seen_dt,
            universe_mode=universe_mode,
            screener_out=screener_out,
            prev_history=prev_history,
            new_history=history,
            log_dir=log_dir,
            source=action_source,
        )
    prog_actions_n = 0
    sync_changed, prog_actions_n = sync_watchlist_history_progression(
        history=history,
        target_day=scan_day,
        eval_time=eval_dt.time(),
        bundles=intra_bundles,
        candidates_map=cand_map,
        log_dir=log_dir,
        store_name=WATCHLIST_STORE_NAME,
        force_save=True,
        log_actions=eff_log_actions,
        action_source=action_source,
        nifty_chg_pct=(screener_out.get("payload") or {}).get("screener_metadata", {}).get("nifty_chg_pct"),
        return_action_count=True,
    )
    _ = sync_changed

    # Build quick reference levels for pinned/audit stocks that didn't clear all gates cleanly
    pin_levels: Dict[str, Dict[str, Optional[float]]] = {}
    for sym_u, cand in cand_map.items():
        aud = audit_map.get(sym_u, {})
        dir_guess = aud.get("direction") or ("LONG" if (cand.stock_chg_pct or 0.0) >= 0 else "SHORT")
        es = compute_entry_and_sl(cand, dir_guess, eff_cfg) if dir_guess in ("LONG", "SHORT") else None
        trig_v = float(es[0]) if es else None
        sl_v = float(es[1]) if es else None
        tp_v = None
        if es and eff_cfg.take_profit_r_mult and eff_cfg.take_profit_r_mult > 0:
            risk_p = abs(trig_v - sl_v)
            tp_raw = (trig_v + eff_cfg.take_profit_r_mult * risk_p) if dir_guess == "LONG" else max(0.05, trig_v - eff_cfg.take_profit_r_mult * risk_p)
            tp_v = float(round_to_tick(tp_raw, eff_cfg.tick_size))
        pin_levels[sym_u] = {
            "entry_trigger": trig_v,
            "stop_loss": sl_v,
            "target_price": tp_v,
        }

    return {
        "target_day": scan_day,
        "cutoff_time": inputs["cutoff_time"],
        "is_replay": inputs["is_replay"],
        "intra_interval": inputs["intra_interval"],
        "macro": inputs["macro"],
        "screener_out": screener_out,
        "history": history,
        "candidates_map": cand_map,
        "audit_map": audit_map,
        "pin_levels": pin_levels,
        "intra_bundles": intra_bundles,
        "daily_prev_close_map": daily_prev_close_map,
        "avg_15m_vol_by_bucket": bucket_vol_map,
        "vol_window_mode": eff_vol_mode,
        "sector_chg_map": inputs.get("sector_chg_map") or {},
        "feed_warnings": inputs.get("feed_warnings") or [],
        "ws_status": inputs.get("ws_status") or {},
        "scanned_at": seen_dt.strftime("%H:%M:%S IST"),
        "actions_logged": int(scan_actions_n + prog_actions_n),
    }


def sync_watchlist_history_progression(
    *,
    history: Dict[str, Dict[str, Any]],
    target_day: date,
    eval_time: time,
    bundles: Optional[Dict[str, ArrayBundle]] = None,
    candidates_map: Optional[Dict[str, StockCandidate]] = None,
    log_dir: Optional[Path] = None,
    store_name: str = WATCHLIST_STORE_NAME,
    force_save: bool = False,
    log_actions: bool = False,
    action_source: str = "UI",
    nifty_chg_pct: Optional[float] = None,
    return_action_count: bool = False,
) -> Any:
    """Update latched Trigger / Target (2R) / SL progression in `history` and log state-flip actions."""
    milestone_changed = False
    cand_by_tkr = candidates_map or {}
    bundle_map = bundles or {}
    emitted_actions: List[Dict[str, Any]] = []
    action_at = f"{eval_time.strftime('%H:%M:%S')} IST"

    for rec in (history or {}).values():
        if not isinstance(rec, dict) or not rec.get("ticker"):
            continue
        t_u = str(rec["ticker"]).upper()
        cand = cand_by_tkr.get(t_u)
        bundle = bundle_map.get(f"{t_u}.NS") or bundle_map.get(t_u)
        live_px = cand.ltp if (cand and cand.ltp > 0) else None
        live_vwap: Optional[float] = float(cand.vwap) if (cand and cand.vwap) else rec.get("vwap")
        if bundle and bundle.get("ts_sec") is not None:
            tech = screener_feeds._extract_intraday_technicals(bundle, target_day=target_day, cutoff_time=eval_time)
            if tech.get("ltp"):
                live_px = float(tech["ltp"])
            if tech.get("vwap"):
                live_vwap = float(tech["vwap"])
                rec["vwap"] = round(live_vwap, 2)
        if cand is not None:
            if cand.prev_close > 0:
                rec["prev_close"] = round(float(cand.prev_close), 4)
            if cand.day_open > 0:
                rec["day_open"] = round(float(cand.day_open), 4)
            if cand.sector_index_chg_pct is not None:
                rec["sector_index_chg_pct"] = cand.sector_index_chg_pct
            if cand.avg_15m_vol_20d > 0:
                rec["avg_15m_vol_20d"] = round(float(cand.avg_15m_vol_20d), 2)
            if cand.live_vol_pace_ratio is not None:
                rec["live_vol_pace_ratio"] = cand.live_vol_pace_ratio

        was_trig = bool(rec.get("triggered"))
        was_tp = bool(rec.get("target_hit"))
        was_sl = bool(rec.get("sl_breached"))
        was_inv = bool(rec.get("pre_trigger_invalidated"))
        was_faded = bool(rec.get("breakout_faded_logged"))

        prog = update_signal_progression_from_bars(
            history_rec=rec,
            direction=rec.get("direction"),
            entry_trigger=rec.get("entry_trigger"),
            stop_loss=rec.get("stop_loss"),
            target_price=rec.get("target_price"),
            bundle=bundle,
            target_day=target_day,
            eval_time=eval_time,
            live_ltp=live_px,
        )
        for flag_k in ("triggered", "target_hit", "sl_breached", "pre_trigger_invalidated"):
            if bool(rec.get(flag_k)) != bool(prog.get(flag_k)):
                milestone_changed = True
        for k_field in (
            "triggered",
            "triggered_at",
            "triggered_ltp",
            "target_hit",
            "target_hit_at",
            "target_hit_ltp",
            "sl_breached",
            "sl_breached_at",
            "pre_trigger_invalidated",
            "peak_fav_ltp",
        ):
            if prog.get(k_field) is not None or k_field in ("triggered", "target_hit", "sl_breached", "pre_trigger_invalidated"):
                rec[k_field] = prog.get(k_field)
        if live_px and live_px > 0:
            rec["last_ltp"] = round(float(live_px), 2)

        if log_actions and log_dir is not None:
            px_val = float(live_px or rec.get("last_ltp") or 0.0)
            prev_c = float(rec.get("prev_close") or 0.0)
            pct_chg = ((px_val - prev_c) / prev_c) * 100.0 if (px_val > 0 and prev_c > 0) else None
            ex_rs = (pct_chg - float(nifty_chg_pct)) if (pct_chg is not None and nifty_chg_pct is not None) else rec.get("excess_rs_pct")
            dir_u = str(rec.get("direction") or "").upper()
            is_vwap_faded = bool(
                prog.get("triggered")
                and not prog.get("target_hit")
                and not prog.get("sl_breached")
                and px_val > 0
                and live_vwap
                and live_vwap > 0
                and ((dir_u == "LONG" and px_val < float(live_vwap) * 0.9975) or (dir_u == "SHORT" and px_val > float(live_vwap) * 1.0025))
            )
            transitions: List[Tuple[str, str]] = []
            if (not was_trig) and bool(prog.get("triggered")):
                transitions.append(("TRIGGERED", f"Crossed entry trigger {rec.get('entry_trigger')} @ {prog.get('triggered_at')}"))
            if (not was_inv) and bool(prog.get("pre_trigger_invalidated")):
                transitions.append(("SETUP_INVALIDATED", f"Breached SL {rec.get('stop_loss')} before triggering {rec.get('entry_trigger')}"))
            if (not was_sl) and bool(prog.get("sl_breached")):
                transitions.append(("SL_BREACHED", f"Stop loss {rec.get('stop_loss')} hit @ {prog.get('sl_breached_at')}"))
            if (not was_tp) and bool(prog.get("target_hit")):
                transitions.append(("HIT_TARGET_2R", f"Target (2R) {rec.get('target_price')} hit @ {prog.get('target_hit_at')}"))
            if (not was_faded) and is_vwap_faded:
                rec["breakout_faded_logged"] = True
                milestone_changed = True
                transitions.append(("BREAKOUT_FADED", f"LTP {px_val:.2f} slipped past VWAP {float(live_vwap):.2f} after breakout"))

            for ev_type, note_txt in transitions:
                act_row = _make_action_row(
                    action_at=action_at,
                    target_day=target_day,
                    event_type=ev_type,
                    ticker=t_u,
                    direction=dir_u,
                    sector=str(rec.get("sector") or ""),
                    price=px_val if px_val > 0 else None,
                    pct_chg=pct_chg,
                    vwap=live_vwap,
                    excess_rs=ex_rs,
                    vol_surge_15m=rec.get("vol_surge_15m"),
                    score=rec.get("score"),
                    entry_trigger=rec.get("entry_trigger"),
                    stop_loss=rec.get("stop_loss"),
                    target_price=rec.get("target_price"),
                    reason_or_notes=note_txt,
                    source=action_source,
                )
                emitted_actions.append(act_row)
                screener_paper.append_watchlist_decision(
                    target_day,
                    {"event_type": "ACTION_EVENT", **act_row},
                    log_dir=log_dir,
                )

    actions_n = 0
    if emitted_actions and log_dir is not None:
        actions_n = screener_paper.append_watchlist_actions(target_day, emitted_actions, log_dir=log_dir)

    if (milestone_changed or force_save) and log_dir is not None and history:
        screener_paper.save_radar_history(
            target_day=target_day,
            history=history,
            log_dir=log_dir,
            store_name=store_name,
        )
    if return_action_count:
        return milestone_changed, actions_n
    return milestone_changed


def _compute_display_pace_ratio(
    bundle: Optional[ArrayBundle],
    *,
    target_day: date,
    cutoff_time: time,
    avg_15m_20d: float,
) -> Optional[float]:
    """Fallback pace estimation for display during active minutes `< 180s` without touching Stage 4 gating."""
    if avg_15m_20d <= 0.0 or not bundle or bundle.get("ts_sec") is None or bundle.get("close") is None:
        return None
    ts = bundle["ts_sec"]
    vol = bundle.get("volume")
    close = bundle["close"]
    if vol is None:
        return None
    day_start = ist_epoch_sec(target_day, time(0, 0))
    open_sec = day_start + 9 * 3600 + 15 * 60
    cutoff_sec = min(day_start + 15 * 3600 + 30 * 60, ist_epoch_sec(target_day, cutoff_time))
    mask = (ts >= open_sec) & (ts <= cutoff_sec) & np.isfinite(close) & (close > 0)
    if not mask.any():
        return None
    order = np.argsort(ts[mask], kind="mergesort")
    t_s = ts[mask][order]
    v_s = np.nan_to_num(vol[mask][order], nan=0.0)
    cur_idx = max(0, (int(t_s[-1]) - open_sec) // 900)
    cur_start = open_sec + cur_idx * 900
    cur_mask = (t_s >= cur_start) & (t_s < cur_start + 900)
    if not cur_mask.any():
        return None
    partial_vol = float(np.sum(v_s[cur_mask]))
    if partial_vol <= 0.0:
        return None
    diffs = np.diff(t_s)
    pos = diffs[diffs > 0]
    step = int(np.min(pos)) if len(pos) > 0 else 60
    span = max(0, int(t_s[cur_mask][-1]) - cur_start)
    covered = max(60, min(900, span + min(step, 300)))
    return round((partial_vol * (900.0 / float(covered))) / avg_15m_20d, 2)


def _resolve_avg_15m_baseline(
    *,
    cand: Optional[StockCandidate],
    fallback_avg_15m_vol_20d: Optional[float],
    fallback_avg_15m_by_bucket: Optional[Dict[str, float]],
    bucket_sec_of_day: Optional[int],
) -> float:
    """Resolve the time-matched 20D 15m volume baseline, falling back to scan-time scalar."""
    if isinstance(fallback_avg_15m_by_bucket, dict) and bucket_sec_of_day is not None:
        b_raw = fallback_avg_15m_by_bucket.get(str(int(bucket_sec_of_day)))
        if b_raw is None:
            b_raw = fallback_avg_15m_by_bucket.get(int(bucket_sec_of_day))
        if b_raw is not None and float(b_raw) > 0.0:
            return float(b_raw)
    if cand and cand.avg_15m_vol_20d > 0.0:
        return float(cand.avg_15m_vol_20d)
    return float(fallback_avg_15m_vol_20d or 0.0)


def _compute_row_live_metrics(
    *,
    ticker: str,
    target_day: date,
    eval_time: time,
    cand: Optional[StockCandidate],
    bundle: Optional[ArrayBundle],
    nifty_chg_pct: Optional[float],
    fallback_ltp: Optional[float],
    fallback_vwap: Optional[float],
    fallback_prev_close: Optional[float] = None,
    fallback_day_open: Optional[float] = None,
    fallback_avg_15m_vol_20d: Optional[float] = None,
    fallback_avg_15m_by_bucket: Optional[Dict[str, float]] = None,
    vol_window_mode: str = VOL_WINDOW_SLIDING,
) -> Dict[str, Optional[float]]:
    """Compute real-time LTP, %Chg, vs Open %, VWAP Dist %, Excess RS %, volume ratios, and OR levels from WSS/1m bars."""
    prev_close = float(cand.prev_close) if (cand and cand.prev_close > 0) else float(fallback_prev_close or 0.0)
    day_open = float(cand.day_open) if (cand and cand.day_open > 0) else float(fallback_day_open or 0.0)
    live_ltp = float(fallback_ltp or 0.0) or (float(cand.ltp) if cand and cand.ltp > 0 else 0.0)
    vwap = fallback_vwap or (float(cand.vwap) if cand and cand.vwap else None)
    vol_surge_15m: Optional[float] = None
    live_pace: Optional[float] = None
    or_high: Optional[float] = None
    or_low: Optional[float] = None

    if bundle and bundle.get("ts_sec") is not None:
        tech = screener_feeds._extract_intraday_technicals(bundle, target_day=target_day, cutoff_time=eval_time)
        if tech.get("ltp"):
            live_ltp = float(tech["ltp"])
        if tech.get("day_open"):
            day_open = float(tech["day_open"])
        if tech.get("vwap"):
            vwap = float(tech["vwap"])
        if tech.get("or_high"):
            or_high = round(float(tech["or_high"]), 2)
        if tech.get("or_low"):
            or_low = round(float(tech["or_low"]), 2)
        cur_bucket_sec = tech.get("bucket_sec_of_day")
        live_bucket_sec = (
            tech.get("live_bucket_sec_of_day")
            or tech.get("active_bucket_sec_of_day")
            or cur_bucket_sec
        )
        avg_15m_cur = _resolve_avg_15m_baseline(
            cand=cand,
            fallback_avg_15m_vol_20d=fallback_avg_15m_vol_20d,
            fallback_avg_15m_by_bucket=fallback_avg_15m_by_bucket,
            bucket_sec_of_day=int(cur_bucket_sec) if cur_bucket_sec is not None else None,
        )
        avg_15m_live = _resolve_avg_15m_baseline(
            cand=cand,
            fallback_avg_15m_vol_20d=fallback_avg_15m_vol_20d,
            fallback_avg_15m_by_bucket=fallback_avg_15m_by_bucket,
            bucket_sec_of_day=int(live_bucket_sec) if live_bucket_sec is not None else None,
        )
        cur_15m_vol = float(tech.get("current_15m_volume") or 0.0)
        sliding_15m_vol = float(tech.get("sliding_15m_volume") or 0.0)
        sliding_weights = tech.get("sliding_15m_weights") or {}
        pace_vol = float(tech.get("live_15m_pace_vol") or 0.0)
        eff_vol_mode = (
            VOL_WINDOW_FIXED
            if str(vol_window_mode or "").strip().lower() == VOL_WINDOW_FIXED
            else VOL_WINDOW_SLIDING
        )
        if eff_vol_mode == VOL_WINDOW_SLIDING and sliding_15m_vol > 0.0:
            avg_15m_sl = (
                screener_feeds.compute_weighted_bucket_baseline(fallback_avg_15m_by_bucket, sliding_weights)
                if (isinstance(fallback_avg_15m_by_bucket, dict) and sliding_weights)
                else 0.0
            )
            eff_sl_base = avg_15m_sl if avg_15m_sl > 0.0 else avg_15m_cur
            if eff_sl_base > 0.0:
                vol_surge_15m = round(sliding_15m_vol / eff_sl_base, 2)
        elif avg_15m_cur > 0.0 and cur_15m_vol > 0.0:
            vol_surge_15m = round(cur_15m_vol / avg_15m_cur, 2)
        if avg_15m_live > 0.0 and pace_vol > 0.0:
            live_pace = round(pace_vol / avg_15m_live, 2)
        elif avg_15m_live > 0.0:
            live_pace = _compute_display_pace_ratio(
                bundle,
                target_day=target_day,
                cutoff_time=eval_time,
                avg_15m_20d=avg_15m_live,
            )

    pct_chg = ((live_ltp - prev_close) / prev_close) * 100.0 if (live_ltp > 0 and prev_close > 0) else (cand.stock_chg_pct if cand else None)
    open_chg = ((live_ltp - day_open) / day_open) * 100.0 if (live_ltp > 0 and day_open > 0) else None
    vwap_dist = ((live_ltp - vwap) / vwap) * 100.0 if (live_ltp > 0 and vwap and vwap > 0) else None
    excess_rs = (float(pct_chg) - float(nifty_chg_pct)) if (pct_chg is not None and nifty_chg_pct is not None) else None

    return {
        "live_ltp": round(live_ltp, 2) if live_ltp > 0 else None,
        "pct_chg": round(float(pct_chg), 2) if pct_chg is not None else None,
        "open_chg": round(float(open_chg), 2) if open_chg is not None else None,
        "vwap": round(float(vwap), 2) if vwap is not None else None,
        "vwap_dist": round(float(vwap_dist), 2) if vwap_dist is not None else None,
        "excess_rs": round(float(excess_rs), 2) if excess_rs is not None else None,
        "vol_surge_15m": vol_surge_15m,
        "live_vol_pace_ratio": live_pace,
        "or_high": or_high,
        "or_low": or_low,
    }


def build_live_watchlist_df(
    *,
    scan_state: Optional[Dict[str, Any]],
    history: Optional[Dict[str, Any]],
    pinned_tickers: Sequence[str] = (),
    live_bundles: Optional[Dict[str, ArrayBundle]] = None,
    eval_time: Optional[time] = None,
    nifty_chg_pct: Optional[float] = None,
    status_scope: str = "Passing + Cooled Off (Today)",
    direction_filter: str = "All",
    sector_filter: Optional[Sequence[str]] = None,
    min_score: float = 0.0,
    min_vol_surge: float = 0.0,
    search_query: str = "",
    sort_by: str = "Score (High→Low)",
    vol_window_mode: Optional[str] = None,
) -> pd.DataFrame:
    """
    Assemble the filterable, live-updating All-Day Watchlist table combining active v2 passes,
    previously qualified intraday tickers, and pinned tickers with live WSS bar metrics.
    """
    cols = [
        "Pin",
        "Ticker",
        "Direction",
        "Watch Status",
        "Signal Status",
        "Score",
        "Live LTP",
        "% Chg",
        "vs Open %",
        "Excess RS %",
        "15m Vol ×",
        "Live Pace ×",
        "VWAP",
        "VWAP Dist %",
        "Entry Trigger",
        "Stop Loss",
        "Target (2R)",
        "OR Low",
        "OR High",
        "Rel ATR %",
        "Sector",
        "Sector %",
        "Catalyst",
        "First Seen",
        "Last Seen",
        "Scans",
        "Filter Notes",
        "Chart",
    ]
    if not scan_state and not history and not pinned_tickers:
        return pd.DataFrame(columns=cols)

    s_state = scan_state or {}
    target_day: date = s_state.get("target_day") or datetime.now(IST).date()
    eff_time = eval_time or s_state.get("cutoff_time") or datetime.now(IST).time()
    payload = (s_state.get("screener_out") or {}).get("payload") or {}
    active_wl = payload.get("watchlist") or []
    sm = payload.get("screener_metadata") or {}
    eff_nifty = nifty_chg_pct if nifty_chg_pct is not None else sm.get("nifty_chg_pct")

    cand_map: Dict[str, StockCandidate] = s_state.get("candidates_map") or {}
    audit_map: Dict[str, Dict[str, Any]] = s_state.get("audit_map") or {}
    pin_levels: Dict[str, Dict[str, Optional[float]]] = s_state.get("pin_levels") or {}
    sector_chg_map: Dict[str, float] = s_state.get("sector_chg_map") or {}
    daily_prev_close_map: Dict[str, float] = s_state.get("daily_prev_close_map") or {}
    avg_bucket_map: Dict[str, Dict[str, float]] = s_state.get("avg_15m_vol_by_bucket") or {}
    eff_vol_mode = (
        VOL_WINDOW_FIXED
        if str(vol_window_mode or s_state.get("vol_window_mode") or VOL_WINDOW_SLIDING).strip().lower() == VOL_WINDOW_FIXED
        else VOL_WINDOW_SLIDING
    )
    base_bundles: Dict[str, ArrayBundle] = s_state.get("intra_bundles") or {}
    bundles_merged = dict(base_bundles)
    if live_bundles:
        bundles_merged.update(live_bundles)

    pinned_set = {t.upper() for t in parse_ticker_csv(",".join(pinned_tickers or []))}
    active_by_tkr: Dict[str, Dict[str, Any]] = {str(w.get("ticker") or "").upper(): w for w in active_wl if w.get("ticker")}
    hist_by_tkr: Dict[str, Dict[str, Any]] = {}
    for rec in (history or {}).values():
        if not isinstance(rec, dict) or not rec.get("ticker"):
            continue
        t_u = str(rec["ticker"]).upper()
        prev_h = hist_by_tkr.get(t_u)
        if prev_h is None or (rec.get("active_now") and not prev_h.get("active_now")):
            hist_by_tkr[t_u] = rec

    all_tkrs: List[str] = list(dict.fromkeys(
        list(active_by_tkr.keys()) + list(hist_by_tkr.keys()) + sorted(pinned_set)
    ))

    rows: List[Dict[str, Any]] = []
    for tkr in all_tkrs:
        w_item = active_by_tkr.get(tkr)
        h_rec = hist_by_tkr.get(tkr)
        aud = audit_map.get(tkr, {})
        cand = cand_map.get(tkr)
        p_lvl = pin_levels.get(tkr, {})
        is_pinned = tkr in pinned_set
        active_now = w_item is not None or bool((h_rec or {}).get("active_now"))

        if status_scope == "Passing Now" and not (active_now or is_pinned):
            continue
        if status_scope == "Passing Now (Strict)" and not active_now:
            continue

        dg = (w_item or {}).get("diagnostics") or {}
        ep = (w_item or {}).get("execution_parameters") or {}
        direction = (
            (w_item or {}).get("direction")
            or (h_rec or {}).get("direction")
            or aud.get("direction")
            or ("LONG" if (cand and (cand.stock_chg_pct or 0.0) >= 0) else ("SHORT" if cand else ""))
        )
        score = float(
            (w_item or {}).get("composite_score")
            or (h_rec or {}).get("score")
            or aud.get("composite_score")
            or 0.0
        )
        trig = ep.get("entry_trigger_price") or (h_rec or {}).get("entry_trigger") or p_lvl.get("entry_trigger")
        sl = ep.get("stop_loss_price") or (h_rec or {}).get("stop_loss") or p_lvl.get("stop_loss")
        tp = ep.get("target_price") or (h_rec or {}).get("target_price") or p_lvl.get("target_price")

        row_bundle = bundles_merged.get(f"{tkr}.NS") or bundles_merged.get(tkr)
        live_m = _compute_row_live_metrics(
            ticker=tkr,
            target_day=target_day,
            eval_time=eff_time,
            cand=cand,
            bundle=row_bundle,
            nifty_chg_pct=eff_nifty,
            fallback_ltp=dg.get("ltp") or (h_rec or {}).get("last_ltp") or aud.get("ltp"),
            fallback_vwap=dg.get("vwap") or (h_rec or {}).get("vwap") or aud.get("vwap"),
            fallback_prev_close=(h_rec or {}).get("prev_close") or daily_prev_close_map.get(tkr),
            fallback_day_open=(h_rec or {}).get("day_open"),
            fallback_avg_15m_vol_20d=(h_rec or {}).get("avg_15m_vol_20d"),
            fallback_avg_15m_by_bucket=(h_rec or {}).get("avg_15m_vol_by_bucket") or avg_bucket_map.get(tkr),
            vol_window_mode=eff_vol_mode,
        )
        vol15 = (
            live_m["vol_surge_15m"]
            if live_m["vol_surge_15m"] is not None
            else (dg.get("vol_surge_15m") or aud.get("vol_surge_15m") or (h_rec or {}).get("vol_surge_15m"))
        )
        live_pace = (
            live_m["live_vol_pace_ratio"]
            if live_m["live_vol_pace_ratio"] is not None
            else (
                (cand.live_vol_pace_ratio if (cand and cand.live_vol_pace_ratio is not None) else None)
                or (h_rec or {}).get("live_vol_pace_ratio")
                or vol15
            )
        )
        ex_rs = live_m["excess_rs"] if live_m["excess_rs"] is not None else (dg.get("excess_rs_pct") or aud.get("excess_rs_pct") or (h_rec or {}).get("excess_rs_pct"))

        qualified_today = (w_item is not None) or (h_rec is not None) or bool(aud.get("passed"))
        prog = update_signal_progression_from_bars(
            history_rec=h_rec,
            direction=direction,
            entry_trigger=trig,
            stop_loss=sl,
            target_price=tp,
            bundle=row_bundle,
            target_day=target_day,
            eval_time=eff_time,
            live_ltp=live_m["live_ltp"],
        )
        sig_status = resolve_live_signal_status(
            direction=direction,
            live_ltp=live_m["live_ltp"],
            entry_trigger=trig,
            stop_loss=sl,
            target_price=tp,
            active_now=active_now,
            is_pinned=is_pinned,
            qualified_today=qualified_today,
            vwap=live_m["vwap"],
            triggered=(bool(prog["triggered"]) if qualified_today else None),
            target_hit=bool(prog["target_hit"]),
            sl_breached=bool(prog["sl_breached"]),
        )
        watch_status = "Passing Now" if active_now else ("Pinned" if is_pinned else "Cooled Off")
        sector = str((w_item or {}).get("sector") or (h_rec or {}).get("sector") or aud.get("sector") or (cand.sector if cand else "UNKNOWN"))
        rej_list = aud.get("rejection_reasons") or (h_rec or {}).get("last_rejection_reasons") or []
        rej_notes = "All Gates Passed" if active_now else (", ".join(rej_list) if rej_list else ("Waiting fresh scan" if is_pinned else "Rotated out of pool"))
        sector_pct = (
            cand.sector_index_chg_pct
            if (cand and cand.sector_index_chg_pct is not None)
            else (sector_chg_map.get(sector) if sector_chg_map.get(sector) is not None else (h_rec or {}).get("sector_index_chg_pct"))
        )

        rows.append(
            {
                "Pin": is_pinned,
                "Ticker": tkr,
                "Direction": direction or "—",
                "Watch Status": watch_status,
                "Signal Status": sig_status,
                "Score": round(score, 2),
                "Live LTP": live_m["live_ltp"],
                "% Chg": live_m["pct_chg"],
                "vs Open %": live_m["open_chg"],
                "Excess RS %": ex_rs,
                "15m Vol ×": vol15,
                "Live Pace ×": live_pace,
                "VWAP": live_m["vwap"],
                "VWAP Dist %": live_m["vwap_dist"],
                "Entry Trigger": trig,
                "Stop Loss": sl,
                "Target (2R)": tp,
                "OR Low": live_m["or_low"] if live_m["or_low"] is not None else (dg.get("or_low") or aud.get("or_low") or (h_rec or {}).get("or_low") or (cand.or_low if cand else None)),
                "OR High": live_m["or_high"] if live_m["or_high"] is not None else (dg.get("or_high") or aud.get("or_high") or (h_rec or {}).get("or_high") or (cand.or_high if cand else None)),
                "Rel ATR %": dg.get("rel_atr_pct") or aud.get("rel_atr_pct") or (h_rec or {}).get("rel_atr_pct"),
                "Sector": sector,
                "Sector %": sector_pct,
                "Catalyst": dg.get("catalyst_tag") or aud.get("catalyst_tag") or (h_rec or {}).get("catalyst_tag") or "NONE",
                "First Seen": str((h_rec or {}).get("first_seen_at") or "—"),
                "Last Seen": str((h_rec or {}).get("last_seen_at") or "—"),
                "Scans": int((h_rec or {}).get("seen_scans") or (1 if active_now else 0)),
                "Filter Notes": rej_notes,
                "Chart": f"https://in.tradingview.com/chart/?symbol=NSE%3A{tkr}",
            }
        )

    df = pd.DataFrame(rows, columns=cols)
    if df.empty:
        return df

    if direction_filter in ("LONG", "SHORT"):
        df = df[df["Direction"] == direction_filter]
    if sector_filter:
        sec_set = {s.upper() for s in sector_filter}
        df = df[df["Sector"].str.upper().isin(sec_set)]
    if min_score > 0.0:
        df = df[(df["Score"].fillna(0.0) >= min_score) | df["Pin"]]
    if min_vol_surge > 0.0:
        df = df[(pd.to_numeric(df["15m Vol ×"], errors="coerce").fillna(0.0) >= min_vol_surge) | df["Pin"]]
    if search_query.strip():
        q = search_query.strip().upper()
        df = df[df["Ticker"].str.contains(q, na=False) | df["Sector"].str.upper().str.contains(q, na=False)]

    if df.empty:
        return df

    if sort_by == "First Seen (Newest)":
        df = df.sort_values(["First Seen", "Score", "Ticker"], ascending=[False, False, True])
    elif sort_by == "% Chg (Abs)":
        df["_abs_chg"] = pd.to_numeric(df["% Chg"], errors="coerce").abs().fillna(-1.0)
        df = df.sort_values(["Pin", "_abs_chg", "Ticker"], ascending=[False, False, True]).drop(columns=["_abs_chg"])
    elif sort_by == "Excess RS %":
        df["_abs_rs"] = pd.to_numeric(df["Excess RS %"], errors="coerce").abs().fillna(-1.0)
        df = df.sort_values(["Pin", "_abs_rs", "Ticker"], ascending=[False, False, True]).drop(columns=["_abs_rs"])
    elif sort_by == "15m Vol Surge":
        df["_vs"] = pd.to_numeric(df["15m Vol ×"], errors="coerce").fillna(-1.0)
        df = df.sort_values(["Pin", "_vs", "Ticker"], ascending=[False, False, True]).drop(columns=["_vs"])
    elif sort_by == "Ticker (A→Z)":
        df = df.sort_values(["Ticker"], ascending=[True])
    else:  # Score (High->Low), Active Passing first
        df["_act"] = df["Watch Status"] == "Passing Now"
        df = df.sort_values(["Pin", "_act", "Score", "Ticker"], ascending=[False, False, False, True]).drop(columns=["_act"])

    return df.reset_index(drop=True)
