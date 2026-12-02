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

from datetime import date, datetime, time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import pandas as pd

from core.intraday_screener import (
    ScreenerConfig,
    StockCandidate,
    compute_entry_and_sl,
    round_to_tick,
    run_intraday_screener,
)
import core.intraday_screener_feeds as screener_feeds
import core.intraday_screener_paper as screener_paper
from core.utils import IST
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


def resolve_live_signal_status(
    direction: Optional[str],
    live_ltp: Optional[float],
    entry_trigger: Optional[float],
    stop_loss: Optional[float],
    target_price: Optional[float],
    active_now: bool,
    is_pinned: bool,
) -> str:
    """Classify real-time price position relative to trigger, stop loss, 2R target, and filter state."""
    dir_u = (direction or "").strip().upper()
    ltp = float(live_ltp or 0.0)
    trig = float(entry_trigger or 0.0)
    sl = float(stop_loss or 0.0)
    tp = float(target_price or 0.0)

    if ltp > 0.0 and dir_u in ("LONG", "SHORT"):
        if tp > 0.0 and ((dir_u == "LONG" and ltp >= tp) or (dir_u == "SHORT" and ltp <= tp)):
            return "Hit Target (2R)"
        if sl > 0.0 and ((dir_u == "LONG" and ltp <= sl) or (dir_u == "SHORT" and ltp >= sl)):
            return "SL Breached"
        if trig > 0.0:
            if (dir_u == "LONG" and ltp >= trig) or (dir_u == "SHORT" and ltp <= trig):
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
        block_new_entries_in_manage_only=bool(halt_after_1430),
        max_entry_chase_pct=src.max_entry_chase_pct,
        take_profit_r_mult=src.take_profit_r_mult,
        enforce_portfolio_mis_cap=False,
    )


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
) -> Dict[str, Any]:
    """
    Execute a full all-day watchlist scan with v2 filters and update `live_watchlist_YYYY-MM-DD.json`.
    Missing user-pinned tickers are evaluated alongside the pool so pinned names stay current.
    """
    now_dt = now_ist or datetime.now(IST)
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
    )

    candidates: List[StockCandidate] = list(inputs.get("candidates") or [])
    intra_bundles: Dict[str, ArrayBundle] = dict(inputs.get("intra_bundles") or {})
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
        )
        for cand in pin_inputs.get("candidates") or []:
            if cand.ticker.upper() not in present:
                candidates.append(cand)
                present.add(cand.ticker.upper())
        intra_bundles.update(pin_inputs.get("intra_bundles") or {})

    eff_cfg = cfg or build_watchlist_screener_config(max_display_items=max(40, int(max_candidates)))
    eval_dt = (
        datetime.combine(inputs["target_day"], inputs["cutoff_time"])
        if (inputs.get("is_replay") or cutoff_time is not None)
        else now_dt
    )
    screener_out = run_intraday_screener(
        candidates=candidates,
        macro=inputs["macro"],
        config=eff_cfg,
        now_ist=eval_dt,
        holidays_set=holidays_set,
    )

    scan_day: date = inputs["target_day"]
    watchlist_items = screener_out["payload"].get("watchlist") or []
    seen_dt = eval_dt if inputs.get("is_replay") else now_dt
    history = screener_paper.record_radar_sightings(
        target_day=scan_day,
        watchlist=watchlist_items,
        seen_at=seen_dt,
        log_dir=log_dir,
        store_name=WATCHLIST_STORE_NAME,
    )

    cand_map: Dict[str, StockCandidate] = {c.ticker.upper(): c for c in candidates}
    audit_map: Dict[str, Dict[str, Any]] = {
        str(a.get("ticker") or "").upper(): a for a in (screener_out.get("audit_rows") or [])
    }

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
        "feed_warnings": inputs.get("feed_warnings") or [],
        "ws_status": inputs.get("ws_status") or {},
        "scanned_at": seen_dt.strftime("%H:%M:%S IST"),
    }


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
) -> Dict[str, Optional[float]]:
    """Compute real-time LTP, %Chg, vs Open %, VWAP Dist %, Excess RS %, volume ratios, and OR levels from WSS/1m bars."""
    prev_close = float(cand.prev_close) if (cand and cand.prev_close > 0) else 0.0
    day_open = float(cand.day_open) if (cand and cand.day_open > 0) else 0.0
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
        avg_15m_20d = float(cand.avg_15m_vol_20d) if (cand and cand.avg_15m_vol_20d > 0) else 0.0
        cur_15m_vol = float(tech.get("current_15m_volume") or 0.0)
        pace_vol = float(tech.get("live_15m_pace_vol") or 0.0)
        if avg_15m_20d > 0.0 and cur_15m_vol > 0.0:
            vol_surge_15m = round(cur_15m_vol / avg_15m_20d, 2)
        if avg_15m_20d > 0.0 and pace_vol > 0.0:
            live_pace = round(pace_vol / avg_15m_20d, 2)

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

        live_m = _compute_row_live_metrics(
            ticker=tkr,
            target_day=target_day,
            eval_time=eff_time,
            cand=cand,
            bundle=bundles_merged.get(f"{tkr}.NS") or bundles_merged.get(tkr),
            nifty_chg_pct=eff_nifty,
            fallback_ltp=dg.get("ltp") or (h_rec or {}).get("last_ltp") or aud.get("ltp"),
            fallback_vwap=dg.get("vwap") or (h_rec or {}).get("vwap") or aud.get("vwap"),
        )
        vol15 = (
            live_m["vol_surge_15m"]
            if live_m["vol_surge_15m"] is not None
            else (dg.get("vol_surge_15m") or aud.get("vol_surge_15m") or (h_rec or {}).get("vol_surge_15m"))
        )
        live_pace = (
            live_m["live_vol_pace_ratio"]
            if live_m["live_vol_pace_ratio"] is not None
            else (cand.live_vol_pace_ratio if cand else None)
        )
        ex_rs = live_m["excess_rs"] if live_m["excess_rs"] is not None else (dg.get("excess_rs_pct") or aud.get("excess_rs_pct") or (h_rec or {}).get("excess_rs_pct"))

        sig_status = resolve_live_signal_status(
            direction=direction,
            live_ltp=live_m["live_ltp"],
            entry_trigger=trig,
            stop_loss=sl,
            target_price=tp,
            active_now=active_now,
            is_pinned=is_pinned,
        )
        watch_status = "Passing Now" if active_now else ("Pinned" if is_pinned else "Cooled Off")
        sector = str((w_item or {}).get("sector") or (h_rec or {}).get("sector") or aud.get("sector") or (cand.sector if cand else "UNKNOWN"))
        rej_notes = ", ".join(aud.get("rejection_reasons") or []) if not active_now else "All Gates Passed"
        if not rej_notes:
            rej_notes = "Waiting fresh scan" if is_pinned else "—"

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
                "Sector %": cand.sector_index_chg_pct if cand else None,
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
