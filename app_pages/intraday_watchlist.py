"""
All-Day Live Intraday Watchlist Monitor Page (v2 Smart Filters).

Standalone full-day watchlist monitor combining the auto-refresh UX of the F&O Volume
Scanner with all v2 smart filters (Hybrid day_open + abs_chg_pct, Sector Headwind guard,
Active ORB Side post-10:00, VWAP Stretch cap, Live 15m Volume Pace, No-Chase 0.15%,
and 2.0R Target levels), without touching the locked 09:35 Paper Book.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from pathlib import Path
import time as pytime
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from core.holidays import get_holidays, get_previous_trading_day, is_wss_active_window
from core.intraday_screener import (
    ScreenerConfig,
    resolve_session_state,
)
import core.intraday_screener_feeds as screener_feeds
import core.intraday_screener_paper as screener_paper
import core.intraday_watchlist as watchlist_mod
import core.watchlist_background as watchlist_bg
from core.utils import IST
from providers.common.stream_base import enforce_market_hours_shutdown

_DEFAULT_KEYS: Dict[str, Any] = {
    "iw_scan_state": None,
    "iw_daily_cache": {},
    "iw_history": {},
    "iw_live_bundles": {},
    "iw_live_ws_status": {},
    "iw_last_scan_ts": 0.0,
    "iw_last_tick_ts": 0.0,
    "iw_auto_scan": False,
    "iw_auto_tick": False,
    "iw_tick_sec": 1,
    "iw_pending_ws_arm": False,
    "iw_ws_armed_key": None,
    "iw_synced_broker_sig": None,
}
for _k, _v in _DEFAULT_KEYS.items():
    if _k not in st.session_state:
        st.session_state[_k] = dict(_v) if isinstance(_v, dict) else _v


def _style_watchlist_cell_dir(val: Any) -> str:
    v = str(val or "").upper()
    if v == "LONG":
        return "color: #10b981; font-weight: 700;"
    if v == "SHORT":
        return "color: #ef4444; font-weight: 700;"
    return ""


def _style_watchlist_signal(val: Any) -> str:
    v = str(val or "")
    if v == "Hit Target (2R)":
        return "color: #10b981; font-weight: 700;"
    if v in ("Active Breakout", "Near Trigger", "Passing Now"):
        return "color: #3b82f6; font-weight: 600;"
    if v in ("Breakout Faded", "Setup Invalidated", "Pinned Watch", "Pinned · Above Trigger", "Pinned · Below SL"):
        return "color: #f59e0b; font-weight: 600;"
    if v == "SL Breached":
        return "color: #ef4444; font-weight: 700;"
    return "color: #6b7280;"


def _style_signed_pct(val: Any) -> str:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return ""
    if num > 0:
        return "color: #10b981;"
    if num < 0:
        return "color: #ef4444;"
    return ""


now_ist = datetime.now(IST)
holidays_set = get_holidays()
session_info = resolve_session_state(now_ist=now_ist, holidays_set=holidays_set)
wss_window_now = is_wss_active_window(now_ist, background_refresh=True)
if not wss_window_now:
    enforce_market_hours_shutdown()

st.title(":material/visibility: All-Day Intraday Watchlist Monitor (v2 Filters)")
st.caption(
    "Live all-day scanner & watchlist monitor powered by v2 smart filters "
    "(Hybrid Day-Open Move · Sector Headwind Guard · Active ORB Side · VWAP Stretch Cap · Live Vol Pace). "
    "Runs independently without altering your 09:35 Paper Book."
)

# --- Sidebar Configuration ---
with st.sidebar:
    st.subheader("Watchlist Feed & Refresh")
    _shared_choice = st.session_state.get("data_source_choice")
    _shared_up = str(st.session_state.get("upstox_access_token") or "").strip()
    _shared_fp = str(st.session_state.get("fivepaisa_access_token") or "").strip()
    _broker_sig = f"{_shared_choice}|{bool(_shared_up)}|{bool(_shared_fp)}"
    if "iw_data_source" not in st.session_state or (
        st.session_state.get("iw_synced_broker_sig") != _broker_sig
        and (_shared_choice or _shared_up or _shared_fp)
    ):
        st.session_state.iw_data_source = watchlist_mod.resolve_default_data_source(
            shared_choice=_shared_choice,
            upstox_token=_shared_up,
            fivepaisa_token=_shared_fp,
        )
        st.session_state.iw_synced_broker_sig = _broker_sig

    data_source = st.segmented_control(
        "Market data feed",
        options=["Yahoo Finance", "Upstox v3", "5paisa Xstream"],
        key="iw_data_source",
    ) or "Yahoo Finance"

    use_live_ws = False
    if data_source in ("Upstox v3", "5paisa Xstream"):
        use_live_ws = st.checkbox(
            "Stream Live WSS",
            value=True,
            key="iw_use_live_ws",
            help="Reuses your shared broker session from F&O Volume Scanner to stream real-time LTP/VWAP ticks.",
        )
        if data_source == "Upstox v3" and not st.session_state.get("upstox_access_token"):
            tok_in = st.text_input("Upstox Access Token", type="password", key="iw_upstox_tok").strip()
            if tok_in:
                st.session_state.upstox_access_token = tok_in
            if not st.session_state.get("upstox_access_token"):
                st.warning("Log in on F&O Volume Scanner or paste token (falling back to Yahoo).")
        elif data_source == "5paisa Xstream" and not st.session_state.get("fivepaisa_access_token"):
            fp_tok = st.text_input("5paisa JWT Token", type="password", key="iw_fp_tok").strip()
            fp_cc = st.text_input("5paisa Client Code", value=str(st.session_state.get("fivepaisa_client_code") or ""), key="iw_fp_cc").strip()
            if fp_tok:
                st.session_state.fivepaisa_access_token = fp_tok
            if fp_cc:
                st.session_state.fivepaisa_client_code = fp_cc
            if not st.session_state.get("fivepaisa_access_token"):
                st.warning("Log in on F&O Volume Scanner or paste JWT (falling back to Yahoo).")

    watch_mode = st.segmented_control(
        "Monitor mode",
        options=["Live Session", "Historical Replay"],
        default="Live Session",
        key="iw_monitor_mode",
    ) or "Live Session"

    is_replay_mode = watch_mode == "Historical Replay"
    replay_day: Optional[date] = None
    replay_cutoff: Optional[time] = None
    if is_replay_mode:
        default_rday = now_ist.date() if (session_info.is_trading_day and now_ist.time() >= time(9, 35)) else get_previous_trading_day(now_ist.date())
        replay_day = st.date_input("Replay date", value=default_rday, max_value=now_ist.date(), key="iw_replay_date")
        replay_cutoff = st.time_input("Replay cutoff (IST)", value=time(11, 30), step=timedelta(minutes=5), key="iw_replay_cutoff")

    up_tok = str(st.session_state.get("upstox_access_token") or "").strip()
    fp_tok = str(st.session_state.get("fivepaisa_access_token") or "").strip()
    fp_cc = str(st.session_state.get("fivepaisa_client_code") or "").strip()
    fp_ukey = str(st.session_state.get("_fp_user_key") or "").strip()

    ws_status_live = watchlist_mod.get_screener_ws_status(
        data_source,
        upstox_token=up_tok,
        fivepaisa_token=fp_tok,
        fivepaisa_client_code=fp_cc,
        use_live_ws=bool(use_live_ws and not is_replay_mode),
    )
    ws_connected_now = bool(ws_status_live and ws_status_live.get("ws_connected"))
    has_broker_auth = (
        (data_source == "Upstox v3" and bool(up_tok))
        or (data_source == "5paisa Xstream" and bool(fp_tok and fp_cc))
    )

    arm_key = (
        f"{data_source}:{bool(up_tok or fp_tok)}"
        if (use_live_ws and ws_connected_now and wss_window_now and not is_replay_mode)
        else None
    )
    if st.session_state.get("iw_pending_ws_arm"):
        st.session_state.iw_auto_tick = True
        st.session_state.iw_auto_scan = True
        st.session_state.iw_tick_sec = 1
        st.session_state.iw_pending_ws_arm = False
        if arm_key:
            st.session_state.iw_ws_armed_key = arm_key
    if arm_key and st.session_state.iw_ws_armed_key != arm_key:
        st.session_state.iw_auto_tick = True
        st.session_state.iw_auto_scan = True
        st.session_state.iw_tick_sec = 1
        st.session_state.iw_ws_armed_key = arm_key
    elif arm_key is None and st.session_state.iw_ws_armed_key is not None:
        st.session_state.iw_ws_armed_key = None

    auto_tick = st.checkbox(
        "Auto-update live prices (WSS / REST)",
        key="iw_auto_tick",
        disabled=is_replay_mode,
        help="Streams live LTP, %Chg, VWAP distance, 15m volume pace, and breakout signals without full rescans.",
    )
    tick_options = (
        [1, 2, 5, 10, 30]
        if (use_live_ws and data_source in ("Upstox v3", "5paisa Xstream"))
        else [10, 30, 60]
    )
    if st.session_state.get("iw_tick_sec") not in tick_options:
        st.session_state.iw_tick_sec = tick_options[0]
    tick_sec = st.selectbox(
        "Price tick cadence",
        options=tick_options,
        format_func=lambda s: "1s (Instant WSS)" if s == 1 else f"{s}s",
        key="iw_tick_sec",
        disabled=(is_replay_mode or not auto_tick),
    )
    auto_scan = st.checkbox(
        "Auto-rescan v2 filters",
        key="iw_auto_scan",
        disabled=is_replay_mode,
        help="Re-evaluates Stages 1–4 periodically to catch newly qualifying breakouts.",
    )
    scan_sec = st.selectbox(
        "Filter rescan cadence",
        options=[60, 120, 300],
        index=1,
        format_func=lambda s: f"{s // 60} min" if s >= 60 else f"{s}s",
        key="iw_scan_sec",
        disabled=(is_replay_mode or not auto_scan),
    )

    if ws_status_live:
        if ws_connected_now:
            st.caption(
                f":material/wifi: WSS Connected · {ws_status_live.get('ticks', 0):,} ticks · "
                f"{ws_status_live.get('symbols_with_ticks', 0)} symbols"
            )
        elif ws_status_live.get("ws_started"):
            st.caption(":material/sync: Connecting live WSS stream…")
    if use_live_ws and has_broker_auth and wss_window_now and (not is_replay_mode) and (not ws_connected_now):
        if st.button("Connect Live WSS Now", key="iw_connect_wss_btn", width="stretch"):
            connect_prov = watchlist_mod.build_screener_provider(
                data_source,
                upstox_token=up_tok,
                fivepaisa_token=fp_tok,
                fivepaisa_client_code=fp_cc,
                fivepaisa_user_key=fp_ukey,
                use_live_ws=True,
            )
            seed_tkrs = watchlist_mod.parse_ticker_csv(str(st.session_state.get("iw_pinned_tickers") or "")) or ["RELIANCE", "HDFCBANK", "ICICIBANK"]
            live_b, live_ws_s = screener_feeds.fetch_watchlist_intraday_bars(
                tickers=seed_tkrs,
                target_day=now_ist.date(),
                provider=connect_prov,
                is_replay=False,
            )
            if live_b:
                st.session_state.iw_live_bundles = {**(st.session_state.get("iw_live_bundles") or {}), **live_b}
            if live_ws_s:
                st.session_state.iw_live_ws_status = live_ws_s
            st.session_state.iw_pending_ws_arm = True
            st.rerun()

    st.divider()
    _UNIVERSE_OPTIONS: List[str] = [
        "NSE Movers & Volume Shockers",
        "Upstox F&O Batch Rank (All ~218)",
        "Upstox F&O Smartlist (Live)",
        "NSE F&O Universe",
        "Custom / Pinned Tickers Only",
    ]
    _saved_runner_cfg = watchlist_bg.load_runner_config(screener_paper.DEFAULT_PAPER_DIR)
    universe_mode = st.selectbox(
        "Candidate pool",
        options=_UNIVERSE_OPTIONS,
        index=0,
        key="iw_universe_mode",
    )
    _parallel_options = [m for m in _UNIVERSE_OPTIONS if m != universe_mode]
    if "iw_parallel_pools" not in st.session_state:
        st.session_state.iw_parallel_pools = [
            m for m in (_saved_runner_cfg.get("parallel_pools") or []) if m in _parallel_options
        ]
    else:
        st.session_state.iw_parallel_pools = [
            m for m in (st.session_state.get("iw_parallel_pools") or []) if m in _parallel_options
        ]
    parallel_pools = st.multiselect(
        "Parallel background pools (separate logs)",
        options=_parallel_options,
        key="iw_parallel_pools",
        help=(
            "Runs alongside the primary pool inside the same Background Monitor (sharing 1 WSS stream) "
            "and writes separate logs under intraday_screener_logs/<pool>/."
        ),
    )
    max_candidates = st.slider("Max candidates to scan", min_value=15, max_value=80, value=50, step=5, key="iw_max_cands")
    pinned_raw = st.text_area(
        "Pinned / custom tickers (kept on watchlist all day)",
        value="RELIANCE, HDFCBANK, ICICIBANK, TCS, INFY, TRENT",
        height=72,
        key="iw_pinned_tickers",
        help="These tickers stay visible with live LTP, VWAP, OR levels, and filter notes even if not currently passing.",
    )

    with st.expander("v2 Smart Filter Thresholds", expanded=False):
        min_rel_atr = st.number_input("Min Rel ATR (%)", min_value=0.5, max_value=5.0, value=1.50, step=0.1, key="iw_min_atr")
        max_rel_atr = st.number_input("Max Rel ATR (%)", min_value=1.5, max_value=10.0, value=3.50, step=0.1, key="iw_max_atr")
        vol_win_label = st.selectbox(
            "15m volume window",
            options=["Sliding 15m (Trailing)", "Fixed 15m Bucket"],
            index=0,
            key="iw_vol_window",
            help="Sliding 15m sums trailing 15 minutes across 1m bars weighted by overlapping 20D clock buckets; Fixed uses completed 09:15/09:30/09:45 buckets.",
        )
        vol_win_mode = "fixed_bucket" if vol_win_label == "Fixed 15m Bucket" else "sliding_15m"
        min_vol_surge = st.number_input("Min 15m volume surge (×)", min_value=1.0, max_value=5.0, value=1.50, step=0.1, key="iw_min_vol")
        min_excess_rs = st.number_input("Min Excess RS vs Nifty (%)", min_value=0.25, max_value=5.0, value=1.00, step=0.1, key="iw_min_rs")
        min_abs_move = st.number_input("Min absolute stock move (%)", min_value=0.0, max_value=3.0, value=0.50, step=0.1, key="iw_min_abs")
        block_headwind = st.checkbox("Block opposite sector headwind", value=True, key="iw_block_hw")
        require_active_or = st.checkbox("Require active OR breakout (09:30+)", value=True, key="iw_act_or")
        allow_post_1430 = st.checkbox("Keep scanning up to 15:00 IST (vs 14:30 cutoff)", value=True, key="iw_post_1430")
        tp_r_mult = st.number_input("Target projection (R multiple)", min_value=0.0, max_value=5.0, value=2.0, step=0.5, key="iw_tp_r")

    st.divider()
    st.subheader("Background Monitor")
    bg_status = watchlist_bg.get_background_watchlist_status()
    bg_running_now = bool(bg_status.get("running"))
    _runner_cfg_payload: Dict[str, Any] = {
        "data_source": data_source,
        "use_live_ws": bool(use_live_ws),
        "universe_mode": universe_mode,
        "parallel_pools": list(parallel_pools),
        "max_candidates": int(max_candidates),
        "pinned_tickers": pinned_raw,
        "scan_interval_sec": int(scan_sec),
        "tick_interval_sec": int(tick_sec),
        "min_rel_atr_pct": float(min_rel_atr),
        "max_rel_atr_pct": float(max_rel_atr),
        "min_vol_surge_15m": float(min_vol_surge),
        "vol_window_mode": vol_win_mode,
        "min_excess_rs_pct": float(min_excess_rs),
        "min_abs_stock_chg_pct": float(min_abs_move),
        "block_sector_headwind": bool(block_headwind),
        "require_active_or": bool(require_active_or),
        "allow_post_1430": bool(allow_post_1430),
        "tp_r_mult": float(tp_r_mult),
    }
    _active_p_list = bg_status.get("parallel_pools") or []
    if bg_running_now:
        _pool_cnt = 1 + len(_active_p_list)
        _pool_note = f"Pools: {_pool_cnt} · " if _active_p_list else ""
        st.success(
            f"Running in background · {_pool_note}Scans: {bg_status.get('scans_completed', 0)} · "
            f"Ticks: {bg_status.get('ticks_completed', 0)} · Actions: {bg_status.get('actions_logged', 0)}"
        )
        if bg_status.get("last_scan_at"):
            st.caption(f"Last bg scan: {bg_status['last_scan_at']} · Tick: {bg_status.get('last_tick_at') or '—'}")
        for _ap in _active_p_list:
            _ap_err = f" · Error: {_ap['last_error']}" if _ap.get("last_error") else ""
            st.caption(f"Parallel: `{_ap.get('universe_mode')}` → `{Path(str(_ap.get('log_dir'))).name}`{_ap_err}")
        if bg_status.get("last_error"):
            st.warning(f"Background notice: {bg_status['last_error']}")
        if st.button("Stop Background Monitor", key="iw_bg_stop_btn", width="stretch"):
            watchlist_bg.stop_background_watchlist_runner(log_dir=screener_paper.DEFAULT_PAPER_DIR)
            st.rerun()
    else:
        if bg_status.get("stop_reason"):
            st.caption(f"Last background status: `{bg_status['stop_reason']}` ({bg_status.get('stopped_at') or '—'})")
        if st.button(
            "Start Background Monitor",
            key="iw_bg_start_btn",
            disabled=is_replay_mode,
            width="stretch",
            help="Keeps scanning, tracking WSS breakouts/2R/SL, and logging every decision/action even if you switch tabs or close the browser.",
        ):
            watchlist_bg.start_background_watchlist_runner(
                config=_runner_cfg_payload,
                upstox_token=up_tok,
                fivepaisa_token=fp_tok,
                fivepaisa_client_code=fp_cc,
                fivepaisa_user_key=fp_ukey,
                log_dir=screener_paper.DEFAULT_PAPER_DIR,
            )
            st.rerun()
        with st.expander("Headless CLI (no browser needed)", expanded=False):
            _cli_parts = [
                ".\\venv\\Scripts\\python.exe -m core.watchlist_background --watch",
                f'--source "{data_source}"',
            ]
            if universe_mode:
                _cli_parts.append(f'--universe "{universe_mode}"')
            for _pm in parallel_pools:
                _cli_parts.append(f'--parallel-universe "{_pm}"')
            st.code(" ".join(_cli_parts), language="powershell")

pinned_list = watchlist_mod.parse_ticker_csv(pinned_raw)
base_cfg = ScreenerConfig(
    min_rel_atr_pct=float(min_rel_atr),
    max_rel_atr_pct=float(max_rel_atr),
    min_vol_surge_15m=float(min_vol_surge),
    vol_window_mode=vol_win_mode,
    min_excess_rs_pct=float(min_excess_rs),
    min_abs_stock_chg_pct=float(min_abs_move),
    block_sector_headwind=bool(block_headwind),
    require_active_or_after=(time(9, 30) if require_active_or else None),
    take_profit_r_mult=(float(tp_r_mult) if float(tp_r_mult) > 0.0 else None),
)
wl_cfg = watchlist_mod.build_watchlist_screener_config(
    base_cfg=base_cfg,
    max_display_items=int(max_candidates),
    max_per_sector=8,
    halt_after_1430=(not bool(allow_post_1430)),
    block_opening_range=True,
    block_mis_squareoff=True,
    block_market_closed=(not is_replay_mode),
    entry_cutoff_time=time(15, 0),
)

# Restore persisted today watchlist history / background snapshot on page open
today_ist = now_ist.date()
pool_profiles = watchlist_bg.list_pool_profiles(
    base_log_dir=screener_paper.DEFAULT_PAPER_DIR,
    config=(bg_status.get("config") if bg_running_now else _runner_cfg_payload),
)
if len(pool_profiles) > 1:
    _profile_labels = [p["label"] for p in pool_profiles]
    if st.session_state.get("iw_view_pool_label") not in _profile_labels:
        st.session_state.iw_view_pool_label = _profile_labels[0]
    _selected_view_label = st.selectbox(
        "Monitor pool view",
        options=_profile_labels,
        key="iw_view_pool_label",
        help="Switch between the Primary pool and any Parallel pool's isolated watchlist, filter audit, and journal.",
    )
    view_profile = next(p for p in pool_profiles if p["label"] == _selected_view_label)
else:
    view_profile = pool_profiles[0]

view_is_primary = bool(view_profile["is_primary"])
view_log_dir = Path(view_profile["log_dir"])
view_file_tag = "" if view_is_primary else f"_{view_profile['id']}"

if not is_replay_mode and view_is_primary:
    if bg_running_now:
        _bg_scan, _bg_bundles, _bg_ws = watchlist_bg.get_background_snapshot()
        if _bg_scan is not None:
            st.session_state.iw_scan_state = _bg_scan
        if _bg_bundles:
            st.session_state.iw_live_bundles = {**(st.session_state.get("iw_live_bundles") or {}), **_bg_bundles}
        if _bg_ws:
            st.session_state.iw_live_ws_status = _bg_ws
    if bg_running_now or not st.session_state.iw_history:
        disk_hist = screener_paper.load_radar_history(
            target_day=today_ist,
            log_dir=screener_paper.DEFAULT_PAPER_DIR,
            store_name=watchlist_mod.WATCHLIST_STORE_NAME,
        )
        if disk_hist:
            st.session_state.iw_history = disk_hist


def _execute_watchlist_scan(scan_now_dt: datetime) -> Dict[str, Any]:
    provider = watchlist_mod.build_screener_provider(
        data_source,
        upstox_token=up_tok,
        fivepaisa_token=fp_tok,
        fivepaisa_client_code=fp_cc,
        fivepaisa_user_key=fp_ukey,
        use_live_ws=bool(use_live_ws and not is_replay_mode),
    )
    custom_only = pinned_list if universe_mode == "Custom / Pinned Tickers Only" else None
    result = watchlist_mod.run_watchlist_scan(
        provider=provider,
        universe_mode=("Custom Ticker List" if universe_mode == "Custom / Pinned Tickers Only" else universe_mode),
        custom_tickers=custom_only,
        pinned_tickers=pinned_list,
        upstox_access_token=up_tok,
        max_candidates=int(max_candidates),
        target_day=(replay_day if is_replay_mode else None),
        cutoff_time=(replay_cutoff if is_replay_mode else None),
        is_replay_mode=is_replay_mode,
        cfg=wl_cfg,
        now_ist=scan_now_dt,
        holidays_set=holidays_set,
        session_cache=st.session_state.iw_daily_cache,
        log_dir=screener_paper.DEFAULT_PAPER_DIR,
        action_source="UI",
        log_actions=(not is_replay_mode),
        vol_window_mode=vol_win_mode,
    )
    st.session_state.iw_scan_state = result
    st.session_state.iw_history = result["history"]
    st.session_state.iw_live_bundles = dict(result["intra_bundles"])
    st.session_state.iw_live_ws_status = result.get("ws_status") or {}
    st.session_state.iw_last_scan_ts = pytime.time()
    st.session_state.iw_last_tick_ts = pytime.time()
    return result


# --- Top Control Strip ---
top_c1, top_c2, top_c3 = st.columns([3.2, 1.0, 1.0], vertical_alignment="center")
with top_c1:
    st.markdown(f"**Session:** `{session_info.state}` · {session_info.note}")
    if not view_is_primary:
        _p_scan_top, _, _ = watchlist_bg.get_background_snapshot(log_dir=view_log_dir) if bg_running_now else (None, {}, {})
        _p_at = f" · Last scan: **{_p_scan_top.get('scanned_at')}**" if _p_scan_top else ""
        st.caption(f"Viewing **{view_profile['label']}** (`{view_log_dir}`){_p_at}")
    else:
        scan_state_cur = st.session_state.iw_scan_state
        if scan_state_cur:
            st.caption(
                f"Last full v2 filter scan: **{scan_state_cur.get('scanned_at')}** "
                f"({scan_state_cur['target_day'].isoformat()} @ {scan_state_cur['cutoff_time'].strftime('%H:%M')} · {scan_state_cur['intra_interval']})"
            )
with top_c2:
    scan_now_clicked = st.button("Scan Watchlist Now", type="primary", icon=":material/refresh:", width="stretch", key="iw_scan_btn")
with top_c3:
    clear_clicked = st.button("Clear Today's History", icon=":material/delete_sweep:", width="stretch", key="iw_clear_btn")

if clear_clicked:
    clear_day = replay_day if (is_replay_mode and replay_day is not None) else today_ist
    screener_paper.clear_radar_history(clear_day, log_dir=view_log_dir, store_name=watchlist_mod.WATCHLIST_STORE_NAME)
    if view_is_primary:
        st.session_state.iw_history = {}
        if st.session_state.iw_scan_state:
            st.session_state.iw_scan_state["history"] = {}
    st.toast("Cleared today's watchlist history.", icon=":material/check:")

if scan_now_clicked:
    with st.spinner("Scanning candidates with v2 filters & building live watchlist..."):
        _scan_res = _execute_watchlist_scan(datetime.now(IST))
    if (
        (not is_replay_mode)
        and wss_window_now
        and use_live_ws
        and (not auto_tick)
        and bool((_scan_res.get("ws_status") or {}).get("ws_connected"))
    ):
        st.session_state.iw_pending_ws_arm = True
        st.rerun()

# Determine live fragment cadence cleanly
frag_interval: Optional[int] = None
if (not is_replay_mode) and wss_window_now and session_info.is_trading_day:
    if bg_running_now:
        frag_interval = max(1, int(tick_sec))
    elif auto_tick:
        frag_interval = int(tick_sec)
    elif auto_scan:
        frag_interval = max(15, int(scan_sec))

if frag_interval is not None and frag_interval <= 5:
    st.markdown(
        "<style>[data-testid='stStatusWidget']{visibility:hidden !important;}</style>",
        unsafe_allow_html=True,
    )


@st.fragment(run_every=frag_interval)
def _render_live_watchlist_fragment() -> None:
    cur_now = datetime.now(IST)
    if view_is_primary:
        cur_state = st.session_state.iw_scan_state
        cur_hist = st.session_state.iw_history or {}
        cur_bundles = st.session_state.get("iw_live_bundles") or {}
        cur_ws_status = st.session_state.get("iw_live_ws_status") or ws_status_live or {}
    else:
        cur_state = None
        cur_bundles = {}
        cur_ws_status = ws_status_live or {}
        cur_hist = screener_paper.load_radar_history(
            target_day=today_ist,
            log_dir=view_log_dir,
            store_name=watchlist_mod.WATCHLIST_STORE_NAME,
        ) or {}

    live_wss_now = is_wss_active_window(cur_now, background_refresh=True)
    if (not is_replay_mode) and (not live_wss_now):
        enforce_market_hours_shutdown()

    if (not is_replay_mode) and live_wss_now and session_info.is_trading_day:
        _bg_now_st = watchlist_bg.get_background_watchlist_status()
        if _bg_now_st.get("running"):
            _b_scan, _b_bundles, _b_ws = watchlist_bg.get_background_snapshot(log_dir=view_log_dir)
            if _b_scan is not None:
                cur_state = _b_scan
                if view_is_primary:
                    st.session_state.iw_scan_state = _b_scan
            if _b_bundles:
                if view_is_primary:
                    cur_bundles = {**(st.session_state.get("iw_live_bundles") or {}), **_b_bundles}
                    st.session_state.iw_live_bundles = cur_bundles
                else:
                    cur_bundles = dict(_b_bundles)
            if _b_ws:
                cur_ws_status = dict(_b_ws)
                if view_is_primary:
                    st.session_state.iw_live_ws_status = _b_ws
            _bg_hist = screener_paper.load_radar_history(
                target_day=today_ist,
                log_dir=view_log_dir,
                store_name=watchlist_mod.WATCHLIST_STORE_NAME,
            )
            if _bg_hist:
                cur_hist = _bg_hist
                if view_is_primary:
                    st.session_state.iw_history = _bg_hist
        elif view_is_primary and auto_scan and (pytime.time() - float(st.session_state.get("iw_last_scan_ts") or 0.0)) >= max(30, int(scan_sec) - 1):
            cur_state = _execute_watchlist_scan(cur_now)
            cur_hist = st.session_state.iw_history or {}
            cur_bundles = st.session_state.get("iw_live_bundles") or {}
            cur_ws_status = st.session_state.get("iw_live_ws_status") or cur_ws_status
        elif view_is_primary and auto_tick and (pytime.time() - float(st.session_state.get("iw_last_tick_ts") or 0.0)) >= max(0.5, float(tick_sec) - 0.3):
            # Lightweight real-time WSS / 1m price + volume overlay (zero NSE HTTP calls)
            wl_rows = ((cur_state or {}).get("screener_out") or {}).get("payload", {}).get("watchlist") or []
            tracked_tkrs = list(dict.fromkeys(
                [str(w.get("ticker")).upper() for w in wl_rows if w.get("ticker")]
                + [str(r.get("ticker")).upper() for r in cur_hist.values() if isinstance(r, dict) and r.get("ticker")]
                + pinned_list
            ))
            if tracked_tkrs:
                tick_prov = watchlist_mod.build_screener_provider(
                    data_source,
                    upstox_token=up_tok,
                    fivepaisa_token=fp_tok,
                    fivepaisa_client_code=fp_cc,
                    fivepaisa_user_key=fp_ukey,
                    use_live_ws=bool(use_live_ws),
                )
                live_b, live_ws_s = screener_feeds.fetch_watchlist_intraday_bars(
                    tickers=tracked_tkrs,
                    target_day=(cur_state["target_day"] if cur_state else today_ist),
                    provider=tick_prov,
                    is_replay=False,
                )
                if live_b:
                    merged_b = dict(st.session_state.get("iw_live_bundles") or {})
                    merged_b.update(live_b)
                    cur_bundles = merged_b
                    st.session_state.iw_live_bundles = merged_b
                    if cur_hist:
                        _fg_nifty = ((cur_state or {}).get("screener_out") or {}).get("payload", {}).get("screener_metadata", {}).get("nifty_chg_pct")
                        watchlist_mod.sync_watchlist_history_progression(
                            history=cur_hist,
                            target_day=(cur_state["target_day"] if cur_state else today_ist),
                            eval_time=cur_now.time(),
                            bundles=merged_b,
                            candidates_map=(cur_state.get("candidates_map") if cur_state else None),
                            log_dir=screener_paper.DEFAULT_PAPER_DIR,
                            log_actions=True,
                            action_source="UI",
                            nifty_chg_pct=_fg_nifty,
                        )
                if live_ws_s:
                    cur_ws_status = live_ws_s
                    st.session_state.iw_live_ws_status = live_ws_s
                st.session_state.iw_last_tick_ts = pytime.time()

    if cur_state is None and not cur_hist and not pinned_list:
        st.info("Click **Scan Watchlist Now** above to screen the F&O universe with the v2 filters and start monitoring.")
        return

    if cur_state is not None:
        sm = cur_state["screener_out"]["payload"]["screener_metadata"]
        nt_reasons = sm.get("no_trade_reasons") or []
        if sm.get("trade_regime") == "NO_TRADE" and nt_reasons:
            st.info(
                f"New entries held ({', '.join(str(r) for r in nt_reasons)}) — live prices & existing watchlist signals continue updating."
            )
        warns = cur_state.get("feed_warnings") or []
        if warns:
            with st.expander(f"Feed notices ({len(warns)})", expanded=False):
                for w in warns:
                    st.caption(f"- {w}")
        with st.container(horizontal=True):
            st.metric("Filter Status", sm["trade_regime"], border=True)
            st.metric("Macro Bias", sm["macro_bias"], delta=f"Score {sm['macro_score']:+.2f}", border=True)
            st.metric(
                "Nifty 50",
                f"{sm['nifty_chg_pct']:+.2f}%" if sm.get("nifty_chg_pct") is not None else "N/A",
                delta=f"Range {sm['nifty_range_pct']:.2f}%" if sm.get("nifty_range_pct") is not None else None,
                border=True,
            )
            st.metric(
                "India VIX",
                f"{sm['india_vix']:.2f}" if sm.get("india_vix") is not None else "N/A",
                delta=f"{sm['india_vix_chg_pct']:+.2f}%" if sm.get("india_vix_chg_pct") is not None else None,
                delta_color="inverse",
                border=True,
            )
            st.metric(
                "Passing Now",
                f"{sm['watchlist_count']} / {sm['candidates_evaluated']}",
                delta=f"{len(cur_hist)} seen today",
                delta_color="off",
                border=True,
            )

    # --- Inline Filter & Sort Strip (like Initial F&O Scanner) ---
    f1, f2, f3, f4, f5 = st.columns([1.4, 0.9, 1.3, 1.2, 1.2], vertical_alignment="bottom")
    with f1:
        scope_opt = st.selectbox(
            "Show",
            options=["Passing + Cooled Off (Today)", "Passing Now", "Passing Now (Strict)"],
            index=0,
            key="iw_disp_scope",
        )
    with f2:
        dir_opt = st.selectbox("Side", options=["All", "LONG", "SHORT"], index=0, key="iw_disp_dir")
    with f3:
        sort_opt = st.selectbox(
            "Sort by",
            options=["Score (High→Low)", "First Seen (Newest)", "% Chg (Abs)", "Excess RS %", "15m Vol Surge", "Ticker (A→Z)"],
            index=0,
            key="iw_disp_sort",
        )
    with f4:
        search_q = st.text_input("Search ticker / sector", value="", placeholder="e.g. TRENT or IT", key="iw_disp_search")
    with f5:
        min_sc = st.number_input("Min score", min_value=0.0, max_value=100.0, value=0.0, step=5.0, key="iw_disp_min_sc")

    eval_t = (
        cur_state["cutoff_time"]
        if (cur_state and cur_state.get("is_replay"))
        else cur_now.time()
    )
    wl_df = watchlist_mod.build_live_watchlist_df(
        scan_state=cur_state,
        history=cur_hist,
        pinned_tickers=pinned_list,
        live_bundles=cur_bundles,
        eval_time=eval_t,
        status_scope=scope_opt,
        direction_filter=dir_opt,
        min_score=float(min_sc),
        search_query=search_q,
        sort_by=sort_opt,
        vol_window_mode=vol_win_mode,
    )

    if wl_df.empty:
        st.warning("No stocks match the current view filters (click **Scan Watchlist Now** or broaden filters).")
    else:
        dl_col1, dl_col2 = st.columns([4, 1], vertical_alignment="center")
        with dl_col1:
            ws_tick_txt = ""
            live_ws = cur_ws_status
            if live_ws.get("ws_connected"):
                ws_tick_txt = f" · Live WSS ({live_ws.get('ticks', 0):,} ticks)"
            st.caption(
                f"Showing **{len(wl_df)}** stocks ({int((wl_df['Watch Status'] == 'Passing Now').sum())} passing now, "
                f"{int(wl_df['Pin'].sum())} pinned) · Tick snapshot: {cur_now.strftime('%H:%M:%S IST')}{ws_tick_txt}"
            )
        with dl_col2:
            st.download_button(
                "Export CSV",
                data=wl_df.to_csv(index=False).encode("utf-8"),
                file_name=f"intraday_watchlist{view_file_tag}_{today_ist.isoformat()}.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
                key="iw_export_csv",
            )

        styled_df = (
            wl_df.style
            .map(_style_watchlist_cell_dir, subset=["Direction"])
            .map(_style_watchlist_signal, subset=["Signal Status"])
            .map(_style_signed_pct, subset=["% Chg", "vs Open %", "Excess RS %", "VWAP Dist %", "Sector %"])
        )
        st.dataframe(
            styled_df,
            hide_index=True,
            width="stretch",
            height=min(720, 48 + 35 * len(wl_df)),
            column_config={
                "Pin": st.column_config.CheckboxColumn("Pin"),
                "Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.1f"),
                "Live LTP": st.column_config.NumberColumn("Live LTP", format="₹%.2f"),
                "% Chg": st.column_config.NumberColumn("% Chg", format="%+.2f%%"),
                "vs Open %": st.column_config.NumberColumn("vs Open %", format="%+.2f%%"),
                "Excess RS %": st.column_config.NumberColumn("Excess RS", format="%+.2f%%"),
                "15m Vol ×": st.column_config.NumberColumn("15m Vol", format="%.2f×"),
                "Live Pace ×": st.column_config.NumberColumn("Live Pace", format="%.2f×"),
                "VWAP": st.column_config.NumberColumn("VWAP", format="₹%.2f"),
                "VWAP Dist %": st.column_config.NumberColumn("VWAP Dist", format="%+.2f%%"),
                "Entry Trigger": st.column_config.NumberColumn("Trigger ₹", format="₹%.2f"),
                "Stop Loss": st.column_config.NumberColumn("SL ₹", format="₹%.2f"),
                "Target (2R)": st.column_config.NumberColumn("Target (2R)", format="₹%.2f"),
                "OR Low": st.column_config.NumberColumn("OR Low", format="₹%.2f"),
                "OR High": st.column_config.NumberColumn("OR High", format="₹%.2f"),
                "Rel ATR %": st.column_config.NumberColumn("Rel ATR", format="%.2f%%"),
                "Sector %": st.column_config.NumberColumn("Sector %", format="%+.2f%%"),
                "Chart": st.column_config.LinkColumn("Chart", display_text="TradingView"),
            },
        )

    if cur_state is not None:
        audit_rows = cur_state["screener_out"].get("audit_rows") or []
        if audit_rows:
            with st.expander(f"Filter audit & rejected candidates ({sum(1 for r in audit_rows if not r['passed'])} filtered)", expanded=False):
                adf = pd.DataFrame(
                    [
                        {
                            "Ticker": r["ticker"],
                            "Sector": r["sector"],
                            "Direction": r["direction"] or "—",
                            "Passed": r["passed"],
                            "Score": r["composite_score"],
                            "LTP": r["ltp"],
                            "Excess RS %": r["excess_rs_pct"],
                            "15m Vol ×": r["vol_surge_15m"],
                            "OR %": r["or_range_pct"],
                            "Rel ATR %": r["rel_atr_pct"],
                            "Reasons": ", ".join(r["rejection_reasons"]) if r["rejection_reasons"] else "Passed",
                        }
                        for r in audit_rows
                    ]
                )
                st.dataframe(adf, hide_index=True, width="stretch")

    # --- Persistent Decision & Action Journal (Post-Market Review) ---
    j_day = replay_day if (is_replay_mode and replay_day is not None) else today_ist
    actions_df = screener_paper.load_watchlist_actions(j_day, log_dir=view_log_dir)
    decisions_path = screener_paper.watchlist_decisions_path(j_day, log_dir=view_log_dir)
    decisions_bytes = decisions_path.read_bytes() if decisions_path.exists() else b""
    with st.expander(
        f"Decision & Action Journal ({len(actions_df)} logged event(s) for {j_day.isoformat()})",
        expanded=(not wss_window_now and not actions_df.empty),
    ):
        jc1, jc2, jc3, jc4 = st.columns([1.8, 1.0, 1.0, 0.9], vertical_alignment="bottom")
        with jc1:
            ev_filter = st.selectbox(
                "Filter action type",
                options=[
                    "Trades & Breakouts Only",
                    "All Events",
                    "QUALIFIED",
                    "TRIGGERED",
                    "HIT_TARGET_2R",
                    "BREAKOUT_FADED",
                    "SL_BREACHED",
                    "SETUP_INVALIDATED",
                    "COOLED_OFF",
                    "RE_QUALIFIED",
                    "SESSION_HOLD",
                    "SCAN_SUMMARY",
                ],
                index=0,
                key="iw_journal_ev_filter",
            )
        with jc2:
            st.download_button(
                "Download Actions CSV",
                data=actions_df.to_csv(index=False).encode("utf-8"),
                file_name=f"watchlist_actions{view_file_tag}_{j_day.isoformat()}.csv",
                mime="text/csv",
                disabled=actions_df.empty,
                width="stretch",
                key="iw_dl_actions_csv",
            )
        with jc3:
            st.download_button(
                "Download Decisions JSONL",
                data=decisions_bytes,
                file_name=f"watchlist_decisions{view_file_tag}_{j_day.isoformat()}.jsonl",
                mime="application/x-ndjson",
                disabled=(len(decisions_bytes) == 0),
                width="stretch",
                key="iw_dl_decisions_jsonl",
            )
        with jc4:
            if st.button("Clear Journal", key="iw_clear_journal_btn", width="stretch"):
                screener_paper.clear_watchlist_journal(j_day, log_dir=view_log_dir)
                st.rerun()

        if actions_df.empty:
            st.caption("No decisions or actions logged yet for this date. Run a scan or start the Background Monitor.")
        else:
            ev_s = actions_df["Event_Type"].astype(str)
            with st.container(horizontal=True):
                st.metric("Qualified", int((ev_s == "QUALIFIED").sum()), border=True)
                st.metric("Triggered", int((ev_s == "TRIGGERED").sum()), border=True)
                st.metric("Hit 2R", int((ev_s == "HIT_TARGET_2R").sum()), border=True)
                st.metric("Breakout Faded", int((ev_s == "BREAKOUT_FADED").sum()), border=True)
                st.metric("SL Breached", int((ev_s == "SL_BREACHED").sum()), border=True)
                st.metric("Invalidated", int((ev_s == "SETUP_INVALIDATED").sum()), border=True)
            j_disp = actions_df.copy()
            if ev_filter == "Trades & Breakouts Only":
                j_disp = j_disp[~j_disp["Event_Type"].isin(["SCAN_SUMMARY"])]
            elif ev_filter != "All Events":
                j_disp = j_disp[j_disp["Event_Type"] == ev_filter]
            st.dataframe(j_disp.iloc[::-1].reset_index(drop=True), hide_index=True, width="stretch")


_render_live_watchlist_fragment()
