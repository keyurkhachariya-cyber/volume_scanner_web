"""
Intraday Stock Screener & Selection Engine (v2 Specification) — Standalone Strategy Page.

Strictly decoupled from `app_pages/scanner.py` and `app_pages/orb_backtest.py`:
- Displays IST Session State Machine & Pre-Market Macro / Nifty / India VIX Regime.
- Supports Yahoo Finance, Upstox v3 (REST + Live WSS), and 5paisa Xstream (REST + Live WSS).
- Runs Stages 1–5 (Regulatory, Microstructure, Catalysts, Technicals, Ranking & MIS Sizing).
- Exports the Section 8 JSON Watchlist contract and runs isolated `@st.fragment` paper monitoring
  with automated 15:10–15:20 MIS squareoff.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from decimal import Decimal
import json
from typing import Any, Dict, List, Optional

import altair as alt
import pandas as pd
import streamlit as st

from core.holidays import get_holidays, get_previous_trading_day, is_wss_active_window
from core.intraday_screener import (
    CATALYST_EARNINGS_SURPRISE,
    CATALYST_NONE,
    CATALYST_ORDER_WIN_REGULATORY,
    REGIME_ACTIVE,
    ScreenerConfig,
    resolve_session_state,
    run_intraday_screener,
)
import core.intraday_screener_feeds as screener_feeds
import core.intraday_screener_paper as screener_paper
from core.utils import IST
import providers
from providers import FivePaisaProvider, MarketDataProvider, UpstoxProvider, YahooProvider
from providers.common.stream_base import enforce_market_hours_shutdown

# Isolated session state keys (prefixed with `isv2_`)
st.session_state.setdefault("isv2_result", None)
st.session_state.setdefault("isv2_feed_meta", None)
st.session_state.setdefault("isv2_paper_trades", None)
st.session_state.setdefault("isv2_paper_events", None)
st.session_state.setdefault("isv2_auto_refresh", False)
st.session_state.setdefault("isv2_ws_auto_armed_key", None)
st.session_state.setdefault("isv2_last_ws_ticks", None)
st.session_state.setdefault("isv2_last_monitor_min", None)
st.session_state.setdefault(
    "isv2_manual_catalysts_df",
    pd.DataFrame(
        [
            {
                "Ticker": "",
                "Catalyst Type": CATALYST_NONE,
                "Earnings Surprise %": 0.0,
                "Age (Hours)": 2.0,
                "Notes": "",
            }
        ]
    ),
)


def _resolve_selected_provider(source_label: str, use_live_ws: bool = True) -> MarketDataProvider:
    """Resolve MarketDataProvider read-only from shared session credentials."""
    if source_label == "Upstox v3":
        tok = str(st.session_state.get("upstox_access_token") or "").strip()
        if tok:
            return UpstoxProvider(access_token=tok, use_live_ws=bool(use_live_ws))
    elif source_label == "5paisa Xstream":
        tok = str(st.session_state.get("fivepaisa_access_token") or "").strip()
        cc = str(st.session_state.get("fivepaisa_client_code") or "").strip()
        ukey = str(st.session_state.get("_fp_user_key") or "").strip()
        if tok:
            return FivePaisaProvider(
                access_token=tok,
                client_code=cc,
                user_key=ukey,
                use_live_ws=bool(use_live_ws),
            )
    return YahooProvider()


def _get_active_ws_status(source_label: str, use_live_ws: bool) -> Optional[Dict[str, Any]]:
    """Inspect active singleton WebSocket stream status without triggering network I/O."""
    if not use_live_ws:
        return None
    if source_label == "Upstox v3":
        tok = str(st.session_state.get("upstox_access_token") or "").strip()
        return providers.get_upstox_stream_status(tok) if tok else None
    if source_label == "5paisa Xstream":
        tok = str(st.session_state.get("fivepaisa_access_token") or "").strip()
        cc = str(st.session_state.get("fivepaisa_client_code") or "").strip()
        return providers.get_fivepaisa_stream_status(tok, cc) if tok else None
    return None


def _resolve_paper_sim_cutoff(
    target_day: date,
    selection_cutoff: time,
    is_replay: bool,
    now_ist_dt: datetime,
) -> time:
    """
    Resolve paper trade simulation end cutoff.
    In Historical Replay mode, candidate selection respects `selection_cutoff` (zero lookahead),
    while the paper simulator advances forward through the full session (up to 15:20 IST, or
    current IST time if replaying earlier today).
    """
    if not is_replay:
        return selection_cutoff
    eod_sim = time(15, 20)
    if target_day < now_ist_dt.date() or now_ist_dt.time() >= eod_sim:
        return eod_sim
    return max(selection_cutoff, min(now_ist_dt.time(), eod_sim))


def _format_signed_inr(val: float) -> str:
    """Format INR currency with leading +/- sign before the rupee symbol."""
    v = round(float(val or 0.0), 2)
    if v > 0:
        return f"+₹{v:,.2f}"
    if v < 0:
        return f"-₹{abs(v):,.2f}"
    return "₹0.00"


def _prepare_paper_positions_display(df: pd.DataFrame, include_date: bool) -> pd.DataFrame:
    """Format paper positions DataFrame with left-to-right trade flow and clean blank markers."""
    if df is None or df.empty:
        return pd.DataFrame()
    ordered_cols = (["Date"] if include_date else []) + [
        "Ticker",
        "Direction",
        "Status",
        "Quantity",
        "Entry_Time",
        "Entry_Price",
        "Stop_Loss",
        "Exit_Time",
        "Exit_Price",
        "Live_LTP",
        "Exit_Reason",
        "Gross_PnL_INR",
        "Costs_INR",
        "Net_PnL_INR",
        "Sector",
        "Rank",
        "Entry_Trigger",
    ]
    available = [c for c in ordered_cols if c in df.columns]
    disp = df[available].copy()
    for txt_col in ("Entry_Time", "Exit_Time", "Exit_Reason"):
        if txt_col in disp.columns:
            disp[txt_col] = disp[txt_col].fillna("—").replace({"": "—", "nan": "—", "None": "—"})
    for px_col in ("Entry_Price", "Exit_Price", "Live_LTP"):
        if px_col in disp.columns:
            disp[px_col] = disp[px_col].where(pd.to_numeric(disp[px_col], errors="coerce").fillna(0.0) > 0.0, None)
    return disp


def _parse_manual_catalysts(df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if df is None or df.empty:
        return out
    for row in df.to_dict("records"):
        tkr = str(row.get("Ticker") or "").strip().upper().removesuffix(".NS")
        if not tkr:
            continue
        cat_type = str(row.get("Catalyst Type") or CATALYST_NONE).strip()
        surp = row.get("Earnings Surprise %")
        age = row.get("Age (Hours)")
        notes = str(row.get("Notes") or "").strip()
        out[tkr] = {
            "catalyst_type": cat_type,
            "earnings_surprise_pct": float(surp) if pd.notna(surp) and float(surp) != 0.0 else None,
            "has_material_order_or_reg_catalyst": cat_type == CATALYST_ORDER_WIN_REGULATORY,
            "age_hours": float(age) if pd.notna(age) else 1.0,
            "summary": notes,
        }
    return out


def _style_audit_status(val: Any) -> str:
    if val is True or val == "PASS":
        return "color: #10b981; font-weight: 600;"
    if val is False or val == "REJECT":
        return "color: #ef4444; font-weight: 600;"
    return ""


now_ist = datetime.now(IST)
holidays_set = get_holidays()
session_info = resolve_session_state(now_ist=now_ist, holidays_set=holidays_set)
wss_window_now = is_wss_active_window(now_ist, background_refresh=True)
if not wss_window_now:
    enforce_market_hours_shutdown()

st.title(":material/radar: Intraday Stock Screener & Selection Engine (v2)")
st.caption(
    "Standalone multi-stage selection strategy (Regulatory → Microstructure → Catalysts → ORB/VWAP/RS → Risk-First MIS Sizing). "
    "Runs independently of the F&O Volume Scanner and Mode A ORB Backtester."
)

# --- Sidebar Configuration ---
with st.sidebar:
    st.subheader("Strategy configuration")
    data_source = st.segmented_control(
        "Market data feed",
        options=["Yahoo Finance", "Upstox v3", "5paisa Xstream"],
        default="Yahoo Finance",
        key="isv2_data_source",
    ) or "Yahoo Finance"

    use_live_ws = False
    if data_source in ("Upstox v3", "5paisa Xstream"):
        use_live_ws = st.checkbox(
            "Stream Live WSS",
            value=True,
            key="isv2_use_live_ws",
            help="Stream real-time ticks via Upstox MarketDataStreamerV3 or 5paisa MarketFeedV3 (09:05–15:35 IST).",
        )
        if data_source == "Upstox v3":
            if not st.session_state.get("upstox_access_token"):
                tok_in = st.text_input(
                    "Upstox Access Token (Daily)",
                    value="",
                    type="password",
                    key="isv2_upstox_tok_input",
                ).strip()
                if tok_in:
                    st.session_state.upstox_access_token = tok_in
            if not st.session_state.get("upstox_access_token"):
                st.warning("No Upstox token found — enter token above or log in on the main page (falling back to Yahoo).")
        elif data_source == "5paisa Xstream":
            if not st.session_state.get("fivepaisa_access_token"):
                fp_tok_in = st.text_input(
                    "5paisa JWT Access Token",
                    value="",
                    type="password",
                    key="isv2_fp_tok_input",
                ).strip()
                fp_cc_in = st.text_input(
                    "5paisa Client Code",
                    value=str(st.session_state.get("fivepaisa_client_code") or ""),
                    key="isv2_fp_cc_input",
                ).strip()
                if fp_tok_in:
                    st.session_state.fivepaisa_access_token = fp_tok_in
                if fp_cc_in:
                    st.session_state.fivepaisa_client_code = fp_cc_in
            if not st.session_state.get("fivepaisa_access_token"):
                st.warning("No 5paisa token found — enter token above or log in on the main page (falling back to Yahoo).")

    run_mode = st.segmented_control(
        "Session mode",
        options=["Live / Latest Session", "Historical Replay"],
        default="Live / Latest Session",
        key="isv2_run_mode",
    ) or "Live / Latest Session"

    is_today_session_ready = (
        now_ist.weekday() < 5
        and now_ist.date() not in holidays_set
        and now_ist.time() >= time(9, 35)
    )
    default_replay_day = now_ist.date() if is_today_session_ready else get_previous_trading_day(now_ist.date())
    if run_mode == "Historical Replay":
        target_day = st.date_input(
            "Replay trading date",
            value=default_replay_day,
            max_value=now_ist.date(),
            key="isv2_replay_date",
        )
        cutoff_time = st.time_input(
            "Replay cutoff time (IST)",
            value=time(9, 35),
            step=timedelta(minutes=5),
            key="isv2_replay_cutoff",
        )
    else:
        target_day = None
        cutoff_time = None

    ws_status_live = _get_active_ws_status(data_source, use_live_ws and run_mode == "Live / Latest Session")
    ws_connected_now = bool(ws_status_live and ws_status_live.get("ws_connected"))

    # Auto-arm fast live monitoring once when WSS connects during active market hours
    arm_key = (
        f"{data_source}:{bool(st.session_state.get('upstox_access_token') or st.session_state.get('fivepaisa_access_token'))}"
        if (use_live_ws and ws_connected_now and wss_window_now and run_mode == "Live / Latest Session")
        else None
    )
    if arm_key and st.session_state.isv2_ws_auto_armed_key != arm_key:
        st.session_state.isv2_auto_refresh = True
        st.session_state.isv2_ws_auto_armed_key = arm_key
    elif arm_key is None and st.session_state.isv2_ws_auto_armed_key is not None:
        st.session_state.isv2_ws_auto_armed_key = None

    auto_monitor = st.checkbox(
        "Auto-refresh paper monitor",
        key="isv2_auto_refresh",
        disabled=(run_mode == "Historical Replay"),
        help="Streams live WSS / REST watchlist bars in an isolated fragment without full-page reruns.",
    )
    cadence_options = (
        [1, 2, 5, 10, 30, 60]
        if (use_live_ws and data_source in ("Upstox v3", "5paisa Xstream"))
        else [10, 30, 60]
    )
    cadence_labels = {
        1: "1 second (Live WSS)",
        2: "2 seconds",
        5: "5 seconds",
        10: "10 seconds",
        30: "30 seconds",
        60: "1 minute",
    }
    monitor_sec = st.selectbox(
        "Monitor refresh interval",
        options=cadence_options,
        index=0,
        format_func=lambda s: cadence_labels.get(s, f"{s}s"),
        key="isv2_monitor_sec",
    )

    if ws_status_live is not None:
        if ws_status_live.get("ws_connected"):
            st.caption(
                f":material/wifi: Live WSS connected · {ws_status_live.get('ticks', 0):,} ticks · "
                f"{ws_status_live.get('symbols_with_ticks', 0)} symbols"
            )
        elif ws_status_live.get("ws_blocked"):
            st.warning(ws_status_live.get("error") or "WSS blocked — using REST fallback.")
        elif ws_status_live.get("ws_started"):
            st.caption(":material/sync: Live WSS connecting…")
        elif ws_status_live.get("error"):
            st.caption(f":material/warning: {ws_status_live['error']}")

    universe_mode = st.selectbox(
        "Candidate pool",
        options=[
            "NSE Movers & Volume Shockers",
            "Upstox F&O Batch Rank (All ~218)",
            "Upstox F&O Smartlist (Live)",
            "NSE F&O Universe",
            "Custom Ticker List",
        ],
        index=0,
        key="isv2_universe_mode",
    )
    if universe_mode.startswith("Upstox") and not st.session_state.get("upstox_access_token"):
        st.caption(":material/info: Upstox token not loaded — will fall back to NSE movers until logged in.")
    custom_tickers_raw = ""
    if universe_mode == "Custom Ticker List":
        custom_tickers_raw = st.text_area(
            "NSE tickers (comma-separated)",
            value="RELIANCE, TCS, HDFCBANK, ICICIBANK, TATAMOTORS, SBIN, INFY, LT",
            key="isv2_custom_tickers",
        )
    max_candidates = st.slider(
        "Max candidates to evaluate",
        min_value=10,
        max_value=80,
        value=40,
        step=5,
        key="isv2_max_candidates",
    )

    with st.expander("Capital & Stage 1–5 thresholds", expanded=False):
        capital_inr = st.number_input("Trading capital (₹)", min_value=10000, max_value=50000000, value=100000, step=10000)
        max_risk_pct = st.number_input("Max risk per trade (%)", min_value=0.1, max_value=5.0, value=1.0, step=0.1)
        max_watchlist_size = st.slider("Watchlist cap", min_value=3, max_value=5, value=5)
        max_per_sector = st.slider("Max stocks per sector", min_value=1, max_value=2, value=2)
        min_rel_atr = st.number_input("Min Relative ATR (%)", min_value=0.5, max_value=5.0, value=1.50, step=0.1)
        max_rel_atr = st.number_input("Max Relative ATR (%)", min_value=1.5, max_value=10.0, value=3.50, step=0.1)
        enforce_max_atr = st.checkbox("Hard-reject Relative ATR above max", value=True)
        min_vol_surge = st.number_input("Min 15m volume surge (×)", min_value=1.0, max_value=5.0, value=1.50, step=0.1)
        min_excess_rs = st.number_input("Min Excess RS vs Nifty (%)", min_value=0.25, max_value=5.0, value=1.00, step=0.1)
        min_nifty_range = st.number_input("No-Trade Nifty range floor (%)", min_value=0.10, max_value=2.0, value=0.30, step=0.05)
        max_vix_spike = st.number_input("No-Trade VIX spike ceiling (%)", min_value=2.0, max_value=25.0, value=8.0, step=0.5)

    with st.expander("Manual catalyst / earnings overrides", expanded=False):
        st.caption("Inject consensus earnings surprises (≥ ±5%) or fresh regulatory catalysts (≤ 24h).")
        st.session_state.isv2_manual_catalysts_df = st.data_editor(
            st.session_state.isv2_manual_catalysts_df,
            num_rows="dynamic",
            width="stretch",
            column_config={
                "Catalyst Type": st.column_config.SelectboxColumn(
                    "Catalyst Type",
                    options=[CATALYST_NONE, CATALYST_EARNINGS_SURPRISE, CATALYST_ORDER_WIN_REGULATORY],
                ),
                "Earnings Surprise %": st.column_config.NumberColumn("Earnings Surprise %", format="%.2f"),
                "Age (Hours)": st.column_config.NumberColumn("Age (Hours)", min_value=0.0, max_value=72.0, format="%.1f"),
            },
            key="isv2_catalyst_editor",
        )

cfg = ScreenerConfig(
    capital_inr=Decimal(str(int(capital_inr))),
    max_risk_pct=Decimal(str(max_risk_pct)) / Decimal("100"),
    max_watchlist_size=int(max_watchlist_size),
    max_per_sector=int(max_per_sector),
    min_rel_atr_pct=float(min_rel_atr),
    max_rel_atr_pct=float(max_rel_atr),
    enforce_max_atr_hard=bool(enforce_max_atr),
    min_vol_surge_15m=float(min_vol_surge),
    min_excess_rs_pct=float(min_excess_rs),
    min_nifty_range_pct=float(min_nifty_range),
    max_vix_spike_pct=float(max_vix_spike),
)

# --- Top Session & Action Bar ---
with st.container(border=True):
    bar_left, bar_right = st.columns([3, 1], vertical_alignment="center")
    with bar_left:
        freeze_badge = "Trading freeze active" if session_info.trading_freeze else "Execution window open"
        ws_badge_txt = ""
        if ws_status_live and ws_status_live.get("ws_connected"):
            ws_badge_txt = f" · Live WSS ({ws_status_live.get('ticks', 0):,} ticks)"
        st.markdown(
            f"**IST Session State:** `{session_info.state}` · {freeze_badge}{ws_badge_txt} · {session_info.note}"
        )
        st.caption(f"Clock: {session_info.as_of_ist}")
    with bar_right:
        run_clicked = st.button(
            "Run screener",
            type="primary",
            icon=":material/play_arrow:",
            width="stretch",
            key="isv2_run_btn",
        )

if run_clicked:
    active_provider = _resolve_selected_provider(
        data_source,
        use_live_ws=bool(use_live_ws and run_mode == "Live / Latest Session"),
    )
    custom_list = (
        [x.strip().upper() for x in custom_tickers_raw.split(",") if x.strip()]
        if universe_mode == "Custom Ticker List"
        else None
    )
    manual_cats = _parse_manual_catalysts(st.session_state.isv2_manual_catalysts_df)
    up_tok = str(st.session_state.get("upstox_access_token") or "").strip() if (
        data_source == "Upstox v3" or universe_mode.startswith("Upstox")
    ) else ""

    with st.spinner("Fetching NSE feeds, macro cues, 20D ATR/ADV baselines, and intraday/WSS bars..."):
        bundle_inputs = screener_feeds.collect_live_screener_inputs(
            target_day=target_day,
            cutoff_time=cutoff_time,
            provider=active_provider,
            universe_mode=universe_mode,
            custom_tickers=custom_list,
            manual_catalysts=manual_cats,
            upstox_access_token=up_tok,
            max_candidates=int(max_candidates),
            is_replay_mode=(run_mode == "Historical Replay"),
        )
        eval_dt = (
            datetime.combine(bundle_inputs["target_day"], bundle_inputs["cutoff_time"], tzinfo=None)
            if bundle_inputs["is_replay"]
            else now_ist
        )
        screener_out = run_intraday_screener(
            candidates=bundle_inputs["candidates"],
            macro=bundle_inputs["macro"],
            config=cfg,
            now_ist=eval_dt,
            holidays_set=holidays_set,
        )
        paper_sim_cutoff = _resolve_paper_sim_cutoff(
            target_day=bundle_inputs["target_day"],
            selection_cutoff=bundle_inputs["cutoff_time"],
            is_replay=bool(bundle_inputs["is_replay"]),
            now_ist_dt=now_ist,
        )
        trades_df, events_df = screener_paper.evaluate_and_record_paper_watchlist(
            payload=screener_out["payload"],
            intra_bundles=bundle_inputs["intra_bundles"],
            target_day=bundle_inputs["target_day"],
            cutoff_time=paper_sim_cutoff,
            log_dir=screener_paper.DEFAULT_PAPER_DIR,
            replace_date=True,
        )
        st.session_state.isv2_result = screener_out
        st.session_state.isv2_feed_meta = {
            "target_day": bundle_inputs["target_day"].isoformat(),
            "cutoff_time": bundle_inputs["cutoff_time"].strftime("%H:%M"),
            "paper_cutoff_time": paper_sim_cutoff.strftime("%H:%M"),
            "is_replay": bundle_inputs["is_replay"],
            "intra_interval": bundle_inputs["intra_interval"],
            "feed_warnings": bundle_inputs["feed_warnings"],
            "ws_status": bundle_inputs.get("ws_status") or {},
        }
        st.session_state.isv2_paper_trades = trades_df
        st.session_state.isv2_paper_events = events_df
        st.session_state.isv2_last_ws_ticks = (bundle_inputs.get("ws_status") or {}).get("ticks")
        st.session_state.isv2_last_monitor_min = datetime.now(IST).strftime("%H:%M")

res = st.session_state.isv2_result
meta_info = st.session_state.isv2_feed_meta

if res is None:
    st.info(
        "Click **Run screener** above to execute Stages 1–5 on live NSE/Yahoo/Upstox/5paisa feeds or switch to **Historical Replay** in the sidebar to inspect any recent trading session."
    )
else:
    payload = res["payload"]
    sm = payload["screener_metadata"]
    macro = res["macro"]
    watchlist = payload["watchlist"]
    audit_rows = res["audit_rows"]

    if meta_info and meta_info.get("feed_warnings"):
        with st.expander(f"Feed notices ({len(meta_info['feed_warnings'])})", expanded=False):
            for msg in meta_info["feed_warnings"]:
                st.caption(f"- {msg}")

    # --- Regime & Macro KPI Strip ---
    regime = sm["trade_regime"]
    bias = sm["macro_bias"]
    regime_delta = "Ready for execution" if regime == REGIME_ACTIVE else "Halted (NO_TRADE)"
    bias_delta = f"Score {macro['macro_score']:+.2f}"
    nifty_str = f"{sm['nifty_chg_pct']:+.2f}%" if sm["nifty_chg_pct"] is not None else "N/A"
    nifty_rng_str = f"{sm['nifty_range_pct']:.2f}%" if sm["nifty_range_pct"] is not None else "N/A"
    vix_str = f"{sm['india_vix']:.2f}" if sm["india_vix"] is not None else "N/A"
    vix_delta = f"{sm['india_vix_chg_pct']:+.2f}%" if sm["india_vix_chg_pct"] is not None else None

    with st.container(horizontal=True):
        st.metric("Trade regime", regime, delta=regime_delta, delta_color="normal" if regime == REGIME_ACTIVE else "inverse", border=True)
        st.metric("Macro bias", bias, delta=bias_delta, border=True)
        st.metric("Nifty 50", nifty_str, delta=f"Range {nifty_rng_str} ({sm['nifty_range_window']})", delta_color="off", border=True)
        st.metric("India VIX", vix_str, delta=vix_delta, delta_color="inverse", border=True)
        st.metric(
            "Funnel yield",
            f"{sm['watchlist_count']} / {sm['candidates_evaluated']}",
            delta=f"{sm['candidates_passing_all_stages']} passed all gates",
            delta_color="off",
            border=True,
        )

    if regime != REGIME_ACTIVE and sm.get("no_trade_reasons"):
        st.warning(f"**NO_TRADE triggered:** {', '.join(sm['no_trade_reasons'])}")
    if meta_info and not meta_info.get("is_replay") and session_info.state == "MARKET_CLOSED":
        st.info(
            "Market is closed right now — **Live / Latest Session** evaluated end-of-day bars. "
            "Switch **Session mode** to **Historical Replay** at **09:35 IST** to inspect the morning `PRIMARY_SCREENER` watchlist."
        )

    tab_watch, tab_funnel, tab_paper, tab_macro = st.tabs(
        [
            ":material/list_alt: Watchlist & JSON contract",
            ":material/filter_alt: 5-stage funnel audit",
            ":material/receipt_long: Paper execution & MIS squareoff",
            ":material/public: Pre-market macro cues",
        ]
    )

    with tab_watch:
        if not watchlist:
            st.info("No actionable watchlist items under the current trade regime.")
        else:
            watch_rows = []
            for item in watchlist:
                ep = item["execution_parameters"]
                dg = item["diagnostics"]
                watch_rows.append(
                    {
                        "Rank": item["rank"],
                        "Ticker": item["ticker"],
                        "Sector": item["sector"],
                        "Direction": item["direction"],
                        "Score": item["composite_score"],
                        "Entry Trigger": ep["entry_trigger_price"],
                        "Stop Loss": ep["stop_loss_price"],
                        "Qty": ep["calculated_quantity"],
                        "Risk (₹)": ep["total_risk_inr"],
                        "Notional (₹)": ep["notional_inr"],
                        "MIS Margin (₹)": ep["mis_margin_inr"],
                        "LTP": dg["ltp"],
                        "VWAP": dg["vwap"],
                        "Rel ATR %": dg["rel_atr_pct"],
                        "Edge Ratio": dg["statutory_edge_ratio"],
                        "15m Vol Surge": dg["vol_surge_15m"],
                        "Excess RS %": dg["excess_rs_pct"],
                        "Catalyst": dg["catalyst_tag"],
                    }
                )
            watch_df = pd.DataFrame(watch_rows)
            st.dataframe(
                watch_df,
                hide_index=True,
                column_config={
                    "Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.1f"),
                    "Entry Trigger": st.column_config.NumberColumn("Entry Trigger", format="₹%.2f"),
                    "Stop Loss": st.column_config.NumberColumn("Stop Loss", format="₹%.2f"),
                    "Risk (₹)": st.column_config.NumberColumn("Risk (₹)", format="₹%.2f"),
                    "Notional (₹)": st.column_config.NumberColumn("Notional (₹)", format="₹%.0f"),
                    "MIS Margin (₹)": st.column_config.NumberColumn("MIS Margin (₹)", format="₹%.0f"),
                    "LTP": st.column_config.NumberColumn("LTP", format="₹%.2f"),
                    "VWAP": st.column_config.NumberColumn("VWAP", format="₹%.2f"),
                    "Rel ATR %": st.column_config.NumberColumn("Rel ATR %", format="%.2f%%"),
                    "15m Vol Surge": st.column_config.NumberColumn("15m Vol Surge", format="%.2f×"),
                    "Excess RS %": st.column_config.NumberColumn("Excess RS %", format="%+.2f%%"),
                },
            )

            score_chart = (
                alt.Chart(watch_df)
                .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                .encode(
                    x=alt.X("Score:Q", title="Composite Score (0–100)"),
                    y=alt.Y("Ticker:N", sort="-x", title=""),
                    color=alt.Color("Direction:N", scale=alt.Scale(domain=["LONG", "SHORT"], range=["#10b981", "#ef4444"])),
                    tooltip=["Ticker", "Direction", "Score", "Excess RS %", "15m Vol Surge", "Catalyst"],
                )
                .properties(height=max(160, len(watch_df) * 40))
            )
            st.altair_chart(score_chart)

        col_json, col_dl = st.columns([4, 1])
        json_text = json.dumps(payload, indent=2)
        with col_json:
            with st.expander("JSON output payload (Section 8 contract)", expanded=False):
                st.code(json_text, language="json")
        with col_dl:
            dl_day = meta_info["target_day"] if meta_info else now_ist.date().isoformat()
            st.download_button(
                "Download JSON",
                data=json_text,
                file_name=f"intraday_watchlist_{dl_day}.json",
                mime="application/json",
                icon=":material/download:",
                width="stretch",
            )

    with tab_funnel:
        audit_df = pd.DataFrame(
            [
                {
                    "Ticker": r["ticker"],
                    "Sector": r["sector"],
                    "Series": r["series"],
                    "F&O": r["is_fno"],
                    "LTP": r["ltp"],
                    "S1 Reg": "PASS" if r["stage1_passed"] else "REJECT",
                    "S2 Micro": "PASS" if r["stage2_passed"] else "REJECT",
                    "S4 Tech": "PASS" if r["stage4_passed"] else "REJECT",
                    "Direction": r["direction"] or "—",
                    "Rel ATR %": r["rel_atr_pct"],
                    "Edge Ratio": r["statutory_edge_ratio"],
                    "Spread %": r["spread_pct"],
                    "OR %": r["or_range_pct"],
                    "Vol Surge": r["vol_surge_15m"],
                    "Excess RS %": r["excess_rs_pct"],
                    "Catalyst Pts": r["catalyst_points"],
                    "Score": r["composite_score"],
                    "Status": "PASS" if r["passed"] else "REJECT",
                    "Reasons": ", ".join(r["rejection_reasons"]) if r["rejection_reasons"] else "OK",
                }
                for r in audit_rows
            ]
        )
        if audit_df.empty:
            st.info("No candidates evaluated in this run.")
        else:
            filter_mode = st.segmented_control(
                "Filter funnel rows",
                options=["All candidates", "Passed only", "Rejected only"],
                default="All candidates",
                key="isv2_funnel_filter",
            )
            view_df = audit_df
            if filter_mode == "Passed only":
                view_df = audit_df[audit_df["Status"] == "PASS"]
            elif filter_mode == "Rejected only":
                view_df = audit_df[audit_df["Status"] == "REJECT"]

            styled = view_df.style.map(_style_audit_status, subset=["S1 Reg", "S2 Micro", "S4 Tech", "Status"])
            st.dataframe(styled, hide_index=True)

    with tab_paper:
        is_live_run = bool(meta_info and not meta_info.get("is_replay") and run_mode == "Live / Latest Session")
        monitor_run_every: Optional[int] = (
            int(monitor_sec)
            if (auto_monitor and is_live_run and wss_window_now and bool(watchlist))
            else None
        )

        @st.fragment(run_every=monitor_run_every)
        def _render_live_paper_monitor() -> None:
            mon_now = datetime.now(IST)
            mon_tickers = [str(w["ticker"]) for w in (payload.get("watchlist") or []) if w.get("ticker")]
            is_replay_flag = bool(meta_info.get("is_replay")) if meta_info else False
            mon_day = (
                date.fromisoformat(meta_info["target_day"])
                if meta_info and meta_info.get("target_day")
                else mon_now.date()
            )

            live_ws_stat = _get_active_ws_status(data_source, use_live_ws and not is_replay_flag)
            cur_ticks = live_ws_stat.get("ticks") if live_ws_stat else None
            cur_min = mon_now.strftime("%H:%M")

            mon_col1, mon_col2 = st.columns([3, 1], vertical_alignment="center")
            with mon_col1:
                if is_replay_flag and meta_info:
                    sim_to = meta_info.get("paper_cutoff_time") or "15:20"
                    st.caption(
                        f":material/history: Historical replay ({mon_day.isoformat()}) · "
                        f"Selected @ {meta_info.get('cutoff_time')} -> Simulated through {sim_to} IST"
                    )
                elif live_ws_stat and live_ws_stat.get("ws_connected"):
                    st.caption(
                        f":material/bolt: Live WSS active ({data_source}) · {live_ws_stat.get('ticks', 0):,} ticks · "
                        f"Last checked {mon_now.strftime('%H:%M:%S IST')}"
                    )
                elif monitor_run_every:
                    st.caption(
                        f":material/autorenew: Auto-refreshing every {monitor_run_every}s · Last checked {mon_now.strftime('%H:%M:%S IST')}"
                    )
                else:
                    st.caption(f"Paper monitor snapshot as of {meta_info.get('cutoff_time') if meta_info else cur_min} IST")
            with mon_col2:
                manual_refresh = st.button(
                    "Refresh monitor",
                    icon=":material/refresh:",
                    width="stretch",
                    key="isv2_refresh_monitor",
                )

            should_poll = manual_refresh or (
                monitor_run_every is not None
                and bool(mon_tickers)
                and (
                    not (live_ws_stat and live_ws_stat.get("ws_connected"))
                    or cur_ticks != st.session_state.get("isv2_last_ws_ticks")
                    or cur_min != st.session_state.get("isv2_last_monitor_min")
                )
            )
            if should_poll and mon_tickers:
                prev_events_df = st.session_state.isv2_paper_events
                prev_ev_count = len(prev_events_df) if prev_events_df is not None else 0
                mon_provider = _resolve_selected_provider(
                    data_source,
                    use_live_ws=bool(use_live_ws and not is_replay_flag),
                )
                mon_bundles, mon_stat = screener_feeds.fetch_watchlist_intraday_bars(
                    tickers=mon_tickers,
                    target_day=mon_day,
                    provider=mon_provider,
                    is_replay=is_replay_flag,
                )
                poll_cutoff = (
                    _resolve_paper_sim_cutoff(
                        mon_day,
                        time.fromisoformat(meta_info["cutoff_time"]),
                        True,
                        mon_now,
                    )
                    if is_replay_flag and meta_info
                    else mon_now.time()
                )
                trades_new, events_new = screener_paper.evaluate_and_record_paper_watchlist(
                    payload=payload,
                    intra_bundles=mon_bundles,
                    target_day=mon_day,
                    cutoff_time=poll_cutoff,
                    log_dir=screener_paper.DEFAULT_PAPER_DIR,
                    replace_date=False,
                )
                st.session_state.isv2_paper_trades = trades_new
                st.session_state.isv2_paper_events = events_new
                st.session_state.isv2_last_ws_ticks = mon_stat.get("ticks") if mon_stat else cur_ticks
                st.session_state.isv2_last_monitor_min = cur_min
                if len(events_new) > prev_ev_count:
                    for ev in events_new.iloc[prev_ev_count:].to_dict("records"):
                        st.toast(
                            f"PAPER {ev['Event_Type']}: {ev['Ticker']} {ev['Direction']} @ ₹{ev['Price']} ({ev['Bar_Time']})",
                            icon=":material/notifications_active:",
                        )

            trades_df = st.session_state.isv2_paper_trades
            if trades_df is None:
                trades_df = screener_paper.load_paper_trades(screener_paper.DEFAULT_PAPER_DIR)
            events_df = st.session_state.isv2_paper_events
            if events_df is None:
                events_df = screener_paper.load_paper_events(screener_paper.DEFAULT_PAPER_DIR)

            active_session_day = mon_day
            if not meta_info and not trades_df.empty:
                latest_str = sorted({str(d) for d in trades_df["Date"].tolist() if str(d).strip()}, reverse=True)
                if latest_str:
                    active_session_day = date.fromisoformat(latest_str[0])

            ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([2.6, 1.1, 1.1], vertical_alignment="center")
            with ctrl_col1:
                scope_choice = st.segmented_control(
                    "Paper P&L scope",
                    options=["session", "all"],
                    default="session",
                    required=True,
                    format_func=lambda opt: (
                        f"This session ({active_session_day.isoformat()})" if opt == "session" else "All logged dates"
                    ),
                    label_visibility="collapsed",
                    key="isv2_paper_scope",
                ) or "session"
            with ctrl_col2:
                if st.button(
                    f"Clear {active_session_day.strftime('%d %b')}",
                    icon=":material/backspace:",
                    width="stretch",
                    key="isv2_clear_paper_session",
                ):
                    screener_paper.clear_paper_logs(screener_paper.DEFAULT_PAPER_DIR, date_filter=active_session_day)
                    st.session_state.isv2_paper_trades = screener_paper.load_paper_trades(screener_paper.DEFAULT_PAPER_DIR)
                    st.session_state.isv2_paper_events = screener_paper.load_paper_events(screener_paper.DEFAULT_PAPER_DIR)
                    st.rerun()
            with ctrl_col3:
                if st.button(
                    "Clear all logs",
                    icon=":material/delete:",
                    width="stretch",
                    key="isv2_clear_paper",
                ):
                    screener_paper.clear_paper_logs(screener_paper.DEFAULT_PAPER_DIR)
                    st.session_state.isv2_paper_trades = screener_paper.load_paper_trades(screener_paper.DEFAULT_PAPER_DIR)
                    st.session_state.isv2_paper_events = screener_paper.load_paper_events(screener_paper.DEFAULT_PAPER_DIR)
                    st.rerun()

            date_scope = active_session_day if scope_choice == "session" else None
            pnl_summary = screener_paper.summarize_paper_pnl(trades_df, date_filter=date_scope)
            scoped_trades = (
                trades_df[trades_df["Date"].astype(str) == active_session_day.isoformat()].reset_index(drop=True)
                if (date_scope is not None and not trades_df.empty)
                else trades_df
            )
            scoped_events = (
                events_df[events_df["Date"].astype(str) == active_session_day.isoformat()].reset_index(drop=True)
                if (date_scope is not None and not events_df.empty)
                else events_df
            )

            with st.container(horizontal=True):
                st.metric(
                    "Realized net (Closed)",
                    _format_signed_inr(pnl_summary["realized_net_inr"]),
                    delta=f"Gross {_format_signed_inr(pnl_summary['realized_gross_inr'])} · Costs ₹{pnl_summary['realized_costs_inr']:,.2f}",
                    delta_color="green" if pnl_summary["realized_net_inr"] > 0 else ("red" if pnl_summary["realized_net_inr"] < 0 else "off"),
                    delta_arrow="off",
                    border=True,
                    help="Net realized P&L across CLOSED positions after 6 bps round-trip statutory friction.",
                )
                st.metric(
                    "Unrealized MTM (Open)",
                    _format_signed_inr(pnl_summary["unrealized_net_inr"]),
                    delta=f"{pnl_summary['open_count']} open · Est. costs ₹{pnl_summary['unrealized_costs_inr']:,.2f}",
                    delta_color="green" if pnl_summary["unrealized_net_inr"] > 0 else ("red" if pnl_summary["unrealized_net_inr"] < 0 else "off"),
                    delta_arrow="off",
                    border=True,
                    help="Mark-to-market Net P&L on OPEN positions at Live LTP, net of estimated 6 bps exit friction.",
                )
                st.metric(
                    "Combined net P&L",
                    _format_signed_inr(pnl_summary["total_net_inr"]),
                    delta=f"Gross {_format_signed_inr(pnl_summary['total_gross_inr'])} · Costs ₹{pnl_summary['total_costs_inr']:,.2f}",
                    delta_color="green" if pnl_summary["total_net_inr"] > 0 else ("red" if pnl_summary["total_net_inr"] < 0 else "off"),
                    delta_arrow="off",
                    border=True,
                    help="Realized closed P&L + Unrealized open MTM. Matches the exact sum of the Net P&L column below.",
                )
                st.metric(
                    "Book breakdown",
                    f"{pnl_summary['closed_count']}C · {pnl_summary['open_count']}O · {pnl_summary['pending_count']}P · {pnl_summary['skipped_count']}S",
                    delta=(
                        f"Win rate {pnl_summary['win_rate_pct']:.1f}% ({pnl_summary['wins']}W / {pnl_summary['losses']}L)"
                        if pnl_summary["closed_count"] > 0
                        else "No closed exits yet"
                    ),
                    delta_color="off",
                    delta_arrow="off",
                    border=True,
                    help="C = Closed, O = Open, P = Pending trigger, S = Skipped after 14:30 IST.",
                )

            if scope_choice == "all" and not trades_df.empty:
                daily_summary = screener_paper.summarize_paper_by_date(trades_df)
                if len(daily_summary) > 1 or not daily_summary.empty:
                    st.subheader("Daily paper P&L summary")
                    st.dataframe(
                        daily_summary,
                        hide_index=True,
                        column_config={
                            "Realized_Net_INR": st.column_config.NumberColumn("Realized net", format="₹%.2f"),
                            "Open_MTM_INR": st.column_config.NumberColumn("Open MTM", format="₹%.2f"),
                            "Costs_INR": st.column_config.NumberColumn("Costs", format="₹%.2f"),
                            "Combined_Net_INR": st.column_config.NumberColumn("Combined net", format="₹%.2f"),
                        },
                    )

            st.subheader("Simulated MIS positions (09:35–15:20 IST)")
            if scoped_trades.empty:
                st.info(
                    f"No simulated positions recorded for {active_session_day.isoformat()}."
                    if scope_choice == "session"
                    else "No simulated paper positions recorded yet."
                )
            else:
                disp_trades = _prepare_paper_positions_display(scoped_trades, include_date=(scope_choice == "all"))
                st.dataframe(
                    disp_trades,
                    hide_index=True,
                    column_config={
                        "Date": st.column_config.TextColumn("Date"),
                        "Ticker": st.column_config.TextColumn("Ticker"),
                        "Direction": st.column_config.TextColumn("Side"),
                        "Status": st.column_config.TextColumn("Status"),
                        "Quantity": st.column_config.NumberColumn("Qty", format="%d"),
                        "Entry_Time": st.column_config.TextColumn("Entry"),
                        "Entry_Price": st.column_config.NumberColumn("Entry ₹", format="₹%.2f"),
                        "Stop_Loss": st.column_config.NumberColumn("SL ₹", format="₹%.2f"),
                        "Exit_Time": st.column_config.TextColumn("Exit"),
                        "Exit_Price": st.column_config.NumberColumn("Exit ₹", format="₹%.2f"),
                        "Live_LTP": st.column_config.NumberColumn("LTP ₹", format="₹%.2f"),
                        "Exit_Reason": st.column_config.TextColumn("Reason"),
                        "Gross_PnL_INR": st.column_config.NumberColumn("Gross P&L", format="₹%.2f"),
                        "Costs_INR": st.column_config.NumberColumn("Costs (6 bps)", format="₹%.2f"),
                        "Net_PnL_INR": st.column_config.NumberColumn("Net P&L", format="₹%.2f"),
                        "Sector": st.column_config.TextColumn("Sector"),
                        "Rank": st.column_config.NumberColumn("Rank", format="#%d"),
                        "Entry_Trigger": st.column_config.NumberColumn("Trigger ₹", format="₹%.2f"),
                    },
                )

            with st.expander("Paper execution event log", expanded=False):
                if scoped_events.empty:
                    st.caption("No entry/exit execution events in this view.")
                else:
                    st.dataframe(
                        scoped_events,
                        hide_index=True,
                        column_config={
                            "Price": st.column_config.NumberColumn("Price ₹", format="₹%.2f"),
                            "Net_PnL_INR": st.column_config.NumberColumn("Net P&L", format="₹%.2f"),
                        },
                    )

        _render_live_paper_monitor()

    with tab_macro:
        with st.container(horizontal=True):
            st.metric("S&P 500", f"{macro['sp500_chg_pct']:+.2f}%" if macro["sp500_chg_pct"] is not None else "N/A", border=True)
            st.metric("Nasdaq", f"{macro['nasdaq_chg_pct']:+.2f}%" if macro["nasdaq_chg_pct"] is not None else "N/A", border=True)
            st.metric("GIFT Nifty", f"{macro['gift_nifty_chg_pct']:+.2f}%" if macro["gift_nifty_chg_pct"] is not None else "N/A", border=True)
            st.metric("Brent Crude", f"{macro['brent_crude_chg_pct']:+.2f}%" if macro["brent_crude_chg_pct"] is not None else "N/A", border=True)
            st.metric("USD/INR", f"{macro['usdinr_chg_pct']:+.2f}%" if macro["usdinr_chg_pct"] is not None else "N/A", border=True)
        if macro.get("notes"):
            st.caption("Macro inputs: " + " | ".join(macro["notes"]))
