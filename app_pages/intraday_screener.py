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
import time as _pytime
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
st.session_state.setdefault("isv2_auto_radar", False)
st.session_state.setdefault("isv2_ws_auto_armed_key", None)
st.session_state.setdefault("isv2_last_ws_ticks", None)
st.session_state.setdefault("isv2_last_monitor_min", None)
st.session_state.setdefault("isv2_daily_feed_cache", {})
st.session_state.setdefault("isv2_radar_result", None)
st.session_state.setdefault("isv2_radar_meta", None)
st.session_state.setdefault("isv2_radar_bundles", {})
st.session_state.setdefault("isv2_radar_history", {})
st.session_state.setdefault("isv2_last_radar_ts", 0.0)
st.session_state.setdefault("isv2_auto_init_attempted_day", None)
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


def _resolve_primary_selection_cutoff(now_ist_dt: datetime) -> time:
    """Anchor the daily primary watchlist selection at 09:35 IST once the ORB primary window completes."""
    return time(9, 35) if now_ist_dt.time() >= time(9, 35) else now_ist_dt.time()


def _resolve_paper_sim_cutoff(
    target_day: date,
    selection_cutoff: time,
    is_replay: bool,
    now_ist_dt: datetime,
) -> time:
    """
    Resolve paper trade simulation end cutoff:
    - Historical Replay walks forward through the full session (up to 15:20 IST, or current IST if today).
    - Live Session evaluates up to current IST time (capped at 15:20 IST on active trading day).
    """
    eod_sim = time(15, 20)
    if is_replay:
        if target_day < now_ist_dt.date() or now_ist_dt.time() >= eod_sim:
            return eod_sim
        return max(selection_cutoff, min(now_ist_dt.time(), eod_sim))
    if target_day == now_ist_dt.date():
        return max(selection_cutoff, min(now_ist_dt.time(), eod_sim))
    return selection_cutoff


def _format_signed_inr(val: float) -> str:
    """Format INR currency with leading +/- sign before the rupee symbol."""
    v = round(float(val or 0.0), 2)
    if v > 0:
        return f"+₹{v:,.2f}"
    if v < 0:
        return f"-₹{abs(v):,.2f}"
    return "₹0.00"


def _watchlist_to_display_df(
    watchlist_items: List[Dict[str, Any]],
    locked_tickers: Optional[set] = None,
    book_tickers: Optional[set] = None,
    default_detected_at: Optional[str] = None,
    radar_history: Optional[Dict[str, Dict[str, Any]]] = None,
) -> pd.DataFrame:
    """Convert Section 8 JSON watchlist items to a display DataFrame shared by Primary & Live Radar tabs."""
    rows: List[Dict[str, Any]] = []
    for item in watchlist_items:
        ep = item["execution_parameters"]
        dg = item["diagnostics"]
        tkr = str(item["ticker"]).upper()
        direction = str(item["direction"]).upper()
        entry: Dict[str, Any] = {
            "Rank": item["rank"],
            "Ticker": tkr,
            "Direction": direction,
            "Score": item["composite_score"],
        }
        if radar_history is not None:
            h_rec = radar_history.get(f"{tkr}__{direction}")
            if isinstance(h_rec, dict):
                entry["First Seen"] = h_rec.get("first_seen_at") or "—"
                entry["Streak Since"] = h_rec.get("streak_start_at") or entry["First Seen"]
                entry["First LTP"] = h_rec.get("first_seen_ltp")
                entry["Scans"] = int(h_rec.get("seen_scans") or 1)
            else:
                entry["First Seen"] = default_detected_at or "—"
                entry["Streak Since"] = entry["First Seen"]
                entry["First LTP"] = dg["ltp"]
                entry["Scans"] = 1
        elif default_detected_at:
            entry["Selected At"] = default_detected_at

        if locked_tickers is not None or book_tickers is not None:
            if book_tickers and tkr in book_tickers:
                entry["Radar Status"] = "In Paper Book"
            elif locked_tickers and tkr in locked_tickers:
                entry["Radar Status"] = "In 09:35 Lock"
            else:
                entry["Radar Status"] = "New Candidate"

        entry.update(
            {
                "Entry Trigger": ep["entry_trigger_price"],
                "Stop Loss": ep["stop_loss_price"],
                "Target": ep.get("target_price"),
                "Qty": ep["calculated_quantity"],
                "LTP": dg["ltp"],
                "VWAP": dg["vwap"],
                "Risk (₹)": ep["total_risk_inr"],
                "Notional (₹)": ep["notional_inr"],
                "MIS Margin (₹)": ep["mis_margin_inr"],
                "Rel ATR %": dg["rel_atr_pct"],
                "Edge Ratio": dg["statutory_edge_ratio"],
                "15m Vol Surge": dg["vol_surge_15m"],
                "Excess RS %": dg["excess_rs_pct"],
                "Sector": item["sector"],
                "Catalyst": dg["catalyst_tag"],
            }
        )
        rows.append(entry)
    return pd.DataFrame(rows)


def _prepare_paper_positions_display(df: pd.DataFrame, include_date: bool) -> pd.DataFrame:
    """Format paper positions DataFrame with left-to-right trade flow and clean blank markers."""
    if df is None or df.empty:
        return pd.DataFrame()
    ordered_cols = (["Date"] if include_date else []) + [
        "Ticker",
        "Direction",
        "Status",
        "Source",
        "Radar_Time",
        "Active_From",
        "Quantity",
        "Entry_Time",
        "Entry_Price",
        "Stop_Loss",
        "Target_Price",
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
    for txt_col in ("Entry_Time", "Exit_Time", "Exit_Reason", "Source", "Radar_Time", "Active_From"):
        if txt_col in disp.columns:
            disp[txt_col] = disp[txt_col].fillna("—").replace({"": "—", "nan": "—", "None": "—"})
    for px_col in ("Entry_Price", "Exit_Price", "Live_LTP", "Target_Price"):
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

    # Auto-arm fast live monitoring & live radar once when WSS connects during active market hours
    arm_key = (
        f"{data_source}:{bool(st.session_state.get('upstox_access_token') or st.session_state.get('fivepaisa_access_token'))}"
        if (use_live_ws and ws_connected_now and wss_window_now and run_mode == "Live / Latest Session")
        else None
    )
    if arm_key and st.session_state.isv2_ws_auto_armed_key != arm_key:
        st.session_state.isv2_auto_refresh = True
        st.session_state.isv2_auto_radar = True
        st.session_state.isv2_ws_auto_armed_key = arm_key
    elif arm_key is None and st.session_state.isv2_ws_auto_armed_key is not None:
        st.session_state.isv2_ws_auto_armed_key = None

    auto_monitor = st.checkbox(
        "Auto-refresh paper monitor",
        key="isv2_auto_refresh",
        disabled=(run_mode == "Historical Replay"),
        help="Streams live WSS / REST active paper trades in an isolated fragment without full-page reruns.",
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
    auto_radar = st.checkbox(
        "Auto-rescan live radar",
        key="isv2_auto_radar",
        disabled=(run_mode == "Historical Replay"),
        help="Re-evaluates Stages 1–5 live against cached 20D/NSE baselines + WSS without altering locked 09:35 paper trades.",
    )
    radar_sec = st.selectbox(
        "Radar rescan interval",
        options=[30, 60, 120, 300],
        index=1,
        format_func=lambda s: f"{s} seconds" if s < 60 else f"{s // 60} minute{'s' if s > 60 else ''}",
        key="isv2_radar_sec",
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
        vol_win_label = st.selectbox(
            "15m volume window",
            options=["Sliding 15m (Trailing)", "Fixed 15m Bucket"],
            index=0,
            help="Sliding 15m sums trailing 15 minutes across 1m bars weighted by overlapping 20D clock buckets.",
        )
        vol_win_mode = "fixed_bucket" if vol_win_label == "Fixed 15m Bucket" else "sliding_15m"
        min_vol_surge = st.number_input("Min 15m volume surge (×)", min_value=1.0, max_value=5.0, value=1.50, step=0.1)
        min_excess_rs = st.number_input("Min Excess RS vs Nifty (%)", min_value=0.25, max_value=5.0, value=1.00, step=0.1)
        min_abs_stock_move = st.number_input("Min absolute stock move (%)", min_value=0.0, max_value=3.0, value=0.50, step=0.1)
        block_sector_headwind = st.checkbox("Block opposite sector headwind (≥0.40%)", value=True)
        block_manage_only_entries = st.checkbox("Halt new entries at 14:30 IST (Manage-Only)", value=True)
        max_entry_chase = st.number_input("Max 09:35 chase past trigger (%)", min_value=0.05, max_value=2.0, value=0.15, step=0.05)
        take_profit_r = st.number_input("Take profit target (R multiple, 0 = off)", min_value=0.0, max_value=5.0, value=2.0, step=0.5)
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
    vol_window_mode=vol_win_mode,
    min_excess_rs_pct=float(min_excess_rs),
    min_abs_stock_chg_pct=float(min_abs_stock_move),
    block_sector_headwind=bool(block_sector_headwind),
    block_new_entries_in_manage_only=bool(block_manage_only_entries),
    max_entry_chase_pct=float(max_entry_chase),
    take_profit_r_mult=(float(take_profit_r) if float(take_profit_r) > 0.0 else None),
    min_nifty_range_pct=float(min_nifty_range),
    max_vix_spike_pct=float(max_vix_spike),
)

def _gather_inputs_and_score(
    scan_target_day: Optional[date],
    scan_cutoff: Optional[time],
    is_replay_flag: bool,
    provider_label: str,
    use_ws_flag: bool,
    universe_label: str,
    custom_raw: str,
    max_cands: int,
    manual_df: pd.DataFrame,
    config_obj: ScreenerConfig,
    now_ist_dt: datetime,
    holidays: set,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Collect feeds (reusing daily session cache) and execute Stages 1–5."""
    active_provider = _resolve_selected_provider(
        provider_label,
        use_live_ws=bool(use_ws_flag and not is_replay_flag),
    )
    custom_list = (
        [x.strip().upper() for x in custom_raw.split(",") if x.strip()]
        if universe_label == "Custom Ticker List"
        else None
    )
    manual_cats = _parse_manual_catalysts(manual_df)
    up_tok = (
        str(st.session_state.get("upstox_access_token") or "").strip()
        if (provider_label == "Upstox v3" or universe_label.startswith("Upstox"))
        else ""
    )
    bundle_inputs = screener_feeds.collect_live_screener_inputs(
        target_day=scan_target_day,
        cutoff_time=scan_cutoff,
        provider=active_provider,
        universe_mode=universe_label,
        custom_tickers=custom_list,
        manual_catalysts=manual_cats,
        upstox_access_token=up_tok,
        max_candidates=int(max_cands),
        is_replay_mode=is_replay_flag,
        session_cache=st.session_state.isv2_daily_feed_cache,
        vol_window_mode=getattr(config_obj, "vol_window_mode", "sliding_15m"),
    )
    if bundle_inputs["is_replay"] or scan_cutoff is not None:
        eval_dt = datetime.combine(bundle_inputs["target_day"], bundle_inputs["cutoff_time"], tzinfo=None)
    else:
        eval_dt = now_ist_dt
    screener_out = run_intraday_screener(
        candidates=bundle_inputs["candidates"],
        macro=bundle_inputs["macro"],
        config=config_obj,
        now_ist=eval_dt,
        holidays_set=holidays,
    )
    return bundle_inputs, screener_out


def _run_and_record_live_radar(scan_dt: datetime) -> Dict[str, Any]:
    """Execute a non-destructive Mid-Day Radar scan and record per-ticker first-seen IST timestamps."""
    r_inputs, r_out = _gather_inputs_and_score(
        scan_target_day=scan_dt.date(),
        scan_cutoff=None,
        is_replay_flag=False,
        provider_label=data_source,
        use_ws_flag=use_live_ws,
        universe_label=universe_mode,
        custom_raw=custom_tickers_raw,
        max_cands=int(max_candidates),
        manual_df=st.session_state.isv2_manual_catalysts_df,
        config_obj=cfg,
        now_ist_dt=scan_dt,
        holidays=holidays_set,
    )
    r_day = r_inputs["target_day"]
    r_hist = screener_paper.record_radar_sightings(
        target_day=r_day,
        watchlist=r_out["payload"]["watchlist"],
        seen_at=scan_dt,
        log_dir=screener_paper.DEFAULT_PAPER_DIR,
    )
    st.session_state.isv2_radar_result = r_out
    st.session_state.isv2_radar_bundles = r_inputs["intra_bundles"]
    st.session_state.isv2_radar_history = r_hist
    st.session_state.isv2_radar_meta = {
        "target_day": r_day.isoformat(),
        "scanned_at": scan_dt.strftime("%H:%M:%S IST"),
        "cutoff_time": r_inputs["cutoff_time"].strftime("%H:%M"),
        "feed_warnings": r_inputs["feed_warnings"],
        "ws_status": r_inputs.get("ws_status") or {},
    }
    st.session_state.isv2_last_radar_ts = _pytime.time()
    return r_out


today_ist = now_ist.date()
is_live_session_day = (run_mode == "Live / Latest Session" and session_info.is_trading_day)
if is_live_session_day and not st.session_state.isv2_radar_history:
    disk_hist = screener_paper.load_radar_history(today_ist, log_dir=screener_paper.DEFAULT_PAPER_DIR)
    if disk_hist:
        st.session_state.isv2_radar_history = disk_hist

disk_lock = (
    screener_paper.load_primary_session_lock(today_ist, log_dir=screener_paper.DEFAULT_PAPER_DIR)
    if is_live_session_day
    else None
)
if is_live_session_day and disk_lock is not None and (
    st.session_state.isv2_result is None
    or (st.session_state.isv2_feed_meta or {}).get("is_replay")
):
    st.session_state.isv2_result = disk_lock["screener_out"]
    st.session_state.isv2_feed_meta = {
        **disk_lock["feed_meta"],
        "locked": True,
        "locked_at": disk_lock.get("locked_at"),
    }
    st.session_state.isv2_paper_trades = screener_paper.load_paper_trades(screener_paper.DEFAULT_PAPER_DIR)
    st.session_state.isv2_paper_events = screener_paper.load_paper_events(screener_paper.DEFAULT_PAPER_DIR)
    if float(st.session_state.get("isv2_last_radar_ts") or 0.0) <= 0.0:
        st.session_state.isv2_last_radar_ts = _pytime.time()

is_locked_live = bool(
    is_live_session_day
    and (
        disk_lock is not None
        or (
            (st.session_state.isv2_feed_meta or {}).get("locked")
            and not (st.session_state.isv2_feed_meta or {}).get("is_replay")
        )
    )
)

# --- Top Session & Action Bar ---
with st.container(border=True):
    bar_left, bar_right = st.columns([3, 1.1], vertical_alignment="center")
    with bar_left:
        freeze_badge = "Trading freeze active" if session_info.trading_freeze else "Execution window open"
        ws_badge_txt = ""
        if ws_status_live and ws_status_live.get("ws_connected"):
            ws_badge_txt = f" · Live WSS ({ws_status_live.get('ticks', 0):,} ticks)"
        lock_badge_txt = ""
        if is_locked_live:
            lock_at = (st.session_state.isv2_feed_meta or {}).get("cutoff_time") or "09:35"
            lock_badge_txt = f" · :material/lock: 09:35 Locked ({lock_at})"
        elif is_live_session_day and time(9, 15) <= now_ist.time() < time(9, 30) and ws_connected_now:
            lock_badge_txt = " · Auto-locks @ 09:35 IST"
        st.markdown(
            f"**IST Session State:** `{session_info.state}` · {freeze_badge}{ws_badge_txt}{lock_badge_txt} · {session_info.note}"
        )
        st.caption(f"Clock: {session_info.as_of_ist}")
    with bar_right:
        run_clicked = st.button(
            "Run screener",
            type="primary",
            icon=":material/play_arrow:",
            width="stretch",
            key="isv2_run_btn",
            help=(
                "Session is locked at 09:35 — clicking scans Live Mid-Day Radar (Now) non-destructively."
                if is_locked_live
                else "Run Stages 1–5 and evaluate paper MIS simulation."
            ),
        )
        unlock_clicked = False
        if is_locked_live:
            unlock_clicked = st.button(
                "Unlock & relock 09:35",
                icon=":material/lock_open:",
                width="stretch",
                key="isv2_unlock_relock",
                help="Clear today's 09:35 session lock and regenerate the primary watchlist & paper book.",
            )

should_auto_lock = bool(
    is_live_session_day
    and time(9, 30) <= now_ist.time() <= time(15, 25)
    and use_live_ws
    and ws_connected_now
    and wss_window_now
    and (not is_locked_live)
    and st.session_state.isv2_result is None
    and st.session_state.isv2_auto_init_attempted_day != today_ist.isoformat()
)

if unlock_clicked:
    screener_paper.clear_primary_session_lock(today_ist, log_dir=screener_paper.DEFAULT_PAPER_DIR)
    st.session_state.isv2_result = None
    st.session_state.isv2_feed_meta = None
    st.session_state.isv2_radar_result = None
    st.session_state.isv2_radar_meta = None
    st.session_state.isv2_auto_init_attempted_day = None
    is_locked_live = False

if run_clicked and is_locked_live:
    with st.spinner("Scanning Live Mid-Day Radar (reusing cached baselines + live WSS)..."):
        r_out = _run_and_record_live_radar(now_ist)
        st.toast(
            f"Live radar updated @ {now_ist.strftime('%H:%M IST')} ({len(r_out['payload']['watchlist'])} picks) — 09:35 lock preserved.",
            icon=":material/radar:",
        )
elif run_clicked or unlock_clicked or should_auto_lock:
    if should_auto_lock:
        st.session_state.isv2_auto_init_attempted_day = today_ist.isoformat()
    is_replay_req = (run_mode == "Historical Replay")
    if is_replay_req:
        sel_day = target_day
        sel_cutoff = cutoff_time
    elif session_info.is_trading_day and now_ist.time() >= time(9, 30):
        sel_day = today_ist
        sel_cutoff = _resolve_primary_selection_cutoff(now_ist)
    else:
        sel_day = None
        sel_cutoff = None

    spin_msg = (
        "Auto-locking today's 09:35 primary watchlist via Live WSS..."
        if should_auto_lock
        else "Fetching NSE feeds, macro cues, 20D ATR/ADV baselines, and intraday/WSS bars..."
    )
    with st.spinner(spin_msg):
        bundle_inputs, screener_out = _gather_inputs_and_score(
            scan_target_day=sel_day,
            scan_cutoff=sel_cutoff,
            is_replay_flag=is_replay_req,
            provider_label=data_source,
            use_ws_flag=use_live_ws,
            universe_label=universe_mode,
            custom_raw=custom_tickers_raw,
            max_cands=int(max_candidates),
            manual_df=st.session_state.isv2_manual_catalysts_df,
            config_obj=cfg,
            now_ist_dt=now_ist,
            holidays=holidays_set,
        )
        paper_sim_cutoff = _resolve_paper_sim_cutoff(
            target_day=bundle_inputs["target_day"],
            selection_cutoff=bundle_inputs["cutoff_time"],
            is_replay=bool(bundle_inputs["is_replay"]),
            now_ist_dt=now_ist,
        )
        replace_flag = bool(bundle_inputs["is_replay"] or unlock_clicked)
        trades_df, events_df = screener_paper.evaluate_and_record_paper_watchlist(
            payload=screener_out["payload"],
            intra_bundles=bundle_inputs["intra_bundles"],
            target_day=bundle_inputs["target_day"],
            cutoff_time=paper_sim_cutoff,
            log_dir=screener_paper.DEFAULT_PAPER_DIR,
            replace_date=replace_flag,
            save_snapshot=True,
            source_tag="PRIMARY_0935",
            default_active_from=time(9, 35),
            max_entry_chase_pct=cfg.max_entry_chase_pct,
            take_profit_r_mult=cfg.take_profit_r_mult,
        )
        should_lock_session = bool(
            (not bundle_inputs["is_replay"])
            and bundle_inputs["cutoff_time"] >= time(9, 30)
            and not screener_out["payload"]["screener_metadata"]["trading_freeze"]
        )
        new_meta = {
            "target_day": bundle_inputs["target_day"].isoformat(),
            "cutoff_time": bundle_inputs["cutoff_time"].strftime("%H:%M"),
            "paper_cutoff_time": paper_sim_cutoff.strftime("%H:%M"),
            "is_replay": bundle_inputs["is_replay"],
            "intra_interval": bundle_inputs["intra_interval"],
            "feed_warnings": bundle_inputs["feed_warnings"],
            "ws_status": bundle_inputs.get("ws_status") or {},
            "locked": should_lock_session,
        }
        if should_lock_session:
            screener_paper.save_primary_session_lock(
                target_day=bundle_inputs["target_day"],
                screener_out=screener_out,
                feed_meta=new_meta,
                log_dir=screener_paper.DEFAULT_PAPER_DIR,
            )
            new_meta["locked_at"] = now_ist.strftime("%Y-%m-%d %H:%M:%S IST")

        st.session_state.isv2_last_radar_ts = _pytime.time()
        st.session_state.isv2_result = screener_out
        st.session_state.isv2_feed_meta = new_meta
        st.session_state.isv2_paper_trades = trades_df
        st.session_state.isv2_paper_events = events_df
        st.session_state.isv2_last_ws_ticks = (bundle_inputs.get("ws_status") or {}).get("ticks")
        st.session_state.isv2_last_monitor_min = datetime.now(IST).strftime("%H:%M")

res = st.session_state.isv2_result
meta_info = st.session_state.isv2_feed_meta

if res is None:
    if is_live_session_day and time(9, 15) <= now_ist.time() < time(9, 30) and ws_connected_now:
        st.info(
            ":material/hourglass_top: **Live WSS connected & recording Opening Range (09:15–09:30 IST).** "
            "Today's primary `09:35` watchlist will auto-lock after the opening range finishes—or click **Run screener** now to inspect macro & pre-open levels."
        )
    else:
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

    _WATCHLIST_COL_CFG = {
        "Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.1f"),
        "First LTP": st.column_config.NumberColumn("First LTP", format="₹%.2f"),
        "Last LTP": st.column_config.NumberColumn("Last LTP", format="₹%.2f"),
        "Entry Trigger": st.column_config.NumberColumn("Entry Trigger", format="₹%.2f"),
        "Stop Loss": st.column_config.NumberColumn("Stop Loss", format="₹%.2f"),
        "Target": st.column_config.NumberColumn("Target (2R)", format="₹%.2f"),
        "Risk (₹)": st.column_config.NumberColumn("Risk (₹)", format="₹%.2f"),
        "Notional (₹)": st.column_config.NumberColumn("Notional (₹)", format="₹%.0f"),
        "MIS Margin (₹)": st.column_config.NumberColumn("MIS Margin (₹)", format="₹%.0f"),
        "LTP": st.column_config.NumberColumn("LTP", format="₹%.2f"),
        "VWAP": st.column_config.NumberColumn("VWAP", format="₹%.2f"),
        "Rel ATR %": st.column_config.NumberColumn("Rel ATR %", format="%.2f%%"),
        "15m Vol Surge": st.column_config.NumberColumn("15m Vol Surge", format="%.2f×"),
        "Excess RS %": st.column_config.NumberColumn("Excess RS %", format="%+.2f%%"),
    }

    tab_watch, tab_radar, tab_funnel, tab_paper, tab_macro = st.tabs(
        [
            ":material/list_alt: Watchlist & JSON contract",
            ":material/radar: Live mid-day radar",
            ":material/filter_alt: 5-stage funnel audit",
            ":material/receipt_long: Paper execution & MIS squareoff",
            ":material/public: Pre-market macro cues",
        ]
    )

    locked_tkrs_watch = {str(w["ticker"]).upper() for w in watchlist if w.get("ticker")}
    active_day_str = (meta_info or {}).get("target_day") or today_ist.isoformat()
    cur_book_df = st.session_state.isv2_paper_trades
    book_tkrs_watch: set = set()
    if cur_book_df is not None and not cur_book_df.empty:
        book_tkrs_watch = {
            str(t).upper()
            for t in cur_book_df[cur_book_df["Date"].astype(str) == active_day_str]["Ticker"].tolist()
        }

    with tab_watch:
        primary_time_lbl = f"{(meta_info or {}).get('cutoff_time') or '09:35'} IST"
        if meta_info and meta_info.get("locked"):
            st.caption(
                f":material/lock: **Daily Primary Watchlist locked** at `{primary_time_lbl}` "
                f"({meta_info.get('locked_at') or 'active session'}) — active all day without overwriting paper trades."
            )
        if not watchlist:
            st.info("No actionable watchlist items under the current trade regime.")
        else:
            watch_df = _watchlist_to_display_df(watchlist, default_detected_at=primary_time_lbl)
            st.dataframe(watch_df, hide_index=True, column_config=_WATCHLIST_COL_CFG)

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

        watch_radar_hist = st.session_state.get("isv2_radar_history") or {}
        if watch_radar_hist and meta_info and not meta_info.get("is_replay"):
            st.subheader("Mid-day radar watchlist & discovery times")
            hist_watch_df = screener_paper.radar_history_to_df(
                watch_radar_hist,
                locked_tickers=locked_tkrs_watch,
                book_tickers=book_tkrs_watch,
            )
            st.dataframe(hist_watch_df, hide_index=True, column_config=_WATCHLIST_COL_CFG)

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

    with tab_radar:
        radar_live_ok = bool(meta_info and not meta_info.get("is_replay") and run_mode == "Live / Latest Session")
        radar_entry_window_ok = (not cfg.block_new_entries_in_manage_only) or (now_ist.time() < time(14, 30))
        radar_run_every: Optional[int] = (
            int(radar_sec)
            if (
                auto_radar
                and radar_live_ok
                and wss_window_now
                and session_info.is_trading_day
                and time(9, 30) <= now_ist.time()
                and radar_entry_window_ok
            )
            else None
        )

        @st.fragment(run_every=radar_run_every)
        def _render_live_radar_tab() -> None:
            r_now = datetime.now(IST)
            radar_manage_cutoff = bool(
                is_live_session_day
                and cfg.block_new_entries_in_manage_only
                and r_now.time() >= time(14, 30)
            )
            r_col1, r_col2 = st.columns([3, 1], vertical_alignment="center")
            with r_col1:
                r_meta = st.session_state.isv2_radar_meta
                if r_meta:
                    st.caption(
                        f":material/radar: Live Mid-Day Radar as of {r_meta.get('scanned_at')} "
                        f"(Stages 1–5 @ {r_meta.get('cutoff_time')} IST · cached 20D/NSE baselines + WSS · 09:35 lock intact)"
                    )
                else:
                    st.caption(
                        ":material/radar: Evaluates Stages 1–5 at current IST time using cached baselines + live WSS without overwriting your locked 09:35 paper book."
                    )
            with r_col2:
                scan_radar_clicked = st.button(
                    "Scan live radar now",
                    icon=":material/radar:",
                    width="stretch",
                    key="isv2_radar_scan_now",
                    disabled=(not radar_live_ok),
                )

            if radar_manage_cutoff:
                st.caption(":material/schedule: Manage-Only window (`14:30+ IST`): auto-radar & new entry promotions are paused before `15:10` MIS square-off.")

            elapsed_sec = _pytime.time() - float(st.session_state.get("isv2_last_radar_ts") or 0.0)
            auto_due = bool(radar_run_every is not None and (not radar_manage_cutoff) and elapsed_sec >= max(15, int(radar_sec) - 1))
            if radar_live_ok and (scan_radar_clicked or auto_due):
                _run_and_record_live_radar(r_now)

            if not radar_live_ok:
                st.info("Live mid-day radar is available in **Live / Latest Session** mode.")
                return

            r_res = st.session_state.isv2_radar_result
            r_hist_map = st.session_state.get("isv2_radar_history") or {}
            r_day = date.fromisoformat((st.session_state.isv2_radar_meta or {}).get("target_day") or r_now.date().isoformat())
            locked_tkrs = {str(w["ticker"]).upper() for w in watchlist if w.get("ticker")}
            cur_trades = st.session_state.isv2_paper_trades
            book_tkrs = set()
            existing_keys = set()
            if cur_trades is not None and not cur_trades.empty:
                day_rows = cur_trades[cur_trades["Date"].astype(str) == r_day.isoformat()]
                book_tkrs = {str(t).upper() for t in day_rows["Ticker"].tolist()}
                existing_keys = {str(k) for k in day_rows["Trade_Key"].tolist()}

            if r_res is None:
                st.info("Click **Scan live radar now** (or click **Run screener** once session is locked) to check current qualifying breakouts.")
            else:
                r_payload = r_res["payload"]
                r_sm = r_payload["screener_metadata"]
                r_watchlist = r_payload.get("watchlist") or []

                with st.container(horizontal=True):
                    st.metric("Radar regime", r_sm["trade_regime"], border=True)
                    st.metric(
                        "Qualifying now",
                        f"{r_sm['watchlist_count']} / {r_sm['candidates_evaluated']}",
                        delta=f"{r_sm['candidates_passing_all_stages']} passed gates",
                        delta_color="off",
                        border=True,
                    )
                    st.metric("Nifty 50 (Now)", f"{r_sm['nifty_chg_pct']:+.2f}%" if r_sm["nifty_chg_pct"] is not None else "N/A", border=True)
                    st.metric("India VIX (Now)", f"{r_sm['india_vix']:.2f}" if r_sm["india_vix"] is not None else "N/A", border=True)

                if not r_watchlist:
                    reasons = ", ".join(r_sm.get("no_trade_reasons") or [])
                    st.info(
                        f"No live radar candidates passed right now{f' ({reasons})' if reasons else ''}. Locked 09:35 watchlist remains unchanged."
                    )
                else:
                    radar_df = _watchlist_to_display_df(
                        r_watchlist,
                        locked_tickers=locked_tkrs,
                        book_tickers=book_tkrs,
                        default_detected_at=f"{r_now.strftime('%H:%M:%S')} IST",
                        radar_history=r_hist_map,
                    )
                    st.dataframe(radar_df, hide_index=True, column_config=_WATCHLIST_COL_CFG)

                    promotable = [
                        it
                        for it in r_watchlist
                        if screener_paper.make_paper_trade_key(r_day, str(it["ticker"]), str(it["direction"])) not in existing_keys
                    ]
                    if promotable and not radar_manage_cutoff:
                        promo_map: Dict[str, Dict[str, Any]] = {}
                        for it in promotable:
                            tkr_p = str(it["ticker"]).upper()
                            dir_p = str(it["direction"]).upper()
                            h_rec = r_hist_map.get(f"{tkr_p}__{dir_p}") or {}
                            first_hhmm = h_rec.get("first_seen_hhmm") or r_now.strftime("%H:%M")
                            lbl = (
                                f"{tkr_p} ({dir_p} @ ₹{it['execution_parameters']['entry_trigger_price']} · "
                                f"radar {first_hhmm} IST)"
                            )
                            it_copy = dict(it)
                            it_copy["radar_time"] = first_hhmm
                            promo_map[lbl] = it_copy
                        p_c1, p_c2 = st.columns([3, 1.2], vertical_alignment="bottom")
                        with p_c1:
                            chosen_labels = st.multiselect(
                                "Promote new radar picks to Paper Book (entries tracked strictly from NOW onward)",
                                options=list(promo_map.keys()),
                                key="isv2_radar_promote_select",
                            )
                        with p_c2:
                            if st.button(
                                "Add to Paper Book",
                                icon=":material/add_circle:",
                                width="stretch",
                                key="isv2_promote_radar_btn",
                                disabled=(len(chosen_labels) == 0),
                            ):
                                selected_items = [promo_map[lbl] for lbl in chosen_labels]
                                t_new, e_new = screener_paper.append_radar_picks_to_paper(
                                    radar_items=selected_items,
                                    intra_bundles=st.session_state.get("isv2_radar_bundles") or {},
                                    target_day=r_day,
                                    discovery_time=r_now.time(),
                                    eval_cutoff=_resolve_paper_sim_cutoff(r_day, r_now.time(), False, r_now),
                                    log_dir=screener_paper.DEFAULT_PAPER_DIR,
                                    take_profit_r_mult=cfg.take_profit_r_mult,
                                )
                                st.session_state.isv2_paper_trades = t_new
                                st.session_state.isv2_paper_events = e_new
                                st.toast(
                                    f"Added {len(selected_items)} live radar pick(s) to Paper Book (Active_From {r_now.strftime('%H:%M')} IST).",
                                    icon=":material/check_circle:",
                                )
                                st.rerun()
                    else:
                        st.caption("All qualifying radar tickers are already active or closed in today's Paper Book.")

            if r_hist_map:
                tl_c1, tl_c2 = st.columns([3, 1], vertical_alignment="center")
                with tl_c1:
                    st.subheader("Today's mid-day radar discovery timeline")
                with tl_c2:
                    if st.button("Clear radar log", icon=":material/clear_all:", width="stretch", key="isv2_clear_radar_hist"):
                        screener_paper.clear_radar_history(r_day, log_dir=screener_paper.DEFAULT_PAPER_DIR)
                        st.session_state.isv2_radar_history = {}
                        st.rerun()
                tl_df = screener_paper.radar_history_to_df(
                    r_hist_map,
                    locked_tickers=locked_tkrs,
                    book_tickers=book_tkrs,
                )
                st.dataframe(tl_df, hide_index=True, column_config=_WATCHLIST_COL_CFG)

        _render_live_radar_tab()

    with tab_funnel:
        radar_audit_available = bool((st.session_state.isv2_radar_result or {}).get("audit_rows"))
        audit_source = "primary"
        if radar_audit_available:
            audit_source = (
                st.segmented_control(
                    "Audit snapshot",
                    options=["primary", "radar"],
                    default="primary",
                    required=True,
                    format_func=lambda o: "09:35 Locked Watchlist" if o == "primary" else "Latest Live Radar",
                    key="isv2_funnel_source",
                )
                or "primary"
            )
        active_audit_rows = (
            st.session_state.isv2_radar_result["audit_rows"]
            if (audit_source == "radar" and radar_audit_available)
            else audit_rows
        )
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
                for r in active_audit_rows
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
        mon_day_outer = (
            date.fromisoformat(meta_info["target_day"])
            if meta_info and meta_info.get("target_day")
            else now_ist.date()
        )
        has_monitor_targets = bool(
            screener_paper.get_monitor_tickers_for_day(payload, st.session_state.isv2_paper_trades, mon_day_outer)
        )
        monitor_run_every: Optional[int] = (
            int(monitor_sec)
            if (auto_monitor and is_live_run and wss_window_now and has_monitor_targets)
            else None
        )

        @st.fragment(run_every=monitor_run_every)
        def _render_live_paper_monitor() -> None:
            mon_now = datetime.now(IST)
            is_replay_flag = bool(meta_info.get("is_replay")) if meta_info else False
            mon_day = (
                date.fromisoformat(meta_info["target_day"])
                if meta_info and meta_info.get("target_day")
                else mon_now.date()
            )
            mon_tickers = screener_paper.get_monitor_tickers_for_day(
                payload,
                st.session_state.isv2_paper_trades,
                mon_day,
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
                        f"Monitoring {len(mon_tickers)} ticker(s) · Last checked {mon_now.strftime('%H:%M:%S IST')}"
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
                    save_snapshot=False,
                    include_existing_active=True,
                    max_entry_chase_pct=cfg.max_entry_chase_pct,
                    take_profit_r_mult=cfg.take_profit_r_mult,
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
                        "Source": st.column_config.TextColumn("Source"),
                        "Radar_Time": st.column_config.TextColumn("Radar time"),
                        "Active_From": st.column_config.TextColumn("Track from"),
                        "Quantity": st.column_config.NumberColumn("Qty", format="%d"),
                        "Entry_Time": st.column_config.TextColumn("Entry"),
                        "Entry_Price": st.column_config.NumberColumn("Entry ₹", format="₹%.2f"),
                        "Stop_Loss": st.column_config.NumberColumn("SL ₹", format="₹%.2f"),
                        "Target_Price": st.column_config.NumberColumn("Target ₹", format="₹%.2f"),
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
