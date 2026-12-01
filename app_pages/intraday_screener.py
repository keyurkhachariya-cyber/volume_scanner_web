"""
Intraday Stock Screener & Selection Engine (v2 Specification) — Standalone Strategy Page.

Strictly decoupled from `app_pages/scanner.py` and `app_pages/orb_backtest.py`:
- Displays IST Session State Machine & Pre-Market Macro / Nifty / India VIX Regime.
- Runs Stages 1–5 (Regulatory, Microstructure, Catalysts, Technicals, Ranking & MIS Sizing).
- Exports the Section 8 JSON Watchlist contract and runs isolated paper monitoring & 15:10 MIS squareoff.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from decimal import Decimal
import json
from typing import Any, Dict, List

import altair as alt
import pandas as pd
import streamlit as st

from core.holidays import get_holidays, get_previous_trading_day
from core.intraday_screener import (
    BIAS_BEARISH,
    BIAS_BULLISH,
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
from providers import FivePaisaProvider, MarketDataProvider, UpstoxProvider, YahooProvider

# Isolated session state keys (prefixed with `isv2_`)
st.session_state.setdefault("isv2_result", None)
st.session_state.setdefault("isv2_feed_meta", None)
st.session_state.setdefault("isv2_paper_trades", None)
st.session_state.setdefault("isv2_paper_events", None)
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


def _resolve_selected_provider(source_label: str) -> MarketDataProvider:
    """Resolve MarketDataProvider read-only from shared session credentials."""
    if source_label == "Upstox v3":
        tok = str(st.session_state.get("upstox_access_token") or "").strip()
        if tok:
            return UpstoxProvider(access_token=tok, use_live_ws=False)
    elif source_label == "5paisa Xstream":
        tok = str(st.session_state.get("fivepaisa_access_token") or "").strip()
        cc = str(st.session_state.get("fivepaisa_client_code") or "").strip()
        if tok:
            return FivePaisaProvider(access_token=tok, client_code=cc, use_live_ws=False)
    return YahooProvider()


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

    if data_source == "Upstox v3" and not st.session_state.get("upstox_access_token"):
        st.warning("No Upstox token found in session — falling back to Yahoo Finance unless logged in on the main page.")
    if data_source == "5paisa Xstream" and not st.session_state.get("fivepaisa_access_token"):
        st.warning("No 5paisa token found in session — falling back to Yahoo Finance unless logged in on the main page.")

    run_mode = st.segmented_control(
        "Session mode",
        options=["Live / Latest Session", "Historical Replay"],
        default="Live / Latest Session",
        key="isv2_run_mode",
    ) or "Live / Latest Session"

    default_replay_day = get_previous_trading_day(now_ist.date())
    if run_mode == "Historical Replay":
        target_day = st.date_input(
            "Replay trading date",
            value=default_replay_day,
            max_value=now_ist.date(),
            key="isv2_replay_date",
        )
        cutoff_time = st.time_input(
            "Replay cutoff time (IST)",
            value=time(10, 15),
            step=timedelta(minutes=5),
            key="isv2_replay_cutoff",
        )
    else:
        target_day = None
        cutoff_time = None

    universe_mode = st.selectbox(
        "Candidate pool",
        options=["NSE Movers & Volume Shockers", "NSE F&O Universe", "Custom Ticker List"],
        index=0,
        key="isv2_universe_mode",
    )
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
        st.markdown(
            f"**IST Session State:** `{session_info.state}` · {freeze_badge} · {session_info.note}"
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
    active_provider = _resolve_selected_provider(data_source)
    custom_list = (
        [x.strip().upper() for x in custom_tickers_raw.split(",") if x.strip()]
        if universe_mode == "Custom Ticker List"
        else None
    )
    manual_cats = _parse_manual_catalysts(st.session_state.isv2_manual_catalysts_df)
    up_tok = str(st.session_state.get("upstox_access_token") or "").strip() if data_source == "Upstox v3" else ""

    with st.spinner("Fetching NSE feeds, macro cues, 20D ATR/ADV baselines, and intraday bars..."):
        bundle_inputs = screener_feeds.collect_live_screener_inputs(
            target_day=target_day,
            cutoff_time=cutoff_time,
            provider=active_provider,
            universe_mode=universe_mode,
            custom_tickers=custom_list,
            manual_catalysts=manual_cats,
            upstox_access_token=up_tok,
            max_candidates=int(max_candidates),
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
        trades_df, events_df = screener_paper.evaluate_and_record_paper_watchlist(
            payload=screener_out["payload"],
            intra_bundles=bundle_inputs["intra_bundles"],
            target_day=bundle_inputs["target_day"],
            cutoff_time=bundle_inputs["cutoff_time"],
            log_dir=screener_paper.DEFAULT_PAPER_DIR,
        )
        st.session_state.isv2_result = screener_out
        st.session_state.isv2_feed_meta = {
            "target_day": bundle_inputs["target_day"].isoformat(),
            "cutoff_time": bundle_inputs["cutoff_time"].strftime("%H:%M"),
            "is_replay": bundle_inputs["is_replay"],
            "intra_interval": bundle_inputs["intra_interval"],
            "feed_warnings": bundle_inputs["feed_warnings"],
        }
        st.session_state.isv2_paper_trades = trades_df
        st.session_state.isv2_paper_events = events_df

res = st.session_state.isv2_result
meta_info = st.session_state.isv2_feed_meta

if res is None:
    st.info(
        "Click **Run screener** above to execute Stages 1–5 on live NSE/Yahoo/broker data or switch to **Historical Replay** in the sidebar to back-check any recent trading session."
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
        trades_df = st.session_state.isv2_paper_trades
        if trades_df is None:
            trades_df = screener_paper.load_paper_trades(screener_paper.DEFAULT_PAPER_DIR)
        events_df = st.session_state.isv2_paper_events
        if events_df is None:
            events_df = screener_paper.load_paper_events(screener_paper.DEFAULT_PAPER_DIR)

        p_col1, p_col2, p_col3, p_col4 = st.columns(4)
        total_net = float(pd.to_numeric(trades_df["Net_PnL_INR"], errors="coerce").fillna(0).sum()) if not trades_df.empty else 0.0
        open_cnt = int((trades_df["Status"] == "OPEN").sum()) if not trades_df.empty else 0
        closed_cnt = int((trades_df["Status"] == "CLOSED").sum()) if not trades_df.empty else 0
        p_col1.metric("Paper net P&L", f"₹{total_net:,.2f}", border=True)
        p_col2.metric("Open positions", open_cnt, border=True)
        p_col3.metric("Closed positions", closed_cnt, border=True)
        with p_col4:
            if st.button("Clear paper logs", icon=":material/delete:", width="stretch", key="isv2_clear_paper"):
                screener_paper.clear_paper_logs(screener_paper.DEFAULT_PAPER_DIR)
                st.session_state.isv2_paper_trades = screener_paper.load_paper_trades(screener_paper.DEFAULT_PAPER_DIR)
                st.session_state.isv2_paper_events = screener_paper.load_paper_events(screener_paper.DEFAULT_PAPER_DIR)
                st.rerun()

        st.subheader("Simulated MIS positions (09:35–15:20 IST)")
        st.dataframe(trades_df, hide_index=True)
        with st.expander("Paper execution event log", expanded=False):
            st.dataframe(events_df, hide_index=True)

    with tab_macro:
        with st.container(horizontal=True):
            st.metric("S&P 500", f"{macro['sp500_chg_pct']:+.2f}%" if macro["sp500_chg_pct"] is not None else "N/A", border=True)
            st.metric("Nasdaq", f"{macro['nasdaq_chg_pct']:+.2f}%" if macro["nasdaq_chg_pct"] is not None else "N/A", border=True)
            st.metric("GIFT Nifty", f"{macro['gift_nifty_chg_pct']:+.2f}%" if macro["gift_nifty_chg_pct"] is not None else "N/A", border=True)
            st.metric("Brent Crude", f"{macro['brent_crude_chg_pct']:+.2f}%" if macro["brent_crude_chg_pct"] is not None else "N/A", border=True)
            st.metric("USD/INR", f"{macro['usdinr_chg_pct']:+.2f}%" if macro["usdinr_chg_pct"] is not None else "N/A", border=True)
        if macro.get("notes"):
            st.caption("Macro inputs: " + " | ".join(macro["notes"]))
