"""
Mode A — Deep Single-Symbol Opening Range Breakout (ORB) Backtester Page.
Backtests 60m Breakout, 30m Retest, and 5m Reversal setups on 1m candle closes with 15:29 IST EOD exit
for NIFTY 50 (pre-bundled 2022-2026 Parquet + incremental Upstox v3 updates) or any NSE F&O stock.
"""

from __future__ import annotations

from datetime import date, datetime
import hashlib
import altair as alt
import pandas as pd
import streamlit as st

from core.holidays import IST, get_holidays
from core.orb_backtest import (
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
    compare_orb_variants,
    run_orb_backtest,
)
from core.orb_data import (
    NIFTY_SYMBOL,
    UPSTOX_MIN_1M_DATE,
    load_symbol_1m_dataset,
    read_uploaded_ohlcv_bytes,
)

_CUTOFF_OPTIONS: dict[str, int | None] = {
    "10:30 AM": 10 * 60 + 30,
    "11:00 AM": 11 * 60,
    "11:30 AM": 11 * 60 + 30,
    "12:00 PM (Default)": 12 * 60,
    "01:00 PM": 13 * 60,
    "02:00 PM": 14 * 60,
    "No Cutoff (Until EOD)": None,
}

_RANGE_OP_LABELS = {
    "All (No filter)": RANGE_ALL,
    "Greater than (>)": RANGE_GT,
    "At most (<=)": RANGE_LTE,
}

_EXIT_OPTIONS = {
    "03:15 PM": 15 * 60 + 15,
    "03:20 PM": 15 * 60 + 20,
    "03:25 PM": 15 * 60 + 25,
    "03:29 PM (Default)": 15 * 60 + 29,
}

_SL_MODE_LABELS = {
    "Opposite ORB Boundary (1m Close)": SL_OPPOSITE_BOUNDARY,
    "Opening Range Midpoint (1m Close)": SL_RANGE_MIDPOINT,
    "Fixed % Stop Loss (1m Close)": SL_FIXED_PCT,
}


@st.cache_data(ttl="6h", max_entries=8, show_spinner=False)
def _cached_load_orb_data(
    symbol: str,
    start_iso: str,
    end_iso: str,
    access_token: str,
    uploaded_bytes: bytes | None,
    uploaded_name: str,
    use_bundled_nifty: bool,
) -> tuple[pd.DataFrame, dict]:
    uploaded_df = None
    if uploaded_bytes:
        uploaded_df = read_uploaded_ohlcv_bytes(uploaded_bytes, uploaded_name or "uploaded.csv")
    return load_symbol_1m_dataset(
        symbol=symbol,
        start_date=date.fromisoformat(start_iso),
        end_date=date.fromisoformat(end_iso),
        access_token=access_token,
        uploaded_df=uploaded_df,
        use_bundled_nifty=use_bundled_nifty,
    )


@st.cache_data(ttl="1h", max_entries=16, show_spinner=False)
def _cached_orb_comparisons(
    symbol: str,
    start_iso: str,
    end_iso: str,
    n_rows: int,
    cfg: OrbConfig,
    holidays_frozen: tuple[date, ...],
    regime_threshold_pct: float,
    _df_ref: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    return compare_orb_variants(
        _df_ref,
        config=cfg,
        holidays_set=set(holidays_frozen),
        regime_threshold_pct=float(regime_threshold_pct),
    )


def _style_matrix_cell(val: object) -> str:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return ""
    if num > 0:
        return "background-color: rgba(16, 185, 129, 0.22); color: #10b981; font-weight: 600;"
    if num < 0:
        return "background-color: rgba(239, 68, 68, 0.22); color: #ef4444; font-weight: 600;"
    return ""


_KPI_COLUMN_CONFIG = {
    "Trades": st.column_config.NumberColumn("Trades", format="%d"),
    "Trigger_%": st.column_config.NumberColumn("Trigger %", format="%.1f%%"),
    "Win_Rate_%": st.column_config.NumberColumn("Win Rate", format="%.2f%%"),
    "Profit_Factor": st.column_config.NumberColumn("Profit Factor", format="%.2f"),
    "Expectancy_%": st.column_config.NumberColumn("Expectancy", format="%.4f%%"),
    "Total_Net_Pts": st.column_config.NumberColumn("Net Pts", format="%.2f"),
    "Simple_Ret_%": st.column_config.NumberColumn("Simple Ret", format="%.2f%%"),
    "Compounded_Ret_%": st.column_config.NumberColumn("Compounded", format="%.2f%%"),
    "Max_DD_%": st.column_config.NumberColumn("Max DD", format="%.2f%%"),
    "Avg_Win_%": st.column_config.NumberColumn("Avg Win", format="%.4f%%"),
    "Avg_Loss_%": st.column_config.NumberColumn("Avg Loss", format="%.4f%%"),
    "Best_%": st.column_config.NumberColumn("Best", format="%.2f%%"),
    "Worst_%": st.column_config.NumberColumn("Worst", format="%.2f%%"),
    "Sharpe": st.column_config.NumberColumn("Sharpe", format="%.2f"),
    "Year": st.column_config.NumberColumn("Year", format="%d"),
    "DTE": st.column_config.NumberColumn("DTE", format="%d"),
}

st.title(":material/analytics: ORB strategy backtester (Mode A)")
st.caption(
    "Backtests the 60m Breakout, 30m Retest, and 5m Reversal setups on 1-minute candle closes "
    "with EOD exit at 15:29 IST across NIFTY 50 or individual NSE F&O stocks."
)

today_ist = datetime.now(IST).date()
default_stock_start = max(UPSTOX_MIN_1M_DATE, date(today_ist.year - 2, today_ist.month, 1))
active_universe = st.session_state.get("universe_symbols") or ["RELIANCE.NS", "HDFCBANK.NS", "INFY.NS", "SBIN.NS", "TCS.NS"]
stock_options = [s.removesuffix(".NS") for s in active_universe]

with st.sidebar:
    st.caption("**1. Instrument & History Window**")
    instrument_mode = st.segmented_control(
        "Instrument type",
        options=["NIFTY 50 Index", "NSE F&O Stock"],
        default="NIFTY 50 Index",
        selection_mode="single",
        key="orb_instrument_mode",
    )
    is_nifty_mode = instrument_mode != "NSE F&O Stock"

    if is_nifty_mode:
        selected_symbol = NIFTY_SYMBOL
        default_start = date(2022, 1, 3)
        use_bundled = True
    else:
        stock_pick = st.selectbox(
            "Select NSE F&O Stock",
            options=stock_options,
            index=stock_options.index("RELIANCE") if "RELIANCE" in stock_options else 0,
            key="orb_stock_symbol",
            help="Fetches 1m history from Upstox v3 (~Jan 2022 onward, 1 month per request).",
        )
        selected_symbol = f"{stock_pick}.NS"
        default_start = default_stock_start
        use_bundled = False

    col_d1, col_d2 = st.columns(2)
    with col_d1:
        start_date = st.date_input(
            "Start date",
            value=default_start,
            min_value=date(2020, 1, 1),
            max_value=today_ist,
            key=f"orb_start_{'idx' if is_nifty_mode else 'stk'}",
        )
    with col_d2:
        end_date = st.date_input(
            "End date",
            value=today_ist,
            min_value=date(2020, 1, 1),
            max_value=today_ist,
            key="orb_end_date",
        )

    with st.expander("Optional: Upload 2020–2021 / custom 1m data", expanded=False):
        st.caption(
            "Upstox v3 starts Jan 2022. Upload CSV or Parquet (`timestamp`/`datetime` + `OHLC`) "
            "to include 2020–2021 sessions (~1,668 total) or custom history."
        )
        uploaded_file = st.file_uploader(
            "1-minute OHLC CSV / Parquet",
            type=["csv", "parquet"],
            key="orb_uploaded_file",
        )

    st.divider()
    st.caption("**2. ORB Setups & Customization**")
    active_setup_groups = st.multiselect(
        "Active ORB setups",
        options=["Breakout", "Retest", "Reversal"],
        default=["Breakout", "Retest", "Reversal"],
        key="orb_setups",
    )
    default_range_pct = 0.5 if is_nifty_mode else 1.2
    sfx = "idx" if is_nifty_mode else "stk"
    custom_specs: list[SetupSpec] = []

    if "Breakout" in active_setup_groups:
        with st.expander("1. Breakout setup rules", expanded=False):
            bo_or_mins = int(
                st.selectbox(
                    "Breakout OR window (mins)",
                    options=[5, 10, 15, 30, 45, 60, 90],
                    index=5,
                    key="orb_bo_or_mins",
                )
            )
            bo_op_label = st.selectbox(
                "Breakout range filter",
                options=["Greater than (>)", "At most (<=)", "All (No filter)"],
                index=0,
                key="orb_bo_range_op",
            )
            bo_op = _RANGE_OP_LABELS[bo_op_label]
            bo_thr = (
                float(
                    st.number_input(
                        "Breakout range threshold (%)",
                        min_value=0.0,
                        max_value=10.0,
                        value=default_range_pct,
                        step=0.05,
                        key=f"orb_bo_min_{sfx}",
                    )
                )
                if bo_op != RANGE_ALL
                else default_range_pct
            )
            bo_cutoff_lbl = st.selectbox(
                "Breakout entry cutoff",
                options=list(_CUTOFF_OPTIONS.keys()),
                index=3,
                key="orb_bo_cutoff",
            )
            custom_specs.append(
                SetupSpec(
                    name=f"{bo_or_mins}m Breakout",
                    mechanism=MECH_BREAKOUT,
                    or_minutes=bo_or_mins,
                    range_op=bo_op,
                    range_threshold_pct=bo_thr,
                    cutoff_minute=_CUTOFF_OPTIONS[bo_cutoff_lbl],
                )
            )

    if "Retest" in active_setup_groups:
        with st.expander("2. Retest setup rules", expanded=False):
            ret_or_mins = int(
                st.selectbox(
                    "Retest OR window (mins)",
                    options=[5, 10, 15, 30, 45, 60, 90],
                    index=3,
                    key="orb_ret_or_mins",
                )
            )
            ret_op_label = st.selectbox(
                "Retest range filter",
                options=["At most (<=)", "Greater than (>)", "All (No filter)"],
                index=0,
                key="orb_ret_range_op",
            )
            ret_op = _RANGE_OP_LABELS[ret_op_label]
            ret_thr = (
                float(
                    st.number_input(
                        "Retest range threshold (%)",
                        min_value=0.05,
                        max_value=10.0,
                        value=default_range_pct,
                        step=0.05,
                        key=f"orb_ret_max_{sfx}",
                    )
                )
                if ret_op != RANGE_ALL
                else default_range_pct
            )
            ret_window_mins = int(
                st.slider(
                    "Retest window (minutes)",
                    min_value=15,
                    max_value=240,
                    value=60,
                    step=5,
                    help="Max minutes after initial breakout for pullback inside range + 2nd breakout.",
                    key="orb_retest_win",
                )
            )
            ret_cutoff_lbl = st.selectbox(
                "Retest entry cutoff",
                options=list(_CUTOFF_OPTIONS.keys()),
                index=6,
                key="orb_ret_cutoff",
            )
            custom_specs.append(
                SetupSpec(
                    name=f"{ret_or_mins}m Retest",
                    mechanism=MECH_RETEST,
                    or_minutes=ret_or_mins,
                    range_op=ret_op,
                    range_threshold_pct=ret_thr,
                    cutoff_minute=_CUTOFF_OPTIONS[ret_cutoff_lbl],
                    retest_window_mins=ret_window_mins,
                )
            )

    if "Reversal" in active_setup_groups:
        with st.expander("3. Reversal setup rules", expanded=False):
            rev_or_mins = int(
                st.selectbox(
                    "Reversal OR window (mins)",
                    options=[5, 10, 15, 30, 45, 60],
                    index=0,
                    key="orb_rev_or_mins",
                )
            )
            rev_op_label = st.selectbox(
                "Reversal range filter",
                options=["All (No filter)", "At most (<=)", "Greater than (>)"],
                index=0,
                key="orb_rev_range_op",
            )
            rev_op = _RANGE_OP_LABELS[rev_op_label]
            rev_thr = (
                float(
                    st.number_input(
                        "Reversal range threshold (%)",
                        min_value=0.05,
                        max_value=10.0,
                        value=default_range_pct,
                        step=0.05,
                        key=f"orb_rev_thr_{sfx}",
                    )
                )
                if rev_op != RANGE_ALL
                else default_range_pct
            )
            rev_cutoff_lbl = st.selectbox(
                "Reversal entry cutoff",
                options=list(_CUTOFF_OPTIONS.keys()),
                index=3,
                key="orb_rev_cutoff",
            )
            custom_specs.append(
                SetupSpec(
                    name=f"{rev_or_mins}m Reversal",
                    mechanism=MECH_REVERSAL,
                    or_minutes=rev_or_mins,
                    range_op=rev_op,
                    range_threshold_pct=rev_thr,
                    cutoff_minute=_CUTOFF_OPTIONS[rev_cutoff_lbl],
                )
            )

    allow_dirs = st.pills(
        "Trade direction",
        options=["Long", "Short"],
        default=["Long", "Short"],
        selection_mode="multi",
        key="orb_dirs",
    )

    st.divider()
    st.caption("**3. Exit, DTE & Execution Costs**")
    sl_label = st.selectbox(
        "Stop-loss rule (1m close)",
        options=list(_SL_MODE_LABELS.keys()),
        index=0,
        key="orb_sl_mode",
    )
    sl_mode = _SL_MODE_LABELS[sl_label]
    fixed_sl_pct = 0.5
    if sl_mode == SL_FIXED_PCT:
        fixed_sl_pct = st.number_input(
            "Fixed stop-loss (%)",
            min_value=0.05,
            max_value=5.0,
            value=0.5,
            step=0.05,
            key="orb_fixed_sl_pct",
        )
    exit_label = st.selectbox(
        "EOD exit bar (IST)",
        options=list(_EXIT_OPTIONS.keys()),
        index=3,
        key="orb_exit_time",
    )
    exit_minute = _EXIT_OPTIONS[exit_label]
    cost_bps = st.number_input(
        "Round-trip cost + slippage (bps)",
        min_value=0.0,
        max_value=100.0,
        value=0.0 if is_nifty_mode else 4.0,
        step=0.5,
        help="1 bps = 0.01%. Subtracted from each trade's Net_Pct and Net_Points.",
        key=f"orb_cost_bps_{'idx' if is_nifty_mode else 'stk'}",
    )
    exclude_dtes = st.pills(
        "Exclude DTE (trading days to expiry)",
        options=[0, 1, 2, 3, 4],
        format_func=lambda d: "0 DTE (Expiry)" if d == 0 else f"{d} DTE",
        default=[],
        selection_mode="multi",
        help="Optional DTE exclusion filter (e.g., toggle '2 DTE' to avoid the weak 2-days-to-expiry window).",
        key="orb_exclude_dtes",
    )

if start_date > end_date:
    st.error("Start date must be on or before End date.")
    st.stop()

if not custom_specs:
    st.info("Select at least one setup in the sidebar to run the backtest.")
    st.stop()

if not allow_dirs:
    st.info("Select at least one trade direction (`Long` or `Short`) in the sidebar.")
    st.stop()

up_tok = str(st.session_state.get("upstox_access_token", "") or "").strip()
uploaded_bytes = uploaded_file.getvalue() if uploaded_file is not None else None
uploaded_name = uploaded_file.name if uploaded_file is not None else ""

data_slot = st.container()
with data_slot.skeleton():
    ohlcv_df, data_meta = _cached_load_orb_data(
        symbol=selected_symbol,
        start_iso=start_date.isoformat(),
        end_iso=end_date.isoformat(),
        access_token=up_tok,
        uploaded_bytes=uploaded_bytes,
        uploaded_name=uploaded_name,
        use_bundled_nifty=use_bundled,
    )

if data_meta.get("error"):
    st.warning(f"Data notice: {data_meta['error']}")
if data_meta.get("pre_2022_note"):
    st.info(
        "Upstox v3 1-minute history starts on **2022-01-01**. "
        "To include **2020–2021** sessions, upload a historical CSV/Parquet in the sidebar."
    )

if ohlcv_df.empty:
    st.warning(f"No 1-minute candles found for **{selected_symbol}** between {start_date} and {end_date}.")
    st.stop()

holidays_set = get_holidays(background_refresh=True)
cfg = OrbConfig(
    setups=tuple(s.name for s in custom_specs),
    exit_minute=int(exit_minute),
    sl_mode=sl_mode,
    fixed_sl_pct=float(fixed_sl_pct),
    cost_bps_roundtrip=float(cost_bps),
    allow_directions=tuple(allow_dirs),
    exclude_dtes=tuple(sorted(exclude_dtes)),
    is_index=is_nifty_mode,
    setup_specs=tuple(custom_specs),
)

trades_df, summary = run_orb_backtest(ohlcv_df, config=cfg, holidays_set=holidays_set)
ov = summary["overall"]

src_parts = " + ".join(data_meta.get("source_parts") or ["Loaded"])
dte_scope = "Weekly expiry (Thu -> Tue Sep 2025)" if is_nifty_mode else "Monthly F&O expiry"
data_slot.success(
    f"**{selected_symbol}** · **{summary['eligible_sessions']:,}** sessions evaluated "
    f"({ohlcv_df['date'].iloc[0]} to {ohlcv_df['date'].iloc[-1]}, **{len(ohlcv_df):,}** 1m bars) · "
    f"Source: {src_parts} · Expiry model: {dte_scope}"
)

with st.container(horizontal=True):
    st.metric("Trades", f"{ov['Trades']:,}", f"{ov['Trigger_%']:.1f}% of sessions", border=True)
    st.metric("Win rate", f"{ov['Win_Rate_%']:.2f}%", f"Avg {ov['Expectancy_%']:+.3f}%/trade", border=True)
    st.metric("Profit factor", f"{ov['Profit_Factor']:.2f}", f"Sharpe {ov['Sharpe']:.2f}", border=True)
    st.metric(
        "Compounded return",
        f"{ov['Compounded_Ret_%']:+.2f}%",
        f"{ov['Total_Net_Pts']:+,.1f} pts · Simple {ov['Simple_Ret_%']:+.2f}%",
        border=True,
    )
    st.metric(
        "Max drawdown",
        f"-{ov['Max_DD_%']:.2f}%",
        f"Best {ov['Best_%']:+.2f}% / Worst {ov['Worst_%']:+.2f}%",
        border=True,
    )

tab_eq, tab_cmp, tab_dte, tab_year, tab_log = st.tabs(
    [
        ":material/show_chart: Equity & setups",
        ":material/compare: <=0.5% vs >0.5% & timings",
        ":material/event: Expiry & DTE",
        ":material/calendar_month: Yearly & direction",
        ":material/table_view: Trade log",
    ]
)

with tab_eq:
    if trades_df.empty:
        st.warning("No trades triggered under the current filter combination.")
    else:
        eq_df = summary["equity_curve"].copy()
        if not eq_df.empty:
            eq_df["Date"] = pd.to_datetime(eq_df["Date"])
            series_cols = [c for c in eq_df.columns if c != "Date"]
            eq_long = eq_df.melt(id_vars="Date", value_vars=series_cols, var_name="Series", value_name="Return_%")
            chart = (
                alt.Chart(eq_long)
                .mark_line(strokeWidth=2)
                .encode(
                    x=alt.X("Date:T", title="Session Date"),
                    y=alt.Y("Return_%:Q", title="Compounded Return (%)"),
                    color=alt.Color("Series:N", title="Portfolio / Setup"),
                    tooltip=[
                        alt.Tooltip("Date:T", format="%Y-%m-%d"),
                        alt.Tooltip("Series:N"),
                        alt.Tooltip("Return_%:Q", format=".2f", title="Return %"),
                    ],
                )
                .properties(height=360)
                .interactive()
            )
            st.altair_chart(chart)

        st.subheader("Performance by setup")
        st.dataframe(
            summary["by_setup"],
            column_config=_KPI_COLUMN_CONFIG,
            hide_index=True,
            key="orb_setup_table",
        )

with tab_cmp:
    cmp_thr = float(
        st.number_input(
            "Comparison range threshold (%) for Narrow (<=) vs Wide (>)",
            min_value=0.05,
            max_value=10.0,
            value=default_range_pct,
            step=0.05,
            key=f"orb_cmp_thr_{sfx}",
            help="Evaluates every active setup across <= threshold%, > threshold%, and All (unfiltered) side-by-side.",
        )
    )
    cmp_results = _cached_orb_comparisons(
        symbol=selected_symbol,
        start_iso=start_date.isoformat(),
        end_iso=end_date.isoformat(),
        n_rows=len(ohlcv_df),
        cfg=cfg,
        holidays_frozen=tuple(sorted(holidays_set)),
        regime_threshold_pct=cmp_thr,
        _df_ref=ohlcv_df,
    )

    st.subheader(f"Opening range filter comparison: <= {cmp_thr:.2f}% vs > {cmp_thr:.2f}%")
    reg_df = cmp_results["range_regimes"]
    if not reg_df.empty:
        reg_chart = (
            alt.Chart(reg_df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Range_Filter:N", sort=None, title="Opening Range Filter"),
                y=alt.Y("Compounded_Ret_%:Q", title="Compounded Return (%)"),
                color=alt.condition(
                    alt.datum["Compounded_Ret_%"] >= 0,
                    alt.value("#10b981"),
                    alt.value("#ef4444"),
                ),
                column=alt.Column("Setup:N", title=None),
                tooltip=["Setup", "Range_Filter", "Trades", "Trigger_%", "Win_Rate_%", "Profit_Factor", "Compounded_Ret_%", "Max_DD_%", "Sharpe"],
            )
            .properties(height=240, width=220)
        )
        st.altair_chart(reg_chart, width="content")
        st.dataframe(
            reg_df,
            column_config=_KPI_COLUMN_CONFIG,
            hide_index=True,
            key="orb_cmp_range_table",
        )

    st.divider()
    st.subheader("Entry cutoff timing comparison")
    cut_df = cmp_results["cutoff_timings"]
    if not cut_df.empty:
        cut_sorted = cut_df.sort_values(["Setup", "_sort_min"]).reset_index(drop=True)
        cut_order = list(dict.fromkeys(cut_sorted["Cutoff"].tolist()))
        cut_chart = (
            alt.Chart(cut_sorted)
            .mark_line(point=True, strokeWidth=2)
            .encode(
                x=alt.X("Cutoff:N", sort=cut_order, title="Latest Allowed Entry Time"),
                y=alt.Y("Compounded_Ret_%:Q", title="Compounded Return (%)"),
                color=alt.Color("Setup:N", title="Setup"),
                tooltip=["Setup", "Cutoff", "Trades", "Win_Rate_%", "Profit_Factor", "Compounded_Ret_%", "Max_DD_%"],
            )
            .properties(height=300)
        )
        st.altair_chart(cut_chart)
        st.dataframe(
            cut_sorted.drop(columns=["_sort_min"]),
            column_config=_KPI_COLUMN_CONFIG,
            hide_index=True,
            key="orb_cmp_cutoff_table",
        )

    st.divider()
    col_or, col_rw = st.columns(2)
    with col_or:
        st.subheader("Opening range duration (5m to 60m)")
        or_df = cmp_results["or_durations"]
        if not or_df.empty:
            or_sorted = or_df.sort_values(["Setup", "OR_Minutes"]).reset_index(drop=True)
            or_order = [f"{m}m OR" for m in sorted(or_sorted["OR_Minutes"].unique())]
            or_chart = (
                alt.Chart(or_sorted)
                .mark_line(point=True, strokeWidth=2)
                .encode(
                    x=alt.X("OR_Window:N", sort=or_order, title="Opening Range Window"),
                    y=alt.Y("Compounded_Ret_%:Q", title="Compounded Return (%)"),
                    color=alt.Color("Setup:N", title="Setup"),
                    tooltip=["Setup", "OR_Window", "Trades", "Win_Rate_%", "Profit_Factor", "Compounded_Ret_%"],
                )
                .properties(height=260)
            )
            st.altair_chart(or_chart)
            st.dataframe(
                or_sorted.drop(columns=["OR_Minutes"]),
                column_config=_KPI_COLUMN_CONFIG,
                hide_index=True,
                key="orb_cmp_or_table",
            )

    with col_rw:
        st.subheader("Retest window duration")
        rw_df = cmp_results["retest_windows"]
        if not rw_df.empty:
            rw_sorted = rw_df.sort_values(["Setup", "Window_Mins"]).reset_index(drop=True)
            rw_order = [f"Within {m}m" for m in sorted(rw_sorted["Window_Mins"].unique())]
            rw_chart = (
                alt.Chart(rw_sorted)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Retest_Window:N", sort=rw_order, title="Retest Window"),
                    y=alt.Y("Compounded_Ret_%:Q", title="Compounded Return (%)"),
                    color=alt.condition(
                        alt.datum["Compounded_Ret_%"] >= 0,
                        alt.value("#10b981"),
                        alt.value("#ef4444"),
                    ),
                    tooltip=["Setup", "Retest_Window", "Trades", "Win_Rate_%", "Profit_Factor", "Compounded_Ret_%"],
                )
                .properties(height=260)
            )
            st.altair_chart(rw_chart)
            st.dataframe(
                rw_sorted.drop(columns=["Window_Mins"]),
                column_config=_KPI_COLUMN_CONFIG,
                hide_index=True,
                key="orb_cmp_rw_table",
            )
        else:
            st.info("Enable **Retest** in the sidebar to compare Retest timing windows (`30m`–`120m`).")

with tab_dte:
    if trades_df.empty:
        st.info("No trades triggered under the current settings.")
    else:
        by_dte = summary["by_dte"]
        if not by_dte.empty:
            dte_chart = (
                alt.Chart(by_dte)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Label:N", sort=None, title="Days to Expiry"),
                    y=alt.Y("Compounded_Ret_%:Q", title="Compounded Return (%)"),
                    color=alt.condition(
                        alt.datum["Compounded_Ret_%"] >= 0,
                        alt.value("#10b981"),
                        alt.value("#ef4444"),
                    ),
                    tooltip=["Label", "Trades", "Win_Rate_%", "Profit_Factor", "Compounded_Ret_%", "Max_DD_%"],
                )
                .properties(height=300)
            )
            st.altair_chart(dte_chart)

        st.subheader("Breakdown by days to expiry (DTE)")
        st.dataframe(
            by_dte,
            column_config=_KPI_COLUMN_CONFIG,
            hide_index=True,
            key="orb_dte_table",
        )

        matrix = summary["setup_dte_matrix"]
        if not matrix.empty:
            st.subheader("Setup x DTE cumulative net return (%)")
            matrix_disp = matrix.copy()
            matrix_disp.columns = [f"{int(c)} DTE" for c in matrix_disp.columns]
            dte_col_cfg = {
                c: st.column_config.NumberColumn(c, format="%.2f%%")
                for c in matrix_disp.columns
            }
            styled_matrix = matrix_disp.style.map(_style_matrix_cell)
            st.dataframe(styled_matrix, column_config=dte_col_cfg, key="orb_dte_matrix")

with tab_year:
    if trades_df.empty:
        st.info("No trades triggered under the current settings.")
    else:
        by_year = summary["by_year"]
        if not by_year.empty:
            yr_chart = (
                alt.Chart(by_year)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Year:O", title="Calendar Year"),
                    y=alt.Y("Compounded_Ret_%:Q", title="Compounded Return (%)"),
                    color=alt.condition(
                        alt.datum["Compounded_Ret_%"] >= 0,
                        alt.value("#10b981"),
                        alt.value("#ef4444"),
                    ),
                    tooltip=["Year", "Trades", "Win_Rate_%", "Profit_Factor", "Compounded_Ret_%", "Max_DD_%"],
                )
                .properties(height=280)
            )
            st.altair_chart(yr_chart)

        col_yr, col_dir = st.columns([1.6, 1.0])
        with col_yr:
            st.subheader("By year")
            st.dataframe(
                by_year,
                column_config=_KPI_COLUMN_CONFIG,
                hide_index=True,
                key="orb_year_table",
            )
        with col_dir:
            st.subheader("By direction")
            st.dataframe(
                summary["by_direction"],
                column_config=_KPI_COLUMN_CONFIG,
                hide_index=True,
                key="orb_dir_table",
            )

with tab_log:
    if trades_df.empty:
        st.info("No trades triggered under the current settings.")
    else:
        setup_opts = list(trades_df["Setup"].unique())
        dir_opts = list(trades_df["Direction"].unique())
        exit_opts = list(trades_df["Exit_Reason"].unique())
        for ss_key, opts in (
            ("orb_log_setup", setup_opts),
            ("orb_log_dir", dir_opts),
            ("orb_log_exit", exit_opts),
        ):
            prev = st.session_state.get(ss_key)
            if prev is None or any(v not in opts for v in prev):
                st.session_state[ss_key] = list(opts)

        col_f1, col_f2, col_f3, col_dl = st.columns([1.4, 1.1, 1.1, 0.9], vertical_alignment="bottom")
        with col_f1:
            log_setup = st.multiselect(
                "Filter setup",
                options=setup_opts,
                key="orb_log_setup",
            )
        with col_f2:
            log_dir = st.multiselect(
                "Filter direction",
                options=dir_opts,
                key="orb_log_dir",
            )
        with col_f3:
            log_exit = st.multiselect(
                "Filter exit",
                options=exit_opts,
                key="orb_log_exit",
            )

        filtered_trades = trades_df[
            trades_df["Setup"].isin(log_setup)
            & trades_df["Direction"].isin(log_dir)
            & trades_df["Exit_Reason"].isin(log_exit)
        ].sort_values(["Date", "Entry_Time"], ascending=[False, False]).reset_index(drop=True)

        with col_dl:
            csv_bytes = filtered_trades.to_csv(index=False).encode("utf-8") if not filtered_trades.empty else b""
            st.download_button(
                "Download CSV",
                icon=":material/download:",
                data=csv_bytes,
                file_name=f"orb_backtest_{selected_symbol.replace(' ', '_')}_{start_date}_{end_date}.csv",
                mime="text/csv",
                disabled=filtered_trades.empty,
                on_click="ignore",
                width="stretch",
            )

        st.dataframe(
            filtered_trades,
            column_config={
                "OR_High": st.column_config.NumberColumn("OR High", format="%.2f"),
                "OR_Low": st.column_config.NumberColumn("OR Low", format="%.2f"),
                "OR_Pct": st.column_config.NumberColumn("OR %", format="%.3f%%"),
                "Entry_Price": st.column_config.NumberColumn("Entry", format="%.2f"),
                "SL_Level": st.column_config.NumberColumn("SL", format="%.2f"),
                "Exit_Price": st.column_config.NumberColumn("Exit", format="%.2f"),
                "Gross_Points": st.column_config.NumberColumn("Gross Pts", format="%.2f"),
                "Net_Points": st.column_config.NumberColumn("Net Pts", format="%.2f"),
                "Gross_Pct": st.column_config.NumberColumn("Gross %", format="%.4f%%"),
                "Net_Pct": st.column_config.NumberColumn("Net %", format="%.4f%%"),
            },
            hide_index=True,
            height=460,
            key="orb_trade_log_table",
        )
