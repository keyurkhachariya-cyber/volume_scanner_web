"""
Mode A — Decoupled Opening Range Breakout (ORB) Strategy Lab & Portfolio Builder Page.
Users can build, customize, and analyze ONE independent ORB strategy at a time in Strategy Lab,
save any number of variants (across NIFTY 50 or NSE F&O stocks) to their Portfolio Basket,
and combine them in Portfolio Builder with additive or normalized capital allocation.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
import json
from pathlib import Path
import re
import altair as alt
import pandas as pd
import streamlit as st

from core.holidays import IST, get_holidays, is_market_open, is_wss_active_window
from core.orb_backtest import (
    ALLOC_ADDITIVE,
    ALLOC_NORMALIZED,
    DEFAULT_EXIT_MINUTE,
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
    PortfolioEntry,
    SetupSpec,
    combine_strategy_runs,
    compare_orb_variants,
    run_orb_backtest,
    summarize_orb_trades,
)
from core.orb_data import (
    NIFTY_SYMBOL,
    UPSTOX_MIN_1M_DATE,
    load_symbol_1m_dataset,
    read_uploaded_ohlcv_bytes,
)
from core.orb_forward import (
    DEFAULT_FORWARD_DIR,
    EVENTS_FILENAME,
    SIGNALS_FILENAME,
    TRADES_FILENAME,
    clear_forward_logs,
    default_nifty_forward_recipes,
    evaluate_and_record_forward_session,
    import_forward_logs,
    load_forward_events,
    load_forward_signals,
    load_forward_trades,
    save_forward_config,
)
from providers.upstox.stream import get_upstox_stream_status

_CUTOFF_OPTIONS: dict[str, int | None] = {
    "10:30 AM": 10 * 60 + 30,
    "11:00 AM": 11 * 60,
    "11:30 AM": 11 * 60 + 30,
    "12:00 PM": 12 * 60,
    "01:00 PM": 13 * 60,
    "02:00 PM": 14 * 60,
    "No cutoff (15:29)": None,
}
_MINUTE_TO_CUTOFF_LABEL = {v: k for k, v in _CUTOFF_OPTIONS.items()}

_RANGE_OP_LABELS: dict[str, str] = {
    "All (No filter)": RANGE_ALL,
    "Greater than (>)": RANGE_GT,
    "At most (<=)": RANGE_LTE,
}
_OP_TO_RANGE_LABEL = {v: k for k, v in _RANGE_OP_LABELS.items()}

_MECH_LABELS: dict[str, str] = {
    "Breakout": MECH_BREAKOUT,
    "Retest": MECH_RETEST,
    "Reversal": MECH_REVERSAL,
}
_MECH_TO_LABEL = {v: k for k, v in _MECH_LABELS.items()}

_EXIT_OPTIONS: dict[str, int] = {
    "03:14 PM (Default)": 15 * 60 + 14,
    "03:15 PM": 15 * 60 + 15,
    "03:20 PM": 15 * 60 + 20,
    "03:25 PM": 15 * 60 + 25,
    "03:29 PM": 15 * 60 + 29,
}

_SL_MODE_LABELS: dict[str, str] = {
    "Opposite ORB Boundary (1m Close)": SL_OPPOSITE_BOUNDARY,
    "Opening Range Midpoint (1m Close)": SL_RANGE_MIDPOINT,
    "Fixed % Stop Loss (1m Close)": SL_FIXED_PCT,
}

_CMP_METRICS: dict[str, str] = {
    "Compounded_Ret_%": "Compounded Return (%)",
    "Profit_Factor": "Profit Factor",
    "Win_Rate_%": "Win Rate (%)",
    "Sharpe": "Annualized Sharpe",
    "Max_DD_%": "Max Drawdown (%)",
}

_COMPACT_KPI_COLS = [
    "Trades",
    "Trigger_%",
    "Win_Rate_%",
    "Profit_Factor",
    "Total_Net_Pts",
    "Compounded_Ret_%",
    "Max_DD_%",
    "Sharpe",
]

_KPI_COLUMN_CONFIG = {
    "Weight": st.column_config.NumberColumn("Weight", format="%.2f"),
    "Standalone_Ret_%": st.column_config.NumberColumn("Standalone %", format="%.2f%%"),
    "Trades": st.column_config.NumberColumn("Trades", format="%d"),
    "Trigger_%": st.column_config.NumberColumn("Trigger %", format="%.1f%%"),
    "Win_Rate_%": st.column_config.NumberColumn("Win Rate", format="%.2f%%"),
    "Profit_Factor": st.column_config.NumberColumn("Profit Factor", format="%.2f"),
    "Expectancy_%": st.column_config.NumberColumn("Expectancy", format="%.4f%%"),
    "Total_Net_Pts": st.column_config.NumberColumn("Net Pts", format="%.2f"),
    "Simple_Ret_%": st.column_config.NumberColumn("Simple Ret", format="%.2f%%"),
    "Compounded_Ret_%": st.column_config.NumberColumn("Return %", format="%.2f%%"),
    "Max_DD_%": st.column_config.NumberColumn("Max DD", format="%.2f%%"),
    "Avg_Win_%": st.column_config.NumberColumn("Avg Win", format="%.4f%%"),
    "Avg_Loss_%": st.column_config.NumberColumn("Avg Loss", format="%.4f%%"),
    "Best_%": st.column_config.NumberColumn("Best", format="%.2f%%"),
    "Worst_%": st.column_config.NumberColumn("Worst", format="%.2f%%"),
    "Sharpe": st.column_config.NumberColumn("Sharpe", format="%.2f"),
    "Year": st.column_config.NumberColumn("Year", format="%d"),
    "DTE": st.column_config.NumberColumn("DTE", format="%d"),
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


@st.cache_data(ttl="1h", max_entries=24, show_spinner=False)
def _cached_run_orb_backtest(
    symbol: str,
    start_iso: str,
    end_iso: str,
    n_rows: int,
    cfg: OrbConfig,
    holidays_frozen: tuple[date, ...],
    _df_ref: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    return run_orb_backtest(
        _df_ref,
        config=cfg,
        holidays_set=set(holidays_frozen),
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


def _style_corr_cell(val: object) -> str:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return ""
    if num >= 0.999:
        return "background-color: rgba(148, 163, 184, 0.18); font-weight: 600;"
    if num <= 0.15:
        return "background-color: rgba(16, 185, 129, 0.22); color: #10b981; font-weight: 600;"
    if num >= 0.55:
        return "background-color: rgba(245, 158, 11, 0.22); color: #f59e0b; font-weight: 600;"
    return ""


def _slug_id(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug or "strategy"


def _suggest_strategy_name(
    symbol: str,
    mech_label: str,
    or_mins: int,
    op_code: str,
    thr: float,
) -> str:
    short_sym = "NIFTY" if symbol == NIFTY_SYMBOL else symbol.removesuffix(".NS")
    if op_code == RANGE_GT:
        filt = f" (> {thr:.2f}%)"
    elif op_code == RANGE_LTE:
        filt = f" (<= {thr:.2f}%)"
    else:
        filt = " (All)"
    return f"{short_sym} · {or_mins}m {mech_label}{filt}"


def _format_rule_summary(
    mechanism: str,
    or_mins: int,
    op: str,
    thr: float,
    cutoff_lbl: str,
    retest_win: int = 60,
) -> str:
    if op == RANGE_GT:
        range_txt = f"range > {thr:.2f}%"
    elif op == RANGE_LTE:
        range_txt = f"range <= {thr:.2f}%"
    else:
        range_txt = "any OR width"
    cutoff_txt = "before EOD" if cutoff_lbl.startswith("No cutoff") else f"before {cutoff_lbl}"

    if mechanism == MECH_BREAKOUT:
        return f"Enter on 1m close outside the **{or_mins}m** opening range when **{range_txt}**, **{cutoff_txt}**."
    if mechanism == MECH_RETEST:
        return (
            f"Wait for 1st breakout of **{or_mins}m** range, pullback inside, then 2nd breakout within "
            f"**{retest_win}m** when **{range_txt}**, **{cutoff_txt}**."
        )
    return (
        f"Wait for initial breakout of **{or_mins}m** range to fail and close across opposite side "
        f"when **{range_txt}**, **{cutoff_txt}**."
    )


def _select_table_cols(df: pd.DataFrame, id_cols: list[str], show_full: bool) -> pd.DataFrame:
    if df.empty or show_full:
        return df
    keep = id_cols + [c for c in _COMPACT_KPI_COLS if c in df.columns]
    return df[keep]


def _default_video_portfolio(end_date: date) -> list[dict]:
    """Build the 3 classic decoupled NIFTY 50 video recipes as initial starter basket."""
    end_iso = end_date.isoformat()
    start_iso = date(2022, 1, 3).isoformat()
    common = {
        "include": True,
        "weight": 1.0,
        "symbol": NIFTY_SYMBOL,
        "is_nifty": True,
        "start_iso": start_iso,
        "end_iso": end_iso,
        "exit_minute": DEFAULT_EXIT_MINUTE,
        "sl_mode": SL_OPPOSITE_BOUNDARY,
        "fixed_sl_pct": 0.5,
        "cost_bps": 0.0,
        "allow_directions": ("Long", "Short"),
        "exclude_dtes": (),
    }
    return [
        {
            **common,
            "id": "nifty_60m_breakout",
            "label": "NIFTY · 60m Breakout (> 0.50%)",
            "spec": SetupSpec("60m Breakout", MECH_BREAKOUT, 60, RANGE_GT, 0.5, cutoff_minute=12 * 60),
        },
        {
            **common,
            "id": "nifty_30m_retest",
            "label": "NIFTY · 30m Retest (<= 0.50%)",
            "spec": SetupSpec("30m Retest", MECH_RETEST, 30, RANGE_LTE, 0.5, cutoff_minute=None, retest_window_mins=60),
        },
        {
            **common,
            "id": "nifty_5m_reversal",
            "label": "NIFTY · 5m Reversal (All)",
            "spec": SetupSpec("5m Reversal", MECH_REVERSAL, 5, RANGE_ALL, 0.5, cutoff_minute=12 * 60),
        },
    ]


def _init_all_defaults(today_ist: date, default_stock_start: date, stock_options: list[str]) -> None:
    """Seed sidebar, Strategy Lab, and Portfolio keys via setdefault (zero session-state warnings)."""
    default_stock = "RELIANCE" if "RELIANCE" in stock_options else (stock_options[0] if stock_options else "RELIANCE")
    defaults: dict[str, object] = {
        "orb_instrument_mode": "NIFTY 50 Index",
        "orb_stock_symbol": default_stock,
        "orb_start_idx": date(2022, 1, 3),
        "orb_start_stk": default_stock_start,
        "orb_end_date": today_ist,
        "orb_dirs": ["Long", "Short"],
        "orb_sl_mode": "Opposite ORB Boundary (1m Close)",
        "orb_fixed_sl_pct": 0.5,
        "orb_exit_time": "03:14 PM (Default)",
        "orb_cost_bps_idx": 0.0,
        "orb_cost_bps_stk": 4.0,
        "orb_exclude_dtes": [],
        "orb_workspace_mode": "Strategy Lab (Single)",
        "orb_lab_mech": "Breakout",
        "_orb_last_mech": "Breakout",
        "orb_lab_or_mins": 60,
        "orb_lab_range_op": "Greater than (>)",
        "orb_lab_cutoff": "12:00 PM",
        "orb_lab_retest_win": 60,
        "orb_lab_thr_idx": 0.5,
        "orb_lab_thr_stk": 1.2,
        "orb_lab_name": _suggest_strategy_name(NIFTY_SYMBOL, "Breakout", 60, RANGE_GT, 0.5),
        "orb_port_alloc": "Additive (each strategy 1x)",
        "orb_fwd_scope": "Active Portfolio Strategies",
        "orb_fwd_auto": False,
        "orb_fwd_use_ws": True,
        "orb_fwd_ws_sec": 1,
        "orb_fwd_interval_sec": 15,
        "orb_fwd_target_date": today_ist,
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)
    st.session_state.setdefault("orb_portfolio", _default_video_portfolio(today_ist))


def _apply_lab_template(mech_label: str, variant: str, symbol: str, default_range_pct: float, sfx: str) -> None:
    """Set Strategy Lab parameters for the chosen mechanism & preset cleanly before redraw."""
    thr = float(default_range_pct)
    if mech_label == "Retest":
        or_mins, def_op, def_cut = 30, "At most (<=)", "No cutoff (15:29)"
    elif mech_label == "Reversal":
        or_mins, def_op, def_cut = 5, "All (No filter)", "12:00 PM"
    else:
        or_mins, def_op, def_cut = 60, "Greater than (>)", "12:00 PM"

    if variant == "unfiltered":
        op_lbl = "All (No filter)"
        cut_lbl = "No cutoff (15:29)"
    elif variant == "morning":
        op_lbl = def_op
        cut_lbl = "11:30 AM"
    else:  # "default"
        op_lbl = def_op
        cut_lbl = def_cut

    st.session_state["orb_lab_mech"] = mech_label
    st.session_state["_orb_last_mech"] = mech_label
    st.session_state["orb_lab_or_mins"] = or_mins
    st.session_state["orb_lab_range_op"] = op_lbl
    st.session_state["orb_lab_cutoff"] = cut_lbl
    st.session_state["orb_lab_retest_win"] = 60
    st.session_state[f"orb_lab_thr_{sfx}"] = thr
    st.session_state["orb_lab_name"] = _suggest_strategy_name(
        symbol, mech_label, or_mins, _RANGE_OP_LABELS[op_lbl], thr
    )


def _on_lab_type_change(symbol: str, default_range_pct: float, sfx: str) -> None:
    chosen = st.session_state.get("orb_lab_mech")
    prev = st.session_state.get("_orb_last_mech") or "Breakout"
    if chosen is None:
        # Clicking active pill deselects in Streamlit: restore without wiping user edits
        st.session_state["orb_lab_mech"] = prev
        return
    if chosen != prev:
        _apply_lab_template(chosen, "default", symbol, default_range_pct, sfx)


def _apply_auto_name(symbol: str, mech_label: str, or_mins: int, op_code: str, thr_val: float) -> None:
    """Update orb_lab_name before widget instantiation on button click."""
    st.session_state["orb_lab_name"] = _suggest_strategy_name(symbol, mech_label, or_mins, op_code, thr_val)


def _save_current_strategy_to_portfolio(recipe: dict) -> None:
    """Save or update a decoupled strategy recipe inside st.session_state['orb_portfolio']."""
    basket: list[dict] = list(st.session_state.get("orb_portfolio") or [])
    idx = next((i for i, r in enumerate(basket) if r["id"] == recipe["id"]), None)
    if idx is not None:
        recipe["weight"] = basket[idx].get("weight", 1.0)
        recipe["include"] = True
        basket[idx] = recipe
        msg = f"Updated **{recipe['label']}** in Portfolio"
    else:
        basket.append(recipe)
        msg = f"Added **{recipe['label']}** to Portfolio ({len(basket)} saved)"
    st.session_state["orb_portfolio"] = basket
    st.session_state["_orb_toast_msg"] = msg


def _load_recipe_into_lab(recipe: dict, today_ist: date) -> None:
    """Populate Strategy Lab controls with an existing saved recipe for editing."""
    spec: SetupSpec = recipe["spec"]
    is_n = bool(recipe.get("is_nifty", True))
    sfx = "idx" if is_n else "stk"

    st.session_state["orb_instrument_mode"] = "NIFTY 50 Index" if is_n else "NSE F&O Stock"
    if not is_n:
        st.session_state["orb_stock_symbol"] = str(recipe["symbol"]).removesuffix(".NS")
    st.session_state[f"orb_start_{sfx}"] = date.fromisoformat(recipe["start_iso"])
    st.session_state["orb_end_date"] = min(date.fromisoformat(recipe["end_iso"]), today_ist)
    st.session_state["orb_dirs"] = list(recipe.get("allow_directions", ("Long", "Short")))
    st.session_state["orb_exclude_dtes"] = list(recipe.get("exclude_dtes", ()))

    sl_rev = {v: k for k, v in _SL_MODE_LABELS.items()}
    st.session_state["orb_sl_mode"] = sl_rev.get(recipe.get("sl_mode", SL_OPPOSITE_BOUNDARY), "Opposite ORB Boundary (1m Close)")
    if recipe.get("sl_mode") == SL_FIXED_PCT:
        st.session_state["orb_fixed_sl_pct"] = float(recipe.get("fixed_sl_pct", 0.5))

    ex_rev = {v: k for k, v in _EXIT_OPTIONS.items()}
    st.session_state["orb_exit_time"] = ex_rev.get(int(recipe.get("exit_minute", DEFAULT_EXIT_MINUTE)), "03:14 PM (Default)")
    st.session_state[f"orb_cost_bps_{sfx}"] = float(recipe.get("cost_bps", 0.0))

    mech_lbl = _MECH_TO_LABEL.get(spec.mechanism, "Breakout")
    st.session_state["orb_lab_mech"] = mech_lbl
    st.session_state["_orb_last_mech"] = mech_lbl
    st.session_state["orb_lab_or_mins"] = int(spec.or_minutes)
    st.session_state["orb_lab_range_op"] = _OP_TO_RANGE_LABEL.get(spec.range_op, "All (No filter)")
    st.session_state[f"orb_lab_thr_{sfx}"] = float(spec.range_threshold_pct)
    st.session_state["orb_lab_cutoff"] = _MINUTE_TO_CUTOFF_LABEL.get(spec.cutoff_minute, "No cutoff (15:29)")
    st.session_state["orb_lab_retest_win"] = int(spec.retest_window_mins)
    st.session_state["orb_lab_name"] = recipe["label"]
    st.session_state["orb_workspace_mode"] = "Strategy Lab (Single)"
    st.session_state["_orb_toast_msg"] = f"Loaded **{recipe['label']}** into Strategy Lab"


def _delete_portfolio_item(recipe_id: str) -> None:
    basket = [r for r in (st.session_state.get("orb_portfolio") or []) if r["id"] != recipe_id]
    st.session_state["orb_portfolio"] = basket
    st.session_state.pop(f"orb_pu_{recipe_id}", None)
    st.session_state.pop(f"orb_pw_{recipe_id}", None)


def _equalize_portfolio_weights() -> None:
    basket = []
    for r in (st.session_state.get("orb_portfolio") or []):
        r_copy = dict(r)
        r_copy["weight"] = 1.0
        basket.append(r_copy)
        st.session_state[f"orb_pw_{r['id']}"] = 1.0
    st.session_state["orb_portfolio"] = basket


def _reset_video_portfolio(today_ist: date) -> None:
    defaults = _default_video_portfolio(today_ist)
    st.session_state["orb_portfolio"] = defaults
    for r in defaults:
        st.session_state[f"orb_pu_{r['id']}"] = True
        st.session_state[f"orb_pw_{r['id']}"] = 1.0


def _clear_portfolio() -> None:
    st.session_state["orb_portfolio"] = []


def _build_lab_recipe_from_state(
    selected_symbol: str,
    is_nifty_mode: bool,
    sfx: str,
    start_date: date,
    end_date: date,
    allow_dirs: list[str] | tuple[str, ...],
    sl_mode: str,
    fixed_sl_pct: float,
    exit_minute: int,
    cost_bps: float,
    exclude_dtes: list[int] | tuple[int, ...],
) -> dict:
    """Build a canonical ORB recipe dict directly from current sidebar + Strategy Lab session state."""
    mech_label = str(st.session_state.get("orb_lab_mech") or "Breakout")
    mech_code = _MECH_LABELS.get(mech_label, MECH_BREAKOUT)
    or_mins = int(st.session_state.get("orb_lab_or_mins") or 60)
    op_label = str(st.session_state.get("orb_lab_range_op") or "Greater than (>)")
    op_code = _RANGE_OP_LABELS.get(op_label, RANGE_GT)
    default_thr = 0.5 if is_nifty_mode else 1.2
    thr_val = float(st.session_state.get(f"orb_lab_thr_{sfx}", default_thr))
    cutoff_lbl = str(st.session_state.get("orb_lab_cutoff") or "12:00 PM")
    retest_win = int(st.session_state.get("orb_lab_retest_win") or 60)
    strategy_label = str(st.session_state.get("orb_lab_name") or "").strip()

    spec = SetupSpec(
        name=f"{or_mins}m {mech_label}",
        mechanism=mech_code,
        or_minutes=or_mins,
        range_op=op_code,
        range_threshold_pct=thr_val,
        cutoff_minute=_CUTOFF_OPTIONS.get(cutoff_lbl, 12 * 60),
        retest_window_mins=retest_win,
    )
    effective_label = strategy_label or _suggest_strategy_name(
        selected_symbol, mech_label, or_mins, op_code, thr_val
    )
    return {
        "id": _slug_id(effective_label),
        "label": effective_label,
        "include": True,
        "weight": 1.0,
        "symbol": selected_symbol,
        "is_nifty": is_nifty_mode,
        "start_iso": start_date.isoformat(),
        "end_iso": end_date.isoformat(),
        "spec": spec,
        "exit_minute": int(exit_minute),
        "sl_mode": sl_mode,
        "fixed_sl_pct": float(fixed_sl_pct),
        "cost_bps": float(cost_bps),
        "allow_directions": tuple(allow_dirs) if allow_dirs else ("Long", "Short"),
        "exclude_dtes": tuple(sorted(exclude_dtes)),
    }


def _format_regime_insight(reg_df: pd.DataFrame, thr: float) -> str:
    notes: list[str] = []
    narrow_lbl = f"<= {thr:.2f}% (Narrow)"
    wide_lbl = f"> {thr:.2f}% (Wide)"
    for setup_name in dict.fromkeys(reg_df["Setup"].tolist()):
        sub = reg_df[reg_df["Setup"] == setup_name].set_index("Range_Filter")
        if narrow_lbl not in sub.index or wide_lbl not in sub.index:
            continue
        n_ret = float(sub.loc[narrow_lbl, "Compounded_Ret_%"])
        w_ret = float(sub.loc[wide_lbl, "Compounded_Ret_%"])
        n_pf = float(sub.loc[narrow_lbl, "Profit_Factor"])
        w_pf = float(sub.loc[wide_lbl, "Profit_Factor"])
        winner = f"> {thr:.2f}%" if w_ret >= n_ret else f"<= {thr:.2f}%"
        notes.append(
            f"**{setup_name}** performs better with **{winner}** (`<= {thr:.2f}%`: {n_ret:+.1f}%, PF {n_pf:.2f} "
            f"vs `> {thr:.2f}%`: {w_ret:+.1f}%, PF {w_pf:.2f})"
        )
    return " · ".join(notes)


# ---------------------------------------------------------------------------
# Sidebar: Market Data & Global Risk Controls (Shared across Lab & Portfolio)
# ---------------------------------------------------------------------------

today_ist = datetime.now(IST).date()
default_stock_start = max(UPSTOX_MIN_1M_DATE, date(today_ist.year - 2, today_ist.month, 1))
active_universe = st.session_state.get("universe_symbols") or ["RELIANCE.NS", "HDFCBANK.NS", "INFY.NS", "SBIN.NS", "TCS.NS"]
stock_options = [s.removesuffix(".NS") for s in active_universe]

_init_all_defaults(today_ist, default_stock_start, stock_options)

with st.sidebar:
    st.subheader(":material/candlestick_chart: Market data (Lab)")
    instrument_mode = (
        st.segmented_control(
            "Instrument",
            options=["NIFTY 50 Index", "NSE F&O Stock"],
            selection_mode="single",
            key="orb_instrument_mode",
        )
        or "NIFTY 50 Index"
    )
    is_nifty_mode = instrument_mode != "NSE F&O Stock"
    sfx = "idx" if is_nifty_mode else "stk"
    default_range_pct = 0.5 if is_nifty_mode else 1.2

    if is_nifty_mode:
        selected_symbol = NIFTY_SYMBOL
        use_bundled = True
    else:
        stock_pick = st.selectbox(
            "NSE F&O stock",
            options=stock_options,
            key="orb_stock_symbol",
            help="Fetches 1m bars via Upstox v3 (~Jan 2022 onward, 1 month per call).",
        )
        selected_symbol = f"{stock_pick}.NS"
        use_bundled = False

    col_d1, col_d2 = st.columns(2)
    with col_d1:
        start_date = st.date_input(
            "From",
            min_value=date(2020, 1, 1),
            max_value=today_ist,
            key=f"orb_start_{sfx}",
        )
    with col_d2:
        end_date = st.date_input(
            "To",
            min_value=date(2020, 1, 1),
            max_value=today_ist,
            key="orb_end_date",
        )

    with st.expander("Upload 2020–2021 / custom 1m data", icon=":material/upload_file:", expanded=False):
        st.caption("Upload CSV or Parquet (`timestamp`/`datetime` + `OHLC`) to include 2020–2021 bars.")
        uploaded_file = st.file_uploader(
            "1-minute OHLC file",
            type=["csv", "parquet"],
            key="orb_uploaded_file",
        )

    st.subheader(":material/shield: Risk & exit (Lab)")
    allow_dirs = st.pills(
        "Directions",
        options=["Long", "Short"],
        selection_mode="multi",
        key="orb_dirs",
    )
    sl_label = st.selectbox(
        "Stop-loss rule (1m close)",
        options=list(_SL_MODE_LABELS.keys()),
        key="orb_sl_mode",
    )
    sl_mode = _SL_MODE_LABELS[sl_label]
    fixed_sl_pct = 0.5
    if sl_mode == SL_FIXED_PCT:
        fixed_sl_pct = float(
            st.number_input(
                "Fixed stop-loss (%)",
                min_value=0.05,
                max_value=5.0,
                step=0.05,
                key="orb_fixed_sl_pct",
            )
        )

    exit_label = st.selectbox(
        "EOD exit time (IST)",
        options=list(_EXIT_OPTIONS.keys()),
        key="orb_exit_time",
    )
    exit_minute = _EXIT_OPTIONS[exit_label]
    cost_bps = float(
        st.number_input(
            "Cost + slippage (bps round-trip)",
            min_value=0.0,
            max_value=100.0,
            step=0.5,
            help="1 bps = 0.01%. Deducted from each trade's net return.",
            key=f"orb_cost_bps_{sfx}",
        )
    )
    exclude_dtes = st.pills(
        "Exclude DTE (trading days to expiry)",
        options=[0, 1, 2, 3, 4],
        format_func=lambda d: "0 DTE (Expiry)" if d == 0 else f"{d} DTE",
        selection_mode="multi",
        help="Optional expiry exclusion filter (e.g., toggle '2 DTE').",
        key="orb_exclude_dtes",
    )


# ---------------------------------------------------------------------------
# Page Header & Top Mode Switch (Strategy Lab vs Portfolio Builder)
# ---------------------------------------------------------------------------

toast_msg = st.session_state.pop("_orb_toast_msg", None)
if toast_msg:
    st.toast(toast_msg, icon=":material/check_circle:")

st.title(":material/analytics: ORB strategy backtester")
st.caption(
    "Build and test **one decoupled ORB strategy at a time** in Strategy Lab, combine strategies in Portfolio Builder, "
    "or **Forward Test (Paper)** live sessions by logging triggered entries and exits directly to CSV without placing orders."
)

portfolio_recipes: list[dict] = list(st.session_state.get("orb_portfolio") or [])
active_recipe_count = sum(1 for r in portfolio_recipes if r.get("include", True))

nav_l, nav_r = st.columns([2.4, 0.9], vertical_alignment="center")
with nav_l:
    workspace_mode = (
        st.segmented_control(
            "Workspace mode",
            options=["Strategy Lab (Single)", "Portfolio Builder", "Forward Test (Paper)"],
            selection_mode="single",
            label_visibility="collapsed",
            key="orb_workspace_mode",
        )
        or "Strategy Lab (Single)"
    )
with nav_r:
    with st.container(horizontal=True, horizontal_alignment="right"):
        st.badge(
            f"Portfolio: {active_recipe_count}/{len(portfolio_recipes)} active",
            color="blue" if active_recipe_count else "gray",
            icon=":material/work:",
        )

up_tok = str(st.session_state.get("upstox_access_token", "") or "").strip()
uploaded_bytes = uploaded_file.getvalue() if uploaded_file is not None else None
uploaded_name = uploaded_file.name if uploaded_file is not None else ""
holidays_set = get_holidays(background_refresh=True)
holidays_frozen = tuple(sorted(holidays_set))


# ===========================================================================
# MODE 1: STRATEGY LAB (SINGLE DECOUPLED STRATEGY)
# ===========================================================================
if workspace_mode == "Strategy Lab (Single)":
    if start_date > end_date:
        st.error("Start date must be on or before End date.")
        st.stop()

    with st.container(border=True):
        top_l, top_r = st.columns([1.4, 1.6], vertical_alignment="center")
        with top_l:
            mech_label = (
                st.segmented_control(
                    "Strategy setup type",
                    options=["Breakout", "Retest", "Reversal"],
                    selection_mode="single",
                    on_change=_on_lab_type_change,
                    args=(selected_symbol, default_range_pct, sfx),
                    key="orb_lab_mech",
                )
                or "Breakout"
            )
        with top_r:
            with st.container(horizontal=True, horizontal_alignment="right"):
                st.button(
                    "Defaults",
                    icon=":material/restart_alt:",
                    on_click=_apply_lab_template,
                    args=(mech_label, "default", selected_symbol, default_range_pct, sfx),
                    key="orb_lab_preset_def",
                )
                st.button(
                    "Unfiltered",
                    icon=":material/all_inclusive:",
                    on_click=_apply_lab_template,
                    args=(mech_label, "unfiltered", selected_symbol, default_range_pct, sfx),
                    key="orb_lab_preset_unf",
                )
                st.button(
                    "Morning (<11:30)",
                    icon=":material/wb_twilight:",
                    on_click=_apply_lab_template,
                    args=(mech_label, "morning", selected_symbol, default_range_pct, sfx),
                    key="orb_lab_preset_morn",
                )

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            or_mins = int(
                st.selectbox(
                    "Opening range",
                    options=[5, 10, 15, 30, 45, 60, 90],
                    format_func=lambda m: f"{m} min",
                    key="orb_lab_or_mins",
                )
            )
        with c2:
            op_label = st.selectbox(
                "Range width filter",
                options=["All (No filter)", "Greater than (>)", "At most (<=)"],
                key="orb_lab_range_op",
            )
            op_code = _RANGE_OP_LABELS[op_label]
        with c3:
            thr_val = float(
                st.number_input(
                    "Range % threshold",
                    min_value=0.0,
                    max_value=10.0,
                    step=0.05,
                    disabled=(op_code == RANGE_ALL),
                    key=f"orb_lab_thr_{sfx}",
                )
            )
        with c4:
            cutoff_lbl = st.selectbox(
                "Entry cutoff time",
                options=list(_CUTOFF_OPTIONS.keys()),
                key="orb_lab_cutoff",
            )

        mech_code = _MECH_LABELS[mech_label]
        retest_win = 60
        if mech_code == MECH_RETEST:
            retest_win = int(
                st.slider(
                    "Max wait after 1st breakout for retest + 2nd breakout (mins)",
                    min_value=15,
                    max_value=240,
                    step=5,
                    key="orb_lab_retest_win",
                )
            )

        save_l, save_m, save_r = st.columns([2.1, 0.8, 1.1], vertical_alignment="bottom")
        with save_l:
            strategy_label = st.text_input(
                "Strategy name (used when saving to Portfolio)",
                placeholder="e.g. NIFTY · 60m Wide Breakout",
                key="orb_lab_name",
            ).strip()
        with save_m:
            st.button(
                "Auto-name",
                icon=":material/auto_fix_high:",
                on_click=_apply_auto_name,
                args=(selected_symbol, mech_label, or_mins, op_code, thr_val),
                width="stretch",
                key="orb_lab_autoname",
            )

        spec = SetupSpec(
            name=f"{or_mins}m {mech_label}",
            mechanism=mech_code,
            or_minutes=or_mins,
            range_op=op_code,
            range_threshold_pct=thr_val,
            cutoff_minute=_CUTOFF_OPTIONS[cutoff_lbl],
            retest_window_mins=retest_win,
        )
        effective_label = strategy_label or _suggest_strategy_name(
            selected_symbol, mech_label, or_mins, op_code, thr_val
        )
        recipe_payload = {
            "id": _slug_id(effective_label),
            "label": effective_label,
            "include": True,
            "weight": 1.0,
            "symbol": selected_symbol,
            "is_nifty": is_nifty_mode,
            "start_iso": start_date.isoformat(),
            "end_iso": end_date.isoformat(),
            "spec": spec,
            "exit_minute": int(exit_minute),
            "sl_mode": sl_mode,
            "fixed_sl_pct": float(fixed_sl_pct),
            "cost_bps": float(cost_bps),
            "allow_directions": tuple(allow_dirs) if allow_dirs else ("Long", "Short"),
            "exclude_dtes": tuple(sorted(exclude_dtes)),
        }
        with save_r:
            st.button(
                "Save to Portfolio",
                type="primary",
                icon=":material/playlist_add:",
                on_click=_save_current_strategy_to_portfolio,
                args=(recipe_payload,),
                width="stretch",
                key="orb_save_to_portfolio",
            )

        st.caption(_format_rule_summary(mech_code, or_mins, op_code, thr_val, cutoff_lbl, retest_win))

    if not allow_dirs:
        st.info("Select at least one direction (`Long` or `Short`) in the sidebar.")
        st.stop()

    meta_slot = st.empty()
    with st.skeleton(height=36):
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
            "Upload a 2020–2021 CSV/Parquet in the sidebar to include earlier years."
        )
    if ohlcv_df.empty:
        st.warning(f"No 1-minute candles found for **{selected_symbol}** between {start_date} and {end_date}.")
        st.stop()

    cfg = OrbConfig(
        setups=(spec.name,),
        exit_minute=int(exit_minute),
        sl_mode=sl_mode,
        fixed_sl_pct=float(fixed_sl_pct),
        cost_bps_roundtrip=float(cost_bps),
        allow_directions=tuple(allow_dirs),
        exclude_dtes=tuple(sorted(exclude_dtes)),
        is_index=is_nifty_mode,
        setup_specs=(spec,),
    )
    trades_df, summary = _cached_run_orb_backtest(
        symbol=selected_symbol,
        start_iso=start_date.isoformat(),
        end_iso=end_date.isoformat(),
        n_rows=len(ohlcv_df),
        cfg=cfg,
        holidays_frozen=holidays_frozen,
        _df_ref=ohlcv_df,
    )
    ov = summary["overall"]

    src_parts = " + ".join(data_meta.get("source_parts") or ["Loaded"])
    dte_scope = "Weekly expiry DTE" if is_nifty_mode else "Monthly F&O DTE"
    meta_slot.markdown(
        f":blue-badge[{selected_symbol}] "
        f":gray-badge[{spec.name}] "
        f"**{summary['eligible_sessions']:,}** sessions ({ohlcv_df['date'].iloc[0]} to {ohlcv_df['date'].iloc[-1]} · {src_parts} · {dte_scope})"
    )

    with st.container(horizontal=True):
        st.metric("Trades", f"{ov['Trades']:,}", f"{ov['Trigger_%']:.1f}% of sessions", border=True)
        st.metric("Win rate", f"{ov['Win_Rate_%']:.2f}%", f"Avg {ov['Expectancy_%']:+.3f}% / trade", border=True)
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

    tab_eq, tab_lab, tab_cal, tab_log = st.tabs(
        [
            ":material/show_chart: Equity & drawdown",
            ":material/compare: <=0.5% vs >0.5% & timings",
            ":material/calendar_month: DTE & yearly",
            ":material/receipt_long: Trade log",
        ]
    )

    with tab_eq:
        if trades_df.empty:
            st.warning("No trades triggered for this strategy under the current rules.")
        else:
            with st.container(border=True):
                st.subheader(f"{effective_label} — Equity curve")
                eq_df = summary["equity_curve"].copy()
                if not eq_df.empty:
                    eq_df["Date"] = pd.to_datetime(eq_df["Date"])
                    eq_mult = 1.0 + eq_df["Combined"] / 100.0
                    eq_df["Drawdown_%"] = ((eq_mult / eq_mult.cummax().clip(lower=1e-9)) - 1.0) * 100.0
                    eq_chart = (
                        alt.Chart(eq_df)
                        .mark_area(line={"color": "#10b981", "strokeWidth": 2}, color="#10b981", opacity=0.16)
                        .encode(
                            x=alt.X("Date:T", title=None),
                            y=alt.Y("Combined:Q", title="Compounded Return (%)"),
                            tooltip=[
                                alt.Tooltip("Date:T", format="%Y-%m-%d"),
                                alt.Tooltip("Combined:Q", format=".2f", title="Return %"),
                                alt.Tooltip("Drawdown_%:Q", format=".2f", title="Drawdown %"),
                            ],
                        )
                        .properties(height=280)
                        .interactive()
                    )
                    st.altair_chart(eq_chart)

                    dd_chart = (
                        alt.Chart(eq_df)
                        .mark_area(line={"color": "#ef4444", "strokeWidth": 1.5}, color="#ef4444", opacity=0.22)
                        .encode(
                            x=alt.X("Date:T", title="Session Date"),
                            y=alt.Y("Drawdown_%:Q", title="Drawdown (%)"),
                            tooltip=[
                                alt.Tooltip("Date:T", format="%Y-%m-%d"),
                                alt.Tooltip("Drawdown_%:Q", format=".2f", title="Drawdown %"),
                            ],
                        )
                        .properties(height=130)
                    )
                    st.altair_chart(dd_chart)

            with st.container(border=True):
                sc_l, sc_r = st.columns([2.0, 1.2], vertical_alignment="center")
                with sc_l:
                    st.subheader("Strategy summary")
                with sc_r:
                    show_full_ov = st.toggle("Show detailed stats", value=False, key="orb_ov_full")
                st.dataframe(
                    _select_table_cols(summary["by_setup"], ["Setup"], show_full_ov),
                    column_config=_KPI_COLUMN_CONFIG,
                    hide_index=True,
                    key="orb_setup_table",
                )

    with tab_lab:
        cmp_views = ["<=0.5% vs >0.5% range", "Entry cutoff time", "Opening range length"]
        if mech_code == MECH_RETEST:
            cmp_views.append("Retest wait window")

        if st.session_state.get("orb_cmp_view") not in cmp_views:
            st.session_state["orb_cmp_view"] = cmp_views[0]

        with st.container(horizontal=True, vertical_alignment="bottom"):
            cmp_view = (
                st.segmented_control(
                    "What to compare",
                    options=cmp_views,
                    selection_mode="single",
                    key="orb_cmp_view",
                )
                or cmp_views[0]
            )
            cmp_metric = (
                st.segmented_control(
                    "Chart metric",
                    options=list(_CMP_METRICS.keys()),
                    format_func=lambda k: _CMP_METRICS[k],
                    default="Compounded_Ret_%",
                    selection_mode="single",
                    key="orb_cmp_metric",
                )
                or "Compounded_Ret_%"
            )

        cmp_thr = default_range_pct
        if cmp_view == "<=0.5% vs >0.5% range":
            c_thr, c_det = st.columns([1.0, 2.0], vertical_alignment="bottom")
            with c_thr:
                cmp_thr = float(
                    st.number_input(
                        "Split threshold (%) for Narrow (<=) vs Wide (>)",
                        min_value=0.05,
                        max_value=10.0,
                        value=default_range_pct,
                        step=0.05,
                        key=f"orb_cmp_thr_{sfx}",
                    )
                )
            with c_det:
                show_full_cmp = st.toggle("Show detailed columns", value=False, key="orb_cmp_full")
        else:
            show_full_cmp = st.toggle("Show detailed columns", value=False, key="orb_cmp_full")

        cmp_results = _cached_orb_comparisons(
            symbol=selected_symbol,
            start_iso=start_date.isoformat(),
            end_iso=end_date.isoformat(),
            n_rows=len(ohlcv_df),
            cfg=cfg,
            holidays_frozen=holidays_frozen,
            regime_threshold_pct=cmp_thr,
            _df_ref=ohlcv_df,
        )
        metric_title = _CMP_METRICS[cmp_metric]

        if cmp_view == "<=0.5% vs >0.5% range":
            reg_df = cmp_results["range_regimes"]
            if not reg_df.empty:
                insight_text = _format_regime_insight(reg_df, cmp_thr)
                if insight_text:
                    st.info(insight_text, icon=":material/lightbulb:")
                with st.container(border=True):
                    st.subheader(f"{spec.name} — <= {cmp_thr:.2f}% (Narrow) vs > {cmp_thr:.2f}% (Wide)")
                    reg_chart = (
                        alt.Chart(reg_df)
                        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                        .encode(
                            x=alt.X("Range_Filter:N", sort=None, title="Opening Range Filter"),
                            y=alt.Y(f"{cmp_metric}:Q", title=metric_title),
                            color=alt.Color(
                                "Range_Filter:N",
                                title="Range Filter",
                                scale=alt.Scale(
                                    domain=[
                                        f"<= {cmp_thr:.2f}% (Narrow)",
                                        f"> {cmp_thr:.2f}% (Wide)",
                                        "All (No Filter)",
                                    ],
                                    range=["#3b82f6", "#10b981", "#94a3b8"],
                                ),
                            ),
                            tooltip=["Range_Filter", "Trades", "Trigger_%", "Win_Rate_%", "Profit_Factor", "Compounded_Ret_%", "Max_DD_%", "Sharpe"],
                        )
                        .properties(height=300)
                    )
                    st.altair_chart(reg_chart)
                    st.dataframe(
                        _select_table_cols(reg_df, ["Setup", "Range_Filter"], show_full_cmp),
                        column_config=_KPI_COLUMN_CONFIG,
                        hide_index=True,
                        key="orb_cmp_range_table",
                    )

        elif cmp_view == "Entry cutoff time":
            cut_df = cmp_results["cutoff_timings"]
            if not cut_df.empty:
                cut_sorted = cut_df.sort_values("_sort_min").reset_index(drop=True)
                cut_order = cut_sorted["Cutoff"].tolist()
                with st.container(border=True):
                    st.subheader(f"{spec.name} — Entry cutoff timing comparison")
                    cut_chart = (
                        alt.Chart(cut_sorted)
                        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                        .encode(
                            x=alt.X("Cutoff:N", sort=cut_order, title="Latest Allowed Entry Time"),
                            y=alt.Y(f"{cmp_metric}:Q", title=metric_title),
                            color=alt.condition(
                                alt.datum[cmp_metric] >= 0,
                                alt.value("#10b981"),
                                alt.value("#ef4444"),
                            ),
                            tooltip=["Cutoff", "Trades", "Win_Rate_%", "Profit_Factor", "Compounded_Ret_%", "Max_DD_%"],
                        )
                        .properties(height=300)
                    )
                    st.altair_chart(cut_chart)
                    st.dataframe(
                        _select_table_cols(cut_sorted.drop(columns=["_sort_min"]), ["Setup", "Cutoff"], show_full_cmp),
                        column_config=_KPI_COLUMN_CONFIG,
                        hide_index=True,
                        key="orb_cmp_cutoff_table",
                    )

        elif cmp_view == "Opening range length":
            or_df = cmp_results["or_durations"]
            if not or_df.empty:
                or_sorted = or_df.sort_values("OR_Minutes").reset_index(drop=True)
                or_order = [f"{m}m OR" for m in sorted(or_sorted["OR_Minutes"].unique())]
                with st.container(border=True):
                    st.subheader(f"{mech_label} — Opening range duration (5m to 60m)")
                    or_chart = (
                        alt.Chart(or_sorted)
                        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                        .encode(
                            x=alt.X("OR_Window:N", sort=or_order, title="Opening Range Window"),
                            y=alt.Y(f"{cmp_metric}:Q", title=metric_title),
                            color=alt.condition(
                                alt.datum[cmp_metric] >= 0,
                                alt.value("#10b981"),
                                alt.value("#ef4444"),
                            ),
                            tooltip=["OR_Window", "Trades", "Win_Rate_%", "Profit_Factor", "Compounded_Ret_%", "Max_DD_%"],
                        )
                        .properties(height=300)
                    )
                    st.altair_chart(or_chart)
                    st.dataframe(
                        _select_table_cols(or_sorted.drop(columns=["OR_Minutes"]), ["Setup", "OR_Window"], show_full_cmp),
                        column_config=_KPI_COLUMN_CONFIG,
                        hide_index=True,
                        key="orb_cmp_or_table",
                    )

        else:  # "Retest wait window"
            rw_df = cmp_results["retest_windows"]
            if not rw_df.empty:
                rw_sorted = rw_df.sort_values("Window_Mins").reset_index(drop=True)
                rw_order = [f"Within {m}m" for m in sorted(rw_sorted["Window_Mins"].unique())]
                with st.container(border=True):
                    st.subheader("Retest confirmation window (30m to 120m)")
                    rw_chart = (
                        alt.Chart(rw_sorted)
                        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                        .encode(
                            x=alt.X("Retest_Window:N", sort=rw_order, title="Retest Window"),
                            y=alt.Y(f"{cmp_metric}:Q", title=metric_title),
                            color=alt.condition(
                                alt.datum[cmp_metric] >= 0,
                                alt.value("#10b981"),
                                alt.value("#ef4444"),
                            ),
                            tooltip=["Retest_Window", "Trades", "Win_Rate_%", "Profit_Factor", "Compounded_Ret_%"],
                        )
                        .properties(height=300)
                    )
                    st.altair_chart(rw_chart)
                    st.dataframe(
                        _select_table_cols(rw_sorted.drop(columns=["Window_Mins"]), ["Setup", "Retest_Window"], show_full_cmp),
                        column_config=_KPI_COLUMN_CONFIG,
                        hide_index=True,
                        key="orb_cmp_rw_table",
                    )

    with tab_cal:
        if trades_df.empty:
            st.info("No trades triggered under the current settings.")
        else:
            show_full_cal = st.toggle("Show detailed columns", value=False, key="orb_cal_full")
            c_left, c_right = st.columns(2)
            with c_left:
                with st.container(border=True):
                    st.subheader("By days to expiry (DTE)")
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
                            .properties(height=250)
                        )
                        st.altair_chart(dte_chart)
                    st.dataframe(
                        _select_table_cols(by_dte, ["Label"], show_full_cal),
                        column_config=_KPI_COLUMN_CONFIG,
                        hide_index=True,
                        key="orb_dte_table",
                    )

            with c_right:
                with st.container(border=True):
                    st.subheader("By calendar year")
                    by_year = summary["by_year"]
                    if not by_year.empty:
                        yr_chart = (
                            alt.Chart(by_year)
                            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                            .encode(
                                x=alt.X("Year:O", title="Year"),
                                y=alt.Y("Compounded_Ret_%:Q", title="Compounded Return (%)"),
                                color=alt.condition(
                                    alt.datum["Compounded_Ret_%"] >= 0,
                                    alt.value("#10b981"),
                                    alt.value("#ef4444"),
                                ),
                                tooltip=["Year", "Trades", "Win_Rate_%", "Profit_Factor", "Compounded_Ret_%", "Max_DD_%"],
                            )
                            .properties(height=250)
                        )
                        st.altair_chart(yr_chart)
                    st.dataframe(
                        _select_table_cols(by_year, ["Year"], show_full_cal),
                        column_config=_KPI_COLUMN_CONFIG,
                        hide_index=True,
                        key="orb_year_table",
                    )

            with st.container(border=True):
                st.subheader("Long vs Short")
                st.dataframe(
                    _select_table_cols(summary["by_direction"], ["Direction"], show_full_cal),
                    column_config=_KPI_COLUMN_CONFIG,
                    hide_index=True,
                    key="orb_dir_table",
                )

    with tab_log:
        if trades_df.empty:
            st.info("No trades triggered under the current settings.")
        else:
            dir_opts = list(trades_df["Direction"].unique())
            exit_opts = list(trades_df["Exit_Reason"].unique())
            for ss_key, opts in (("orb_log_dir", dir_opts), ("orb_log_exit", exit_opts)):
                prev = st.session_state.get(ss_key)
                if prev is None or any(v not in opts for v in prev):
                    st.session_state[ss_key] = list(opts)

            f1, f2, f3, f4 = st.columns([1.2, 1.2, 1.0, 0.9], vertical_alignment="bottom")
            with f1:
                log_dir = st.multiselect("Direction", options=dir_opts, key="orb_log_dir")
            with f2:
                log_exit = st.multiselect("Exit reason", options=exit_opts, key="orb_log_exit")
            with f3:
                outcome_filter = st.selectbox("Outcome", options=["All", "Winners", "Losers"], key="orb_log_outcome")

            filtered = trades_df[trades_df["Direction"].isin(log_dir) & trades_df["Exit_Reason"].isin(log_exit)]
            if outcome_filter == "Winners":
                filtered = filtered[filtered["Net_Pct"] > 0]
            elif outcome_filter == "Losers":
                filtered = filtered[filtered["Net_Pct"] < 0]
            filtered = filtered.sort_values(["Date", "Entry_Time"], ascending=[False, False]).reset_index(drop=True)

            with f4:
                csv_bytes = filtered.to_csv(index=False).encode("utf-8") if not filtered.empty else b""
                st.download_button(
                    "Download CSV",
                    icon=":material/download:",
                    data=csv_bytes,
                    file_name=f"orb_{_slug_id(effective_label)}_{start_date}_{end_date}.csv",
                    mime="text/csv",
                    disabled=filtered.empty,
                    on_click="ignore",
                    width="stretch",
                )

            st.dataframe(
                filtered,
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
                height=440,
                key="orb_trade_log_table",
            )


# ===========================================================================
# MODE 2: PORTFOLIO BUILDER (COMBINE SAVED DECOUPLED STRATEGIES)
# ===========================================================================
elif workspace_mode == "Portfolio Builder":
    with st.container(border=True):
        pb_hdr_l, pb_hdr_r = st.columns([1.4, 1.6], vertical_alignment="center")
        with pb_hdr_l:
            alloc_choice = (
                st.segmented_control(
                    "Allocation model",
                    options=["Additive (each strategy 1x)", "Capital split (normalize to 100%)"],
                    selection_mode="single",
                    key="orb_port_alloc",
                )
                or "Additive (each strategy 1x)"
            )
            alloc_mode = ALLOC_NORMALIZED if alloc_choice.startswith("Capital split") else ALLOC_ADDITIVE
        with pb_hdr_r:
            with st.container(horizontal=True, horizontal_alignment="right"):
                st.button(
                    "Equal weights",
                    icon=":material/balance:",
                    on_click=_equalize_portfolio_weights,
                    disabled=(len(portfolio_recipes) == 0),
                    key="orb_port_equalize",
                )
                st.button(
                    "Load 3 video defaults",
                    icon=":material/library_add:",
                    on_click=_reset_video_portfolio,
                    args=(today_ist,),
                    key="orb_port_load_defaults",
                )
                st.button(
                    "Clear all",
                    icon=":material/delete_sweep:",
                    on_click=_clear_portfolio,
                    disabled=(len(portfolio_recipes) == 0),
                    key="orb_port_clear",
                )

        if not portfolio_recipes:
            st.info(
                "Your portfolio basket is empty. Build and **Save to Portfolio** from Strategy Lab, "
                "or click **Load 3 video defaults** above."
            )
        else:
            st.caption(
                "Toggle individual strategies on/off, adjust capital weights, or click **Edit** to open any strategy in Strategy Lab."
            )
            updated_basket: list[dict] = []
            for recipe in portfolio_recipes:
                pid = recipe["id"]
                spec: SetupSpec = recipe["spec"]
                st.session_state.setdefault(f"orb_pu_{pid}", bool(recipe.get("include", True)))
                st.session_state.setdefault(f"orb_pw_{pid}", float(recipe.get("weight", 1.0)))

                r1, r2, r3, r4, r5 = st.columns([0.65, 2.5, 1.15, 0.9, 1.0], vertical_alignment="center")
                with r1:
                    inc = st.checkbox("Use", key=f"orb_pu_{pid}")
                with r2:
                    st.markdown(f"**{recipe['label']}**")
                    cut_str = _MINUTE_TO_CUTOFF_LABEL.get(spec.cutoff_minute, "No cutoff (15:29)")
                    st.caption(_format_rule_summary(spec.mechanism, spec.or_minutes, spec.range_op, spec.range_threshold_pct, cut_str, spec.retest_window_mins))
                with r3:
                    st.badge(recipe["symbol"], color="blue")
                    st.caption(f"{recipe['start_iso']} → {recipe['end_iso']}")
                with r4:
                    wt = float(
                        st.number_input(
                            "Weight",
                            min_value=0.0,
                            max_value=10.0,
                            step=0.25,
                            disabled=not inc,
                            key=f"orb_pw_{pid}",
                        )
                    )
                with r5:
                    with st.container(horizontal=True):
                        st.button(
                            "Edit",
                            icon=":material/edit:",
                            on_click=_load_recipe_into_lab,
                            args=(recipe, today_ist),
                            key=f"orb_pedit_{pid}",
                        )
                        st.button(
                            "Remove",
                            icon=":material/delete:",
                            on_click=_delete_portfolio_item,
                            args=(pid,),
                            key=f"orb_pdel_{pid}",
                        )

                r_copy = dict(recipe)
                r_copy["include"] = inc
                r_copy["weight"] = wt
                updated_basket.append(r_copy)
            st.session_state["orb_portfolio"] = updated_basket
            portfolio_recipes = updated_basket

    included_recipes = [r for r in portfolio_recipes if r.get("include", True) and float(r.get("weight", 0.0)) > 0.0]
    if not included_recipes:
        st.info("Check at least one strategy with weight > 0 above to see combined portfolio results.")
        st.stop()

    entries: list[PortfolioEntry] = []
    with st.skeleton(height=42):
        for recipe in included_recipes:
            sym = recipe["symbol"]
            is_n = bool(recipe.get("is_nifty", sym == NIFTY_SYMBOL))
            r_df, _ = _cached_load_orb_data(
                symbol=sym,
                start_iso=recipe["start_iso"],
                end_iso=recipe["end_iso"],
                access_token=up_tok,
                uploaded_bytes=uploaded_bytes,
                uploaded_name=uploaded_name,
                use_bundled_nifty=is_n,
            )
            if r_df.empty:
                continue
            r_spec: SetupSpec = recipe["spec"]
            r_cfg = OrbConfig(
                setups=(r_spec.name,),
                exit_minute=int(recipe.get("exit_minute", DEFAULT_EXIT_MINUTE)),
                sl_mode=recipe.get("sl_mode", SL_OPPOSITE_BOUNDARY),
                fixed_sl_pct=float(recipe.get("fixed_sl_pct", 0.5)),
                cost_bps_roundtrip=float(recipe.get("cost_bps", 0.0)),
                allow_directions=tuple(recipe.get("allow_directions", ("Long", "Short"))),
                exclude_dtes=tuple(recipe.get("exclude_dtes", ())),
                is_index=is_n,
                setup_specs=(r_spec,),
            )
            tdf, sum_r = _cached_run_orb_backtest(
                symbol=sym,
                start_iso=recipe["start_iso"],
                end_iso=recipe["end_iso"],
                n_rows=len(r_df),
                cfg=r_cfg,
                holidays_frozen=holidays_frozen,
                _df_ref=r_df,
            )
            entries.append(
                PortfolioEntry(
                    strategy_id=recipe["id"],
                    label=recipe["label"],
                    symbol=sym,
                    trades_df=tdf,
                    session_dates=tuple(sum_r.get("session_dates") or ()),
                    weight=float(recipe.get("weight", 1.0)),
                    total_sessions=int(sum_r.get("eligible_sessions", 0)),
                )
            )

    comb_trades, port_sum = combine_strategy_runs(entries, allocation_mode=alloc_mode)
    pov = port_sum["overall"]

    with st.container(horizontal=True):
        st.metric("Trades", f"{pov['Trades']:,}", f"{len(entries)} combined strategies", border=True)
        st.metric("Win rate", f"{pov['Win_Rate_%']:.2f}%", f"Avg {pov['Expectancy_%']:+.3f}% / trade", border=True)
        st.metric("Profit factor", f"{pov['Profit_Factor']:.2f}", f"Sharpe {pov['Sharpe']:.2f}", border=True)
        st.metric(
            "Portfolio return",
            f"{pov['Compounded_Ret_%']:+.2f}%",
            f"{pov['Total_Net_Pts']:+,.1f} pts · Simple {pov['Simple_Ret_%']:+.2f}%",
            border=True,
        )
        st.metric(
            "Max drawdown",
            f"-{pov['Max_DD_%']:.2f}%",
            f"Best {pov['Best_%']:+.2f}% / Worst {pov['Worst_%']:+.2f}%",
            border=True,
        )

    tab_p_eq, tab_p_cal, tab_p_log = st.tabs(
        [
            ":material/stacked_line_chart: Combined vs individual",
            ":material/calendar_month: DTE, yearly & direction",
            ":material/receipt_long: Combined trade log",
        ]
    )

    with tab_p_eq:
        if comb_trades.empty:
            st.warning("No trades triggered across the active strategies.")
        else:
            with st.container(border=True):
                st.subheader("Combined portfolio vs component equity curves")
                peq_df = port_sum["equity_curve"].copy()
                peq_df["Date"] = pd.to_datetime(peq_df["Date"])
                series_cols = [c for c in peq_df.columns if c != "Date"]
                peq_long = peq_df.melt(id_vars="Date", value_vars=series_cols, var_name="Series", value_name="Return_%")
                peq_chart = (
                    alt.Chart(peq_long)
                    .mark_line()
                    .encode(
                        x=alt.X("Date:T", title=None),
                        y=alt.Y("Return_%:Q", title="Compounded Return (%)"),
                        color=alt.Color("Series:N", title="Portfolio / Strategy"),
                        strokeWidth=alt.condition(
                            alt.datum["Series"] == "Portfolio (Combined)",
                            alt.value(3.2),
                            alt.value(1.5),
                        ),
                        tooltip=[
                            alt.Tooltip("Date:T", format="%Y-%m-%d"),
                            alt.Tooltip("Series:N"),
                            alt.Tooltip("Return_%:Q", format=".2f", title="Return %"),
                        ],
                    )
                    .properties(height=320)
                    .interactive()
                )
                st.altair_chart(peq_chart)

                pdd_df = port_sum["drawdown_curve"].copy()
                pdd_df["Date"] = pd.to_datetime(pdd_df["Date"])
                pdd_chart = (
                    alt.Chart(pdd_df)
                    .mark_area(line={"color": "#ef4444", "strokeWidth": 1.5}, color="#ef4444", opacity=0.22)
                    .encode(
                        x=alt.X("Date:T", title="Session Date"),
                        y=alt.Y("Drawdown_%:Q", title="Portfolio DD (%)"),
                        tooltip=[
                            alt.Tooltip("Date:T", format="%Y-%m-%d"),
                            alt.Tooltip("Drawdown_%:Q", format=".2f", title="Drawdown %"),
                        ],
                    )
                    .properties(height=130)
                )
                st.altair_chart(pdd_chart)

            with st.container(border=True):
                ps_l, ps_r = st.columns([2.0, 1.2], vertical_alignment="center")
                with ps_l:
                    st.subheader("Individual vs combined portfolio scorecard")
                with ps_r:
                    show_full_p = st.toggle("Show detailed stats", value=False, key="orb_port_full")
                st.dataframe(
                    _select_table_cols(port_sum["by_strategy"], ["Strategy", "Symbol", "Weight", "Standalone_Ret_%"], show_full_p),
                    column_config=_KPI_COLUMN_CONFIG,
                    hide_index=True,
                    key="orb_port_scorecard",
                )

            corr_df = port_sum["correlation_matrix"]
            if not corr_df.empty and len(corr_df.columns) >= 2:
                with st.container(border=True):
                    st.subheader("Daily return correlation across strategies")
                    st.caption("Lower correlation (<= 0.15 green) means strategies win/lose on different days and smooth drawdown.")
                    styled_corr = corr_df.style.format("{:.2f}").map(_style_corr_cell)
                    st.dataframe(styled_corr, key="orb_port_corr")

    with tab_p_cal:
        if comb_trades.empty:
            st.info("No trades triggered across active strategies.")
        else:
            show_full_pcal = st.toggle("Show detailed columns", value=False, key="orb_pcal_full")
            p_l, p_r = st.columns(2)
            with p_l:
                with st.container(border=True):
                    st.subheader("Portfolio by DTE")
                    p_dte = port_sum["by_dte"]
                    if not p_dte.empty:
                        dte_c = (
                            alt.Chart(p_dte)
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
                            .properties(height=250)
                        )
                        st.altair_chart(dte_c)
                    st.dataframe(
                        _select_table_cols(p_dte, ["Label"], show_full_pcal),
                        column_config=_KPI_COLUMN_CONFIG,
                        hide_index=True,
                        key="orb_port_dte_table",
                    )

            with p_r:
                with st.container(border=True):
                    st.subheader("Portfolio by calendar year")
                    p_yr = port_sum["by_year"]
                    if not p_yr.empty:
                        yr_c = (
                            alt.Chart(p_yr)
                            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                            .encode(
                                x=alt.X("Year:O", title="Year"),
                                y=alt.Y("Compounded_Ret_%:Q", title="Compounded Return (%)"),
                                color=alt.condition(
                                    alt.datum["Compounded_Ret_%"] >= 0,
                                    alt.value("#10b981"),
                                    alt.value("#ef4444"),
                                ),
                                tooltip=["Year", "Trades", "Win_Rate_%", "Profit_Factor", "Compounded_Ret_%", "Max_DD_%"],
                            )
                            .properties(height=250)
                        )
                        st.altair_chart(yr_c)
                    st.dataframe(
                        _select_table_cols(p_yr, ["Year"], show_full_pcal),
                        column_config=_KPI_COLUMN_CONFIG,
                        hide_index=True,
                        key="orb_port_year_table",
                    )

            pb_l, pb_r = st.columns(2)
            with pb_l:
                s_mat = port_sum["strategy_dte_matrix"]
                if not s_mat.empty:
                    with st.container(border=True):
                        st.subheader("Strategy x DTE weighted net return (%)")
                        m_disp = s_mat.copy()
                        m_disp.columns = [f"{int(c)} DTE" for c in m_disp.columns]
                        dte_cfg = {c: st.column_config.NumberColumn(c, format="%.2f%%") for c in m_disp.columns}
                        st.dataframe(m_disp.style.map(_style_matrix_cell), column_config=dte_cfg, key="orb_port_dte_matrix")
            with pb_r:
                with st.container(border=True):
                    st.subheader("Long vs Short")
                    st.dataframe(
                        _select_table_cols(port_sum["by_direction"], ["Direction"], show_full_pcal),
                        column_config=_KPI_COLUMN_CONFIG,
                        hide_index=True,
                        key="orb_port_dir_table",
                    )

    with tab_p_log:
        if comb_trades.empty:
            st.info("No trades triggered across active strategies.")
        else:
            strat_opts = list(comb_trades["Strategy"].unique())
            dir_opts = list(comb_trades["Direction"].unique())
            exit_opts = list(comb_trades["Exit_Reason"].unique())
            for ss_key, opts in (
                ("orb_plog_strat", strat_opts),
                ("orb_plog_dir", dir_opts),
                ("orb_plog_exit", exit_opts),
            ):
                prev = st.session_state.get(ss_key)
                if prev is None or any(v not in opts for v in prev):
                    st.session_state[ss_key] = list(opts)

            pf1, pf2, pf3, pf4, pf5 = st.columns([1.4, 1.0, 1.0, 1.0, 0.9], vertical_alignment="bottom")
            with pf1:
                pl_strat = st.multiselect("Strategy", options=strat_opts, key="orb_plog_strat")
            with pf2:
                pl_dir = st.multiselect("Direction", options=dir_opts, key="orb_plog_dir")
            with pf3:
                pl_exit = st.multiselect("Exit", options=exit_opts, key="orb_plog_exit")
            with pf4:
                pl_out = st.selectbox("Outcome", options=["All", "Winners", "Losers"], key="orb_plog_out")

            p_filt = comb_trades[
                comb_trades["Strategy"].isin(pl_strat)
                & comb_trades["Direction"].isin(pl_dir)
                & comb_trades["Exit_Reason"].isin(pl_exit)
            ]
            if pl_out == "Winners":
                p_filt = p_filt[p_filt["Weighted_Net_Pct"] > 0]
            elif pl_out == "Losers":
                p_filt = p_filt[p_filt["Weighted_Net_Pct"] < 0]
            p_filt = p_filt.sort_values(["Date", "Entry_Time", "Strategy"], ascending=[False, False, True]).reset_index(drop=True)

            with pf5:
                p_csv = p_filt.to_csv(index=False).encode("utf-8") if not p_filt.empty else b""
                st.download_button(
                    "Download CSV",
                    icon=":material/download:",
                    data=p_csv,
                    file_name=f"orb_portfolio_{start_date}_{end_date}.csv",
                    mime="text/csv",
                    disabled=p_filt.empty,
                    on_click="ignore",
                    width="stretch",
                )

            st.dataframe(
                p_filt,
                column_config={
                    "Weight": st.column_config.NumberColumn("Weight", format="%.2f"),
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
                    "Weighted_Net_Pct": st.column_config.NumberColumn("Weighted %", format="%.4f%%"),
                    "Weighted_Net_Pts": st.column_config.NumberColumn("Weighted Pts", format="%.2f"),
                },
                hide_index=True,
                height=440,
                key="orb_port_log_table",
            )


# ===========================================================================
# MODE 3: FORWARD TEST (PAPER TRADING — DOCUMENT ENTRIES & EXITS TO FILE)
# ===========================================================================
else:
    fwd_log_dir = Path(st.session_state.get("_orb_fwd_log_dir") or DEFAULT_FORWARD_DIR)
    if st.session_state.get("orb_fwd_target_date") is None or st.session_state["orb_fwd_target_date"] > today_ist:
        st.session_state["orb_fwd_target_date"] = today_ist

    st.info(
        "**Paper forward-test mode — zero broker orders are placed.** "
        "Whenever an Entry or Exit (Stop Loss / EOD Close) triggers on a closed 1m candle, it is documented automatically to CSV files for later analysis.",
        icon=":material/description:",
    )

    with st.container(border=True):
        fc1, fc2, fc3 = st.columns([1.7, 1.4, 1.5], vertical_alignment="bottom")
        with fc1:
            fwd_scope = (
                st.segmented_control(
                    "Strategies to monitor",
                    options=["Active Portfolio Strategies", "Current Strategy Lab Setup"],
                    selection_mode="single",
                    key="orb_fwd_scope",
                )
                or "Active Portfolio Strategies"
            )
        with fc2:
            fwd_use_ws = st.toggle(
                "Stream Live WSS (Upstox)",
                disabled=(not bool(up_tok)),
                key="orb_fwd_use_ws",
                help="Uses your shared Upstox WebSocket (1m I1 candles + live LTP) when logged into Upstox; automatically falls back to REST / Yahoo Open API if off or unavailable.",
            )
            fwd_auto = st.toggle(
                "Auto-monitor live (09:05–15:35 IST)",
                key="orb_fwd_auto",
                help="Evaluates live WebSocket bars (1s) or REST/Yahoo bars during NSE trading hours without flickering the page.",
            )
        with fc3:
            ws_status_pre = get_upstox_stream_status(up_tok) if (up_tok and fwd_use_ws) else None
            ws_blocked_pre = bool(ws_status_pre and ws_status_pre.get("ws_blocked"))
            ws_live_pre = bool(
                ws_status_pre and ws_status_pre.get("ws_connected") and not ws_blocked_pre
            )
            with st.container(horizontal=True, vertical_alignment="bottom"):
                if up_tok and fwd_use_ws and not ws_blocked_pre:
                    fwd_ws_sec = int(
                        st.selectbox(
                            "WSS refresh",
                            options=[1, 2, 5, 10],
                            format_func=lambda s: f"{s}s",
                            disabled=(not fwd_auto),
                            key="orb_fwd_ws_sec",
                        )
                    )
                    fwd_rest_sec = int(st.session_state.get("orb_fwd_interval_sec", 15))
                else:
                    fwd_ws_sec = int(st.session_state.get("orb_fwd_ws_sec", 1))
                    fwd_rest_sec = int(
                        st.selectbox(
                            "Poll cadence",
                            options=[15, 30, 60],
                            format_func=lambda s: f"{s}s",
                            disabled=(not fwd_auto),
                            key="orb_fwd_interval_sec",
                        )
                    )
                check_now_clicked = st.button(
                    "Check & Log Now",
                    type="primary",
                    icon=":material/play_arrow:",
                    key="orb_fwd_check_now",
                )

        tool_l, tool_r = st.columns([2.4, 1.0], vertical_alignment="center")
        with tool_l:
            st.caption(
                f"Journal files: `{fwd_log_dir / TRADES_FILENAME}` (trades), `{fwd_log_dir / EVENTS_FILENAME}` (events), & `{fwd_log_dir / SIGNALS_FILENAME}` (JSON signals)"
            )
        with tool_r:
            with st.container(horizontal=True, horizontal_alignment="right"):
                with st.popover("Session & Log Tools", icon=":material/folder_open:"):
                    fwd_target_date = st.date_input(
                        "Session date (IST)",
                        min_value=today_ist - timedelta(days=7),
                        max_value=today_ist,
                        key="orb_fwd_target_date",
                        help="Defaults to Today (IST). You can also select a recent session within 7 days to inspect/record missed triggers.",
                    )
                    st.divider()
                    st.caption("Restore or merge backed-up CSV logs (useful on Streamlit Cloud):")
                    up_tr = st.file_uploader(
                        "Upload orb_forward_trades.csv",
                        type=["csv"],
                        key="orb_fwd_up_trades",
                    )
                    up_ev = st.file_uploader(
                        "Upload orb_forward_events.csv",
                        type=["csv"],
                        key="orb_fwd_up_events",
                    )
                    if st.button(
                        "Import CSV Backup",
                        icon=":material/upload:",
                        disabled=(up_tr is None and up_ev is None),
                        key="orb_fwd_import_btn",
                    ):
                        n_t, n_e = import_forward_logs(
                            trades_bytes=up_tr.getvalue() if up_tr is not None else None,
                            events_bytes=up_ev.getvalue() if up_ev is not None else None,
                            log_dir=fwd_log_dir,
                        )
                        st.session_state["_orb_toast_msg"] = f"Imported {n_t} trade(s) and {n_e} event(s) into forward logs."
                        st.rerun()
                    st.divider()
                    cl_1, cl_2 = st.columns(2)
                    with cl_1:
                        if st.button("Clear date", icon=":material/event_busy:", key="orb_fwd_clear_day"):
                            clear_forward_logs(log_dir=fwd_log_dir, date_filter=fwd_target_date)
                            st.session_state["_orb_toast_msg"] = f"Cleared forward logs for {fwd_target_date.isoformat()}."
                            st.rerun()
                    with cl_2:
                        if st.button("Clear all", icon=":material/delete_sweep:", key="orb_fwd_clear_all"):
                            clear_forward_logs(log_dir=fwd_log_dir, date_filter=None)
                            st.session_state["_orb_toast_msg"] = "Cleared all forward-test CSV & JSONL signal logs."
                            st.rerun()
                    st.divider()
                    st.caption("Headless background monitor (keeps logging even if browser closes):")
                    st.code(".\\venv\\Scripts\\python.exe -m core.orb_forward --watch", language="bash")

    if fwd_scope == "Current Strategy Lab Setup":
        monitored_recipes = [
            _build_lab_recipe_from_state(
                selected_symbol=selected_symbol,
                is_nifty_mode=is_nifty_mode,
                sfx=sfx,
                start_date=start_date,
                end_date=end_date,
                allow_dirs=allow_dirs,
                sl_mode=sl_mode,
                fixed_sl_pct=fixed_sl_pct,
                exit_minute=exit_minute,
                cost_bps=cost_bps,
                exclude_dtes=exclude_dtes,
            )
        ]
    else:
        monitored_recipes = [r for r in portfolio_recipes if r.get("include", True)]

    if not monitored_recipes:
        st.warning("No active strategies selected for forward testing.")
        if st.button("Load 3 NIFTY ORB defaults", icon=":material/library_add:", key="orb_fwd_load_def"):
            _reset_video_portfolio(today_ist)
            st.rerun()
        st.stop()

    fwd_target_date = st.session_state.get("orb_fwd_target_date") or today_ist
    wss_window_now = is_wss_active_window(datetime.now(IST), background_refresh=True)
    if fwd_auto and fwd_target_date == today_ist and wss_window_now:
        if ws_live_pre:
            fwd_run_every: int | None = fwd_ws_sec
        elif up_tok and fwd_use_ws and not ws_blocked_pre:
            fwd_run_every = 3
        else:
            fwd_run_every = fwd_rest_sec
    else:
        fwd_run_every = None

    if fwd_auto and fwd_target_date == today_ist and not wss_window_now:
        st.caption(":material/schedule: NSE market is currently closed — live monitoring will resume automatically during `09:05–15:35 IST` on trading days.")
    elif not up_tok:
        st.caption(":material/info: Upstox token not connected — using **Yahoo Finance Open API** (`^NSEI` 1m REST). Log into Upstox in the **F&O Volume Scanner** sidebar to stream live WebSocket 1m candles.")

    try:
        save_forward_config(monitored_recipes, log_dir=fwd_log_dir)
    except Exception:
        pass

    @st.fragment(run_every=fwd_run_every)
    def _render_forward_monitor() -> None:
        bars_override = st.session_state.get("_orb_fwd_bars_override")
        eval_as_of = st.session_state.get("_orb_fwd_as_of_override")

        res = evaluate_and_record_forward_session(
            recipes=monitored_recipes,
            target_date=fwd_target_date,
            as_of_ist=eval_as_of,
            access_token=up_tok,
            log_dir=fwd_log_dir,
            holidays_set=holidays_set,
            bars_by_symbol=bars_override,
            use_live_ws=bool(fwd_use_ws and up_tok),
        )

        for ev in res["newly_logged_entries"]:
            warn_txt = f" [{ev['Warning']}]" if ev.get("Warning") else ""
            st.toast(
                f"PAPER ENTRY logged: {ev['Strategy']} {ev['Direction']} @ {ev['Price']:.2f} ({ev['Bar_Time']}){warn_txt}",
                icon=":material/warning:" if ev.get("Warning") else ":material/login:",
            )
        for ev in res["newly_logged_exits"]:
            st.toast(
                f"PAPER EXIT logged: {ev['Strategy']} {ev['Reason']} @ {ev['Price']:.2f} ({ev['Net_Points']:+.2f} pts)",
                icon=":material/logout:",
            )

        as_of_str = res["as_of_ist"].strftime("%d-%b %H:%M:%S IST")
        sym_meta = res.get("symbol_meta") or {}
        ws_now_live = any(bool(m.get("ws_connected")) and not bool(m.get("ws_blocked")) for m in sym_meta.values())
        ws_ticks_max = max((int(m.get("ws_ticks") or 0) for m in sym_meta.values()), default=0)
        ws_any_blocked = any(bool(m.get("ws_blocked")) for m in sym_meta.values())

        with st.container(horizontal=True, vertical_alignment="center"):
            st.badge(
                f"Session: {fwd_target_date.isoformat()}",
                color="blue",
                icon=":material/calendar_today:",
            )
            st.badge(
                "Market OPEN" if res["market_open"] else "Market CLOSED",
                color="green" if res["market_open"] else "gray",
                icon=":material/sensors:" if res["market_open"] else ":material/bedtime:",
            )
            if up_tok and fwd_use_ws:
                if ws_now_live:
                    st.badge(f"WSS LIVE ({ws_ticks_max} ticks)", color="green", icon=":material/bolt:")
                elif ws_any_blocked:
                    st.badge("WSS Blocked (REST fallback)", color="orange", icon=":material/warning:")
                elif wss_window_now and fwd_target_date == today_ist:
                    st.badge("WSS Connecting...", color="blue", icon=":material/sync:")
            for sym_name, meta in sym_meta.items():
                ltp_val = meta.get("live_ltp")
                src_lbl = meta.get("data_source") or "Open API"
                ltp_txt = f"{sym_name}: {ltp_val:,.2f} ({src_lbl})" if ltp_val is not None else f"{sym_name} ({src_lbl})"
                st.badge(ltp_txt, color="violet", icon=":material/show_chart:")
            st.badge(f"Checked {as_of_str}", color="gray", icon=":material/update:")

        if (
            bars_override is None
            and fwd_auto
            and fwd_target_date == today_ist
            and wss_window_now
            and ((ws_now_live != ws_live_pre) or (ws_any_blocked != ws_blocked_pre))
        ):
            st.rerun()

        for sym_name, meta in sym_meta.items():
            if meta.get("fallback_reason"):
                st.caption(f":material/info: **{sym_name}** data fallback (`{meta.get('data_source')}`): {meta['fallback_reason']}")
            if meta.get("error"):
                st.warning(f"{sym_name} feed notice: {meta['error']}")

        status_df = pd.DataFrame(res["statuses"])
        with st.container(border=True):
            st.subheader(f"Live strategy monitor ({len(monitored_recipes)} monitored)")
            st.dataframe(
                status_df[
                    [
                        "Strategy",
                        "Symbol",
                        "Setup",
                        "State",
                        "Direction",
                        "DTE",
                        "OR_Low",
                        "OR_High",
                        "OR_Pct",
                        "Entry_Time",
                        "Entry_Price",
                        "SL_Level",
                        "Exit_Time",
                        "Exit_Price",
                        "Points",
                        "Warning",
                        "Detail",
                    ]
                ]
                if not status_df.empty
                else status_df,
                column_config={
                    "OR_Low": st.column_config.NumberColumn("OR Low", format="%.2f"),
                    "OR_High": st.column_config.NumberColumn("OR High", format="%.2f"),
                    "OR_Pct": st.column_config.NumberColumn("OR %", format="%.3f%%"),
                    "Entry_Price": st.column_config.NumberColumn("Entry", format="%.2f"),
                    "SL_Level": st.column_config.NumberColumn("SL", format="%.2f"),
                    "Exit_Price": st.column_config.NumberColumn("Exit", format="%.2f"),
                    "Points": st.column_config.NumberColumn("Pts (MTM/Net)", format="%+.2f"),
                    "Warning": st.column_config.TextColumn("Warning"),
                },
                hide_index=True,
                key="orb_fwd_status_tbl",
            )

        trades_df = res["trades_df"]
        events_df = res["events_df"]
        signals_list = load_forward_signals(fwd_log_dir)
        open_count = int((trades_df["Status"] == "OPEN").sum()) if not trades_df.empty else 0
        closed_df = trades_df[trades_df["Status"] == "CLOSED"].copy() if not trades_df.empty else pd.DataFrame()

        with st.container(border=True):
            dl_l, dl_r = st.columns([1.8, 1.6], vertical_alignment="center")
            with dl_l:
                st.subheader("Documented files & analysis")
                st.caption(
                    f"**{len(events_df)}** logged events (`ENTRY` / `EXIT`) · **{len(signals_list)}** JSON signals · **{len(trades_df)}** trades (**{open_count}** open, **{len(closed_df)}** closed)"
                )
            with dl_r:
                with st.container(horizontal=True, horizontal_alignment="right"):
                    t_csv_bytes = trades_df.to_csv(index=False).encode("utf-8") if not trades_df.empty else b""
                    e_csv_bytes = events_df.to_csv(index=False).encode("utf-8") if not events_df.empty else b""
                    sig_jsonl_bytes = (
                        ("\n".join(json.dumps(s, ensure_ascii=False) for s in signals_list) + "\n").encode("utf-8")
                        if signals_list
                        else b""
                    )
                    st.download_button(
                        "Trades CSV",
                        icon=":material/download:",
                        data=t_csv_bytes,
                        file_name=TRADES_FILENAME,
                        mime="text/csv",
                        disabled=trades_df.empty,
                        on_click="ignore",
                        key="orb_fwd_dl_trades",
                    )
                    st.download_button(
                        "Events CSV",
                        icon=":material/download:",
                        data=e_csv_bytes,
                        file_name=EVENTS_FILENAME,
                        mime="text/csv",
                        disabled=events_df.empty,
                        on_click="ignore",
                        key="orb_fwd_dl_events",
                    )
                    st.download_button(
                        "Signals JSONL",
                        icon=":material/download:",
                        data=sig_jsonl_bytes,
                        file_name=SIGNALS_FILENAME,
                        mime="application/x-ndjson",
                        disabled=(not signals_list),
                        on_click="ignore",
                        key="orb_fwd_dl_signals",
                    )

            if not closed_df.empty:
                closed_for_sum = closed_df.copy()
                closed_for_sum["Date"] = pd.to_datetime(closed_for_sum["Date"]).dt.date
                closed_for_sum["DTE"] = pd.to_numeric(closed_for_sum["DTE"], errors="coerce").fillna(0).astype(int)
                closed_for_sum["Year"] = pd.to_numeric(closed_for_sum["Year"], errors="coerce").fillna(0).astype(int)
                fwd_sum = summarize_orb_trades(
                    closed_for_sum,
                    total_sessions=int(closed_for_sum["Date"].nunique()),
                )
                fov = fwd_sum["overall"]
                with st.container(horizontal=True):
                    st.metric("Closed / Open", f"{fov['Trades']} / {open_count}", "Paper trades", border=True)
                    st.metric("Win rate", f"{fov['Win_Rate_%']:.2f}%", f"Expectancy {fov['Expectancy_%']:+.3f}%", border=True)
                    st.metric("Profit factor", f"{fov['Profit_Factor']:.2f}", f"Sharpe {fov['Sharpe']:.2f}", border=True)
                    st.metric(
                        "Forward return",
                        f"{fov['Compounded_Ret_%']:+.2f}%",
                        f"{fov['Total_Net_Pts']:+,.2f} pts · Simple {fov['Simple_Ret_%']:+.2f}%",
                        border=True,
                    )
                    st.metric("Max drawdown", f"-{fov['Max_DD_%']:.2f}%", f"Best {fov['Best_%']:+.2f}% / Worst {fov['Worst_%']:+.2f}%", border=True)
            else:
                fwd_sum = None
                with st.container(horizontal=True):
                    st.metric("Open paper trades", f"{open_count}", "Awaiting SL / EOD exit", border=True)
                    st.metric("Closed paper trades", "0", "Appears after first exit", border=True)
                    st.metric("Logged events", f"{len(events_df)}", "ENTRY + EXIT records", border=True)

            tab_ev, tab_tr, tab_an = st.tabs(
                [
                    ":material/event_list: Entry & Exit Events",
                    ":material/table_view: Trade Journal",
                    ":material/show_chart: Analysis & Equity",
                ]
            )

            with tab_ev:
                if events_df.empty:
                    st.info("No Entry or Exit events documented yet.")
                else:
                    ev_disp = events_df.sort_values(["Date", "Bar_Time", "Event_Type"], ascending=[False, False, False]).reset_index(drop=True)
                    st.dataframe(
                        ev_disp,
                        column_config={
                            "Price": st.column_config.NumberColumn("Price", format="%.2f"),
                            "SL_Level": st.column_config.NumberColumn("SL", format="%.2f"),
                            "OR_High": st.column_config.NumberColumn("OR High", format="%.2f"),
                            "OR_Low": st.column_config.NumberColumn("OR Low", format="%.2f"),
                            "OR_Pct": st.column_config.NumberColumn("OR %", format="%.3f%%"),
                            "Gross_Points": st.column_config.NumberColumn("Gross Pts", format="%.2f"),
                            "Net_Points": st.column_config.NumberColumn("Net Pts", format="%.2f"),
                            "Gross_Pct": st.column_config.NumberColumn("Gross %", format="%.4f%%"),
                            "Net_Pct": st.column_config.NumberColumn("Net %", format="%.4f%%"),
                            "Warning": st.column_config.TextColumn("Warning"),
                        },
                        hide_index=True,
                        key="orb_fwd_events_tbl",
                    )

            with tab_tr:
                if trades_df.empty:
                    st.info("No forward trades documented yet.")
                else:
                    tj_c1, tj_c2 = st.columns(2)
                    with tj_c1:
                        st_filter = st.segmented_control(
                            "Trade status",
                            options=["All", "OPEN", "CLOSED"],
                            default="All",
                            key="orb_fwd_status_filter",
                        ) or "All"
                    with tj_c2:
                        strat_choices = ["All Strategies"] + sorted(trades_df["Strategy"].dropna().unique().tolist())
                        strat_filter = st.selectbox("Strategy", options=strat_choices, key="orb_fwd_strat_filter")

                    t_disp = trades_df.copy()
                    if st_filter != "All":
                        t_disp = t_disp[t_disp["Status"] == st_filter]
                    if strat_filter != "All Strategies":
                        t_disp = t_disp[t_disp["Strategy"] == strat_filter]

                    st.dataframe(
                        t_disp,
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
                            "Warning": st.column_config.TextColumn("Warning"),
                        },
                        hide_index=True,
                        key="orb_fwd_journal_tbl",
                    )

            with tab_an:
                if fwd_sum is None or closed_df.empty:
                    st.info("Analysis charts and per-strategy scorecard appear after the first closed trade.")
                else:
                    eq_fwd = fwd_sum["equity_curve"].copy()
                    if not eq_fwd.empty:
                        eq_fwd["Date"] = pd.to_datetime(eq_fwd["Date"])
                        f_chart = (
                            alt.Chart(eq_fwd)
                            .mark_area(line={"color": "#10b981", "strokeWidth": 2}, color="#10b981", opacity=0.16)
                            .encode(
                                x=alt.X("Date:T", title="Session Date"),
                                y=alt.Y("Combined:Q", title="Cumulative Forward Return (%)"),
                                tooltip=[
                                    alt.Tooltip("Date:T", format="%Y-%m-%d"),
                                    alt.Tooltip("Combined:Q", format=".2f", title="Return %"),
                                ],
                            )
                            .properties(height=240)
                        )
                        st.altair_chart(f_chart)
                    strat_group = (
                        closed_df.groupby(["Strategy", "Setup", "Symbol"], as_index=False)
                        .agg(
                            Trades=("Trade_Key", "count"),
                            Wins=("Net_Points", lambda s: int((pd.to_numeric(s, errors="coerce") > 0).sum())),
                            Total_Net_Pts=("Net_Points", lambda s: round(float(pd.to_numeric(s, errors="coerce").sum()), 2)),
                            Simple_Ret_Pct=("Net_Pct", lambda s: round(float(pd.to_numeric(s, errors="coerce").sum()), 3)),
                        )
                    )
                    strat_group["Win_Rate_%"] = (
                        (strat_group["Wins"] / strat_group["Trades"].clip(lower=1)) * 100.0
                    ).round(2)
                    st.dataframe(
                        strat_group,
                        column_config={
                            "Total_Net_Pts": st.column_config.NumberColumn("Net Pts", format="%.2f"),
                            "Simple_Ret_Pct": st.column_config.NumberColumn("Simple Ret %", format="%.3f%%"),
                            "Win_Rate_%": st.column_config.NumberColumn("Win Rate", format="%.2f%%"),
                        },
                        hide_index=True,
                        key="orb_fwd_scorecard_tbl",
                    )

    _render_forward_monitor()

