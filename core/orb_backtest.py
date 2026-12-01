"""
Vectorized/session-level Opening Range Breakout (ORB) backtest engine for Mode A:
Evaluates the three 1-minute ORB setups strictly on 1m candle closes with EOD exit at 15:14 IST:
  1. 60m Breakout: OR > 0.5%, first 1m close outside 60m range before 12:00 PM.
  2. 30m Retest: OR <= 0.5%, initial breakout -> pullback inside range -> 2nd breakout within 60 mins
     (invalidated if opposite boundary is crossed before pulling back).
  3. 5m Reversal: initial 5m breakout fails and closes on opposite side of 5m range before 12:00 PM.
Includes holiday-aware NSE weekly/monthly Expiry & DTE calculation (handling the Sep 1, 2025 Thu->Tue switch),
dual-boundary cross invalidation, 50+ pt gap-over next-open slippage handling, and 15:14 EOD priority over SL.
"""

from __future__ import annotations

from calendar import monthrange
from dataclasses import dataclass
from datetime import date, datetime, timedelta
import math
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from core.holidays import get_holidays

EXPIRY_TUESDAY_SWITCH_DATE = date(2025, 9, 1)

SETUP_BREAKOUT_60M = "60m Breakout"
SETUP_RETEST_30M = "30m Retest"
SETUP_REVERSAL_5M = "5m Reversal"
ALL_SETUPS: Tuple[str, ...] = (SETUP_BREAKOUT_60M, SETUP_RETEST_30M, SETUP_REVERSAL_5M)

MECH_BREAKOUT = "breakout"
MECH_RETEST = "retest"
MECH_REVERSAL = "reversal"

RANGE_ALL = "all"
RANGE_GT = "gt"
RANGE_LTE = "lte"

SL_OPPOSITE_BOUNDARY = "opposite_boundary"
SL_RANGE_MIDPOINT = "range_midpoint"
SL_FIXED_PCT = "fixed_pct"

ALLOC_ADDITIVE = "additive"
ALLOC_NORMALIZED = "normalized"

MARKET_OPEN_MIN = 9 * 60 + 15   # 09:15 (555)
FIRST_HOUR_OPEN_MAX_MIN = 9 * 60 + 20
DEFAULT_EXIT_MINUTE = 15 * 60 + 14  # 15:14 (914)
DEFAULT_GAP_SLIPPAGE_PTS = 50.0


@dataclass(frozen=True)
class PortfolioEntry:
    """One independently executed strategy run to weight and combine into a portfolio."""

    strategy_id: str
    label: str
    symbol: str
    trades_df: pd.DataFrame
    session_dates: Tuple[date, ...] = ()
    weight: float = 1.0
    total_sessions: int = 0


@dataclass(frozen=True)
class SetupSpec:
    """Configurable definition for a single ORB strategy variant."""

    name: str
    mechanism: str                       # "breakout" | "retest" | "reversal"
    or_minutes: int                      # 5, 15, 30, 45, 60, ...
    range_op: str = RANGE_ALL            # "all" | "gt" | "lte"
    range_threshold_pct: float = 0.5
    cutoff_minute: Optional[int] = 12 * 60
    retest_window_mins: int = 60


@dataclass(frozen=True)
class OrbConfig:
    setups: Tuple[str, ...] = ALL_SETUPS
    breakout_min_range_pct: float = 0.5
    retest_max_range_pct: float = 0.5
    cutoff_minute: int = 12 * 60          # 12:00 PM (720)
    retest_window_mins: int = 60
    exit_minute: int = DEFAULT_EXIT_MINUTE  # 15:14 PM (914)
    sl_mode: str = SL_OPPOSITE_BOUNDARY
    fixed_sl_pct: float = 0.5
    cost_bps_roundtrip: float = 0.0
    allow_directions: Tuple[str, ...] = ("Long", "Short")
    exclude_dtes: Tuple[int, ...] = ()
    is_index: bool = True
    min_session_bars: int = 180
    setup_specs: Optional[Tuple[SetupSpec, ...]] = None
    gap_slippage_pts: float = DEFAULT_GAP_SLIPPAGE_PTS
    invalidate_dual_cross: bool = True


def resolve_setup_specs(cfg: OrbConfig) -> Tuple[SetupSpec, ...]:
    """Return active SetupSpecs (explicit custom specs if provided, else derived from legacy OrbConfig fields)."""
    if cfg.setup_specs is not None:
        return cfg.setup_specs
    defaults = {
        SETUP_BREAKOUT_60M: SetupSpec(
            name=SETUP_BREAKOUT_60M,
            mechanism=MECH_BREAKOUT,
            or_minutes=60,
            range_op=RANGE_GT,
            range_threshold_pct=float(cfg.breakout_min_range_pct),
            cutoff_minute=int(cfg.cutoff_minute),
        ),
        SETUP_RETEST_30M: SetupSpec(
            name=SETUP_RETEST_30M,
            mechanism=MECH_RETEST,
            or_minutes=30,
            range_op=RANGE_LTE,
            range_threshold_pct=float(cfg.retest_max_range_pct),
            cutoff_minute=None,
            retest_window_mins=int(cfg.retest_window_mins),
        ),
        SETUP_REVERSAL_5M: SetupSpec(
            name=SETUP_REVERSAL_5M,
            mechanism=MECH_REVERSAL,
            or_minutes=5,
            range_op=RANGE_ALL,
            range_threshold_pct=0.5,
            cutoff_minute=int(cfg.cutoff_minute),
        ),
    }
    return tuple(defaults[s] for s in cfg.setups if s in defaults)


def _roll_back_trading_day(d: date, holidays_set: Set[date]) -> date:
    cur = d
    while cur.weekday() >= 5 or cur in holidays_set:
        cur -= timedelta(days=1)
    return cur


def _week_nifty_expiry(week_monday: date, holidays_set: Set[date]) -> date:
    """Resolve NSE Nifty weekly expiry for a Monday-anchored week (Thu before Sep 2025, Tue from Sep 2025)."""
    thu = week_monday + timedelta(days=3)
    target = week_monday + timedelta(days=1) if thu >= EXPIRY_TUESDAY_SWITCH_DATE else thu
    return _roll_back_trading_day(target, holidays_set)


def _month_last_expiry(year: int, month: int, holidays_set: Set[date]) -> date:
    """Resolve NSE monthly F&O expiry for a given year/month (Thu before Sep 2025, Tue from Sep 2025)."""
    last_dom = date(year, month, monthrange(year, month)[1])
    target_wd = 1 if last_dom >= EXPIRY_TUESDAY_SWITCH_DATE else 3
    offset = (last_dom.weekday() - target_wd) % 7
    nominal = last_dom - timedelta(days=offset)
    return _roll_back_trading_day(nominal, holidays_set)


def get_expiry_and_dte(
    trade_date: date,
    holidays_set: Set[date],
    is_index: bool = True,
) -> Tuple[date, int]:
    """
    Return (expiry_date, trading_days_to_expiry) for an NSE session date.
    0 DTE means trade_date itself is expiry day.
    """
    if is_index:
        wk_mon = trade_date - timedelta(days=trade_date.weekday())
        exp_date = _week_nifty_expiry(wk_mon, holidays_set)
        if trade_date > exp_date:
            exp_date = _week_nifty_expiry(wk_mon + timedelta(days=7), holidays_set)
    else:
        exp_date = _month_last_expiry(trade_date.year, trade_date.month, holidays_set)
        if trade_date > exp_date:
            nxt_y, nxt_m = (trade_date.year + 1, 1) if trade_date.month == 12 else (trade_date.year, trade_date.month + 1)
            exp_date = _month_last_expiry(nxt_y, nxt_m, holidays_set)

    dte = 0
    cur = trade_date + timedelta(days=1)
    while cur <= exp_date:
        if cur.weekday() < 5 and cur not in holidays_set:
            dte += 1
        cur += timedelta(days=1)
    return exp_date, dte


def _fmt_minute(min_of_day: int) -> str:
    return f"{min_of_day // 60:02d}:{min_of_day % 60:02d}"


def prepare_sessions(
    df: pd.DataFrame,
    min_session_bars: int = 180,
) -> List[Tuple[date, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Slice normalized 1m OHLCV DataFrame into regular-hours per-session NumPy views.
    Skips short special/Muhurat sessions (< min_session_bars or opening past 09:20).
    """
    if df is None or df.empty:
        return []

    mods = df["minute_of_day"].to_numpy(dtype=np.int32, copy=False)
    reg_mask = (mods >= MARKET_OPEN_MIN) & (mods <= 15 * 60 + 29)
    reg = df.loc[reg_mask]
    if reg.empty:
        return []

    dates_arr = reg["date"].to_numpy()
    mins_arr = reg["minute_of_day"].to_numpy(dtype=np.int32, copy=False)
    opens_arr = reg["open"].to_numpy(dtype=np.float64, copy=False)
    highs_arr = reg["high"].to_numpy(dtype=np.float64, copy=False)
    lows_arr = reg["low"].to_numpy(dtype=np.float64, copy=False)
    closes_arr = reg["close"].to_numpy(dtype=np.float64, copy=False)

    splits = np.flatnonzero(dates_arr[1:] != dates_arr[:-1]) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [len(dates_arr)]))

    sessions: List[Tuple[date, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for s_idx, e_idx in zip(starts, ends):
        if (e_idx - s_idx) < min_session_bars:
            continue
        m_slice = mins_arr[s_idx:e_idx]
        if int(m_slice[0]) > FIRST_HOUR_OPEN_MAX_MIN:
            continue
        sessions.append(
            (
                dates_arr[s_idx],
                m_slice,
                opens_arr[s_idx:e_idx],
                highs_arr[s_idx:e_idx],
                lows_arr[s_idx:e_idx],
                closes_arr[s_idx:e_idx],
            )
        )
    return sessions


def _simulate_exit(
    ent_idx: int,
    direction: int,
    or_high: float,
    or_low: float,
    mins: np.ndarray,
    closes: np.ndarray,
    cfg: OrbConfig,
    entry_px_override: Optional[float] = None,
) -> Tuple[int, float, float, str]:
    """Simulate 1m-close SL exit or EOD square-off (square-off takes priority on exit_minute bar)."""
    entry_px = float(closes[ent_idx]) if entry_px_override is None else float(entry_px_override)
    if cfg.sl_mode == SL_RANGE_MIDPOINT:
        sl_lvl = 0.5 * (or_high + or_low)
        strict_cmp = False
    elif cfg.sl_mode == SL_FIXED_PCT:
        frac = cfg.fixed_sl_pct / 100.0
        sl_lvl = entry_px * (1.0 - frac if direction > 0 else 1.0 + frac)
        strict_cmp = False
    else:
        sl_lvl = or_low if direction > 0 else or_high
        strict_cmp = True

    eod_candidates = np.flatnonzero(mins <= cfg.exit_minute)
    eod_idx = int(eod_candidates[-1]) if len(eod_candidates) else (len(closes) - 1)
    if eod_idx <= ent_idx:
        return eod_idx, float(closes[eod_idx]), sl_lvl, "EOD Close"

    # At exact exit_minute, Time_Square_Off (EOD Close) has priority over Stop Loss
    sl_stop = eod_idx if int(mins[eod_idx]) == int(cfg.exit_minute) else (eod_idx + 1)
    if sl_stop <= ent_idx + 1:
        return eod_idx, float(closes[eod_idx]), sl_lvl, "EOD Close"

    post_c = closes[ent_idx + 1 : sl_stop]
    if direction > 0:
        hit_mask = (post_c < sl_lvl) if strict_cmp else (post_c <= sl_lvl)
    else:
        hit_mask = (post_c > sl_lvl) if strict_cmp else (post_c >= sl_lvl)

    if hit_mask.any():
        rel_j = int(np.argmax(hit_mask))
        ex_idx = ent_idx + 1 + rel_j
        return ex_idx, float(closes[ex_idx]), sl_lvl, "Stop Loss"

    return eod_idx, float(closes[eod_idx]), sl_lvl, "EOD Close"


def _passes_range_filter(or_pct: float, range_op: str, threshold_pct: float) -> bool:
    if range_op == RANGE_GT:
        return or_pct > threshold_pct
    if range_op == RANGE_LTE:
        return or_pct <= threshold_pct
    return True


def _find_dual_cross_rel_pos(
    highs: np.ndarray,
    lows: np.ndarray,
    or_high: float,
    or_low: float,
    scan_idx: np.ndarray,
) -> Optional[int]:
    """Return first position in `scan_idx` where one candle crosses both OR boundaries."""
    if len(scan_idx) == 0:
        return None
    dual_mask = (highs[scan_idx] > or_high) & (lows[scan_idx] < or_low)
    if not dual_mask.any():
        return None
    return int(np.argmax(dual_mask))


def _check_gap_slippage_entry(
    ent_idx: int,
    direction: int,
    or_high: float,
    or_low: float,
    opens: np.ndarray,
    closes: np.ndarray,
    mins: np.ndarray,
    cfg: OrbConfig,
) -> Tuple[int, float, str, bool]:
    """
    Detect gap-over breakout (bar opened inside [or_low, or_high] and closed >= gap_slippage_pts beyond boundary).
    Returns `(exec_idx, entry_px, warning_str, waiting_next_open)`.
    """
    if cfg.is_index and cfg.gap_slippage_pts > 0.0:
        bar_open = float(opens[ent_idx])
        bar_close = float(closes[ent_idx])
        op_in_range = (or_low <= bar_open <= or_high)
        overshoot = (bar_close - or_high) if direction > 0 else (or_low - bar_close)
        if op_in_range and overshoot >= float(cfg.gap_slippage_pts):
            next_idx = ent_idx + 1
            if next_idx < len(opens) and int(mins[next_idx]) <= int(cfg.exit_minute):
                return next_idx, float(opens[next_idx]), "HIGH_SLIPPAGE_WARNING", False
            return ent_idx, bar_close, "HIGH_SLIPPAGE_WARNING", True
    return ent_idx, float(closes[ent_idx]), "", False


def _eval_setup_spec(
    mins: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    spec: SetupSpec,
    cfg: OrbConfig,
) -> Optional[Tuple[int, int, float, float, float]]:
    """Evaluate a generic SetupSpec (breakout / retest / reversal) on one session's 1m arrays."""
    or_mins = max(1, int(spec.or_minutes))
    or_end_min = MARKET_OPEN_MIN + or_mins
    or_mask = (mins >= MARKET_OPEN_MIN) & (mins < or_end_min)
    min_or_bars = max(4 if or_mins >= 5 else 1, int(or_mins * 0.65)) if cfg.min_session_bars >= 180 else 1
    if or_mask.sum() < min_or_bars:
        return None
    day_open = float(opens[0])
    if day_open <= 0.0:
        return None

    or_high = float(np.max(highs[or_mask]))
    or_low = float(np.min(lows[or_mask]))
    or_pct = ((or_high - or_low) / day_open) * 100.0
    if not _passes_range_filter(or_pct, spec.range_op, float(spec.range_threshold_pct)):
        return None

    scan_end = cfg.exit_minute if spec.cutoff_minute is None else min(int(spec.cutoff_minute), int(cfg.exit_minute))
    if scan_end <= or_end_min:
        return None

    scan_idx = np.flatnonzero((mins >= or_end_min) & (mins < scan_end))
    if len(scan_idx) == 0:
        return None

    dual_pos = (
        _find_dual_cross_rel_pos(highs, lows, or_high, or_low, scan_idx)
        if cfg.invalidate_dual_cross
        else None
    )

    sub_c = closes[scan_idx]
    bo_mask = (sub_c > or_high) | (sub_c < or_low)
    if not bo_mask.any():
        return None

    first_pos = int(np.argmax(bo_mask))
    if dual_pos is not None and dual_pos <= first_pos:
        return None

    first_idx = int(scan_idx[first_pos])
    init_dir = 1 if closes[first_idx] > or_high else -1

    if spec.mechanism == MECH_BREAKOUT:
        return first_idx, init_dir, or_high, or_low, or_pct

    if spec.mechanism == MECH_RETEST:
        if len(scan_idx) < 3:
            return None
        deadline_min = int(mins[first_idx]) + int(spec.retest_window_mins)
        reentered = False
        for rel_pos, idx in enumerate(scan_idx[first_pos + 1 :], start=first_pos + 1):
            if dual_pos is not None and dual_pos <= rel_pos:
                return None
            m_val = int(mins[idx])
            if m_val > deadline_min:
                break
            px = float(closes[idx])
            if not reentered:
                # Edge Case Invalidation: crossing opposite boundary before pulling back marks setup DEAD
                if (init_dir > 0 and px < or_low) or (init_dir < 0 and px > or_high):
                    return None
                if or_low <= px <= or_high:
                    reentered = True
            else:
                if (init_dir > 0 and px > or_high) or (init_dir < 0 and px < or_low):
                    return int(idx), init_dir, or_high, or_low, or_pct
        return None

    if spec.mechanism == MECH_REVERSAL:
        if len(scan_idx) < 2:
            return None
        rem_idx = scan_idx[first_pos + 1 :]
        if len(rem_idx) == 0:
            return None
        rem_c = closes[rem_idx]
        rev_mask = (rem_c < or_low) if init_dir > 0 else (rem_c > or_high)
        if not rev_mask.any():
            return None
        rev_pos = first_pos + 1 + int(np.argmax(rev_mask))
        if dual_pos is not None and dual_pos <= rev_pos:
            return None
        ent_idx = int(scan_idx[rev_pos])
        return ent_idx, -init_dir, or_high, or_low, or_pct

    return None


def _run_orb_prepared(
    prepared_sessions: List[Tuple[date, date, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    specs: Tuple[SetupSpec, ...],
    cfg: OrbConfig,
) -> pd.DataFrame:
    """Run ORB evaluation over pre-filtered (trade_d, exp_date, dte, mins, opens, highs, lows, closes) tuples."""
    records: List[Dict[str, Any]] = []
    for trade_d, exp_date, dte, mins, opens, highs, lows, closes in prepared_sessions:
        for spec in specs:
            trig = _eval_setup_spec(mins, opens, highs, lows, closes, spec, cfg)
            if trig is None:
                continue
            ent_idx, direction, or_high, or_low, or_pct = trig
            dir_label = "Long" if direction > 0 else "Short"
            if dir_label not in cfg.allow_directions:
                continue

            exec_idx, entry_px, entry_warn, _ = _check_gap_slippage_entry(
                ent_idx, direction, or_high, or_low, opens, closes, mins, cfg
            )
            ex_idx, exit_px, sl_lvl, exit_reason = _simulate_exit(
                exec_idx, direction, or_high, or_low, mins, closes, cfg, entry_px_override=entry_px
            )
            gross_pts = float(direction) * (exit_px - entry_px)
            gross_pct = (gross_pts / entry_px) * 100.0 if entry_px > 0 else 0.0
            cost_pts = entry_px * (cfg.cost_bps_roundtrip / 10000.0)
            net_pts = gross_pts - cost_pts
            net_pct = (net_pts / entry_px) * 100.0 if entry_px > 0 else 0.0

            records.append(
                {
                    "Date": trade_d,
                    "Year": trade_d.year,
                    "Weekday": trade_d.strftime("%a"),
                    "Expiry": exp_date,
                    "DTE": int(dte),
                    "Setup": spec.name,
                    "Direction": dir_label,
                    "OR_High": round(or_high, 2),
                    "OR_Low": round(or_low, 2),
                    "OR_Pct": round(or_pct, 3),
                    "Entry_Time": _fmt_minute(int(mins[exec_idx])),
                    "Entry_Price": round(entry_px, 2),
                    "SL_Level": round(sl_lvl, 2),
                    "Exit_Time": _fmt_minute(int(mins[ex_idx])),
                    "Exit_Price": round(exit_px, 2),
                    "Exit_Reason": exit_reason,
                    "Gross_Points": round(gross_pts, 2),
                    "Net_Points": round(net_pts, 2),
                    "Gross_Pct": round(gross_pct, 4),
                    "Net_Pct": round(net_pct, 4),
                    "Warning": entry_warn,
                }
            )
    return pd.DataFrame(records)


def _prepare_dte_sessions(
    df: pd.DataFrame,
    cfg: OrbConfig,
    holidays_set: Optional[Set[date]] = None,
) -> Tuple[List[Tuple[date, date, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]], int]:
    sessions = prepare_sessions(df, min_session_bars=cfg.min_session_bars)
    hols = get_holidays(background_refresh=True) if holidays_set is None else holidays_set
    excluded_dtes = set(cfg.exclude_dtes)
    eligible = []
    for trade_d, mins, opens, highs, lows, closes in sessions:
        exp_date, dte = get_expiry_and_dte(trade_d, hols, is_index=cfg.is_index)
        if dte in excluded_dtes:
            continue
        eligible.append((trade_d, exp_date, dte, mins, opens, highs, lows, closes))
    return eligible, len(sessions)


def run_orb_backtest(
    df: pd.DataFrame,
    config: Optional[OrbConfig] = None,
    holidays_set: Optional[Set[date]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Execute Mode A ORB backtest across all valid sessions in `df`.
    Returns (trades_df, summary_dict).
    """
    cfg = config or OrbConfig()
    specs = resolve_setup_specs(cfg)
    prepared, raw_count = _prepare_dte_sessions(df, cfg, holidays_set=holidays_set)
    trades_df = _run_orb_prepared(prepared, specs, cfg)
    summary = summarize_orb_trades(
        trades_df,
        total_sessions=len(prepared),
        setup_order=[s.name for s in specs],
    )
    summary["raw_sessions"] = raw_count
    summary["eligible_sessions"] = len(prepared)
    summary["session_dates"] = tuple(p[0] for p in prepared)
    return trades_df, summary


def _compute_group_stats(sub: pd.DataFrame, total_sessions: int) -> Dict[str, Any]:
    if sub.empty:
        return {
            "Trades": 0,
            "Trigger_%": 0.0,
            "Win_Rate_%": 0.0,
            "Profit_Factor": 0.0,
            "Expectancy_%": 0.0,
            "Total_Net_Pts": 0.0,
            "Simple_Ret_%": 0.0,
            "Compounded_Ret_%": 0.0,
            "Max_DD_%": 0.0,
            "Avg_Win_%": 0.0,
            "Avg_Loss_%": 0.0,
            "Best_%": 0.0,
            "Worst_%": 0.0,
            "Sharpe": 0.0,
        }

    net_pct = sub["Net_Pct"].to_numpy(dtype=np.float64)
    net_pts = sub["Net_Points"].to_numpy(dtype=np.float64)
    n = len(net_pct)
    wins = net_pct > 0.0
    losses = net_pct < 0.0
    win_rate = (float(wins.sum()) / n) * 100.0
    gross_win = float(net_pct[wins].sum()) if wins.any() else 0.0
    gross_loss = float(abs(net_pct[losses].sum())) if losses.any() else 0.0
    pf = (gross_win / gross_loss) if gross_loss > 0 else (float("inf") if gross_win > 0 else 0.0)

    ordered = sub.sort_values(["Date", "Entry_Time"], kind="mergesort")
    ord_pct = ordered["Net_Pct"].to_numpy(dtype=np.float64)
    eq = np.cumprod(1.0 + ord_pct / 100.0)
    peaks = np.maximum.accumulate(np.concatenate(([1.0], eq)))[1:]
    dd = ((eq - peaks) / peaks) * 100.0
    max_dd = float(abs(dd.min())) if len(dd) else 0.0
    comp_ret = (float(eq[-1]) - 1.0) * 100.0 if len(eq) else 0.0

    # Annualized Sharpe across all evaluated sessions (inactive sessions count as 0.0% return)
    daily_trade_ret = ordered.groupby("Date", sort=True)["Net_Pct"].sum().to_numpy(dtype=np.float64)
    if total_sessions > len(daily_trade_ret):
        padded = np.zeros(total_sessions, dtype=np.float64)
        padded[: len(daily_trade_ret)] = daily_trade_ret
        daily_ret = padded
    else:
        daily_ret = daily_trade_ret
    std_d = float(np.std(daily_ret, ddof=1)) if len(daily_ret) > 1 else 0.0
    sharpe = (float(np.mean(daily_ret)) / std_d) * math.sqrt(252.0) if std_d > 0 else 0.0

    return {
        "Trades": n,
        "Trigger_%": round((n / total_sessions) * 100.0, 1) if total_sessions > 0 else 0.0,
        "Win_Rate_%": round(win_rate, 2),
        "Profit_Factor": round(pf, 2) if math.isfinite(pf) else 99.99,
        "Expectancy_%": round(float(np.mean(net_pct)), 4),
        "Total_Net_Pts": round(float(np.sum(net_pts)), 2),
        "Simple_Ret_%": round(float(np.sum(net_pct)), 2),
        "Compounded_Ret_%": round(comp_ret, 2),
        "Max_DD_%": round(max_dd, 2),
        "Avg_Win_%": round(float(net_pct[wins].mean()), 4) if wins.any() else 0.0,
        "Avg_Loss_%": round(float(net_pct[losses].mean()), 4) if losses.any() else 0.0,
        "Best_%": round(float(np.max(net_pct)), 2),
        "Worst_%": round(float(np.min(net_pct)), 2),
        "Sharpe": round(sharpe, 2),
    }


def summarize_orb_trades(
    trades_df: pd.DataFrame,
    total_sessions: int = 0,
    setup_order: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Compute overall KPIs, equity curves, and Setup / DTE / Year / Direction breakdowns."""
    overall = _compute_group_stats(trades_df, total_sessions)
    if trades_df is None or trades_df.empty:
        return {
            "overall": overall,
            "by_setup": pd.DataFrame(),
            "by_dte": pd.DataFrame(),
            "by_year": pd.DataFrame(),
            "by_direction": pd.DataFrame(),
            "setup_dte_matrix": pd.DataFrame(),
            "equity_curve": pd.DataFrame(),
        }

    ordered_names = list(setup_order) if setup_order else list(dict.fromkeys(trades_df["Setup"].tolist()))
    for s_name in trades_df["Setup"].unique():
        if s_name not in ordered_names:
            ordered_names.append(s_name)

    setup_rows = []
    for s_name in ordered_names:
        sub = trades_df[trades_df["Setup"] == s_name]
        if not sub.empty:
            setup_rows.append({"Setup": s_name, **_compute_group_stats(sub, total_sessions)})

    dte_rows = []
    for dte_val in sorted(trades_df["DTE"].unique()):
        sub = trades_df[trades_df["DTE"] == dte_val]
        dte_rows.append({"DTE": int(dte_val), "Label": "Expiry Day (0 DTE)" if dte_val == 0 else f"{dte_val} DTE", **_compute_group_stats(sub, 0)})

    year_rows = []
    for yr in sorted(trades_df["Year"].unique()):
        sub = trades_df[trades_df["Year"] == yr]
        year_rows.append({"Year": int(yr), **_compute_group_stats(sub, 0)})

    dir_rows = []
    for d_name in ("Long", "Short"):
        sub = trades_df[trades_df["Direction"] == d_name]
        if not sub.empty:
            dir_rows.append({"Direction": d_name, **_compute_group_stats(sub, 0)})

    pivot = trades_df.pivot_table(
        index="Setup",
        columns="DTE",
        values="Net_Pct",
        aggfunc="sum",
        fill_value=0.0,
    )

    # Combined & per-setup daily equity curve
    ordered = trades_df.sort_values(["Date", "Entry_Time"], kind="mergesort")
    daily_tot = ordered.groupby("Date", sort=True)["Net_Pct"].sum().reset_index()
    daily_tot["Combined"] = (np.cumprod(1.0 + daily_tot["Net_Pct"].to_numpy(dtype=np.float64) / 100.0) - 1.0) * 100.0
    eq_df = daily_tot[["Date", "Combined"]].copy()

    for s_name in ordered_names:
        sub = ordered[ordered["Setup"] == s_name]
        if sub.empty:
            continue
        s_daily = sub.groupby("Date", sort=True)["Net_Pct"].sum()
        aligned = eq_df["Date"].map(s_daily).fillna(0.0).to_numpy(dtype=np.float64)
        eq_df[s_name] = (np.cumprod(1.0 + aligned / 100.0) - 1.0) * 100.0

    return {
        "overall": overall,
        "by_setup": pd.DataFrame(setup_rows),
        "by_dte": pd.DataFrame(dte_rows),
        "by_year": pd.DataFrame(year_rows),
        "by_direction": pd.DataFrame(dir_rows),
        "setup_dte_matrix": pivot.round(2),
        "equity_curve": eq_df,
    }


def _run_variant_specs(
    prepared: List[Tuple[date, date, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    variant_specs: Tuple[SetupSpec, ...],
    cfg: OrbConfig,
) -> Dict[str, Dict[str, Any]]:
    tdf = _run_orb_prepared(prepared, variant_specs, cfg)
    out: Dict[str, Dict[str, Any]] = {}
    total_sessions = len(prepared)
    for spec in variant_specs:
        sub = tdf[tdf["Setup"] == spec.name] if not tdf.empty else tdf
        out[spec.name] = _compute_group_stats(sub, total_sessions)
    return out


def compare_orb_variants(
    df: pd.DataFrame,
    config: Optional[OrbConfig] = None,
    holidays_set: Optional[Set[date]] = None,
    regime_threshold_pct: float = 0.5,
    cutoff_minutes: Tuple[Optional[int], ...] = (
        10 * 60 + 30,
        11 * 60,
        11 * 60 + 30,
        12 * 60,
        13 * 60,
        14 * 60,
        None,
    ),
    or_durations: Tuple[int, ...] = (5, 15, 30, 45, 60),
    retest_windows: Tuple[int, ...] = (30, 45, 60, 90, 120),
) -> Dict[str, pd.DataFrame]:
    """
    Evaluate <=X% vs >X% range regimes, entry cutoff timings, OR durations, and retest windows
    side-by-side over the same prepared 1m sessions.
    """
    cfg = config or OrbConfig()
    specs = resolve_setup_specs(cfg)
    prepared, _ = _prepare_dte_sessions(df, cfg, holidays_set=holidays_set)
    if not prepared or not specs:
        empty = pd.DataFrame()
        return {"range_regimes": empty, "cutoff_timings": empty, "or_durations": empty, "retest_windows": empty}

    thr = float(regime_threshold_pct)
    # 1. <= X% vs > X% vs All range regime comparison (one variant spec per (setup, regime))
    regime_defs = [
        (f"<= {thr:.2f}% (Narrow)", RANGE_LTE),
        (f"> {thr:.2f}% (Wide)", RANGE_GT),
        ("All (No Filter)", RANGE_ALL),
    ]
    reg_specs: List[SetupSpec] = []
    reg_lookup: Dict[str, Tuple[str, str]] = {}
    for spec in specs:
        for reg_label, reg_op in regime_defs:
            v_name = f"{spec.name} | {reg_label}"
            reg_specs.append(
                SetupSpec(
                    name=v_name,
                    mechanism=spec.mechanism,
                    or_minutes=spec.or_minutes,
                    range_op=reg_op,
                    range_threshold_pct=thr,
                    cutoff_minute=spec.cutoff_minute,
                    retest_window_mins=spec.retest_window_mins,
                )
            )
            reg_lookup[v_name] = (spec.name, reg_label)

    reg_stats = _run_variant_specs(prepared, tuple(reg_specs), cfg)
    range_rows = [
        {"Setup": reg_lookup[k][0], "Range_Filter": reg_lookup[k][1], **reg_stats[k]}
        for k in reg_lookup
    ]

    # 2. Entry cutoff timing comparison across each active setup
    cut_specs: List[SetupSpec] = []
    cut_lookup: Dict[str, Tuple[str, str, int]] = {}
    for spec in specs:
        for cm in cutoff_minutes:
            c_label = "No Cutoff (15:29)" if cm is None else f"< {_fmt_minute(int(cm))}"
            v_name = f"{spec.name} | {c_label}"
            cut_specs.append(
                SetupSpec(
                    name=v_name,
                    mechanism=spec.mechanism,
                    or_minutes=spec.or_minutes,
                    range_op=spec.range_op,
                    range_threshold_pct=spec.range_threshold_pct,
                    cutoff_minute=cm,
                    retest_window_mins=spec.retest_window_mins,
                )
            )
            cut_lookup[v_name] = (spec.name, c_label, int(cm) if cm is not None else 9999)

    cut_stats = _run_variant_specs(prepared, tuple(cut_specs), cfg)
    cutoff_rows = [
        {"Setup": cut_lookup[k][0], "Cutoff": cut_lookup[k][1], "_sort_min": cut_lookup[k][2], **cut_stats[k]}
        for k in cut_lookup
    ]

    # 3. Opening range duration comparison across each active setup
    or_specs: List[SetupSpec] = []
    or_lookup: Dict[str, Tuple[str, str, int]] = {}
    for spec in specs:
        for or_m in or_durations:
            or_lbl = f"{int(or_m)}m OR"
            v_name = f"{spec.name} | {or_lbl}"
            or_specs.append(
                SetupSpec(
                    name=v_name,
                    mechanism=spec.mechanism,
                    or_minutes=int(or_m),
                    range_op=spec.range_op,
                    range_threshold_pct=spec.range_threshold_pct,
                    cutoff_minute=spec.cutoff_minute,
                    retest_window_mins=spec.retest_window_mins,
                )
            )
            or_lookup[v_name] = (spec.name, or_lbl, int(or_m))

    or_stats = _run_variant_specs(prepared, tuple(or_specs), cfg)
    or_rows = [
        {"Setup": or_lookup[k][0], "OR_Window": or_lookup[k][1], "OR_Minutes": or_lookup[k][2], **or_stats[k]}
        for k in or_lookup
    ]

    # 4. Retest window comparison for active Retest specs
    ret_specs: List[SetupSpec] = []
    ret_lookup: Dict[str, Tuple[str, str, int]] = {}
    for spec in specs:
        if spec.mechanism != MECH_RETEST:
            continue
        for rw in retest_windows:
            rw_lbl = f"Within {int(rw)}m"
            v_name = f"{spec.name} | {rw_lbl}"
            ret_specs.append(
                SetupSpec(
                    name=v_name,
                    mechanism=MECH_RETEST,
                    or_minutes=spec.or_minutes,
                    range_op=spec.range_op,
                    range_threshold_pct=spec.range_threshold_pct,
                    cutoff_minute=spec.cutoff_minute,
                    retest_window_mins=int(rw),
                )
            )
            ret_lookup[v_name] = (spec.name, rw_lbl, int(rw))

    ret_rows: List[Dict[str, Any]] = []
    if ret_specs:
        ret_stats = _run_variant_specs(prepared, tuple(ret_specs), cfg)
        ret_rows = [
            {"Setup": ret_lookup[k][0], "Retest_Window": ret_lookup[k][1], "Window_Mins": ret_lookup[k][2], **ret_stats[k]}
            for k in ret_lookup
        ]

    return {
        "range_regimes": pd.DataFrame(range_rows),
        "cutoff_timings": pd.DataFrame(cutoff_rows),
        "or_durations": pd.DataFrame(or_rows),
        "retest_windows": pd.DataFrame(ret_rows),
    }


def _daily_portfolio_stats(
    daily_ret: np.ndarray,
    trade_ret: np.ndarray,
    trade_pts: np.ndarray,
    total_sessions: int,
) -> Dict[str, Any]:
    """Compute portfolio KPIs using trade-level win/PF and daily-compounded equity/DD/Sharpe."""
    n = int(len(trade_ret))
    if n == 0:
        return _compute_group_stats(pd.DataFrame(), total_sessions)

    wins = trade_ret > 0.0
    losses = trade_ret < 0.0
    win_rate = (float(wins.sum()) / n) * 100.0
    gross_win = float(trade_ret[wins].sum()) if wins.any() else 0.0
    gross_loss = float(abs(trade_ret[losses].sum())) if losses.any() else 0.0
    pf = (gross_win / gross_loss) if gross_loss > 0 else (float("inf") if gross_win > 0 else 0.0)

    d_arr = np.asarray(daily_ret, dtype=np.float64)
    eq = np.cumprod(1.0 + d_arr / 100.0) if len(d_arr) else np.array([1.0], dtype=np.float64)
    peaks = np.maximum.accumulate(np.concatenate(([1.0], eq)))[1:] if len(d_arr) else np.array([1.0], dtype=np.float64)
    dd = ((eq - peaks) / peaks) * 100.0
    max_dd = float(abs(dd.min())) if len(dd) else 0.0
    comp_ret = (float(eq[-1]) - 1.0) * 100.0 if len(eq) else 0.0

    # Pad Sharpe with zero-return evaluated sessions when total_sessions exceeds daily rows
    if total_sessions > len(d_arr):
        padded = np.zeros(total_sessions, dtype=np.float64)
        padded[: len(d_arr)] = d_arr
        sharpe_arr = padded
    else:
        sharpe_arr = d_arr
    std_d = float(np.std(sharpe_arr, ddof=1)) if len(sharpe_arr) > 1 else 0.0
    sharpe = (float(np.mean(sharpe_arr)) / std_d) * math.sqrt(252.0) if std_d > 0 else 0.0

    return {
        "Trades": n,
        "Trigger_%": round((n / total_sessions) * 100.0, 1) if total_sessions > 0 else 0.0,
        "Win_Rate_%": round(win_rate, 2),
        "Profit_Factor": round(pf, 2) if math.isfinite(pf) else 99.99,
        "Expectancy_%": round(float(np.mean(trade_ret)), 4),
        "Total_Net_Pts": round(float(np.sum(trade_pts)), 2),
        "Simple_Ret_%": round(float(np.sum(trade_ret)), 2),
        "Compounded_Ret_%": round(comp_ret, 2),
        "Max_DD_%": round(max_dd, 2),
        "Avg_Win_%": round(float(trade_ret[wins].mean()), 4) if wins.any() else 0.0,
        "Avg_Loss_%": round(float(trade_ret[losses].mean()), 4) if losses.any() else 0.0,
        "Best_%": round(float(np.max(trade_ret)), 2),
        "Worst_%": round(float(np.min(trade_ret)), 2),
        "Sharpe": round(sharpe, 2),
    }


def combine_strategy_runs(
    entries: Tuple[PortfolioEntry, ...] | List[PortfolioEntry],
    allocation_mode: str = ALLOC_ADDITIVE,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Combine independently executed ORB strategies into a weighted portfolio.
    - allocation_mode == 'additive': uses each entry's weight as a direct multiplier (default 1.0x per strategy).
    - allocation_mode == 'normalized': scales active weights to sum to 1.0 (100% total capital split).
    Returns (combined_trades_df, portfolio_summary_dict).
    """
    active = [e for e in entries if float(e.weight) > 0.0]
    if not active:
        empty = pd.DataFrame()
        return empty, {
            "overall": _compute_group_stats(empty, 0),
            "by_strategy": empty,
            "by_dte": empty,
            "by_year": empty,
            "by_direction": empty,
            "strategy_dte_matrix": empty,
            "equity_curve": empty,
            "drawdown_curve": empty,
            "correlation_matrix": empty,
            "eligible_sessions": 0,
        }

    raw_weight_sum = sum(float(e.weight) for e in active)
    # Disambiguate duplicate labels if two entries happen to share the same name
    used_labels: Dict[str, int] = {}
    unique_labels: List[str] = []
    for e in active:
        cnt = used_labels.get(e.label, 0) + 1
        used_labels[e.label] = cnt
        unique_labels.append(e.label if cnt == 1 else f"{e.label} #{cnt}")

    all_date_set: Set[date] = set()
    max_sessions = 0
    for e in active:
        all_date_set.update(e.session_dates)
        if e.trades_df is not None and not e.trades_df.empty:
            all_date_set.update(e.trades_df["Date"].tolist())
        sess_n = len(e.session_dates) if e.session_dates else int(e.total_sessions)
        if sess_n > max_sessions:
            max_sessions = sess_n

    all_dates = sorted(all_date_set)
    total_sessions = max(len(all_dates), max_sessions)

    daily_cols: Dict[str, np.ndarray] = {}
    tagged_frames: List[pd.DataFrame] = []
    strategy_rows: List[Dict[str, Any]] = []
    date_index = pd.Index(all_dates, name="Date") if all_dates else pd.Index([], name="Date")

    for e, lbl in zip(active, unique_labels):
        eff_w = (
            (float(e.weight) / raw_weight_sum)
            if (allocation_mode == ALLOC_NORMALIZED and raw_weight_sum > 0)
            else float(e.weight)
        )
        tdf = e.trades_df.copy() if (e.trades_df is not None and not e.trades_df.empty) else pd.DataFrame()
        n_sess_e = len(e.session_dates) if e.session_dates else (int(e.total_sessions) or total_sessions)

        if not tdf.empty:
            tdf["Strategy"] = lbl
            tdf["Symbol"] = e.symbol
            tdf["Weight"] = round(eff_w, 4)
            tdf["Weighted_Net_Pct"] = (tdf["Net_Pct"].astype(float) * eff_w).round(4)
            tdf["Weighted_Net_Pts"] = (tdf["Net_Points"].astype(float) * eff_w).round(2)
            tagged_frames.append(tdf)

            s_daily_series = tdf.groupby("Date", sort=True)["Weighted_Net_Pct"].sum()
            aligned_daily = date_index.map(s_daily_series).fillna(0.0).to_numpy(dtype=np.float64)
            w_stats = _daily_portfolio_stats(
                aligned_daily,
                tdf["Weighted_Net_Pct"].to_numpy(dtype=np.float64),
                tdf["Weighted_Net_Pts"].to_numpy(dtype=np.float64),
                total_sessions=n_sess_e,
            )
            raw_stats = _compute_group_stats(tdf, n_sess_e)
        else:
            aligned_daily = np.zeros(len(date_index), dtype=np.float64)
            w_stats = _compute_group_stats(pd.DataFrame(), n_sess_e)
            raw_stats = w_stats

        daily_cols[lbl] = aligned_daily
        strategy_rows.append(
            {
                "Strategy": lbl,
                "Symbol": e.symbol,
                "Weight": round(eff_w * 100.0, 1) if allocation_mode == ALLOC_NORMALIZED else round(eff_w, 2),
                "Standalone_Ret_%": raw_stats["Compounded_Ret_%"],
                **w_stats,
            }
        )

    combined_trades = (
        pd.concat(tagged_frames, ignore_index=True)
        .sort_values(["Date", "Entry_Time", "Strategy"], kind="mergesort")
        .reset_index(drop=True)
        if tagged_frames
        else pd.DataFrame()
    )

    if combined_trades.empty or not all_dates:
        empty = pd.DataFrame()
        return combined_trades, {
            "overall": _compute_group_stats(empty, total_sessions),
            "by_strategy": pd.DataFrame(strategy_rows),
            "by_dte": empty,
            "by_year": empty,
            "by_direction": empty,
            "strategy_dte_matrix": empty,
            "equity_curve": empty,
            "drawdown_curve": empty,
            "correlation_matrix": empty,
            "eligible_sessions": total_sessions,
        }

    daily_df = pd.DataFrame(daily_cols, index=date_index)
    port_daily = daily_df.sum(axis=1).to_numpy(dtype=np.float64)
    port_stats = _daily_portfolio_stats(
        port_daily,
        combined_trades["Weighted_Net_Pct"].to_numpy(dtype=np.float64),
        combined_trades["Weighted_Net_Pts"].to_numpy(dtype=np.float64),
        total_sessions=total_sessions,
    )

    strategy_rows.append(
        {
            "Strategy": "Portfolio (Combined)",
            "Symbol": "ALL",
            "Weight": 100.0 if allocation_mode == ALLOC_NORMALIZED else round(raw_weight_sum, 2),
            "Standalone_Ret_%": port_stats["Compounded_Ret_%"],
            **port_stats,
        }
    )

    # Equity curve & drawdown across all dates
    port_eq = (np.cumprod(1.0 + port_daily / 100.0) - 1.0) * 100.0
    port_eq_mult = 1.0 + port_eq / 100.0
    port_peaks = np.maximum.accumulate(np.concatenate(([1.0], port_eq_mult)))[1:]
    port_dd = ((port_eq_mult - port_peaks) / port_peaks) * 100.0

    eq_df = pd.DataFrame({"Date": all_dates, "Portfolio (Combined)": np.round(port_eq, 3)})
    for lbl in unique_labels:
        s_eq = (np.cumprod(1.0 + daily_cols[lbl] / 100.0) - 1.0) * 100.0
        eq_df[lbl] = np.round(s_eq, 3)

    dd_df = pd.DataFrame({"Date": all_dates, "Drawdown_%": np.round(port_dd, 3)})

    # Daily return correlation matrix across active strategies
    if len(unique_labels) >= 2 and len(daily_df) > 1:
        corr_df = daily_df.corr().fillna(0.0).round(2)
        for lbl in unique_labels:
            corr_df.loc[lbl, lbl] = 1.0
    elif len(unique_labels) == 1:
        corr_df = pd.DataFrame([[1.0]], index=unique_labels, columns=unique_labels)
    else:
        corr_df = pd.DataFrame()

    # DTE / Year / Direction breakdowns using daily-aggregated weighted returns
    def _group_breakdown(group_col: str, keys: List[Any], label_fn=None) -> pd.DataFrame:
        rows: List[Dict[str, Any]] = []
        for k in keys:
            sub = combined_trades[combined_trades[group_col] == k]
            if sub.empty:
                continue
            d_ret = sub.groupby("Date", sort=True)["Weighted_Net_Pct"].sum().to_numpy(dtype=np.float64)
            stats = _daily_portfolio_stats(
                d_ret,
                sub["Weighted_Net_Pct"].to_numpy(dtype=np.float64),
                sub["Weighted_Net_Pts"].to_numpy(dtype=np.float64),
                total_sessions=0,
            )
            row: Dict[str, Any] = {group_col: int(k) if group_col in ("DTE", "Year") else k}
            if label_fn is not None:
                row["Label"] = label_fn(k)
            row.update(stats)
            rows.append(row)
        return pd.DataFrame(rows)

    by_dte = _group_breakdown(
        "DTE",
        sorted(combined_trades["DTE"].unique()),
        label_fn=lambda d: "Expiry Day (0 DTE)" if int(d) == 0 else f"{int(d)} DTE",
    )
    by_year = _group_breakdown("Year", sorted(combined_trades["Year"].unique()))
    by_dir = _group_breakdown("Direction", [d for d in ("Long", "Short") if d in set(combined_trades["Direction"])])

    pivot = combined_trades.pivot_table(
        index="Strategy",
        columns="DTE",
        values="Weighted_Net_Pct",
        aggfunc="sum",
        fill_value=0.0,
    ).round(2)

    return combined_trades, {
        "overall": port_stats,
        "by_strategy": pd.DataFrame(strategy_rows),
        "by_dte": by_dte,
        "by_year": by_year,
        "by_direction": by_dir,
        "strategy_dte_matrix": pivot,
        "equity_curve": eq_df,
        "drawdown_curve": dd_df,
        "correlation_matrix": corr_df,
        "eligible_sessions": total_sessions,
    }
