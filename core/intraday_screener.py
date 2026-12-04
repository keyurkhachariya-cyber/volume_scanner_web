"""
Intraday Stock Screener & Selection Engine (v2 Specification — Standalone Strategy).

Implements the deterministic 5-stage intraday selection pipeline for NSE/BSE equities:
1. IST Market Session State Machine (08:30 – 15:20 IST)
2. Stage 1: Hard Regulatory Exclusions (Series EQ, ASM/GSM, Circuit Guardrail, Liquidity, Ex-Date)
3. Stage 2: Microstructure & Volatility Scoring (L1 Spread, Wilder ATR_14, Statutory Edge Ratio)
4. Stage 3: Catalysts & Sector Diversification (24h freshness rule, 1–2 stocks/sector cap)
5. Stage 4: Technical Validation (Cumulative VWAP pullback/bounce, 15m ORB Exhaustion, Vol Surge, Excess RS)
6. Stage 5: Composite Ranking, No-Trade Regime Trigger, Risk-First MIS Position Sizing, & JSON Contract
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, datetime, time
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from core.holidays import get_holidays
from core.utils import IST, localize_ist

DEFAULT_TICK_SIZE = Decimal("0.05")
DEFAULT_CAPITAL_INR = Decimal("100000")
DEFAULT_MAX_RISK_PCT = Decimal("0.01")
DEFAULT_MAX_NOTIONAL_PCT = Decimal("0.50")
DEFAULT_MIS_MARGIN_RATE = Decimal("0.20")  # SEBI Group-1 5x MIS peak margin (20%)
STATUTORY_ROUND_TRIP_FRICTION_RATE = 0.0006  # 6 bps (STT, exchange, SEBI, stamp, GST)

SESSION_PRE_MARKET_MACRO = "PRE_MARKET_MACRO"
SESSION_PRE_OPEN_COLLECTION = "PRE_OPEN_COLLECTION"
SESSION_EQUILIBRIUM_PRICE = "EQUILIBRIUM_PRICE"
SESSION_OPENING_RANGE = "OPENING_RANGE"
SESSION_PRIMARY_SCREENER = "PRIMARY_SCREENER"
SESSION_ACTIVE_MONITORING = "ACTIVE_MONITORING"
SESSION_MANAGE_ONLY = "MANAGE_ONLY"
SESSION_MIS_SQUAREOFF = "MIS_SQUAREOFF"
SESSION_MARKET_CLOSED = "MARKET_CLOSED"

REGIME_ACTIVE = "ACTIVE"
REGIME_NO_TRADE = "NO_TRADE"

BIAS_BULLISH = "BULLISH"
BIAS_BEARISH = "BEARISH"
BIAS_NEUTRAL = "NEUTRAL"

CATALYST_EARNINGS_SURPRISE = "EARNINGS_SURPRISE"
CATALYST_ORDER_WIN_REGULATORY = "ORDER_WIN_REGULATORY"
CATALYST_SECTOR_TAILWIND = "SECTOR_TAILWIND"
CATALYST_NONE = "NONE"

VOL_WINDOW_SLIDING = "sliding_15m"
VOL_WINDOW_FIXED = "fixed_bucket"


@dataclass(frozen=True)
class SessionStateInfo:
    """Current IST session state and operational permissions."""

    state: str
    as_of_ist: str
    is_trading_day: bool
    trading_freeze: bool
    allow_new_entries: bool
    must_squareoff: bool
    note: str


@dataclass(frozen=True)
class ScreenerConfig:
    """Configurable thresholds and defaults for the v2 Intraday Stock Screener."""

    capital_inr: Decimal = DEFAULT_CAPITAL_INR
    max_risk_pct: Decimal = DEFAULT_MAX_RISK_PCT
    max_notional_pct: Decimal = DEFAULT_MAX_NOTIONAL_PCT
    mis_margin_rate: Decimal = DEFAULT_MIS_MARGIN_RATE
    tick_size: Decimal = DEFAULT_TICK_SIZE

    min_watchlist_size: int = 2
    target_min_watchlist: int = 3
    max_watchlist_size: int = 5
    max_per_sector: int = 2

    # Stage 1: Regulatory Guardrails
    allowed_series: Tuple[str, ...] = ("EQ",)
    rejected_series: Tuple[str, ...] = ("BE", "BZ", "ST", "XT", "SM")
    min_static_band_non_fno_pct: float = 5.0
    circuit_atr_buffer_mult: float = 0.5
    skip_narrow_fno_flex_band: bool = True
    min_adv_20d: int = 100_000
    min_turnover_inr: float = 50_000_000.0  # ₹5,00,00,000 (5 Cr)

    # Stage 2: Microstructure & Volatility
    max_spread_pct: float = 0.10
    allow_missing_spread_fallback: bool = True
    min_rel_atr_pct: float = 1.50
    max_rel_atr_pct: float = 3.50
    enforce_max_atr_hard: bool = True
    min_statutory_edge_ratio: float = 15.0
    friction_rate: float = STATUTORY_ROUND_TRIP_FRICTION_RATE

    # Stage 3: Catalysts & Sector Alignment
    earnings_surprise_min_pct: float = 5.0
    sector_tailwind_min_pct: float = 0.40
    block_sector_headwind: bool = True
    sector_headwind_max_pct: float = 0.40
    catalyst_freshness_hours: float = 24.0

    # Stage 4: Technicals
    vwap_tolerance_pct: float = 0.15  # 0.9985 / 1.0015
    max_or_atr_exhaustion_ratio: float = 0.75
    min_vol_surge_15m: float = 1.50
    vol_window_mode: str = VOL_WINDOW_SLIDING
    min_excess_rs_pct: float = 1.00
    min_open_body_pct: float = 0.25
    min_abs_stock_chg_pct: float = 0.50
    gap_counter_min_pct: float = 0.50
    min_gap_reversal_open_chg_pct: float = 1.00
    require_active_or_after: Optional[time] = time(10, 0)
    max_vwap_stretch_atr_mult: float = 0.70
    max_vwap_stretch_pct: float = 2.00
    min_live_vol_pace_ratio: float = 0.80

    # Stage 5: Regime & Entry/SL/Target defaults
    min_nifty_range_pct: float = 0.30
    max_vix_spike_pct: float = 8.0
    block_new_entries_in_opening_range: bool = True
    block_new_entries_in_manage_only: bool = True
    block_new_entries_in_mis_squareoff: bool = True
    block_new_entries_when_market_closed: bool = False
    new_entry_cutoff_time: Optional[time] = time(15, 0)
    min_atr_sl_mult: float = 0.35
    max_atr_sl_mult: float = 1.00
    max_entry_chase_pct: float = 0.15
    take_profit_r_mult: Optional[float] = 2.0
    enforce_portfolio_mis_cap: bool = True

    # Composite Ranking Weights (sum to 1.0)
    weight_microstructure: float = 0.25
    weight_technicals: float = 0.40
    weight_catalyst: float = 0.25
    weight_macro: float = 0.10


@dataclass
class StockCandidate:
    """Normalized market, regulatory, technical, and catalyst snapshot for one stock."""

    ticker: str
    sector: str = "UNKNOWN"
    series: str = "EQ"
    is_fno: bool = True

    # Surveillance & Corporate Actions
    in_short_term_asm: bool = False
    in_long_term_asm: bool = False
    in_gsm: bool = False
    has_unadjusted_corp_action_ex_date: bool = False
    corp_action_note: str = ""

    # Circuit & Liquidity
    static_band_pct: Optional[float] = None
    upper_circuit_limit: Optional[float] = None
    lower_circuit_limit: Optional[float] = None
    adv_20d: float = 0.0
    turnover_20d_inr: float = 0.0
    today_turnover_inr: float = 0.0

    # Quote & Microstructure
    ltp: float = 0.0
    prev_close: float = 0.0
    day_open: float = 0.0
    best_bid: Optional[float] = None
    best_ask: Optional[float] = None
    daily_atr_14: Optional[float] = None

    # Intraday Opening Range, VWAP, Volume & RS
    or_high: Optional[float] = None
    or_low: Optional[float] = None
    vwap: Optional[float] = None
    pullback_5m_low: Optional[float] = None
    bounce_5m_high: Optional[float] = None
    current_15m_volume: float = 0.0
    avg_15m_vol_20d: float = 0.0
    live_vol_pace_ratio: Optional[float] = None
    stock_chg_pct: Optional[float] = None

    # Pre-open & Catalysts
    equilibrium_price: Optional[float] = None
    gap_pct: Optional[float] = None
    catalyst_type: str = CATALYST_NONE
    earnings_surprise_pct: Optional[float] = None
    has_material_order_or_reg_catalyst: bool = False
    catalyst_age_hours: Optional[float] = None
    catalyst_summary: str = ""
    sector_index_chg_pct: Optional[float] = None


@dataclass
class MacroSnapshot:
    """Pre-market macro indicators and live Nifty 50 / India VIX regime telemetry."""

    sp500_chg_pct: Optional[float] = None
    nasdaq_chg_pct: Optional[float] = None
    gift_nifty_chg_pct: Optional[float] = None
    brent_crude_chg_pct: Optional[float] = None
    usdinr_chg_pct: Optional[float] = None

    nifty_ltp: Optional[float] = None
    nifty_prev_close: Optional[float] = None
    nifty_chg_pct: Optional[float] = None
    nifty_range_pct: Optional[float] = None
    nifty_range_window: str = "09:15-09:30"

    india_vix: Optional[float] = None
    india_vix_prev_close: Optional[float] = None
    india_vix_chg_pct: Optional[float] = None

    macro_bias: str = BIAS_NEUTRAL
    macro_score: float = 0.0
    notes: List[str] = field(default_factory=list)


def round_to_tick(
    price: Decimal | float,
    tick_size: Decimal = DEFAULT_TICK_SIZE,
    rounding: str = ROUND_HALF_UP,
) -> Decimal:
    """Snap a price cleanly to the nearest NSE tick (default ₹0.05)."""
    d_price = price if isinstance(price, Decimal) else Decimal(str(price))
    if tick_size <= Decimal("0"):
        return d_price
    steps = (d_price / tick_size).to_integral_value(rounding=rounding)
    return (steps * tick_size).quantize(tick_size)


def _to_ist_datetime(now_ist: Optional[datetime]) -> datetime:
    if now_ist is None:
        return datetime.now(IST)
    if now_ist.tzinfo is None:
        return localize_ist(now_ist)
    return now_ist.astimezone(IST)


def resolve_session_state(
    now_ist: Optional[datetime] = None,
    holidays_set: Optional[Set[date]] = None,
) -> SessionStateInfo:
    """Resolve the current IST market session state from 08:30 to 15:20 IST."""
    now = _to_ist_datetime(now_ist)

    holidays = get_holidays() if holidays_set is None else holidays_set
    is_trading = now.weekday() < 5 and now.date() not in holidays
    as_of_str = now.strftime("%Y-%m-%d %H:%M:%S IST")

    if not is_trading:
        return SessionStateInfo(
            state=SESSION_MARKET_CLOSED,
            as_of_ist=as_of_str,
            is_trading_day=False,
            trading_freeze=True,
            allow_new_entries=False,
            must_squareoff=False,
            note="Weekend or NSE holiday — live session inactive.",
        )

    t = now.time()
    windows: Tuple[Tuple[time, time, str, bool, bool, bool, str], ...] = (
        (
            time(8, 30),
            time(9, 0),
            SESSION_PRE_MARKET_MACRO,
            True,
            False,
            False,
            "Ingest global macro & NSE master surveillance files.",
        ),
        (
            time(9, 0),
            time(9, 8),
            SESSION_PRE_OPEN_COLLECTION,
            True,
            False,
            False,
            "NSE pre-open call auction order entry window.",
        ),
        (
            time(9, 8),
            time(9, 15),
            SESSION_EQUILIBRIUM_PRICE,
            True,
            False,
            False,
            "Capture pre-open equilibrium prices & overnight gaps.",
        ),
        (
            time(9, 15),
            time(9, 30),
            SESSION_OPENING_RANGE,
            True,
            False,
            False,
            "Construct 15-min Opening Range & cumulative VWAP; trading freeze enforced.",
        ),
        (
            time(9, 30),
            time(9, 35),
            SESSION_PRIMARY_SCREENER,
            False,
            True,
            False,
            "Run Stages 1–5 and publish top 3–5 watchlist JSON payload.",
        ),
        (
            time(9, 35),
            time(14, 30),
            SESSION_ACTIVE_MONITORING,
            False,
            True,
            False,
            "Monitor live ticks against ORB/VWAP triggers and rolling regime.",
        ),
        (
            time(14, 30),
            time(15, 10),
            SESSION_MANAGE_ONLY,
            False,
            False,
            False,
            "Manage open positions & stops only; no new intraday entries.",
        ),
        (
            time(15, 10),
            time(15, 20),
            SESSION_MIS_SQUAREOFF,
            True,
            False,
            True,
            "Discontinue tracking and square off open MIS positions before RMS.",
        ),
    )

    for start_t, end_t, state_name, freeze, allow_entry, squareoff, note in windows:
        if start_t <= t < end_t or (state_name == SESSION_MIS_SQUAREOFF and t == time(15, 20)):
            return SessionStateInfo(
                state=state_name,
                as_of_ist=as_of_str,
                is_trading_day=True,
                trading_freeze=freeze,
                allow_new_entries=allow_entry,
                must_squareoff=squareoff,
                note=note,
            )

    return SessionStateInfo(
        state=SESSION_MARKET_CLOSED,
        as_of_ist=as_of_str,
        is_trading_day=True,
        trading_freeze=True,
        allow_new_entries=False,
        must_squareoff=t > time(15, 20),
        note="Outside active 08:30–15:20 IST session window.",
    )


def compute_wilder_atr(
    highs: Sequence[float] | np.ndarray,
    lows: Sequence[float] | np.ndarray,
    closes: Sequence[float] | np.ndarray,
    period: int = 14,
) -> Optional[float]:
    """
    Compute Wilder's 14-period Average True Range on completed daily OHLC bars.
    Requires at least `period + 1` valid bars so bar `1` has a valid prior close.
    """
    if period <= 0:
        return None
    h = np.asarray(highs, dtype=np.float64)
    l = np.asarray(lows, dtype=np.float64)
    c = np.asarray(closes, dtype=np.float64)
    n = min(len(h), len(l), len(c))
    if n < period + 1:
        return None
    h, l, c = h[-n:], l[-n:], c[-n:]
    valid = np.isfinite(h) & np.isfinite(l) & np.isfinite(c) & (h > 0) & (l > 0) & (c > 0)
    if not valid.all():
        h, l, c = h[valid], l[valid], c[valid]
    if len(c) < period + 1:
        return None

    tr = np.maximum(
        h[1:] - l[1:],
        np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])),
    )
    if len(tr) < period:
        return None

    atr = float(np.mean(tr[:period]))
    alpha_prev = float(period - 1)
    inv_period = 1.0 / float(period)
    for val in tr[period:]:
        atr = (atr * alpha_prev + float(val)) * inv_period
    return atr if math.isfinite(atr) and atr > 0.0 else None


def compute_macro_bias(macro: MacroSnapshot) -> MacroSnapshot:
    """
    Derive deterministic pre-market macro bias (BULLISH / BEARISH / NEUTRAL) from global cues:
    - Positive weights for GIFT Nifty, S&P 500, Nasdaq
    - Negative weights for sharp spikes in Brent Crude and USD/INR
    """
    weighted_sum = 0.0
    total_weight = 0.0
    notes: List[str] = list(macro.notes)

    positive_inputs = (
        ("GIFT Nifty", macro.gift_nifty_chg_pct, 0.45),
        ("S&P 500", macro.sp500_chg_pct, 0.25),
        ("Nasdaq", macro.nasdaq_chg_pct, 0.15),
    )
    for label, val, w in positive_inputs:
        if val is not None and math.isfinite(val):
            weighted_sum += float(val) * w
            total_weight += w
            notes.append(f"{label}: {val:+.2f}%")

    # Rising Brent crude (>+1.5%) or surging USD/INR (>+0.4%) are macro headwinds for India
    if macro.brent_crude_chg_pct is not None and math.isfinite(macro.brent_crude_chg_pct):
        brent = float(macro.brent_crude_chg_pct)
        weighted_sum -= 0.10 * (brent * 0.5)
        total_weight += 0.10
        notes.append(f"Brent: {brent:+.2f}%")
    if macro.usdinr_chg_pct is not None and math.isfinite(macro.usdinr_chg_pct):
        fx = float(macro.usdinr_chg_pct)
        weighted_sum -= 0.05 * fx
        total_weight += 0.05
        notes.append(f"USD/INR: {fx:+.2f}%")

    score = (weighted_sum / total_weight) if total_weight > 0.0 else 0.0
    if score >= 0.30:
        bias = BIAS_BULLISH
    elif score <= -0.30:
        bias = BIAS_BEARISH
    else:
        bias = BIAS_NEUTRAL

    return MacroSnapshot(
        sp500_chg_pct=macro.sp500_chg_pct,
        nasdaq_chg_pct=macro.nasdaq_chg_pct,
        gift_nifty_chg_pct=macro.gift_nifty_chg_pct,
        brent_crude_chg_pct=macro.brent_crude_chg_pct,
        usdinr_chg_pct=macro.usdinr_chg_pct,
        nifty_ltp=macro.nifty_ltp,
        nifty_prev_close=macro.nifty_prev_close,
        nifty_chg_pct=macro.nifty_chg_pct,
        nifty_range_pct=macro.nifty_range_pct,
        nifty_range_window=macro.nifty_range_window,
        india_vix=macro.india_vix,
        india_vix_prev_close=macro.india_vix_prev_close,
        india_vix_chg_pct=macro.india_vix_chg_pct,
        macro_bias=bias,
        macro_score=round(score, 4),
        notes=notes,
    )


def evaluate_stage1_regulatory(
    cand: StockCandidate,
    cfg: ScreenerConfig,
) -> Tuple[bool, List[str], Dict[str, Any]]:
    """Stage 1 binary safety guardrails: EQ series, ASM/GSM, circuit bands, liquidity, ex-date."""
    reasons: List[str] = []
    series_norm = (cand.series or "").strip().upper()
    if series_norm in cfg.rejected_series or series_norm not in cfg.allowed_series:
        reasons.append(f"SERIES_REJECTED:{series_norm or 'EMPTY'}")

    if cand.in_short_term_asm:
        reasons.append("SURVEILLANCE_ST_ASM")
    if cand.in_long_term_asm:
        reasons.append("SURVEILLANCE_LT_ASM")
    if cand.in_gsm:
        reasons.append("SURVEILLANCE_GSM")

    if (
        not cand.is_fno
        and cand.static_band_pct is not None
        and cand.static_band_pct <= cfg.min_static_band_non_fno_pct
    ):
        reasons.append(f"STATIC_BAND_LE_{cfg.min_static_band_non_fno_pct:g}PCT")

    atr = cand.daily_atr_14
    dist_upper: Optional[float] = None
    dist_lower: Optional[float] = None
    # Broker quote feeds (e.g. Upstox) sometimes report a narrow ±3% rolling flex operating range
    # on "No Band" F&O equities instead of the true 10%+ exchange freeze band.
    is_narrow_fno_flex = False
    if (
        cfg.skip_narrow_fno_flex_band
        and cand.is_fno
        and cand.static_band_pct is None
        and cand.upper_circuit_limit is not None
        and cand.lower_circuit_limit is not None
        and cand.ltp > 0.0
    ):
        band_span_pct = ((cand.upper_circuit_limit - cand.lower_circuit_limit) / cand.ltp) * 100.0
        if 0.0 < band_span_pct < 9.0:
            is_narrow_fno_flex = True

    if atr is not None and atr > 0.0 and cand.ltp > 0.0 and not is_narrow_fno_flex:
        min_buffer = cfg.circuit_atr_buffer_mult * atr
        if cand.upper_circuit_limit is not None and cand.upper_circuit_limit > 0.0:
            dist_upper = cand.upper_circuit_limit - cand.ltp
            if dist_upper < min_buffer:
                reasons.append("CIRCUIT_PROXIMITY_UPPER")
        if cand.lower_circuit_limit is not None and cand.lower_circuit_limit > 0.0:
            dist_lower = cand.ltp - cand.lower_circuit_limit
            if dist_lower < min_buffer:
                reasons.append("CIRCUIT_PROXIMITY_LOWER")

    if cand.adv_20d < cfg.min_adv_20d:
        reasons.append("LIQUIDITY_ADV_20D_LOW")

    effective_turnover = max(cand.turnover_20d_inr, cand.today_turnover_inr)
    if effective_turnover < cfg.min_turnover_inr:
        reasons.append("LIQUIDITY_TURNOVER_LOW")

    if cand.has_unadjusted_corp_action_ex_date:
        reasons.append("CORP_ACTION_EX_DATE")

    metrics = {
        "series": series_norm,
        "adv_20d": round(cand.adv_20d, 0),
        "turnover_inr": round(effective_turnover, 2),
        "dist_upper_circuit": round(dist_upper, 2) if dist_upper is not None else None,
        "dist_lower_circuit": round(dist_lower, 2) if dist_lower is not None else None,
    }
    return len(reasons) == 0, reasons, metrics


def evaluate_stage2_microstructure(
    cand: StockCandidate,
    cfg: ScreenerConfig,
) -> Tuple[bool, List[str], Dict[str, Any]]:
    """Stage 2 microstructure & volatility validation: spread, Wilder ATR%, statutory cost edge."""
    reasons: List[str] = []
    spread_pct: Optional[float] = None
    spread_checked = False

    if cand.best_bid is not None and cand.best_ask is not None:
        spread_checked = True
        if cand.best_bid <= 0.0 or cand.best_ask < cand.best_bid:
            reasons.append("INVALID_BID_ASK_DEPTH")
        else:
            spread_pct = ((cand.best_ask - cand.best_bid) / cand.best_bid) * 100.0
            if spread_pct > cfg.max_spread_pct:
                reasons.append("BID_ASK_SPREAD_WIDE")
    elif not cfg.allow_missing_spread_fallback:
        reasons.append("BID_ASK_DEPTH_MISSING")

    rel_atr_pct: Optional[float] = None
    round_trip_friction_inr: Optional[float] = None
    statutory_edge_ratio: Optional[float] = None

    if cand.ltp <= 0.0 or cand.daily_atr_14 is None or cand.daily_atr_14 <= 0.0:
        reasons.append("ATR_OR_LTP_MISSING")
    else:
        rel_atr_pct = (cand.daily_atr_14 / cand.ltp) * 100.0
        round_trip_friction_inr = cand.ltp * cfg.friction_rate
        statutory_edge_ratio = (
            (cand.daily_atr_14 / round_trip_friction_inr)
            if round_trip_friction_inr > 0.0
            else None
        )
        if rel_atr_pct < cfg.min_rel_atr_pct:
            reasons.append("REL_ATR_BELOW_MIN")
        elif cfg.enforce_max_atr_hard and rel_atr_pct > cfg.max_rel_atr_pct:
            reasons.append("REL_ATR_ABOVE_MAX")
        if statutory_edge_ratio is None or statutory_edge_ratio < cfg.min_statutory_edge_ratio:
            reasons.append("STATUTORY_EDGE_LOW")

    # Microstructure sub-score [0..100]: peaks at middle of [1.5%, 3.5%] ATR band + tight spread
    micro_score = 0.0
    if rel_atr_pct is not None and rel_atr_pct > 0.0:
        mid_atr = 0.5 * (cfg.min_rel_atr_pct + cfg.max_rel_atr_pct)
        half_span = max(0.5, 0.5 * (cfg.max_rel_atr_pct - cfg.min_rel_atr_pct))
        atr_fit = max(0.0, 1.0 - abs(rel_atr_pct - mid_atr) / (half_span * 1.4))
        if spread_pct is not None:
            spread_fit = max(0.0, 1.0 - (spread_pct / max(cfg.max_spread_pct, 1e-6)))
        else:
            spread_fit = 0.65
        micro_score = round(100.0 * (0.70 * atr_fit + 0.30 * spread_fit), 2)

    metrics = {
        "spread_pct": round(spread_pct, 4) if spread_pct is not None else None,
        "spread_checked": spread_checked,
        "daily_atr_14": round(cand.daily_atr_14, 2) if cand.daily_atr_14 is not None else None,
        "rel_atr_pct": round(rel_atr_pct, 3) if rel_atr_pct is not None else None,
        "round_trip_friction_inr": round(round_trip_friction_inr, 4) if round_trip_friction_inr is not None else None,
        "statutory_edge_ratio": round(statutory_edge_ratio, 2) if statutory_edge_ratio is not None else None,
        "micro_score": micro_score,
    }
    return len(reasons) == 0, reasons, metrics


def evaluate_stage3_catalyst(
    cand: StockCandidate,
    direction: Optional[str],
    cfg: ScreenerConfig,
) -> Dict[str, Any]:
    """
    Stage 3 catalyst scoring with strict 24h freshness rule (`PRICED_IN` if > 24h old).
    """
    is_stale = cand.catalyst_age_hours is not None and cand.catalyst_age_hours > cfg.catalyst_freshness_hours
    if is_stale:
        return {
            "catalyst_points": 0.0,
            "catalyst_tag": "PRICED_IN",
            "is_fresh": False,
        }

    pts = 0.0
    tag = CATALYST_NONE

    if (
        cand.earnings_surprise_pct is not None
        and abs(cand.earnings_surprise_pct) >= cfg.earnings_surprise_min_pct
    ):
        pts = 100.0
        tag = CATALYST_EARNINGS_SURPRISE
    elif cand.catalyst_type == CATALYST_EARNINGS_SURPRISE:
        pts = 100.0
        tag = CATALYST_EARNINGS_SURPRISE

    if cand.has_material_order_or_reg_catalyst or cand.catalyst_type == CATALYST_ORDER_WIN_REGULATORY:
        if 90.0 > pts:
            pts = 90.0
            tag = CATALYST_ORDER_WIN_REGULATORY

    sec_chg = cand.sector_index_chg_pct
    sector_headwind = False
    if sec_chg is not None:
        tailwind_ok = (
            (direction == "LONG" and sec_chg >= cfg.sector_tailwind_min_pct)
            or (direction == "SHORT" and sec_chg <= -cfg.sector_tailwind_min_pct)
            or (direction is None and abs(sec_chg) >= cfg.sector_tailwind_min_pct)
        )
        headwind_hit = (
            (direction == "LONG" and sec_chg <= -cfg.sector_headwind_max_pct)
            or (direction == "SHORT" and sec_chg >= cfg.sector_headwind_max_pct)
        )
        if tailwind_ok and 50.0 > pts:
            pts = 50.0
            tag = CATALYST_SECTOR_TAILWIND
        elif headwind_hit and pts == 0.0:
            sector_headwind = True
            tag = "SECTOR_HEADWIND"

    return {
        "catalyst_points": pts,
        "catalyst_tag": tag,
        "is_fresh": True,
        "sector_headwind": sector_headwind,
    }


def evaluate_stage4_technicals(
    cand: StockCandidate,
    nifty_chg_pct: Optional[float],
    rel_atr_pct: Optional[float],
    cfg: ScreenerConfig,
    eval_time: Optional[time] = None,
) -> Tuple[bool, Optional[str], List[str], Dict[str, Any]]:
    """
    Stage 4 technical validation (post 09:30 IST):
    - Excess Relative Strength vs Nifty 50 (>= +1.00% Long / <= -1.00% Short)
    - Hybrid day_open + absolute stock_chg_pct directional strength (gap-reversal aware)
    - Cumulative Session VWAP alignment, 5m pullback tolerance, & over-extension ceiling
    - Post-10:00 active OR breakout confirmation (`LTP >= OR_High` Long / `<= OR_Low` Short)
    - 15m ORB Exhaustion Filter (OR_Range_Pct <= 0.75 * Relative_ATR_Pct)
    - 15m Volume Surge (>= 1.50x) + real-time partial-bucket follow-through pace guard
    """
    reasons: List[str] = []
    stock_chg = cand.stock_chg_pct
    if stock_chg is None and cand.prev_close > 0.0 and cand.ltp > 0.0:
        stock_chg = ((cand.ltp - cand.prev_close) / cand.prev_close) * 100.0

    open_chg_pct: Optional[float] = (
        ((cand.ltp - cand.day_open) / cand.day_open) * 100.0
        if cand.day_open > 0.0 and cand.ltp > 0.0
        else None
    )
    gap_from_open_pct: Optional[float] = cand.gap_pct
    if gap_from_open_pct is None and cand.day_open > 0.0 and cand.prev_close > 0.0:
        gap_from_open_pct = ((cand.day_open - cand.prev_close) / cand.prev_close) * 100.0

    excess_rs: Optional[float] = None
    direction: Optional[str] = None
    if stock_chg is not None and nifty_chg_pct is not None:
        excess_rs = stock_chg - nifty_chg_pct
        if excess_rs >= cfg.min_excess_rs_pct:
            direction = "LONG"
        elif excess_rs <= -cfg.min_excess_rs_pct:
            direction = "SHORT"
        else:
            reasons.append("EXCESS_RS_INSUFFICIENT")
    else:
        reasons.append("RS_DATA_MISSING")

    # Hybrid intraday candle alignment & absolute move floor (prevents 0.00% flat stocks triggering purely on weak Nifty,
    # while allowing genuine counter-gap reversals with strong >=1.00% recovery/fade from day_open).
    if direction == "LONG":
        if open_chg_pct is not None and open_chg_pct < cfg.min_open_body_pct:
            reasons.append("INTRADAY_BELOW_OPEN_BODY")
        is_counter_gap_rev = bool(
            gap_from_open_pct is not None
            and gap_from_open_pct <= -cfg.gap_counter_min_pct
            and open_chg_pct is not None
            and open_chg_pct >= cfg.min_gap_reversal_open_chg_pct
        )
        if stock_chg is not None and stock_chg < cfg.min_abs_stock_chg_pct and not is_counter_gap_rev:
            reasons.append("ABS_STOCK_MOVE_LOW")
    elif direction == "SHORT":
        if open_chg_pct is not None and open_chg_pct > -cfg.min_open_body_pct:
            reasons.append("INTRADAY_ABOVE_OPEN_BODY")
        is_counter_gap_rev = bool(
            gap_from_open_pct is not None
            and gap_from_open_pct >= cfg.gap_counter_min_pct
            and open_chg_pct is not None
            and open_chg_pct <= -cfg.min_gap_reversal_open_chg_pct
        )
        if stock_chg is not None and stock_chg > -cfg.min_abs_stock_chg_pct and not is_counter_gap_rev:
            reasons.append("ABS_STOCK_MOVE_LOW")

    # VWAP alignment, pullback tolerance & over-extension ceiling
    vwap_ok = False
    directional_vwap_dist: Optional[float] = None
    if cand.vwap is None or cand.vwap <= 0.0 or cand.ltp <= 0.0:
        reasons.append("VWAP_MISSING")
    elif direction == "LONG":
        tol_floor = cand.vwap * (1.0 - cfg.vwap_tolerance_pct / 100.0)
        pullback_low = cand.pullback_5m_low if cand.pullback_5m_low is not None else cand.ltp
        if cand.ltp > cand.vwap and pullback_low >= tol_floor:
            vwap_ok = True
            directional_vwap_dist = ((cand.ltp - cand.vwap) / cand.vwap) * 100.0
        else:
            if cand.ltp <= cand.vwap:
                reasons.append("LTP_BELOW_VWAP")
            if pullback_low < tol_floor:
                reasons.append("VWAP_PULLBACK_TOO_DEEP")
    elif direction == "SHORT":
        tol_ceil = cand.vwap * (1.0 + cfg.vwap_tolerance_pct / 100.0)
        bounce_high = cand.bounce_5m_high if cand.bounce_5m_high is not None else cand.ltp
        if cand.ltp < cand.vwap and bounce_high <= tol_ceil:
            vwap_ok = True
            directional_vwap_dist = ((cand.vwap - cand.ltp) / cand.vwap) * 100.0
        else:
            if cand.ltp >= cand.vwap:
                reasons.append("LTP_ABOVE_VWAP")
            if bounce_high > tol_ceil:
                reasons.append("VWAP_BOUNCE_TOO_HIGH")

    if vwap_ok and directional_vwap_dist is not None:
        max_stretch = cfg.max_vwap_stretch_pct
        if rel_atr_pct is not None and rel_atr_pct > 0.0 and cfg.max_vwap_stretch_atr_mult > 0.0:
            max_stretch = min(max_stretch, cfg.max_vwap_stretch_atr_mult * rel_atr_pct)
        if max_stretch > 0.0 and directional_vwap_dist > max_stretch:
            vwap_ok = False
            reasons.append("VWAP_OVEREXTENDED")

    # 15-min ORB Exhaustion Filter & Post-10:00 active breakout confirmation
    or_range_pct: Optional[float] = None
    or_headroom = 0.0
    if cand.or_high is None or cand.or_low is None or cand.or_low <= 0.0 or cand.or_high < cand.or_low:
        reasons.append("OPENING_RANGE_MISSING")
    else:
        or_range_pct = ((cand.or_high - cand.or_low) / cand.or_low) * 100.0
        if rel_atr_pct is None or rel_atr_pct <= 0.0:
            reasons.append("ATR_MISSING_FOR_ORB_FILTER")
        else:
            exhaustion_cap = cfg.max_or_atr_exhaustion_ratio * rel_atr_pct
            if or_range_pct > exhaustion_cap:
                reasons.append("ORB_EXHAUSTION_EXCEEDED")
            elif exhaustion_cap > 0.0:
                or_headroom = max(0.0, 1.0 - (or_range_pct / exhaustion_cap))

        if (
            eval_time is not None
            and cfg.require_active_or_after is not None
            and eval_time >= cfg.require_active_or_after
            and cand.ltp > 0.0
        ):
            if direction == "LONG" and cand.ltp < cand.or_high:
                reasons.append("LTP_BELOW_OR_HIGH")
            elif direction == "SHORT" and cand.ltp > cand.or_low:
                reasons.append("LTP_ABOVE_OR_LOW")

    # 15m Volume Surge + real-time follow-through pace guard (catches stale completed spikes that already died)
    vol_surge: Optional[float] = None
    if cand.avg_15m_vol_20d <= 0.0 or cand.current_15m_volume <= 0.0:
        reasons.append("VOL_SURGE_DATA_MISSING")
    else:
        vol_surge = cand.current_15m_volume / cand.avg_15m_vol_20d
        if vol_surge < cfg.min_vol_surge_15m:
            reasons.append("VOL_SURGE_15M_LOW")
        if (
            cand.live_vol_pace_ratio is not None
            and cfg.min_live_vol_pace_ratio > 0.0
            and cand.live_vol_pace_ratio < cfg.min_live_vol_pace_ratio
        ):
            reasons.append("VOL_FOLLOWTHROUGH_FADED")

    # Technical sub-score [0..100]
    rs_norm = min(1.0, abs(excess_rs) / 4.0) if excess_rs is not None else 0.0
    vol_norm = min(1.0, (vol_surge - 1.0) / 3.0) if (vol_surge is not None and vol_surge > 1.0) else 0.0
    vwap_bonus = 1.0 if vwap_ok else 0.0
    tech_score = round(
        100.0 * (0.40 * rs_norm + 0.35 * vol_norm + 0.15 * or_headroom + 0.10 * vwap_bonus),
        2,
    )

    metrics = {
        "stock_chg_pct": round(stock_chg, 2) if stock_chg is not None else None,
        "open_chg_pct": round(open_chg_pct, 2) if open_chg_pct is not None else None,
        "excess_rs_pct": round(excess_rs, 2) if excess_rs is not None else None,
        "or_high": round(cand.or_high, 2) if cand.or_high is not None else None,
        "or_low": round(cand.or_low, 2) if cand.or_low is not None else None,
        "or_range_pct": round(or_range_pct, 3) if or_range_pct is not None else None,
        "vwap": round(cand.vwap, 2) if cand.vwap is not None else None,
        "vol_surge_15m": round(vol_surge, 2) if vol_surge is not None else None,
        "live_vol_pace_ratio": cand.live_vol_pace_ratio,
        "tech_score": tech_score,
    }
    return len(reasons) == 0, direction, reasons, metrics


def compute_entry_and_sl(
    cand: StockCandidate,
    direction: str,
    cfg: ScreenerConfig,
) -> Optional[Tuple[Decimal, Decimal]]:
    """
    Compute tick-aligned breakout trigger (`entry_trigger_price`) and structural PA+ATR stop-loss (`stop_loss_price`).

    Defaults (documented & configurable via `ScreenerConfig`):
    - LONG: `entry = round_to_tick(or_high + tick)`, structural anchor `max(or_low, vwap*(1-tol))`,
      clamped within `[entry - max_atr_sl_mult * ATR_14, entry - min_atr_sl_mult * ATR_14]`.
    - SHORT: symmetric mirror anchored below `or_low` with stop above `or_high` / VWAP bounce.
    """
    if (
        cand.or_high is None
        or cand.or_low is None
        or cand.daily_atr_14 is None
        or cand.daily_atr_14 <= 0.0
    ):
        return None

    tick = cfg.tick_size
    atr = float(cand.daily_atr_14)
    vwap_tol = cfg.vwap_tolerance_pct / 100.0

    if direction == "LONG":
        entry_d = round_to_tick(Decimal(str(cand.or_high)) + tick, tick, rounding=ROUND_CEILING)
        entry_f = float(entry_d)
        anchors = [float(cand.or_low)]
        if cand.vwap is not None and cand.vwap > 0.0:
            vwap_band = cand.vwap * (1.0 - vwap_tol)
            if vwap_band < entry_f:
                anchors.append(vwap_band)
        structural_sl = max(a for a in anchors if a < entry_f) if any(a < entry_f for a in anchors) else (entry_f - 0.5 * atr)
        min_sl_bound = entry_f - cfg.max_atr_sl_mult * atr
        max_sl_bound = entry_f - cfg.min_atr_sl_mult * atr
        clamped_sl = min(max(structural_sl, min_sl_bound), max_sl_bound)
        sl_d = round_to_tick(clamped_sl, tick, rounding=ROUND_FLOOR)
        if sl_d >= entry_d:
            sl_d = entry_d - tick
        if sl_d <= Decimal("0"):
            return None
        return entry_d, sl_d

    if direction == "SHORT":
        entry_d = round_to_tick(Decimal(str(cand.or_low)) - tick, tick, rounding=ROUND_FLOOR)
        if entry_d <= Decimal("0"):
            return None
        entry_f = float(entry_d)
        anchors = [float(cand.or_high)]
        if cand.vwap is not None and cand.vwap > 0.0:
            vwap_band = cand.vwap * (1.0 + vwap_tol)
            if vwap_band > entry_f:
                anchors.append(vwap_band)
        structural_sl = min(a for a in anchors if a > entry_f) if any(a > entry_f for a in anchors) else (entry_f + 0.5 * atr)
        min_sl_bound = entry_f + cfg.min_atr_sl_mult * atr
        max_sl_bound = entry_f + cfg.max_atr_sl_mult * atr
        clamped_sl = max(min(structural_sl, max_sl_bound), min_sl_bound)
        sl_d = round_to_tick(clamped_sl, tick, rounding=ROUND_CEILING)
        if sl_d <= entry_d:
            sl_d = entry_d + tick
        return entry_d, sl_d

    return None


def compute_position_size(
    entry_price: Decimal,
    sl_price: Decimal,
    direction: str,
    cap: Decimal = DEFAULT_CAPITAL_INR,
    max_risk_pct: Decimal = DEFAULT_MAX_RISK_PCT,
    max_notional_pct: Decimal = DEFAULT_MAX_NOTIONAL_PCT,
    mis_margin_rate: Decimal = DEFAULT_MIS_MARGIN_RATE,
    tick_size: Decimal = DEFAULT_TICK_SIZE,
) -> Dict[str, Any]:
    """
    SEBI Risk-First MIS position sizer (Decimal-exact, tick-aligned, zero-division safe).

    Matches the BRD Python reference contract while enforcing direction consistency
    (`LONG` requires `sl_price < entry_price`; `SHORT` requires `sl_price > entry_price`).
    """
    dir_norm = (direction or "").strip().upper()
    entry_d = round_to_tick(entry_price, tick_size)
    sl_d = round_to_tick(sl_price, tick_size)

    invalid_reason: Optional[str] = None
    if cap <= Decimal("0") or entry_d <= Decimal("0") or sl_d <= Decimal("0"):
        invalid_reason = "NON_POSITIVE_PRICE_OR_CAPITAL"
    elif dir_norm == "LONG" and sl_d >= entry_d:
        invalid_reason = "LONG_SL_NOT_BELOW_ENTRY"
    elif dir_norm == "SHORT" and sl_d <= entry_d:
        invalid_reason = "SHORT_SL_NOT_ABOVE_ENTRY"
    elif dir_norm not in ("LONG", "SHORT"):
        invalid_reason = f"INVALID_DIRECTION:{dir_norm}"

    risk_per_share = abs(entry_d - sl_d)
    if invalid_reason is None and risk_per_share <= Decimal("0"):
        invalid_reason = "ZERO_RISK_PER_SHARE"

    if invalid_reason is not None:
        return {
            "entry": float(entry_d),
            "stop_loss": float(sl_d),
            "quantity": 0,
            "qty_risk": 0,
            "qty_cap": 0,
            "risk_per_share": float(risk_per_share),
            "notional_inr": 0.0,
            "total_risk_inr": 0.0,
            "mis_margin_inr": 0.0,
            "valid": False,
            "error": invalid_reason,
        }

    max_risk = cap * max_risk_pct
    max_notional = cap * max_notional_pct
    qty_risk = int(max_risk // risk_per_share)
    qty_cap = int(max_notional // entry_d)
    final_qty = max(0, min(qty_risk, qty_cap))
    notional = (Decimal(final_qty) * entry_d).quantize(Decimal("0.01"))
    total_risk = (Decimal(final_qty) * risk_per_share).quantize(Decimal("0.01"))
    mis_margin = (notional * mis_margin_rate).quantize(Decimal("0.01"))

    return {
        "entry": float(entry_d),
        "stop_loss": float(sl_d),
        "quantity": final_qty,
        "qty_risk": qty_risk,
        "qty_cap": qty_cap,
        "risk_per_share": float(risk_per_share),
        "notional_inr": float(notional),
        "total_risk_inr": float(total_risk),
        "mis_margin_inr": float(mis_margin),
        "valid": final_qty > 0,
        "error": None if final_qty > 0 else "ZERO_AFFORDABLE_QUANTITY",
    }


def _compute_macro_alignment_score(
    direction: str,
    macro_bias: str,
    nifty_chg_pct: Optional[float] = None,
) -> float:
    """Blend pre-market macro bias (40%) with live Nifty intraday direction (60%) when Nifty moves >= 0.40%."""
    if macro_bias == BIAS_BULLISH:
        pre_score = 100.0 if direction == "LONG" else 20.0
    elif macro_bias == BIAS_BEARISH:
        pre_score = 100.0 if direction == "SHORT" else 20.0
    else:
        pre_score = 50.0

    if nifty_chg_pct is not None and math.isfinite(nifty_chg_pct) and abs(nifty_chg_pct) >= 0.40:
        if nifty_chg_pct > 0.0:
            live_score = 100.0 if direction == "LONG" else 20.0
        else:
            live_score = 100.0 if direction == "SHORT" else 20.0
        return round(0.40 * pre_score + 0.60 * live_score, 2)
    return pre_score


def evaluate_trade_regime(
    passing_count: int,
    macro: MacroSnapshot,
    cfg: ScreenerConfig,
    session_info: Optional[SessionStateInfo] = None,
    eval_time: Optional[time] = None,
) -> Tuple[str, List[str]]:
    """Evaluate Stage 5 NO_TRADE regime triggers."""
    triggers: List[str] = []
    if passing_count < cfg.min_watchlist_size:
        triggers.append(f"PASSING_CANDIDATES_LT_{cfg.min_watchlist_size} ({passing_count})")
    if (
        session_info is not None
        and session_info.state == SESSION_OPENING_RANGE
        and cfg.block_new_entries_in_opening_range
    ):
        triggers.append("SESSION_OPENING_RANGE_HOLD (09:15-09:30 IST)")
    if (
        session_info is not None
        and session_info.state == SESSION_MANAGE_ONLY
        and cfg.block_new_entries_in_manage_only
    ):
        triggers.append("SESSION_MANAGE_ONLY_NO_NEW_ENTRIES (14:30-15:10 IST)")
    if (
        session_info is not None
        and session_info.state == SESSION_MIS_SQUAREOFF
        and cfg.block_new_entries_in_mis_squareoff
    ):
        triggers.append("SESSION_MIS_SQUAREOFF_FREEZE (15:10-15:20 IST)")
    if (
        session_info is not None
        and session_info.state == SESSION_MARKET_CLOSED
        and cfg.block_new_entries_when_market_closed
    ):
        triggers.append("SESSION_MARKET_CLOSED_NO_NEW_ENTRIES")
    if (
        cfg.new_entry_cutoff_time is not None
        and session_info is not None
        and session_info.is_trading_day
        and eval_time is not None
        and eval_time >= cfg.new_entry_cutoff_time
        and (
            session_info.state in (SESSION_ACTIVE_MONITORING, SESSION_MANAGE_ONLY)
            or (session_info.state == SESSION_MARKET_CLOSED and eval_time <= time(15, 35))
        )
    ):
        triggers.append(f"AFTER_NEW_ENTRY_CUTOFF ({cfg.new_entry_cutoff_time.strftime('%H:%M')} IST)")
    if macro.nifty_range_pct is not None and macro.nifty_range_pct <= cfg.min_nifty_range_pct:
        triggers.append(
            f"NIFTY_RANGE_LE_{cfg.min_nifty_range_pct:.2f}PCT ({macro.nifty_range_pct:.2f}% in {macro.nifty_range_window})"
        )
    if macro.india_vix_chg_pct is not None and macro.india_vix_chg_pct >= cfg.max_vix_spike_pct:
        triggers.append(
            f"INDIA_VIX_SPIKE_GE_{cfg.max_vix_spike_pct:.1f}PCT ({macro.india_vix_chg_pct:+.2f}%)"
        )
    regime = REGIME_NO_TRADE if triggers else REGIME_ACTIVE
    return regime, triggers


def run_intraday_screener(
    candidates: Iterable[StockCandidate],
    macro: Optional[MacroSnapshot] = None,
    config: Optional[ScreenerConfig] = None,
    now_ist: Optional[datetime] = None,
    holidays_set: Optional[Set[date]] = None,
) -> Dict[str, Any]:
    """
    Execute Stages 1–5 end-to-end and return both:
    - `payload`: strict Section 8 JSON contract (`screener_metadata`, `watchlist`)
    - `audit_rows`: complete per-symbol funnel audit trail across every stage
    """
    cfg = config or ScreenerConfig()
    macro_resolved = compute_macro_bias(macro or MacroSnapshot())
    session_info = resolve_session_state(now_ist=now_ist, holidays_set=holidays_set)
    eval_time = _to_ist_datetime(now_ist).time() if now_ist is not None else None

    passing_pool: List[Dict[str, Any]] = []
    audit_rows: List[Dict[str, Any]] = []

    for cand in candidates:
        s1_ok, s1_reasons, s1_meta = evaluate_stage1_regulatory(cand, cfg)
        s2_ok, s2_reasons, s2_meta = evaluate_stage2_microstructure(cand, cfg)
        s4_ok, direction, s4_reasons, s4_meta = evaluate_stage4_technicals(
            cand,
            nifty_chg_pct=macro_resolved.nifty_chg_pct,
            rel_atr_pct=s2_meta.get("rel_atr_pct"),
            cfg=cfg,
            eval_time=eval_time,
        )
        s3_meta = evaluate_stage3_catalyst(cand, direction=direction, cfg=cfg)

        passed_all_gates = s1_ok and s2_ok and s4_ok and direction is not None
        rejection_reasons = s1_reasons + s2_reasons + s4_reasons
        if cfg.block_sector_headwind and s3_meta.get("sector_headwind"):
            passed_all_gates = False
            rejection_reasons.append("SECTOR_HEADWIND_CONFLICT")

        sizing: Optional[Dict[str, Any]] = None
        composite_score = 0.0
        if passed_all_gates and direction is not None:
            entry_sl = compute_entry_and_sl(cand, direction=direction, cfg=cfg)
            if entry_sl is None:
                passed_all_gates = False
                rejection_reasons.append("ENTRY_SL_CALC_FAILED")
            else:
                entry_d, sl_d = entry_sl
                sizing = compute_position_size(
                    entry_price=entry_d,
                    sl_price=sl_d,
                    direction=direction,
                    cap=cfg.capital_inr,
                    max_risk_pct=cfg.max_risk_pct,
                    max_notional_pct=cfg.max_notional_pct,
                    mis_margin_rate=cfg.mis_margin_rate,
                    tick_size=cfg.tick_size,
                )
                if not sizing["valid"]:
                    passed_all_gates = False
                    rejection_reasons.append(str(sizing.get("error") or "POSITION_SIZING_INVALID"))
                else:
                    macro_align = _compute_macro_alignment_score(
                        direction,
                        macro_resolved.macro_bias,
                        nifty_chg_pct=macro_resolved.nifty_chg_pct,
                    )
                    composite_score = round(
                        cfg.weight_microstructure * float(s2_meta["micro_score"])
                        + cfg.weight_technicals * float(s4_meta["tech_score"])
                        + cfg.weight_catalyst * float(s3_meta["catalyst_points"])
                        + cfg.weight_macro * macro_align,
                        2,
                    )

        audit_entry = {
            "ticker": cand.ticker.removesuffix(".NS").removesuffix(".BO").upper(),
            "raw_symbol": cand.ticker,
            "sector": cand.sector or "UNKNOWN",
            "series": s1_meta["series"],
            "is_fno": cand.is_fno,
            "ltp": round(cand.ltp, 2),
            "direction": direction,
            "passed": passed_all_gates,
            "stage1_passed": s1_ok,
            "stage2_passed": s2_ok,
            "stage4_passed": s4_ok,
            "rejection_reasons": rejection_reasons,
            "composite_score": composite_score,
            "adv_20d": s1_meta["adv_20d"],
            "turnover_inr": s1_meta["turnover_inr"],
            "spread_pct": s2_meta["spread_pct"],
            "daily_atr_14": s2_meta["daily_atr_14"],
            "rel_atr_pct": s2_meta["rel_atr_pct"],
            "statutory_edge_ratio": s2_meta["statutory_edge_ratio"],
            "catalyst_tag": s3_meta["catalyst_tag"],
            "catalyst_points": s3_meta["catalyst_points"],
            "excess_rs_pct": s4_meta["excess_rs_pct"],
            "or_range_pct": s4_meta["or_range_pct"],
            "vol_surge_15m": s4_meta["vol_surge_15m"],
            "vwap": s4_meta["vwap"],
            "or_high": s4_meta["or_high"],
            "or_low": s4_meta["or_low"],
            "sizing": sizing,
            "catalyst_summary": cand.catalyst_summary,
        }
        audit_rows.append(audit_entry)
        if passed_all_gates and sizing is not None:
            passing_pool.append(audit_entry)

    # Sort descending by composite_score, then excess RS magnitude, then ticker for deterministic ties
    passing_pool.sort(
        key=lambda r: (
            -float(r["composite_score"]),
            -abs(float(r["excess_rs_pct"] or 0.0)),
            r["ticker"],
        )
    )

    # Enforce Stage 3 sector diversification cap (1–2 stocks/sector) & Stage 5 portfolio MIS margin budget
    selected: List[Dict[str, Any]] = []
    sector_counts: Dict[str, int] = {}
    used_mis_margin = Decimal("0")
    for item in passing_pool:
        if len(selected) >= cfg.max_watchlist_size:
            break
        sec = (item["sector"] or "UNKNOWN").strip().upper()
        if sector_counts.get(sec, 0) >= cfg.max_per_sector:
            item["passed"] = False
            item["rejection_reasons"] = list(item["rejection_reasons"]) + ["SECTOR_CAP_EXCEEDED"]
            continue
        item_margin = Decimal(str(item["sizing"]["mis_margin_inr"]))
        if cfg.enforce_portfolio_mis_cap and (used_mis_margin + item_margin) > cfg.capital_inr:
            item["passed"] = False
            item["rejection_reasons"] = list(item["rejection_reasons"]) + ["PORTFOLIO_MIS_CAPITAL_CAP"]
            continue
        sector_counts[sec] = sector_counts.get(sec, 0) + 1
        used_mis_margin += item_margin
        selected.append(item)

    trade_regime, regime_triggers = evaluate_trade_regime(
        passing_count=len(selected),
        macro=macro_resolved,
        cfg=cfg,
        session_info=session_info,
        eval_time=eval_time,
    )

    watchlist_json: List[Dict[str, Any]] = []
    if trade_regime == REGIME_ACTIVE:
        for rank_idx, item in enumerate(selected, start=1):
            sz = item["sizing"]
            entry_val = float(sz["entry"])
            sl_val = float(sz["stop_loss"])
            risk_pts = abs(entry_val - sl_val)
            target_px: Optional[float] = None
            if cfg.take_profit_r_mult is not None and cfg.take_profit_r_mult > 0.0 and risk_pts > 0.0:
                tp_raw = (
                    entry_val + cfg.take_profit_r_mult * risk_pts
                    if item["direction"] == "LONG"
                    else max(float(cfg.tick_size), entry_val - cfg.take_profit_r_mult * risk_pts)
                )
                target_px = float(round_to_tick(tp_raw, cfg.tick_size))
            watchlist_json.append(
                {
                    "rank": rank_idx,
                    "ticker": item["ticker"],
                    "sector": item["sector"],
                    "direction": item["direction"],
                    "composite_score": item["composite_score"],
                    "execution_parameters": {
                        "entry_trigger_price": entry_val,
                        "stop_loss_price": sl_val,
                        "target_price": target_px,
                        "calculated_quantity": sz["quantity"],
                        "total_risk_inr": sz["total_risk_inr"],
                        "notional_inr": sz["notional_inr"],
                        "mis_margin_inr": sz["mis_margin_inr"],
                    },
                    "diagnostics": {
                        "ltp": item["ltp"],
                        "vwap": item["vwap"],
                        "or_high": item["or_high"],
                        "or_low": item["or_low"],
                        "or_range_pct": item["or_range_pct"],
                        "daily_atr_14": item["daily_atr_14"],
                        "rel_atr_pct": item["rel_atr_pct"],
                        "statutory_edge_ratio": item["statutory_edge_ratio"],
                        "spread_pct": item["spread_pct"],
                        "vol_surge_15m": item["vol_surge_15m"],
                        "excess_rs_pct": item["excess_rs_pct"],
                        "catalyst_tag": item["catalyst_tag"],
                        "catalyst_points": item["catalyst_points"],
                    },
                }
            )

    payload = {
        "screener_metadata": {
            "trade_regime": trade_regime,
            "macro_bias": macro_resolved.macro_bias,
            "macro_score": macro_resolved.macro_score,
            "session_state": session_info.state,
            "as_of_ist": session_info.as_of_ist,
            "trading_freeze": session_info.trading_freeze,
            "no_trade_reasons": regime_triggers,
            "nifty_chg_pct": macro_resolved.nifty_chg_pct,
            "nifty_range_pct": macro_resolved.nifty_range_pct,
            "nifty_range_window": macro_resolved.nifty_range_window,
            "india_vix": macro_resolved.india_vix,
            "india_vix_chg_pct": macro_resolved.india_vix_chg_pct,
            "candidates_evaluated": len(audit_rows),
            "candidates_passing_all_stages": len(passing_pool),
            "watchlist_count": len(watchlist_json),
        },
        "watchlist": watchlist_json,
    }

    return {
        "payload": payload,
        "audit_rows": audit_rows,
        "session_info": asdict(session_info),
        "macro": asdict(macro_resolved),
    }
