"""
Shared WebSocket market stream state, rolling 1-minute volume burst computation,
intraday REST seeding, and TodaySummary builder used by broker stream adapters.
"""

from __future__ import annotations

import atexit
from datetime import date, datetime, time
import hashlib
import math
import re
import threading
import time as pytime
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

from core.holidays import is_wss_active_window
from core.utils import IST, ist_epoch_sec, localize_ist, time_to_sec
from providers.base import ArrayBundle, TodaySummary

MARKET_OPEN_SEC = 9 * 3600 + 15 * 60
_ASPNET_DATE_RE = re.compile(r"/Date\((-?\d+)")
_GUARD_INTERVAL_SEC = 30.0
_GUARD_LOCK = threading.Lock()
_GUARD_STOPPERS: Dict[str, Callable[[], None]] = {}
_GUARD_STOP_EVENT = threading.Event()
_GUARD_THREAD: Optional[threading.Thread] = None


def to_float(val: Any) -> Optional[float]:
    """Safely coerce numeric or string quote fields to float, returning None for NaN/blanks."""
    if val is None or val == "":
        return None
    try:
        num = float(val)
        return None if math.isnan(num) else num
    except (TypeError, ValueError):
        return None


def parse_quote_ts_sec(raw_ts: Any) -> Optional[int]:
    """Parse epoch sec/ms, ISO string, or ASP.NET /Date(ms+offset)/ into positive UTC epoch seconds."""
    if raw_ts is None or raw_ts == "":
        return None
    num = to_float(raw_ts)
    if num is not None:
        if num <= 1e8:
            return None
        return int(num // 1000) if num > 1e11 else int(num)
    raw_str = str(raw_ts).strip()
    m = _ASPNET_DATE_RE.search(raw_str)
    if m:
        try:
            ms = int(m.group(1))
            sec = ms // 1000 if abs(ms) > 10**11 else ms
            return sec if sec > 1e8 else None
        except ValueError:
            return None
    try:
        dt = datetime.fromisoformat(raw_str.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = localize_ist(dt)
        sec = int(dt.timestamp())
        return sec if sec > 1e8 else None
    except ValueError:
        return None


def snapshots_to_summaries(
    snapshots: List[Dict[str, Any]], cutoff: time
) -> Dict[str, TodaySummary]:
    """Convert normalized quote snapshots into TodaySummary 8-tuples bounded by cutoff."""
    out: Dict[str, TodaySummary] = {}
    cutoff_sec = time_to_sec(cutoff)
    for snap in snapshots:
        sym = snap.get("sym")
        vtt = snap.get("vtt")
        tick_sec = snap.get("tick_sec")
        if not sym or vtt is None or vtt <= 0.0 or tick_sec is None:
            continue
        t_ist = datetime.fromtimestamp(tick_sec, IST).time()
        last_bar_time = t_ist if time_to_sec(t_ist) <= cutoff_sec else cutoff
        out[sym] = (
            float(vtt),
            snap.get("ltp"),
            snap.get("day_open"),
            snap.get("day_high"),
            snap.get("day_low"),
            last_bar_time,
            snap.get("atp"),
            None,
        )
    return out


def secret_fingerprint(*parts: str) -> str:
    """Short deterministic SHA-256 fingerprint for indexing active singleton streams by credential."""
    joined = "|".join(parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


def compute_burst_from_minute_buckets(
    minute_vols: Dict[int, float],
    vol_today: float,
    cutoff_bound_sec: int,
    bar_interval_sec: int,
) -> Optional[float]:
    """Compare trailing 15m active-bar mean volume against session active-bar mean."""
    if not minute_vols or vol_today <= 0.0:
        return None
    valid_secs = sorted(ts for ts, v in minute_vols.items() if ts <= cutoff_bound_sec and v is not None)
    if not valid_secs:
        return None

    step_sec = max(60, int(bar_interval_sec))
    if step_sec >= 300:
        agg: Dict[int, float] = {}
        for ts in valid_secs:
            bucket = (ts // step_sec) * step_sec
            agg[bucket] = agg.get(bucket, 0.0) + max(0.0, float(minute_vols[ts]))
        series = [agg[k] for k in sorted(agg.keys())]
    else:
        series = [max(0.0, float(minute_vols[k])) for k in valid_secs]

    recent_bars = max(1, 900 // step_sec)
    if len(series) <= recent_bars:
        return None
    recent_avg = sum(series[-recent_bars:]) / float(recent_bars)
    session_avg = vol_today / float(len(series))
    return (recent_avg / session_avg) if session_avg > 0.0 else None


def new_symbol_quote_state(feed_date: Optional[date] = None) -> Dict[str, Any]:
    """Create a clean per-symbol intraday quote accumulator dictionary."""
    return {
        "feed_date": feed_date,
        "ltp": None,
        "day_open": None,
        "day_high": None,
        "day_low": None,
        "atp": None,
        "vtt": None,
        "best_bid": None,
        "best_ask": None,
        "last_vtt": None,
        "last_ts_sec": None,
        "minute_vols": {},
        "minute_ohlc": {},
        "pv_sum": 0.0,
        "pv_vol": 0.0,
    }


def aggregate_fut_oi_by_symbol(
    sym_to_fut_keys: Dict[str, List[str]],
    oi_by_key: Dict[str, float],
    prev_oi_by_key: Optional[Dict[str, Optional[float]]] = None,
    prev_oi_by_sym: Optional[Dict[str, Optional[float]]] = None,
) -> Dict[str, Dict[str, Optional[float]]]:
    """
    Aggregate contract-level Futures OI (e.g. Near+Next+Far expiries) into per-underlying records:
    {SYM: {"oi": float, "oi_prev": Optional[float], "oi_chg": Optional[float], "oi_chg_pct": Optional[float]}}.
    """
    out: Dict[str, Dict[str, Optional[float]]] = {}
    for sym, keys in sym_to_fut_keys.items():
        base_sym = sym.removesuffix(".NS").removesuffix(".BO").strip().upper()
        if not base_sym or not keys:
            continue
        oi_sum = 0.0
        has_oi = False
        prev_sum = 0.0
        has_key_prev = False
        for key in keys:
            cur_val = to_float(oi_by_key.get(key))
            if cur_val is not None and cur_val >= 0.0:
                oi_sum += cur_val
                has_oi = True
            if prev_oi_by_key is not None:
                prev_val = to_float(prev_oi_by_key.get(key))
                if prev_val is not None and prev_val >= 0.0:
                    prev_sum += prev_val
                    has_key_prev = True
        if not has_oi:
            continue

        oi_prev: Optional[float] = prev_sum if has_key_prev else None
        if oi_prev is None and prev_oi_by_sym is not None:
            sym_prev = to_float(prev_oi_by_sym.get(base_sym))
            if sym_prev is not None and sym_prev >= 0.0:
                oi_prev = sym_prev

        oi_chg = (oi_sum - oi_prev) if oi_prev is not None else None
        oi_chg_pct = ((oi_chg / oi_prev) * 100.0) if (oi_chg is not None and oi_prev is not None and oi_prev > 0.0) else None
        out[base_sym] = {
            "oi": oi_sum,
            "oi_prev": oi_prev,
            "oi_chg": oi_chg,
            "oi_chg_pct": oi_chg_pct,
        }
    return out


def backfill_stream_fut_oi_seed(
    stream: Any,
    fut_key_to_sym: Dict[str, str],
    today_ist: date,
    cache_lock: threading.Lock,
    oi_cache: Dict[str, Any],
    oi_seed_cache: Dict[str, Tuple[date, List[Dict[str, Any]]]],
    tok_fp: str,
) -> None:
    """Apply deferred REST Futures OI seed entries onto a newly created stream during cache hits."""
    needs_seed_fn = getattr(stream, "needs_fut_oi_seed", None)
    if not callable(needs_seed_fn) or not needs_seed_fn(today_ist):
        return
    with cache_lock:
        seed_rec = oi_seed_cache.get(tok_fp) if tok_fp in oi_cache else None
        seed_entries = list(seed_rec[1]) if (seed_rec is not None and seed_rec[0] == today_ist) else None
    if seed_entries:
        stream.ensure_instruments({}, fut_key_to_sym=fut_key_to_sym)
        stream.seed_fut_oi_snapshots(seed_entries, seed_date=today_ist)


class BaseMarketStream:
    """Thread-safe base accumulator shared across real-time WebSocket stream providers."""

    def __init__(self, key_to_sym: Dict[str, str]) -> None:
        self.key_to_sym: Dict[str, str] = dict(key_to_sym)
        self._state_lock = threading.Lock()
        self._started: bool = False
        self._connected: bool = False
        self._stop_requested: bool = False
        self._last_error: Optional[str] = None
        self._last_msg_mono: float = 0.0
        self._tick_count: int = 0
        self._fut_tick_count: int = 0
        self._seeded_date: Optional[date] = None
        self._connect_seq: int = 0
        self._ohlc_seeded_state_by_sym: Dict[str, Tuple[date, int]] = {}
        self._fut_oi_seeded_date: Optional[date] = None
        self._quotes_by_sym: Dict[str, Dict[str, Any]] = {}
        self._fut_key_to_sym: Dict[str, str] = {}
        self._fut_oi_by_key: Dict[str, Dict[str, Any]] = {}
        self._subscribed_keys: set[str] = set()

    def _get_or_reset_state_locked(self, sym: str, feed_date: Optional[date]) -> Dict[str, Any]:
        state = self._quotes_by_sym.get(sym)
        if state is None or (feed_date is not None and state.get("feed_date") not in (None, feed_date)):
            state = new_symbol_quote_state(feed_date)
            self._quotes_by_sym[sym] = state
        elif feed_date is not None:
            state["feed_date"] = feed_date
        return state

    def _apply_quote_tick_locked(
        self,
        sym: str,
        feed_date: Optional[date],
        tick_sec: Optional[int],
        ltp: Optional[float],
        day_open: Optional[float],
        day_high: Optional[float],
        day_low: Optional[float],
        atp: Optional[float],
        vtt: Optional[float],
        explicit_minute_bars: Optional[List[Tuple[int, float]]] = None,
        explicit_minute_ohlc: Optional[List[Tuple[int, float, float, float, float, Optional[float]]]] = None,
        best_bid: Optional[float] = None,
        best_ask: Optional[float] = None,
    ) -> None:
        """Merge one live tick or snapshot into symbol state, tracking 1m volume, 1m OHLC bars, L1 depth, and VWAP."""
        state = self._get_or_reset_state_locked(sym, feed_date)
        if ltp is not None and ltp > 0:
            state["ltp"] = ltp
        if day_open is not None and day_open > 0:
            state["day_open"] = day_open
        if day_high is not None and day_high > 0:
            state["day_high"] = day_high if state["day_high"] is None else max(state["day_high"], day_high)
        if day_low is not None and day_low > 0:
            state["day_low"] = day_low if state["day_low"] is None else min(state["day_low"], day_low)
        if atp is not None and atp > 0:
            state["atp"] = atp
        if (
            best_bid is not None
            and best_ask is not None
            and best_bid > 0
            and best_ask > 0
            and best_ask < best_bid
        ):
            state["best_bid"] = None
            state["best_ask"] = None
        else:
            if best_bid is not None:
                if best_bid > 0:
                    state["best_bid"] = float(best_bid)
                    if state["best_ask"] is not None and state["best_ask"] < state["best_bid"]:
                        state["best_ask"] = None
                else:
                    state["best_bid"] = None
            if best_ask is not None:
                if best_ask > 0:
                    state["best_ask"] = float(best_ask)
                    if state["best_bid"] is not None and state["best_ask"] < state["best_bid"]:
                        state["best_bid"] = None
                else:
                    state["best_ask"] = None
        if tick_sec is not None:
            prev_ts = state["last_ts_sec"]
            state["last_ts_sec"] = tick_sec if prev_ts is None else max(prev_ts, tick_sec)

        minute_vols = state["minute_vols"]
        if explicit_minute_bars:
            for b_sec, b_vol in explicit_minute_bars:
                minute_vols[b_sec] = max(float(minute_vols.get(b_sec, 0.0)), float(b_vol))

        minute_ohlc = state["minute_ohlc"]
        explicit_ohlc_secs: set[int] = set()
        if explicit_minute_ohlc:
            for raw_sec, b_o, b_h, b_l, b_c, b_v in explicit_minute_ohlc:
                b_sec = (int(raw_sec) // 60) * 60
                explicit_ohlc_secs.add(b_sec)
                vol_val = float(b_v) if b_v is not None and not math.isnan(float(b_v)) else 0.0
                prev_bar = minute_ohlc.get(b_sec)
                prev_v = prev_bar[4] if prev_bar is not None else 0.0
                minute_ohlc[b_sec] = [
                    float(b_o),
                    float(b_h),
                    float(b_l),
                    float(b_c),
                    max(prev_v, vol_val),
                ]

        if ltp is not None and ltp > 0 and tick_sec is not None:
            m_sec = (int(tick_sec) // 60) * 60
            if m_sec not in explicit_ohlc_secs:
                px_val = float(ltp)
                cur_bar = minute_ohlc.get(m_sec)
                if cur_bar is None:
                    minute_ohlc[m_sec] = [px_val, px_val, px_val, px_val, float(minute_vols.get(m_sec, 0.0))]
                else:
                    if px_val > cur_bar[1]:
                        cur_bar[1] = px_val
                    if px_val < cur_bar[2]:
                        cur_bar[2] = px_val
                    cur_bar[3] = px_val
                    cur_bar[4] = max(cur_bar[4], float(minute_vols.get(m_sec, 0.0)))

        if vtt is not None and vtt >= 0:
            prev_vtt = state["last_vtt"]
            if prev_vtt is not None and vtt > prev_vtt:
                delta_v = vtt - prev_vtt
                if not explicit_minute_bars and tick_sec is not None:
                    m_sec = (tick_sec // 60) * 60
                    minute_vols[m_sec] = minute_vols.get(m_sec, 0.0) + delta_v
                    if m_sec in minute_ohlc:
                        minute_ohlc[m_sec][4] = max(minute_ohlc[m_sec][4], float(minute_vols[m_sec]))
                px = ltp if (ltp is not None and ltp > 0) else state.get("ltp")
                if px is not None and px > 0:
                    state["pv_sum"] += float(px) * delta_v
                    state["pv_vol"] += delta_v
            state["vtt"] = vtt if state["vtt"] is None else max(state["vtt"], vtt)
            state["last_vtt"] = state["vtt"]

    def needs_intraday_seed(self, today: date) -> bool:
        with self._state_lock:
            return self._seeded_date != today

    def mark_seeded_date(self, today: date) -> None:
        """Mark intraday 1-minute seeding complete/unneeded for today under lock."""
        with self._state_lock:
            self._seeded_date = today

    def ingest_quote_snapshots(self, snapshots: Iterable[Dict[str, Any]]) -> int:
        """Merge REST batch quote snapshots into symbol state without altering WebSocket tick counts."""
        applied = 0
        with self._state_lock:
            for snap in snapshots:
                sym = snap.get("sym")
                if not sym:
                    continue
                self._apply_quote_tick_locked(
                    sym=sym,
                    feed_date=snap.get("feed_date"),
                    tick_sec=snap.get("tick_sec"),
                    ltp=snap.get("ltp"),
                    day_open=snap.get("day_open"),
                    day_high=snap.get("day_high"),
                    day_low=snap.get("day_low"),
                    atp=snap.get("atp"),
                    vtt=snap.get("vtt"),
                )
                applied += 1
        return applied

    def _seed_symbol_bundle_locked(
        self,
        today: date,
        sym: str,
        bundle: ArrayBundle,
        open_sec: int,
        day_end_sec: int,
    ) -> None:
        if bundle is None:
            return
        ts_sec = bundle.get("ts_sec")
        vol_col = bundle.get("volume")
        open_col = bundle.get("open")
        high_col = bundle.get("high")
        low_col = bundle.get("low")
        close_col = bundle.get("close")
        if ts_sec is None or len(ts_sec) == 0:
            return

        mask = (ts_sec >= open_sec) & (ts_sec < day_end_sec)
        if not mask.any():
            return

        t_sub = ts_sec[mask]
        v_sub = np.nan_to_num(vol_col[mask], nan=0.0) if vol_col is not None else None
        state = self._get_or_reset_state_locked(sym, today)

        if v_sub is not None:
            mvols = state["minute_vols"]
            for ts_val, vol_val in zip(t_sub, v_sub):
                m_sec = int(ts_val)
                mvols[m_sec] = max(float(mvols.get(m_sec, 0.0)), float(vol_val))
            seeded_sum = float(np.sum(v_sub, dtype=np.float64))
            if state["vtt"] is None:
                state["vtt"] = seeded_sum
                state["last_vtt"] = seeded_sum

            # Seed running price*volume numerator/denominator so VWAP works even if feed omits ATP
            c_sub = close_col[mask] if close_col is not None else None
            if c_sub is not None and state["pv_vol"] == 0.0:
                if high_col is not None and low_col is not None:
                    tp = (high_col[mask] + low_col[mask] + c_sub) / 3.0
                    nan_tp = np.isnan(tp)
                    if nan_tp.any():
                        tp = np.where(nan_tp, c_sub, tp)
                else:
                    tp = c_sub
                valid_pv = (~np.isnan(tp)) & (v_sub > 0.0)
                if valid_pv.any():
                    pv_v = float(np.sum(v_sub[valid_pv], dtype=np.float64))
                    if pv_v > 0.0:
                        state["pv_sum"] = float(np.sum(tp[valid_pv] * v_sub[valid_pv], dtype=np.float64))
                        state["pv_vol"] = pv_v

        if open_col is not None and high_col is not None and low_col is not None and close_col is not None:
            o_sub = open_col[mask]
            h_sub = high_col[mask]
            l_sub = low_col[mask]
            c_sub = close_col[mask]
            m_ohlc = state["minute_ohlc"]
            for idx in range(len(t_sub)):
                o_v, h_v, l_v, c_v = float(o_sub[idx]), float(h_sub[idx]), float(l_sub[idx]), float(c_sub[idx])
                if math.isnan(o_v) or math.isnan(h_v) or math.isnan(l_v) or math.isnan(c_v):
                    continue
                b_sec = (int(t_sub[idx]) // 60) * 60
                vol_v = float(v_sub[idx]) if v_sub is not None else 0.0
                if b_sec not in m_ohlc:
                    m_ohlc[b_sec] = [o_v, h_v, l_v, c_v, vol_v]

        if open_col is not None and state["day_open"] is None:
            o_sub = open_col[mask]
            valid_o = o_sub[~np.isnan(o_sub)]
            if len(valid_o):
                state["day_open"] = float(valid_o[0])
        if high_col is not None:
            h_sub = high_col[mask]
            if not np.isnan(h_sub).all():
                h_val = float(np.nanmax(h_sub))
                state["day_high"] = h_val if state["day_high"] is None else max(state["day_high"], h_val)
        if low_col is not None:
            l_sub = low_col[mask]
            if not np.isnan(l_sub).all():
                l_val = float(np.nanmin(l_sub))
                state["day_low"] = l_val if state["day_low"] is None else min(state["day_low"], l_val)
        if close_col is not None and state["ltp"] is None:
            c_sub = close_col[mask]
            valid_c = c_sub[~np.isnan(c_sub)]
            if len(valid_c):
                state["ltp"] = float(valid_c[-1])
        if len(t_sub) and state["last_ts_sec"] is None:
            state["last_ts_sec"] = int(t_sub.max())
        self._ohlc_seeded_state_by_sym[sym] = (today, self._connect_seq)

    def needs_symbol_ohlc_seed(self, today: date, sym: str) -> bool:
        """Return True when single-symbol intraday 1m OHLC seed is needed (init or post-reconnect)."""
        with self._state_lock:
            return self._ohlc_seeded_state_by_sym.get(sym) != (today, self._connect_seq)

    def seed_symbol_intraday_ohlc(self, today: date, sym: str, bundle: ArrayBundle) -> None:
        """Seed one symbol's intraday 1m OHLC bars without marking scanner's global bulk seed done."""
        day_start_sec = ist_epoch_sec(today, time(0, 0))
        open_sec = day_start_sec + MARKET_OPEN_SEC
        day_end_sec = day_start_sec + 86400
        with self._state_lock:
            self._seed_symbol_bundle_locked(today, sym, bundle, open_sec, day_end_sec)

    def seed_from_intraday_bundles(self, today: date, bundles: Dict[str, ArrayBundle]) -> None:
        """Seed today's 1-minute volume buckets, 1m OHLC bars, open/high/low, and running VWAP."""
        day_start_sec = ist_epoch_sec(today, time(0, 0))
        open_sec = day_start_sec + MARKET_OPEN_SEC
        day_end_sec = day_start_sec + 86400

        with self._state_lock:
            for sym, bundle in bundles.items():
                self._seed_symbol_bundle_locked(today, sym, bundle, open_sec, day_end_sec)
            self._seeded_date = today

    def get_status(self) -> Dict[str, Any]:
        with self._state_lock:
            last_age = (pytime.monotonic() - self._last_msg_mono) if self._last_msg_mono > 0 else None
            return {
                "ws_connected": self._connected,
                "ws_started": self._started,
                "subscribed": len(self.key_to_sym),
                "subscribed_fut": len(self._fut_key_to_sym),
                "ticks": self._tick_count,
                "fut_ticks": self._fut_tick_count,
                "symbols_with_ticks": len(self._quotes_by_sym),
                "last_tick_age_s": round(last_age, 1) if last_age is not None else None,
                "error": self._last_error,
            }

    def get_live_quote(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Return latest in-memory quote snapshot for `symbol` (supports 0-volume indices too)."""
        with self._state_lock:
            state = self._quotes_by_sym.get(symbol)
            if not state or state.get("ltp") is None:
                return None
            return {
                "ltp": state.get("ltp"),
                "day_open": state.get("day_open"),
                "day_high": state.get("day_high"),
                "day_low": state.get("day_low"),
                "atp": state.get("atp"),
                "vtt": state.get("vtt"),
                "best_bid": state.get("best_bid"),
                "best_ask": state.get("best_ask"),
                "feed_date": state.get("feed_date"),
                "tick_sec": state.get("last_ts_sec"),
            }

    def get_minute_ohlc_bundle(self, symbol: str, today: date) -> Optional[ArrayBundle]:
        """Return ascending 1m OHLCV ArrayBundle accumulated for `symbol` on `today` from live WS + seed."""
        day_start_sec = ist_epoch_sec(today, time(0, 0))
        open_sec = day_start_sec + MARKET_OPEN_SEC
        day_end_sec = day_start_sec + 86400
        with self._state_lock:
            state = self._quotes_by_sym.get(symbol)
            if not state or state.get("feed_date") != today:
                return None
            m_ohlc = state.get("minute_ohlc")
            if not m_ohlc:
                return None
            keys = sorted(k for k in m_ohlc if open_sec <= k < day_end_sec)
            if not keys:
                return None
            return {
                "ts_sec": np.asarray(keys, dtype=np.int64),
                "open": np.asarray([m_ohlc[k][0] for k in keys], dtype=np.float64),
                "high": np.asarray([m_ohlc[k][1] for k in keys], dtype=np.float64),
                "low": np.asarray([m_ohlc[k][2] for k in keys], dtype=np.float64),
                "close": np.asarray([m_ohlc[k][3] for k in keys], dtype=np.float64),
                "volume": np.asarray([m_ohlc[k][4] for k in keys], dtype=np.float64),
            }

    def get_today_summaries(
        self,
        symbols: Iterable[str],
        today: date,
        cutoff: time,
        bar_interval_sec: int = 60,
    ) -> Dict[str, TodaySummary]:
        """Build 8-tuple TodaySummary records for all symbols having valid today live data."""
        day_start_sec = ist_epoch_sec(today, time(0, 0))
        open_sec = day_start_sec + MARKET_OPEN_SEC
        cutoff_bound_sec = day_start_sec + time_to_sec(cutoff)
        out: Dict[str, TodaySummary] = {}

        with self._state_lock:
            for sym in symbols:
                state = self._quotes_by_sym.get(sym)
                if not state or state.get("feed_date") != today:
                    continue
                last_ts = state.get("last_ts_sec")
                if last_ts is None or last_ts < open_sec:
                    continue
                eff_ts = min(int(last_ts), cutoff_bound_sec)
                rel_sec = eff_ts - day_start_sec
                if rel_sec < MARKET_OPEN_SEC or rel_sec >= 86400:
                    continue
                last_bar_time = time(rel_sec // 3600, (rel_sec % 3600) // 60, rel_sec % 60)

                vol_today = state.get("vtt")
                if vol_today is None or vol_today <= 0.0:
                    continue
                ltp = state.get("ltp")
                day_open = state.get("day_open") or ltp
                day_high = state.get("day_high") or ltp
                day_low = state.get("day_low") or ltp
                vwap = state.get("atp")
                if vwap is None and state.get("pv_vol", 0.0) > 0.0:
                    vwap = state["pv_sum"] / state["pv_vol"]
                vol_burst_15m = compute_burst_from_minute_buckets(
                    state.get("minute_vols") or {},
                    float(vol_today),
                    cutoff_bound_sec,
                    bar_interval_sec,
                )
                out[sym] = (
                    float(vol_today),
                    ltp,
                    day_open,
                    day_high,
                    day_low,
                    last_bar_time,
                    vwap,
                    vol_burst_15m,
                )
        return out

    def set_fut_instruments(self, fut_key_to_sym: Dict[str, str]) -> List[str]:
        """Register Futures keys separately from equity keys; return newly added Futures keys."""
        new_keys: List[str] = []
        with self._state_lock:
            for fkey, sym in fut_key_to_sym.items():
                k = str(fkey).strip()
                if not k:
                    continue
                if k not in self._fut_key_to_sym and k not in self.key_to_sym:
                    new_keys.append(k)
                self._fut_key_to_sym[k] = sym.removesuffix(".NS").removesuffix(".BO").strip().upper()
        return new_keys

    def needs_fut_oi_seed(self, seed_date: date) -> bool:
        """Return True when Futures contract snapshots have not yet been seeded for seed_date."""
        with self._state_lock:
            return self._fut_oi_seeded_date != seed_date

    def seed_fut_oi_snapshots(self, entries: Iterable[Dict[str, Any]], seed_date: Optional[date] = None) -> int:
        """Seed initial Futures contract OI and previous_oi without overwriting newer WS ticks."""
        applied = 0
        with self._state_lock:
            for item in entries:
                fkey = str(item.get("key") or "").strip()
                if not fkey:
                    continue
                cur = self._fut_oi_by_key.get(fkey)
                if cur is None or (seed_date is not None and cur.get("date") != seed_date):
                    cur = {"oi": None, "oi_prev": None, "ts_sec": None, "date": seed_date}
                    self._fut_oi_by_key[fkey] = cur
                oi_val = to_float(item.get("oi"))
                prev_val = to_float(item.get("oi_prev"))
                ts_sec = item.get("ts_sec")
                if prev_val is not None and prev_val >= 0.0:
                    cur["oi_prev"] = prev_val
                if oi_val is not None and oi_val >= 0.0:
                    cur_ts = cur.get("ts_sec") or 0
                    if cur["oi"] is None or (ts_sec is not None and int(ts_sec) >= int(cur_ts)):
                        cur["oi"] = oi_val
                        if ts_sec is not None:
                            cur["ts_sec"] = int(ts_sec)
                if seed_date is not None:
                    cur["date"] = seed_date
                applied += 1
            if seed_date is not None and applied > 0:
                self._fut_oi_seeded_date = seed_date
        return applied

    def _apply_fut_oi_tick_locked(
        self,
        fut_key: str,
        oi: Optional[float],
        tick_sec: Optional[int] = None,
        feed_date: Optional[date] = None,
    ) -> None:
        oi_val = to_float(oi)
        if oi_val is None or oi_val < 0.0:
            return
        self._fut_tick_count += 1
        cur = self._fut_oi_by_key.get(fut_key)
        if cur is None:
            cur = {"oi": oi_val, "oi_prev": None, "ts_sec": tick_sec, "date": feed_date}
            self._fut_oi_by_key[fut_key] = cur
            return
        if feed_date is not None and cur.get("date") not in (None, feed_date):
            cur["oi_prev"] = None
            cur["date"] = feed_date
        elif feed_date is not None:
            cur["date"] = feed_date
        cur["oi"] = oi_val
        if tick_sec is not None:
            prev_ts = cur.get("ts_sec")
            cur["ts_sec"] = tick_sec if prev_ts is None else max(int(prev_ts), int(tick_sec))

    def get_fut_oi_by_symbol(
        self,
        sym_to_fut_keys: Dict[str, List[str]],
        prev_oi_by_sym: Optional[Dict[str, Optional[float]]] = None,
    ) -> Tuple[Dict[str, Dict[str, Optional[float]]], Optional[int]]:
        """Aggregate in-memory Futures OI snapshots per underlying symbol safely under lock."""
        with self._state_lock:
            oi_by_key: Dict[str, float] = {}
            prev_oi_by_key: Dict[str, Optional[float]] = {}
            latest_ts: Optional[int] = None
            for keys in sym_to_fut_keys.values():
                for key in keys:
                    rec = self._fut_oi_by_key.get(key)
                    if not rec:
                        continue
                    if rec.get("oi") is not None:
                        oi_by_key[key] = float(rec["oi"])
                    if rec.get("oi_prev") is not None:
                        prev_oi_by_key[key] = float(rec["oi_prev"])
                    ts_val = rec.get("ts_sec")
                    if ts_val is not None:
                        latest_ts = int(ts_val) if latest_ts is None else max(latest_ts, int(ts_val))
        rows = aggregate_fut_oi_by_symbol(
            sym_to_fut_keys=sym_to_fut_keys,
            oi_by_key=oi_by_key,
            prev_oi_by_key=prev_oi_by_key if prev_oi_by_key else None,
            prev_oi_by_sym=prev_oi_by_sym,
        )
        return rows, latest_ts


def enforce_market_hours_shutdown() -> bool:
    """Stop all registered live WebSocket streams if outside the NSE WSS window; returns True if stopped."""
    if is_wss_active_window(background_refresh=True):
        return False
    with _GUARD_LOCK:
        stoppers = list(_GUARD_STOPPERS.values())
        _GUARD_STOPPERS.clear()
    for stop_fn in stoppers:
        try:
            stop_fn()
        except Exception:
            pass
    return bool(stoppers)


def _stream_guard_loop() -> None:
    while not _GUARD_STOP_EVENT.wait(_GUARD_INTERVAL_SEC):
        with _GUARD_LOCK:
            has_streams = bool(_GUARD_STOPPERS)
        if not has_streams:
            break
        if enforce_market_hours_shutdown():
            break


def register_stream_stopper(name: str, stop_fn: Callable[[], None]) -> None:
    """Register a live WebSocket stream to be auto-disconnected once market closes (> 15:35 IST)."""
    global _GUARD_THREAD
    with _GUARD_LOCK:
        _GUARD_STOPPERS[name] = stop_fn
        if _GUARD_THREAD is None or not _GUARD_THREAD.is_alive():
            _GUARD_STOP_EVENT.clear()
            _GUARD_THREAD = threading.Thread(
                target=_stream_guard_loop,
                name="wss_market_close_guard",
                daemon=True,
            )
            _GUARD_THREAD.start()


def unregister_stream_stopper(name: str) -> None:
    """Unregister a WebSocket stream stopper after manual or scheduled disconnect."""
    with _GUARD_LOCK:
        _GUARD_STOPPERS.pop(name, None)
        if not _GUARD_STOPPERS:
            _GUARD_STOP_EVENT.set()


def _shutdown_stream_guard() -> None:
    _GUARD_STOP_EVENT.set()
    with _GUARD_LOCK:
        _GUARD_STOPPERS.clear()


atexit.register(_shutdown_stream_guard)
