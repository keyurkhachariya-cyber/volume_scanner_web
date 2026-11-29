"""
Historical 1-minute OHLCV data loader for Mode A ORB Backtester:
- Loads pre-bundled NIFTY 50 compressed Parquet (data/nifty50_1m.parquet) for instant 0-API cloud startup.
- Incrementally fetches missing recent/requested months from Upstox v3 historical candles (~Jan 2022 -> present)
  using shared HTTP/2 AsyncSession + sliding rate limiter.
- Supports NSE F&O equities resolved via Upstox instrument master and custom CSV/Parquet upload stitching
  (e.g., 2020-2021 archives merged seamlessly with 2022+ live API history).
"""

from __future__ import annotations

from calendar import monthrange
from datetime import date, datetime, time, timedelta
import io
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from core.holidays import get_holidays
from core.utils import IST
from providers.common.http_runtime import fetch_json_urls_async
from providers.common.stream_base import secret_fingerprint
from providers.upstox.instruments import resolve_instrument_keys
from providers.upstox.provider import _UPSTOX_API_BASE, _parse_upstox_candles
import providers.yahoo.client as yahoo_client

NIFTY_SYMBOL = "NIFTY 50"
NIFTY_INSTRUMENT_KEY = "NSE_INDEX|Nifty 50"
UPSTOX_MIN_1M_DATE = date(2022, 1, 1)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
BUNDLED_NIFTY_PARQUET = DATA_DIR / "nifty50_1m.parquet"

_FETCH_CONCURRENCY = 8
_FETCH_MAX_PER_SEC = 20
_FETCH_MAX_PER_MIN = 350
_FETCH_MAX_PER_30MIN = 1800

_EMPTY_COLS = ["ts_sec", "date", "minute_of_day", "open", "high", "low", "close", "volume"]


def empty_ohlcv_df() -> pd.DataFrame:
    """Return an empty normalized 1-minute OHLCV DataFrame with canonical dtypes."""
    return pd.DataFrame(
        {
            "ts_sec": pd.Series(dtype="int64"),
            "date": pd.Series(dtype="object"),
            "minute_of_day": pd.Series(dtype="int32"),
            "open": pd.Series(dtype="float64"),
            "high": pd.Series(dtype="float64"),
            "low": pd.Series(dtype="float64"),
            "close": pd.Series(dtype="float64"),
            "volume": pd.Series(dtype="float64"),
        }
    )


def iter_month_ranges(start_date: date, end_date: date) -> List[Tuple[date, date]]:
    """Split [start_date, end_date] inclusive into <= 1-calendar-month intervals for Upstox v3 1m API."""
    if start_date > end_date:
        return []
    ranges: List[Tuple[date, date]] = []
    cur = start_date
    while cur <= end_date:
        last_dom = monthrange(cur.year, cur.month)[1]
        chunk_end = min(end_date, date(cur.year, cur.month, last_dom))
        ranges.append((cur, chunk_end))
        cur = chunk_end + timedelta(days=1)
    return ranges


def _finalize_ohlcv_df(df: pd.DataFrame) -> pd.DataFrame:
    """Sort, deduplicate by ts_sec, derive IST date & minute_of_day, and enforce canonical columns."""
    if df is None or df.empty:
        return empty_ohlcv_df()

    work = df.copy()
    work["ts_sec"] = pd.to_numeric(work["ts_sec"], errors="coerce")
    work = work.dropna(subset=["ts_sec", "open", "high", "low", "close"])
    if work.empty:
        return empty_ohlcv_df()

    work["ts_sec"] = work["ts_sec"].astype(np.int64)
    work = work.sort_values("ts_sec", kind="mergesort").drop_duplicates(subset=["ts_sec"], keep="last")
    if "volume" not in work.columns:
        work["volume"] = 0.0
    else:
        work["volume"] = pd.to_numeric(work["volume"], errors="coerce").fillna(0.0).astype(np.float64)

    for col in ("open", "high", "low", "close"):
        work[col] = pd.to_numeric(work[col], errors="coerce").astype(np.float64)

    dt_ist = pd.to_datetime(work["ts_sec"], unit="s", utc=True).dt.tz_convert(IST)
    work["date"] = dt_ist.dt.date
    work["minute_of_day"] = (dt_ist.dt.hour * 60 + dt_ist.dt.minute).astype(np.int32)
    return work[_EMPTY_COLS].reset_index(drop=True)


def _bundles_to_df(bundles: Iterable[Dict[str, Optional[np.ndarray]]]) -> pd.DataFrame:
    ts_parts: List[np.ndarray] = []
    o_parts: List[np.ndarray] = []
    h_parts: List[np.ndarray] = []
    l_parts: List[np.ndarray] = []
    c_parts: List[np.ndarray] = []
    v_parts: List[np.ndarray] = []

    for b in bundles:
        ts_arr = b.get("ts_sec")
        c_arr = b.get("close")
        if ts_arr is None or c_arr is None or len(ts_arr) == 0:
            continue
        n = len(ts_arr)
        ts_parts.append(ts_arr)
        o_parts.append(b["open"] if b.get("open") is not None else c_arr)
        h_parts.append(b["high"] if b.get("high") is not None else c_arr)
        l_parts.append(b["low"] if b.get("low") is not None else c_arr)
        c_parts.append(c_arr)
        v_parts.append(b["volume"] if b.get("volume") is not None else np.zeros(n, dtype=np.float64))

    if not ts_parts:
        return empty_ohlcv_df()

    raw = pd.DataFrame(
        {
            "ts_sec": np.concatenate(ts_parts),
            "open": np.concatenate(o_parts),
            "high": np.concatenate(h_parts),
            "low": np.concatenate(l_parts),
            "close": np.concatenate(c_parts),
            "volume": np.concatenate(v_parts),
        }
    )
    return _finalize_ohlcv_df(raw)


def fetch_upstox_1m_range(
    instrument_key: str,
    start_date: date,
    end_date: date,
    access_token: str = "",
    timeout: int = 12,
) -> Tuple[pd.DataFrame, int, Optional[str]]:
    """
    Fetch 1-minute historical candles from Upstox v3 in <= 1-month concurrent chunks.
    Returns (df, failed_chunk_count, error_message_or_none).
    """
    eff_start = max(start_date, UPSTOX_MIN_1M_DATE)
    chunks = iter_month_ranges(eff_start, end_date)
    if not chunks or not instrument_key:
        return empty_ohlcv_df(), 0, None

    from urllib.parse import quote as _url_quote

    enc_key = _url_quote(instrument_key, safe="")
    chunk_urls = [
        (
            f"{c_start.isoformat()}__{c_end.isoformat()}",
            f"{_UPSTOX_API_BASE}/v3/historical-candle/{enc_key}/minutes/1/{c_end.isoformat()}/{c_start.isoformat()}",
        )
        for c_start, c_end in chunks
    ]

    headers: Dict[str, str] = {"Accept": "application/json"}
    clean_tok = (access_token or "").strip()
    if clean_tok:
        headers["Authorization"] = f"Bearer {clean_tok}"

    err_state: Dict[str, Any] = {"msg": None, "auth_failed": False}
    limiter_key = f"upstox_orb:{secret_fingerprint(clean_tok or 'public')}"

    def _on_auth() -> None:
        err_state["auth_failed"] = True
        err_state["msg"] = "Upstox rejected token (HTTP 401/403). Clear expired token or paste today's token."

    def _on_rl() -> None:
        if not err_state["msg"]:
            err_state["msg"] = "Upstox rate limit hit (HTTP 429) while fetching historical months."

    try:
        results, failed = yahoo_client._run_coro_sync(
            lambda: fetch_json_urls_async(
                sym_urls=chunk_urls,
                headers=headers,
                parser_fn=_parse_upstox_candles,
                max_concurrency=_FETCH_CONCURRENCY,
                max_per_sec=_FETCH_MAX_PER_SEC,
                max_per_min=_FETCH_MAX_PER_MIN,
                max_per_30min=_FETCH_MAX_PER_30MIN,
                limiter_key=limiter_key,
                on_auth_error=_on_auth,
                on_rate_limit=_on_rl,
                should_abort=lambda: bool(err_state["auth_failed"]),
                timeout=timeout,
            )
        )
    except Exception as exc:
        return empty_ohlcv_df(), len(chunk_urls), f"Upstox historical fetch failed: {exc}"

    df = _bundles_to_df(results.values())
    if failed and not err_state["msg"]:
        err_state["msg"] = f"{len(failed)} monthly chunk(s) failed to download."
    elif not failed and not err_state["auth_failed"]:
        err_state["msg"] = None

    return df, len(failed), err_state["msg"]


def normalize_uploaded_ohlcv_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize an uploaded CSV/Parquet OHLCV table into canonical (ts_sec, date, minute_of_day, O, H, L, C, V).
    Accepts ts_sec, combined datetime/timestamp columns, or separate date + time columns.
    """
    if raw_df is None or raw_df.empty:
        return empty_ohlcv_df()

    cols_lower = {str(c).strip().lower(): c for c in raw_df.columns}

    def _pick(*names: str) -> Optional[Any]:
        for name in names:
            if name in cols_lower:
                return cols_lower[name]
        return None

    o_col = _pick("open", "o")
    h_col = _pick("high", "h")
    l_col = _pick("low", "l")
    c_col = _pick("close", "c")
    if not (o_col and h_col and l_col and c_col):
        raise ValueError("Uploaded file must include Open, High, Low, Close columns.")

    v_col = _pick("volume", "vol", "v")
    ts_col = _pick("ts_sec", "epoch", "epoch_sec")
    if ts_col:
        ts_vals = pd.to_numeric(raw_df[ts_col], errors="coerce")
    else:
        dt_col = _pick("timestamp", "datetime", "date_time", "time_stamp")
        d_col = _pick("date")
        t_col = _pick("time")
        if dt_col:
            parsed = pd.to_datetime(raw_df[dt_col], errors="coerce")
        elif d_col and t_col:
            parsed = pd.to_datetime(
                raw_df[d_col].astype(str).str.strip() + " " + raw_df[t_col].astype(str).str.strip(),
                errors="coerce",
            )
        elif d_col:
            parsed = pd.to_datetime(raw_df[d_col], errors="coerce")
        else:
            raise ValueError("Uploaded file needs a 'timestamp'/'datetime' (or 'date' + 'time') column.")

        parsed = parsed.dropna()
        if parsed.empty:
            return empty_ohlcv_df()
        if parsed.dt.tz is None:
            parsed = parsed.dt.tz_localize(IST, ambiguous="NaT", nonexistent="NaT")
        else:
            parsed = parsed.dt.tz_convert(IST)
        raw_df = raw_df.loc[parsed.dropna().index]
        parsed = parsed.dropna()
        idx_dt = pd.DatetimeIndex(parsed)
        as_unit = getattr(idx_dt, "as_unit", None)
        ts_vals = as_unit("s").asi8 if as_unit is not None else (idx_dt.asi8 // 1_000_000_000).astype(np.int64)

    out = pd.DataFrame(
        {
            "ts_sec": ts_vals,
            "open": raw_df[o_col].values,
            "high": raw_df[h_col].values,
            "low": raw_df[l_col].values,
            "close": raw_df[c_col].values,
            "volume": raw_df[v_col].values if v_col else 0.0,
        }
    )
    return _finalize_ohlcv_df(out)


def read_uploaded_ohlcv_bytes(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Parse uploaded .csv or .parquet file bytes into a canonical 1m OHLCV DataFrame."""
    ext = Path(filename).suffix.lower()
    buf = io.BytesIO(file_bytes)
    if ext == ".parquet":
        raw_df = pd.read_parquet(buf)
    else:
        raw_df = pd.read_csv(buf)
    return normalize_uploaded_ohlcv_df(raw_df)


def load_bundled_nifty_1m(path: Path = BUNDLED_NIFTY_PARQUET) -> pd.DataFrame:
    """Load pre-bundled Nifty 50 1m Parquet file if present."""
    if not path.exists():
        return empty_ohlcv_df()
    raw = pd.read_parquet(path)
    return _finalize_ohlcv_df(raw)


def save_bundled_nifty_1m(df: pd.DataFrame, path: Path = BUNDLED_NIFTY_PARQUET) -> Path:
    """Save normalized OHLCV dataset cleanly as compact ZSTD Parquet for repo/Cloud bundling."""
    clean = _finalize_ohlcv_df(df)
    path.parent.mkdir(parents=True, exist_ok=True)
    disk_df = clean[["ts_sec", "open", "high", "low", "close", "volume"]]
    disk_df.to_parquet(path, index=False, compression="zstd")
    return path


def resolve_orb_instrument_key(symbol: str) -> Optional[str]:
    """Resolve NIFTY 50 or an NSE equity symbol ('RELIANCE.NS') to an Upstox instrument key."""
    cleaned = (symbol or "").strip()
    if not cleaned:
        return None
    upper = cleaned.upper()
    if upper in ("NIFTY 50", "NIFTY", "^NSEI", "NSE_INDEX|NIFTY 50"):
        return NIFTY_INSTRUMENT_KEY
    sym_ns = cleaned if (upper.endswith(".NS") or upper.endswith(".BO")) else f"{upper}.NS"
    sym_map, _ = resolve_instrument_keys([sym_ns])
    return sym_map.get(sym_ns)


def merge_ohlcv_frames(frames: Iterable[pd.DataFrame]) -> pd.DataFrame:
    """Combine multiple OHLCV DataFrames cleanly, deduplicating timestamps in ascending order."""
    non_empty = [f for f in frames if f is not None and not f.empty]
    if not non_empty:
        return empty_ohlcv_df()
    combined = pd.concat(
        [f[["ts_sec", "open", "high", "low", "close", "volume"]] for f in non_empty],
        ignore_index=True,
    )
    return _finalize_ohlcv_df(combined)


def _trim_non_trading_bounds(s_d: date, e_d: date, hols: set[date]) -> Optional[Tuple[date, date]]:
    cur_s, cur_e = s_d, e_d
    while cur_s <= cur_e and (cur_s.weekday() >= 5 or cur_s in hols):
        cur_s += timedelta(days=1)
    while cur_e >= cur_s and (cur_e.weekday() >= 5 or cur_e in hols):
        cur_e -= timedelta(days=1)
    return (cur_s, cur_e) if cur_s <= cur_e else None


def load_symbol_1m_dataset(
    symbol: str,
    start_date: date,
    end_date: date,
    access_token: str = "",
    uploaded_df: Optional[pd.DataFrame] = None,
    use_bundled_nifty: bool = True,
    bundled_path: Path = BUNDLED_NIFTY_PARQUET,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Load canonical 1m OHLCV data for NIFTY 50 or a single NSE stock across [start_date, end_date].
    Combines pre-bundled Parquet (for NIFTY 50), incremental Upstox v3 gaps, and uploaded CSV/Parquet.
    """
    parts: List[pd.DataFrame] = []
    meta: Dict[str, Any] = {
        "symbol": symbol,
        "source_parts": [],
        "bundled_rows": 0,
        "api_rows": 0,
        "uploaded_rows": 0,
        "failed_chunks": 0,
        "error": None,
        "pre_2022_note": False,
    }

    is_nifty = (symbol or "").strip().upper() in ("NIFTY 50", "NIFTY", "^NSEI", NIFTY_INSTRUMENT_KEY.upper())
    bundled_min: Optional[date] = None
    bundled_max: Optional[date] = None

    if is_nifty and use_bundled_nifty:
        bundled = load_bundled_nifty_1m(bundled_path)
        if not bundled.empty:
            parts.append(bundled)
            bundled_min = bundled["date"].iloc[0]
            bundled_max = bundled["date"].iloc[-1]
            meta["bundled_rows"] = len(bundled)
            meta["source_parts"].append(f"Bundled Parquet ({bundled_min} -> {bundled_max})")

    if uploaded_df is not None and not uploaded_df.empty:
        parts.append(uploaded_df)
        meta["uploaded_rows"] = len(uploaded_df)
        meta["source_parts"].append(
            f"Uploaded ({uploaded_df['date'].iloc[0]} -> {uploaded_df['date'].iloc[-1]})"
        )

    # Determine missing Upstox v3 trading spans (>= 2022-01-01) not already covered by bundled Nifty data
    hols = get_holidays(background_refresh=True)
    raw_spans: List[Tuple[date, date]] = []
    api_start = max(start_date, UPSTOX_MIN_1M_DATE)
    if api_start <= end_date:
        if bundled_min is None or bundled_max is None:
            raw_spans.append((api_start, end_date))
        else:
            if api_start < bundled_min:
                raw_spans.append((api_start, min(end_date, bundled_min - timedelta(days=1))))
            if end_date > bundled_max:
                raw_spans.append((max(api_start, bundled_max + timedelta(days=1)), end_date))

    api_spans = [
        trimmed
        for trimmed in (_trim_non_trading_bounds(s_d, e_d, hols) for s_d, e_d in raw_spans)
        if trimmed is not None
    ]

    if api_spans:
        ikey = resolve_orb_instrument_key(symbol)
        if not ikey:
            meta["error"] = f"Could not resolve Upstox instrument key for {symbol}."
        else:
            for s_d, e_d in api_spans:
                if s_d > e_d:
                    continue
                fetched_df, failed_cnt, err_msg = fetch_upstox_1m_range(
                    ikey, s_d, e_d, access_token=access_token
                )
                meta["failed_chunks"] += failed_cnt
                if err_msg and not meta["error"]:
                    meta["error"] = err_msg
                if not fetched_df.empty:
                    parts.append(fetched_df)
                    meta["api_rows"] += len(fetched_df)
                    meta["source_parts"].append(f"Upstox v3 ({s_d} -> {e_d})")

    merged = merge_ohlcv_frames(parts)
    if not merged.empty:
        mask = (merged["date"] >= start_date) & (merged["date"] <= end_date)
        merged = merged.loc[mask].reset_index(drop=True)

    if start_date < UPSTOX_MIN_1M_DATE and (
        uploaded_df is None or uploaded_df.empty or uploaded_df["date"].min() > start_date
    ):
        meta["pre_2022_note"] = True

    meta["total_rows"] = len(merged)
    meta["sessions"] = int(merged["date"].nunique()) if not merged.empty else 0
    return merged, meta
