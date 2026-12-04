"""
Live Data, Macro, Surveillance, Catalyst & Historical Bar Feeds for the v2 Intraday Stock Screener.

Strictly isolated from `core/scanner.py` and `core/orb_backtest.py`:
- Reuses `core.holidays`, `core.universe`, `core.utils`, and `providers/` read-only.
- Ingests NSE India public feeds (Movers/Volume Shockers, Equity Master, Surveillance ASM/GSM,
  Corporate Actions Ex-Date, Corporate Announcements, Pre-Open Equilibrium, All-Indices/Sectoral indices).
- Fetches L1 bid-ask depth & circuit limits from Upstox `/v2/market-quote/quotes` when connected,
  or NSE equity quote API fallback.
- Computes completed-day Wilder ATR(14), ADV(20D), 20D turnover, time-matched 15m baseline volume,
  opening range (09:15–09:30), cumulative VWAP, and 5m pullback/bounce levels.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import date, datetime, time, timedelta
import io
import json
import math
from pathlib import Path
import re
import threading
import time as pytime
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
from urllib.parse import quote as _url_quote

import numpy as np
import requests

from core.holidays import get_holidays, get_previous_trading_day, is_market_open, is_wss_active_window
from core.intraday_screener import (
    CATALYST_EARNINGS_SURPRISE,
    CATALYST_NONE,
    CATALYST_ORDER_WIN_REGULATORY,
    MacroSnapshot,
    StockCandidate,
    compute_macro_bias,
    compute_wilder_atr,
)
import core.universe as universe_mod
from core.utils import (
    CACHE_DIR,
    IST,
    decode_json_response,
    ist_epoch_sec,
    parse_nse_date,
    parse_nse_ts,
)
from providers.base import ArrayBundle, MarketDataProvider
from providers.fivepaisa.instruments import resolve_scrip_codes
from providers.fivepaisa.stream import get_active_fivepaisa_stream, get_or_start_fivepaisa_stream
from providers.upstox.instruments import get_upstox_nse_fut_map, resolve_instrument_keys
from providers.upstox.stream import get_active_upstox_stream, get_or_start_upstox_stream
from providers.yahoo.provider import YahooProvider

SCREENER_CACHE_DIR = CACHE_DIR / "intraday_screener"

_NSE_LOCK = threading.Lock()
_NSE_SESSION: Any = None
_NSE_SESSION_CREATED_MONO: float = 0.0
_NSE_COOLDOWN_UNTIL_MONO: float = 0.0
_NSE_SESSION_TTL_SEC = 1500.0
_NSE_BACKOFF_SEC = 120.0
_NSE_RESP_CACHE: Dict[str, Tuple[float, Any]] = {}
_NSE_RESP_CACHE_TTL_SEC = 30.0

_SECTOR_INDEX_MAP: Tuple[Tuple[str, str], ...] = (
    ("NIFTY BANK", "BANKING"),
    ("NIFTY PSU BANK", "BANKING"),
    ("NIFTY FIN SERVICE", "FINANCIAL SERVICES"),
    ("NIFTY IT", "IT"),
    ("NIFTY AUTO", "AUTO"),
    ("NIFTY PHARMA", "PHARMA"),
    ("NIFTY HEALTHCARE INDEX", "HEALTHCARE"),
    ("NIFTY METAL", "METALS"),
    ("NIFTY FMCG", "FMCG"),
    ("NIFTY ENERGY", "ENERGY"),
    ("NIFTY OIL & GAS", "OIL & GAS"),
    ("NIFTY REALTY", "REALTY"),
    ("NIFTY MEDIA", "MEDIA"),
    ("NIFTY INFRA", "INFRASTRUCTURE"),
    ("NIFTY CONSUMER DURABLES", "CONSUMER DURABLES"),
    ("NIFTY COMMODITIES", "COMMODITIES"),
    ("NIFTY SERVICES SECTOR", "SERVICES"),
    ("NIFTY INDIA CONSUMPTION", "CONSUMER SERVICES"),
)

_SECTOR_CSV_SLUGS: Tuple[Tuple[str, str], ...] = (
    ("ind_niftybanklist.csv", "BANKING"),
    ("ind_niftypsubanklist.csv", "BANKING"),
    ("ind_niftyfinancelist.csv", "FINANCIAL SERVICES"),
    ("ind_niftyitlist.csv", "IT"),
    ("ind_niftyautolist.csv", "AUTO"),
    ("ind_niftypharmalist.csv", "PHARMA"),
    ("ind_niftyhealthcarelist.csv", "HEALTHCARE"),
    ("ind_niftymetallist.csv", "METALS"),
    ("ind_niftyfmcglist.csv", "FMCG"),
    ("ind_niftyenergylist.csv", "ENERGY"),
    ("ind_niftyoilgaslist.csv", "OIL & GAS"),
    ("ind_niftyrealtylist.csv", "REALTY"),
    ("ind_niftymedialist.csv", "MEDIA"),
    ("ind_niftyinfralist.csv", "INFRASTRUCTURE"),
    ("ind_niftyconsumerdurableslist.csv", "CONSUMER DURABLES"),
    ("ind_niftycommoditieslist.csv", "COMMODITIES"),
)

_NIFTY500_INDUSTRY_MAP: Dict[str, str] = {
    "FINANCIAL SERVICES": "FINANCIAL SERVICES",
    "INFORMATION TECHNOLOGY": "IT",
    "AUTOMOBILE AND AUTO COMPONENTS": "AUTO",
    "HEALTHCARE": "HEALTHCARE",
    "METALS & MINING": "METALS",
    "FAST MOVING CONSUMER GOODS": "FMCG",
    "POWER": "ENERGY",
    "OIL GAS & CONSUMABLE FUELS": "OIL & GAS",
    "REALTY": "REALTY",
    "MEDIA ENTERTAINMENT & PUBLICATION": "MEDIA",
    "CONSUMER DURABLES": "CONSUMER DURABLES",
    "CAPITAL GOODS": "INFRASTRUCTURE",
    "CONSTRUCTION": "INFRASTRUCTURE",
    "CONSTRUCTION MATERIALS": "COMMODITIES",
    "CHEMICALS": "COMMODITIES",
}

_ORDER_REG_KEYWORDS = (
    "order",
    "contract",
    "award",
    "letter of intent",
    "letter of award",
    "loa",
    "usfda",
    "approval",
    "clearance",
    "regulatory",
    "acquisition",
    "expansion",
    "joint venture",
)
_EARNINGS_KEYWORDS = (
    "financial results",
    "unaudited financial",
    "audited financial",
    "quarterly results",
    "q1",
    "q2",
    "q3",
    "q4",
    "earnings",
)


def _strip_ns(sym: str) -> str:
    return (sym or "").strip().upper().removesuffix(".NS").removesuffix(".BO")


def _to_ns(sym: str) -> str:
    clean = _strip_ns(sym)
    return f"{clean}.NS" if clean else ""


def _safe_float(val: Any) -> Optional[float]:
    if val is None or val == "" or val == "-":
        return None
    if isinstance(val, str):
        val = val.replace(",", "").strip()
        if not val or val == "-":
            return None
    try:
        num = float(val)
        return num if np.isfinite(num) else None
    except (TypeError, ValueError):
        return None


def _sanitize_bid_ask_pair(raw_bid: Any, raw_ask: Any) -> Tuple[Optional[float], Optional[float]]:
    """Keep strictly positive L1 quotes and drop crossed auction/closing pairs (`ask < bid`)."""
    b = _safe_float(raw_bid)
    a = _safe_float(raw_ask)
    bid = b if (b is not None and b > 0.0) else None
    ask = a if (a is not None and a > 0.0) else None
    if bid is not None and ask is not None and ask < bid:
        return None, None
    return bid, ask


def _get_nse_session(timeout: int = 8) -> Any:
    """Create or reuse a cookie-warmed NSE curl_cffi browser session."""
    global _NSE_SESSION, _NSE_SESSION_CREATED_MONO
    from curl_cffi import requests as curl_requests

    now_mono = pytime.monotonic()
    with _NSE_LOCK:
        if _NSE_SESSION is not None and (now_mono - _NSE_SESSION_CREATED_MONO) < _NSE_SESSION_TTL_SEC:
            return _NSE_SESSION
        if _NSE_SESSION is not None:
            try:
                _NSE_SESSION.close()
            except Exception:
                pass
            _NSE_SESSION = None

        sess = curl_requests.Session(impersonate="chrome")
        sess.get(
            "https://www.nseindia.com/",
            headers={
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9",
            },
            timeout=timeout,
        )
        _NSE_SESSION = sess
        _NSE_SESSION_CREATED_MONO = pytime.monotonic()
        return sess


def _fetch_nse_endpoint(
    api_url: str,
    referer: str = "https://www.nseindia.com/",
    timeout: int = 8,
    cache_ttl_sec: float = _NSE_RESP_CACHE_TTL_SEC,
) -> Any:
    """Fetch JSON/text from an NSE endpoint with short response caching & Akamai cooldown protection."""
    global _NSE_COOLDOWN_UNTIL_MONO, _NSE_SESSION
    now_mono = pytime.monotonic()
    with _NSE_LOCK:
        if cache_ttl_sec > 0.0:
            cached_entry = _NSE_RESP_CACHE.get(api_url)
            if cached_entry is not None and (now_mono - cached_entry[0]) < cache_ttl_sec:
                return cached_entry[1]
        if now_mono < _NSE_COOLDOWN_UNTIL_MONO:
            raise RuntimeError("NSE feed in cooldown backoff after rate limit.")

    sess = _get_nse_session(timeout=timeout)
    resp = sess.get(
        api_url,
        headers={
            "Accept": "application/json, text/plain, */*",
            "Referer": referer,
        },
        timeout=timeout,
    )
    if resp.status_code in (401, 403, 429):
        with _NSE_LOCK:
            _NSE_COOLDOWN_UNTIL_MONO = pytime.monotonic() + _NSE_BACKOFF_SEC
            try:
                sess.close()
            except Exception:
                pass
            _NSE_SESSION = None
        raise RuntimeError(f"NSE returned HTTP {resp.status_code} for {api_url}")
    resp.raise_for_status()
    decoded = decode_json_response(resp)
    if cache_ttl_sec > 0.0 and decoded is not None:
        with _NSE_LOCK:
            now_store = pytime.monotonic()
            if len(_NSE_RESP_CACHE) > 64:
                expired = [k for k, (ts_k, _) in _NSE_RESP_CACHE.items() if (now_store - ts_k) >= cache_ttl_sec]
                for k in expired:
                    _NSE_RESP_CACHE.pop(k, None)
            _NSE_RESP_CACHE[api_url] = (now_store, decoded)
    return decoded


def _read_daily_json_cache(name: str, today: date) -> Optional[Any]:
    path = SCREENER_CACHE_DIR / f"{name}_{today.isoformat()}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _write_daily_json_cache(name: str, today: date, payload: Any) -> None:
    try:
        SCREENER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path = SCREENER_CACHE_DIR / f"{name}_{today.isoformat()}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
    except Exception:
        pass


def fetch_nse_equity_series_map(today: Optional[date] = None) -> Tuple[Dict[str, str], Optional[str]]:
    """
    Fetch official NSE EQUITY_L.csv master mapping {TICKER: SERIES} (e.g. 'EQ', 'BE', 'BZ', 'SM').
    Cached once per day under .cache/intraday_screener/.
    """
    ref_day = today or datetime.now(IST).date()
    cached = _read_daily_json_cache("nse_equity_series", ref_day)
    if isinstance(cached, dict) and cached:
        return cached, None

    url = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
    try:
        resp = requests.get(
            url,
            headers={"User-Agent": "Mozilla/5.0", "Accept": "text/csv,*/*"},
            timeout=10,
        )
        resp.raise_for_status()
        reader = csv.DictReader(io.StringIO(resp.text))
        series_map: Dict[str, str] = {}
        for row in reader:
            sym = str(row.get("SYMBOL") or "").strip().upper()
            ser = str(row.get(" SERIES") or row.get("SERIES") or "").strip().upper()
            if sym and ser:
                series_map[sym] = ser
        if series_map:
            _write_daily_json_cache("nse_equity_series", ref_day, series_map)
            return series_map, None
    except Exception as exc:
        return {}, f"NSE EQUITY_L.csv unavailable ({exc})"
    return {}, "NSE EQUITY_L.csv returned empty map"


def fetch_nse_all_indices() -> Tuple[Dict[str, Dict[str, Any]], Optional[str]]:
    """Fetch NSE /api/allIndices for live Nifty 50, India VIX, and Sectoral Index % changes."""
    try:
        payload = _fetch_nse_endpoint(
            "https://www.nseindia.com/api/allIndices",
            referer="https://www.nseindia.com/market-data/live-market-indices",
        )
        rows = (payload or {}).get("data") or []
        out: Dict[str, Dict[str, Any]] = {}
        for item in rows:
            if not isinstance(item, dict):
                continue
            for key_field in ("index", "indexSymbol"):
                name = str(item.get(key_field) or "").strip().upper()
                if name and name not in out:
                    out[name] = item
        return out, None
    except Exception as exc:
        return {}, f"NSE allIndices unavailable ({exc})"


def _parse_sector_csv(text: str, sector_label: Optional[str] = None) -> Dict[str, str]:
    """Parse NSE Archives index constituent CSV into {TICKER: SECTOR}."""
    mapped: Dict[str, str] = {}
    reader = csv.DictReader(io.StringIO(text))
    for row in reader:
        sym = str(row.get("Symbol") or row.get("SYMBOL") or "").strip().upper()
        if not sym:
            continue
        if sector_label:
            mapped[sym] = sector_label
        else:
            ind = str(row.get("Industry") or "").strip().upper()
            if ind:
                mapped[sym] = _NIFTY500_INDUSTRY_MAP.get(ind, ind)
    return mapped


def fetch_nse_sector_map(
    today: Optional[date] = None,
    all_indices: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[Dict[str, str], Dict[str, float], List[str]]:
    """
    Build {TICKER: sector_name} from official NSE Archives index CSVs and
    {sector_name: index_chg_pct} from live NSE allIndices.
    """
    ref_day = today or datetime.now(IST).date()
    warnings: List[str] = []
    sector_chg: Dict[str, float] = {}

    if all_indices:
        for idx_name, sector_label in _SECTOR_INDEX_MAP:
            entry = all_indices.get(idx_name)
            if isinstance(entry, dict):
                pct = _safe_float(entry.get("percentChange") or entry.get("pChange") or entry.get("percChange"))
                if pct is not None and sector_label not in sector_chg:
                    sector_chg[sector_label] = pct

    cached_map = _read_daily_json_cache("nse_sector_map", ref_day)
    if isinstance(cached_map, dict) and cached_map:
        return cached_map, sector_chg, warnings

    sector_map: Dict[str, str] = {}
    headers = {"User-Agent": "Mozilla/5.0", "Accept": "text/csv,*/*"}

    def _fetch_csv(slug: str, label: Optional[str]) -> Tuple[Optional[str], Dict[str, str], Optional[str]]:
        url = f"https://nsearchives.nseindia.com/content/indices/{slug}"
        try:
            resp = requests.get(url, headers=headers, timeout=8)
            resp.raise_for_status()
            return label, _parse_sector_csv(resp.text, sector_label=label), None
        except Exception as exc:
            return label, {}, f"{slug}: {exc}"

    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_fetch_csv, slug, label) for slug, label in _SECTOR_CSV_SLUGS]
        f_n500 = pool.submit(_fetch_csv, "ind_nifty500list.csv", None)
        for fut in futs:
            _, parsed, err = fut.result()
            if parsed:
                for sym, sec in parsed.items():
                    sector_map.setdefault(sym, sec)
            elif err:
                warnings.append(err)
        _, n500_parsed, err_500 = f_n500.result()
        if n500_parsed:
            for sym, sec in n500_parsed.items():
                sector_map.setdefault(sym, sec)
        elif err_500:
            warnings.append(err_500)

    if sector_map:
        _write_daily_json_cache("nse_sector_map", ref_day, sector_map)
        warnings = []  # Clear partial notices when sector map populated cleanly
    return sector_map, sector_chg, warnings


def _parse_reg_ind_surveillance_csv(text: str) -> Dict[str, Set[str]]:
    """
    Parse NSE `REG_INDDDMMYY.csv` surveillance indicators.
    In NSE's REG_IND schema, '100' (or blank/'NA'/'-') means clean; stage codes ('0','1','2',...) indicate active measures.
    """
    st_asm: Set[str] = set()
    lt_asm: Set[str] = set()
    gsm: Set[str] = set()
    clean_tokens = {"", "100", "NA", "-", "NONE"}

    reader = csv.DictReader(io.StringIO(text))
    for row in reader:
        sym = str(row.get("Symbol") or row.get("SYMBOL") or "").strip().upper()
        if not sym:
            continue
        gsm_val = str(row.get("GSM") or "").strip().upper()
        lt_val = str(row.get("Long_Term_Additional_Surveillance_Measure (Long Term ASM)") or "").strip().upper()
        st_val = str(row.get("Short_Term_Additional_Surveillance_Measure (Short Term ASM)") or "").strip().upper()
        if gsm_val not in clean_tokens:
            gsm.add(sym)
        if lt_val not in clean_tokens:
            lt_asm.add(sym)
        if st_val not in clean_tokens:
            st_asm.add(sym)
    return {"st_asm": st_asm, "lt_asm": lt_asm, "gsm": gsm}


def fetch_nse_surveillance_blacklist(today: Optional[date] = None) -> Tuple[Dict[str, Set[str]], Optional[str]]:
    """
    Fetch official ASM / GSM surveillance sets from NSE Archives `REG_IND{DDMMYY}.csv` (cached daily).
    Steps back up to 7 days if today's EOD surveillance file has not yet been published.
    """
    ref_day = today or datetime.now(IST).date()
    cached = _read_daily_json_cache("nse_surveillance", ref_day)
    if isinstance(cached, dict):
        return {
            "st_asm": set(cached.get("st_asm") or []),
            "lt_asm": set(cached.get("lt_asm") or []),
            "gsm": set(cached.get("gsm") or []),
        }, None

    headers = {"User-Agent": "Mozilla/5.0", "Accept": "text/csv,*/*"}
    last_err: Optional[str] = None
    for offset in range(7):
        probe_day = ref_day - timedelta(days=offset)
        if probe_day.weekday() >= 5:
            continue
        stamp = probe_day.strftime("%d%m%y")
        url = f"https://nsearchives.nseindia.com/content/cm/REG_IND{stamp}.csv"
        try:
            resp = requests.get(url, headers=headers, timeout=8)
            if resp.status_code == 404:
                last_err = f"REG_IND{stamp}.csv not published yet (404)"
                continue
            resp.raise_for_status()
            parsed = _parse_reg_ind_surveillance_csv(resp.text)
            _write_daily_json_cache(
                "nse_surveillance",
                ref_day,
                {
                    "st_asm": sorted(parsed["st_asm"]),
                    "lt_asm": sorted(parsed["lt_asm"]),
                    "gsm": sorted(parsed["gsm"]),
                },
            )
            return parsed, None
        except Exception as exc:
            last_err = f"NSE surveillance REG_IND unavailable ({exc})"

    return {"st_asm": set(), "lt_asm": set(), "gsm": set()}, last_err


def _parse_sec_list_bands(text: str) -> Dict[str, Dict[str, Any]]:
    """Parse NSE `sec_list.csv` into {TICKER: {'series': str, 'static_band_pct': Optional[float]}}."""
    out: Dict[str, Dict[str, Any]] = {}
    reader = csv.DictReader(io.StringIO(text))
    for row in reader:
        sym = str(row.get("Symbol") or row.get("SYMBOL") or "").strip().upper()
        if not sym:
            continue
        ser = str(row.get("Series") or row.get("SERIES") or "").strip().upper()
        band_val = _safe_float(row.get("Band"))
        out[sym] = {"series": ser, "static_band_pct": band_val}
    return out


def fetch_nse_sec_list_bands(today: Optional[date] = None) -> Tuple[Dict[str, Dict[str, Any]], Optional[str]]:
    """Fetch official NSE `sec_list.csv` static price bands & series (cached daily)."""
    ref_day = today or datetime.now(IST).date()
    cached = _read_daily_json_cache("nse_sec_list", ref_day)
    if isinstance(cached, dict) and cached:
        return cached, None

    url = "https://nsearchives.nseindia.com/content/equities/sec_list.csv"
    try:
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "text/csv,*/*"}, timeout=10)
        resp.raise_for_status()
        parsed = _parse_sec_list_bands(resp.text)
        if parsed:
            _write_daily_json_cache("nse_sec_list", ref_day, parsed)
            return parsed, None
    except Exception as exc:
        return {}, f"NSE sec_list.csv unavailable ({exc})"
    return {}, "NSE sec_list.csv returned empty map"


def fetch_nse_corp_actions_ex_date(target_day: Optional[date] = None) -> Tuple[Dict[str, str], Optional[str]]:
    """
    Fetch NSE corporate actions and return {TICKER: subject} for Splits/Bonus/Rights with ex-date == target_day.
    """
    ref_day = target_day or datetime.now(IST).date()
    cache_key = f"nse_corp_actions_{ref_day.isoformat()}"
    cached = _read_daily_json_cache(cache_key, ref_day)
    if isinstance(cached, dict):
        return cached, None

    try:
        payload = _fetch_nse_endpoint(
            "https://www.nseindia.com/api/corporates-corporateActions?index=equities",
            referer="https://www.nseindia.com/companies-listing/corporate-filings-actions",
            timeout=8,
        )
        rows = payload if isinstance(payload, list) else (payload or {}).get("data") or []
        flagged: Dict[str, str] = {}
        for row in rows:
            if not isinstance(row, dict):
                continue
            sym = str(row.get("symbol") or "").strip().upper()
            ex_dt = parse_nse_date(str(row.get("exDate") or ""))
            subj = str(row.get("subject") or row.get("purpose") or "").strip()
            low = subj.lower()
            if (
                sym
                and ex_dt == ref_day
                and any(k in low for k in ("split", "sub-division", "subdivision", "bonus", "rights"))
            ):
                flagged[sym] = subj
        _write_daily_json_cache(cache_key, ref_day, flagged)
        return flagged, None
    except Exception as exc:
        return {}, f"NSE corporate actions unavailable ({exc})"


def fetch_nse_corporate_announcements(
    now_ist: Optional[datetime] = None,
) -> Tuple[Dict[str, Dict[str, Any]], Optional[str]]:
    """
    Fetch recent NSE corporate announcements and classify fresh (<24h) Stage 3 catalysts.
    """
    ref_now = now_ist or datetime.now(IST)
    try:
        payload = _fetch_nse_endpoint(
            "https://www.nseindia.com/api/corporate-announcements?index=equities",
            referer="https://www.nseindia.com/companies-listing/corporate-filings-announcements",
            timeout=8,
        )
        rows = payload if isinstance(payload, list) else (payload or {}).get("data") or []
        out: Dict[str, Dict[str, Any]] = {}
        for row in rows:
            if not isinstance(row, dict):
                continue
            sym = str(row.get("symbol") or "").strip().upper()
            if not sym:
                continue
            dt_str = str(row.get("an_dt") or row.get("dt") or row.get("sort_date") or "").strip()
            ann_dt = parse_nse_ts(dt_str)
            age_hours: Optional[float] = None
            if ann_dt is not None:
                age_hours = max(0.0, (ref_now - ann_dt).total_seconds() / 3600.0)
                if age_hours > 24.0:
                    continue
            desc = " ".join(
                str(row.get(k) or "") for k in ("desc", "attchmntText", "sm_name")
            ).strip()
            low = desc.lower()
            if any(k in low for k in _ORDER_REG_KEYWORDS):
                cat_type = CATALYST_ORDER_WIN_REGULATORY
            elif any(k in low for k in _EARNINGS_KEYWORDS):
                cat_type = CATALYST_EARNINGS_SURPRISE
            else:
                continue
            existing = out.get(sym)
            if existing is None or (cat_type == CATALYST_ORDER_WIN_REGULATORY and existing["catalyst_type"] != cat_type):
                out[sym] = {
                    "catalyst_type": cat_type,
                    "age_hours": round(age_hours, 2) if age_hours is not None else 1.0,
                    "summary": desc[:140],
                }
        return out, None
    except Exception as exc:
        return {}, f"NSE announcements unavailable ({exc})"


def fetch_nse_pre_open_equilibrium() -> Tuple[Dict[str, Dict[str, float]], Optional[str]]:
    """Fetch NSE 09:08–09:15 single-price equilibrium & gap % for pre-open equities."""
    try:
        payload = _fetch_nse_endpoint(
            "https://www.nseindia.com/api/market-data-pre-open?key=ALL",
            referer="https://www.nseindia.com/market-data/pre-open-market-cm-and-emerge-market",
            timeout=8,
        )
        rows = (payload or {}).get("data") or []
        out: Dict[str, Dict[str, float]] = {}
        for row in rows:
            if not isinstance(row, dict):
                continue
            meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else row
            sym = str(meta.get("symbol") or "").strip().upper()
            eq_price = _safe_float(meta.get("iep") or meta.get("lastPrice"))
            prev_close = _safe_float(meta.get("previousClose"))
            p_chg = _safe_float(meta.get("pChange"))
            if sym and eq_price is not None and eq_price > 0:
                gap = (
                    p_chg
                    if p_chg is not None
                    else (((eq_price - prev_close) / prev_close) * 100.0 if prev_close and prev_close > 0 else 0.0)
                )
                out[sym] = {
                    "equilibrium_price": eq_price,
                    "gap_pct": round(gap, 3),
                }
        return out, None
    except Exception as exc:
        return {}, f"NSE pre-open unavailable ({exc})"


def fetch_nse_movers_pool(
    max_symbols: int = 50,
    fallback_to_fno: bool = True,
) -> Tuple[List[str], Dict[str, Dict[str, Any]], List[str]]:
    """
    Build a balanced intraday candidate pool from live NSE gainers, losers, and volume shockers,
    prioritizing liquid F&O names and interleaving round-robin so gainers never crowd out losers
    or volume shockers. Falls back to static F&O list only when `fallback_to_fno=True`.
    """
    hints: Dict[str, Dict[str, Any]] = {}
    warnings: List[str] = []

    try:
        fno_syms, fno_src = universe_mod.get_fno_universe(force_refresh=False)
    except Exception:
        fno_syms, fno_src = [], "unavailable"
    fno_set = {_strip_ns(s) for s in fno_syms}

    endpoints = (
        (
            "gainers",
            "https://www.nseindia.com/api/live-analysis-variations?index=gainers",
            "https://www.nseindia.com/market-data/top-gainers-losers",
        ),
        (
            "losers",
            "https://www.nseindia.com/api/live-analysis-variations?index=losers",
            "https://www.nseindia.com/market-data/top-gainers-losers",
        ),
        (
            "volume_shockers",
            "https://www.nseindia.com/api/live-analysis-volume-gainers",
            "https://www.nseindia.com/market-data/volume-gainers-spurts",
        ),
    )

    feed_fno: Dict[str, List[str]] = {}
    feed_other: Dict[str, List[str]] = {}
    for feed_name, url, ref in endpoints:
        fno_list: List[str] = []
        other_list: List[str] = []
        seen_feed: Set[str] = set()
        try:
            payload = _fetch_nse_endpoint(url, referer=ref, timeout=7)
            rows: List[Any] = []
            if isinstance(payload, dict):
                if isinstance(payload.get("data"), list):
                    rows = payload["data"]
                else:
                    for key in ("FOSec", "NIFTY", "BANKNIFTY", "allSec", "legends"):
                        bucket = payload.get(key)
                        if isinstance(bucket, dict) and isinstance(bucket.get("data"), list):
                            rows.extend(bucket["data"])
            elif isinstance(payload, list):
                rows = payload

            for row in rows:
                if not isinstance(row, dict):
                    continue
                sym = str(row.get("symbol") or "").strip().upper()
                if not sym or "NIFTY" in sym or "&" == sym:
                    continue
                if sym not in seen_feed:
                    seen_feed.add(sym)
                    if sym in fno_set:
                        fno_list.append(sym)
                    else:
                        other_list.append(sym)
                hint = hints.setdefault(sym, {})
                for src_k, dst_k in (
                    ("ltp", "ltp"),
                    ("lastPrice", "ltp"),
                    ("prev_price", "prev_close"),
                    ("previousClose", "prev_close"),
                    ("perChange", "nse_pct_chg"),
                    ("pChange", "nse_pct_chg"),
                    ("turnover", "today_turnover_inr"),
                    ("totalTradedValue", "today_turnover_inr"),
                ):
                    val = _safe_float(row.get(src_k))
                    if val is not None and dst_k not in hint:
                        hint[dst_k] = val
                ser = str(row.get("series") or "").strip().upper()
                if ser and "series" not in hint:
                    hint["series"] = ser
                hint.setdefault("mover_sources", []).append(feed_name)
        except Exception as exc:
            warnings.append(f"NSE {feed_name}: {exc}")
        feed_fno[feed_name] = fno_list
        feed_other[feed_name] = other_list

    ordered_syms: List[str] = []
    seen_global: Set[str] = set()
    feed_names = [name for name, _, _ in endpoints]
    for tier_buckets in (feed_fno, feed_other):
        max_len = max((len(tier_buckets[n]) for n in feed_names), default=0)
        for idx in range(max_len):
            for n in feed_names:
                bucket = tier_buckets[n]
                if idx < len(bucket):
                    sym = bucket[idx]
                    if sym not in seen_global:
                        seen_global.add(sym)
                        ordered_syms.append(sym)
                        if len(ordered_syms) >= max_symbols:
                            break
            if len(ordered_syms) >= max_symbols:
                break
        if len(ordered_syms) >= max_symbols:
            break

    if not ordered_syms and fallback_to_fno and fno_syms:
        ordered_syms = [_strip_ns(s) for s in fno_syms[:max_symbols]]
        warnings.append(f"Using fallback universe ({fno_src}) because live NSE movers feed returned no symbols.")

    return ordered_syms[:max_symbols], hints, warnings


def _fetch_upstox_batch_quote_records(
    symbols_ns: Sequence[str],
    access_token: str,
) -> Tuple[Dict[str, Dict[str, Any]], Optional[str]]:
    """Read-only Upstox /v2/market-quote/quotes lookup returning L1 depth, circuits, price, and turnover."""
    tok = (access_token or "").strip()
    if not tok or not symbols_ns:
        return {}, "Upstox access token is missing."
    try:
        sym_to_key, _ = resolve_instrument_keys(symbols_ns)
    except Exception as exc:
        return {}, f"Failed resolving Upstox equity keys: {exc}"
    if not sym_to_key:
        return {}, "No Upstox equity instrument keys mapped."

    key_to_sym = {k: _strip_ns(s) for s, k in sym_to_key.items()}
    keys = list(key_to_sym.keys())
    out: Dict[str, Dict[str, Any]] = {}
    headers = {"Authorization": f"Bearer {tok}", "Accept": "application/json"}
    last_err: Optional[str] = None

    for i in range(0, len(keys), 450):
        chunk = ",".join(keys[i : i + 450])
        try:
            url = f"https://api.upstox.com/v2/market-quote/quotes?instrument_key={_url_quote(chunk, safe=',|')}"
            resp = requests.get(url, headers=headers, timeout=8)
            if resp.status_code != 200:
                last_err = f"Upstox batch quotes returned HTTP {resp.status_code}."
                continue
            payload = decode_json_response(resp)
            data = (payload or {}).get("data") or {}
            if not isinstance(data, dict):
                continue
            for entry_key, entry in data.items():
                if not isinstance(entry, dict):
                    continue
                ikey = str(entry.get("instrument_token") or "").strip()
                ticker = key_to_sym.get(ikey)
                if not ticker and ":" in str(entry_key):
                    ticker = str(entry_key).split(":", 1)[1].strip().upper()
                if not ticker:
                    continue
                depth = entry.get("depth") if isinstance(entry.get("depth"), dict) else {}
                buys = depth.get("buy") if isinstance(depth.get("buy"), list) else []
                sells = depth.get("sell") if isinstance(depth.get("sell"), list) else []
                raw_bid = buys[0].get("price") if buys and isinstance(buys[0], dict) else None
                raw_ask = sells[0].get("price") if sells and isinstance(sells[0], dict) else None
                best_bid, best_ask = _sanitize_bid_ask_pair(raw_bid, raw_ask)

                ltp = _safe_float(entry.get("last_price"))
                net_chg = _safe_float(entry.get("net_change"))
                prev_close = (
                    (ltp - net_chg)
                    if (ltp is not None and net_chg is not None and (ltp - net_chg) > 0.0)
                    else None
                )
                pct_chg = (
                    ((net_chg / prev_close) * 100.0)
                    if (net_chg is not None and prev_close is not None and prev_close > 0.0)
                    else None
                )
                vol = _safe_float(entry.get("volume")) or 0.0
                atp = _safe_float(entry.get("average_price")) or (ltp or 0.0)
                today_to = (vol * atp) if (vol > 0.0 and atp > 0.0) else 0.0

                out[ticker] = {
                    "best_bid": best_bid,
                    "best_ask": best_ask,
                    "upper_circuit": _safe_float(entry.get("upper_circuit_limit")),
                    "lower_circuit": _safe_float(entry.get("lower_circuit_limit")),
                    "ltp": ltp,
                    "prev_close": prev_close,
                    "pct_chg": pct_chg,
                    "volume": vol,
                    "today_turnover_inr": today_to,
                }
        except Exception as exc:
            last_err = f"Upstox batch quotes error: {exc}"
            continue
    return out, (last_err if not out else None)


def _fetch_upstox_depth_and_circuits(
    symbols_ns: List[str],
    access_token: str,
) -> Dict[str, Dict[str, Optional[float]]]:
    """Read-only Upstox /v2/market-quote/quotes lookup for L1 bid/ask depth and circuit limits."""
    records, _ = _fetch_upstox_batch_quote_records(symbols_ns, access_token)
    return {
        tkr: {
            "best_bid": rec["best_bid"],
            "best_ask": rec["best_ask"],
            "upper_circuit": rec["upper_circuit"],
            "lower_circuit": rec["lower_circuit"],
        }
        for tkr, rec in records.items()
    }


def fetch_upstox_smartlist_movers(
    access_token: str,
    max_symbols: int = 50,
    fallback_to_fno: bool = True,
) -> Tuple[List[str], Dict[str, Dict[str, Any]], List[str]]:
    """
    Fetch live F&O movers from Upstox `/v2/market/smartlist/futures`
    across PRICE_GAINERS, PRICE_LOSERS, and MOST_ACTIVE categories.
    """
    tok = (access_token or "").strip()
    if not tok:
        syms, hints, warns = fetch_nse_movers_pool(max_symbols=max_symbols, fallback_to_fno=fallback_to_fno)
        warns.insert(0, "Upstox token missing — fell back to NSE movers pool.")
        return syms, hints, warns

    try:
        fut_map = get_upstox_nse_fut_map()
    except Exception as exc:
        syms, hints, warns = fetch_nse_movers_pool(max_symbols=max_symbols, fallback_to_fno=fallback_to_fno)
        warns.insert(0, f"Upstox F&O master unavailable ({exc}) — fell back to NSE movers pool.")
        return syms, hints, warns

    fut_key_to_base: Dict[str, str] = {}
    for sym_base, contracts in fut_map.items():
        for c in contracts:
            fkey = str(c.get("key") or "").strip()
            if fkey and fkey not in fut_key_to_base:
                fut_key_to_base[fkey] = sym_base.upper()

    headers = {"Authorization": f"Bearer {tok}", "Accept": "application/json"}
    categories = ("PRICE_GAINERS", "PRICE_LOSERS", "MOST_ACTIVE")
    warnings: List[str] = []
    ordered_syms: List[str] = []
    seen: Set[str] = set()
    hints: Dict[str, Dict[str, Any]] = {}

    def _fetch_cat(cat: str) -> Tuple[str, List[Dict[str, Any]], Optional[str]]:
        url = (
            "https://api.upstox.com/v2/market/smartlist/futures"
            f"?asset_type=STOCK&category={cat}&page_number=1&page_size=25"
        )
        try:
            resp = requests.get(url, headers=headers, timeout=8)
            if resp.status_code != 200:
                return cat, [], f"Upstox Smartlist {cat} returned HTTP {resp.status_code}"
            payload = decode_json_response(resp)
            items = ((payload or {}).get("data") or {}).get("smartlist") or []
            return cat, items if isinstance(items, list) else [], None
        except Exception as exc:
            return cat, [], f"Upstox Smartlist {cat}: {exc}"

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(_fetch_cat, categories))

    for cat, items, err in results:
        if err:
            warnings.append(err)
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            ikey = str(item.get("instrument_key") or "").strip()
            tkr = fut_key_to_base.get(ikey)
            if not tkr:
                continue
            if tkr not in seen:
                seen.add(tkr)
                ordered_syms.append(tkr)
            price_info = item.get("price") if isinstance(item.get("price"), dict) else {}
            hint = hints.setdefault(tkr, {})
            hint.setdefault("mover_sources", []).append(f"upstox_smartlist_{cat.lower()}")
            pct = _safe_float(price_info.get("change_pct"))
            if pct is not None and "nse_pct_chg" not in hint:
                hint["nse_pct_chg"] = pct

    if not ordered_syms:
        fb_syms, fb_hints, fb_warns = fetch_nse_movers_pool(
            max_symbols=max_symbols,
            fallback_to_fno=fallback_to_fno,
        )
        return fb_syms, fb_hints, warnings + fb_warns

    return ordered_syms[:max_symbols], hints, warnings


def fetch_upstox_fno_batch_ranked_pool(
    fno_syms: Sequence[str],
    access_token: str,
    max_symbols: int = 50,
    fallback_to_fno: bool = True,
) -> Tuple[List[str], Dict[str, Dict[str, Any]], Dict[str, Dict[str, Optional[float]]], List[str]]:
    """
    Rank all ~218 NSE F&O cash equities in 1 single Upstox `/v2/market-quote/quotes` GET call
    by `|% Chg| × log10(Turnover Cr)` and reuse the response for L1 depth & circuits.
    """
    records, err = _fetch_upstox_batch_quote_records(fno_syms, access_token)
    if not records:
        fb_syms, fb_hints, fb_warns = fetch_nse_movers_pool(
            max_symbols=max_symbols,
            fallback_to_fno=fallback_to_fno,
        )
        warns = ([err] if err else []) + fb_warns
        return fb_syms, fb_hints, {}, warns

    scored: List[Tuple[float, str]] = []
    hints: Dict[str, Dict[str, Any]] = {}
    depth_map: Dict[str, Dict[str, Optional[float]]] = {}
    for tkr, rec in records.items():
        pct_abs = abs(float(rec["pct_chg"] or 0.0))
        to_cr = max(0.0, float(rec["today_turnover_inr"] or 0.0) / 1e7)
        score = pct_abs * max(0.5, math.log10(max(10.0, to_cr)))
        if not math.isfinite(score):
            continue
        scored.append((score, tkr))
        hints[tkr] = {
            "ltp": rec["ltp"],
            "prev_close": rec["prev_close"],
            "nse_pct_chg": rec["pct_chg"],
            "today_turnover_inr": rec["today_turnover_inr"],
            "mover_sources": ["upstox_fno_batch_rank"],
        }
        depth_map[tkr] = {
            "best_bid": rec["best_bid"],
            "best_ask": rec["best_ask"],
            "upper_circuit": rec["upper_circuit"],
            "lower_circuit": rec["lower_circuit"],
        }

    scored.sort(key=lambda x: (-x[0], x[1]))
    top_tickers = [t for _, t in scored[:max_symbols]]
    return top_tickers, hints, {t: depth_map[t] for t in top_tickers if t in depth_map}, []


def _parse_nextapi_quote_entry(payload: Any) -> Optional[Dict[str, Any]]:
    """Parse NSE NextApi `GetQuoteApi` payload into L1 depth, circuit bounds, static band, and series."""
    if not isinstance(payload, dict):
        return None
    eq_list = payload.get("equityResponse")
    if not isinstance(eq_list, list) or not eq_list or not isinstance(eq_list[0], dict):
        return None
    entry = eq_list[0]
    order_book = entry.get("orderBook") if isinstance(entry.get("orderBook"), dict) else {}
    price_info = entry.get("priceInfo") if isinstance(entry.get("priceInfo"), dict) else {}
    meta_data = entry.get("metaData") if isinstance(entry.get("metaData"), dict) else {}

    best_bid, best_ask = _sanitize_bid_ask_pair(order_book.get("buyPrice1"), order_book.get("sellPrice1"))

    lower_cp: Optional[float] = None
    upper_cp: Optional[float] = None
    band_span = str(price_info.get("priceBand") or "").strip()
    if "-" in band_span:
        parts = [p.strip() for p in band_span.split("-", 1)]
        if len(parts) == 2:
            lower_cp = _safe_float(parts[0])
            upper_cp = _safe_float(parts[1])

    band_pct = _safe_float(price_info.get("ppriceBand") or price_info.get("pPriceBand"))
    series = str(meta_data.get("series") or "").strip().upper() or None
    return {
        "best_bid": best_bid,
        "best_ask": best_ask,
        "upper_circuit": upper_cp,
        "lower_circuit": lower_cp,
        "static_band_pct": band_pct,
        "series": series,
    }


def _fetch_nse_quote_depth_fallback(tickers: List[str], max_calls: int = 12) -> Dict[str, Dict[str, Optional[float]]]:
    """Fetch L1 bid/ask and price band from NSE NextApi quote endpoint for top shortlisted tickers."""
    out: Dict[str, Dict[str, Optional[float]]] = {}
    targets = tickers[:max_calls]
    if not targets:
        return out

    def _one(sym: str) -> Tuple[str, Optional[Dict[str, Optional[float]]]]:
        try:
            q_url = (
                "https://www.nseindia.com/api/NextApi/apiClient/GetQuoteApi"
                f"?functionName=getSymbolData&marketType=N&series=EQ&symbol={_url_quote(sym)}"
            )
            payload = _fetch_nse_endpoint(
                q_url,
                referer=f"https://www.nseindia.com/get-quotes/equity?symbol={_url_quote(sym)}",
                timeout=6,
            )
            return sym, _parse_nextapi_quote_entry(payload)
        except Exception:
            return sym, None

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_one, s) for s in targets]
        for fut in as_completed(futs):
            sym, parsed = fut.result()
            if parsed:
                out[sym] = parsed
    return out


def _intraday_slice_mask_no_future(
    ts_arr: np.ndarray,
    open_sec: int,
    upper_sec: int,
) -> np.ndarray:
    """Select bars in `[open_sec, upper_sec]`, excluding incomplete future >=5m buckets when prior bars exist."""
    base_mask = (ts_arr >= open_sec) & (ts_arr <= upper_sec)
    in_day = ts_arr[ts_arr >= open_sec]
    if len(in_day) >= 2:
        diffs = np.diff(np.sort(in_day))
        pos = diffs[diffs > 0]
        step = int(np.min(pos)) if len(pos) > 0 else 60
        if step >= 240:
            completed = (ts_arr >= open_sec) & (ts_arr + step <= upper_sec)
            if completed.any():
                return completed
    return base_mask


def fetch_macro_snapshot(
    target_day: date,
    cutoff_time: time,
    provider: Optional[MarketDataProvider] = None,
    all_indices: Optional[Dict[str, Dict[str, Any]]] = None,
) -> MacroSnapshot:
    """
    Fetch pre-market global macro cues + intraday Nifty 50 range and India VIX % change.
    Evaluates Nifty range across 09:15–10:00 (or 09:15–cutoff_time if earlier than 10:00).
    """
    active_provider = provider if provider is not None else YahooProvider()
    macro_tickers = ["^GSPC", "^IXIC", "BZ=F", "INR=X", "^NSEI", "^INDIAVIX"]
    daily_bundles, _ = active_provider.fetch_bars(
        [(s, "10d") for s in macro_tickers],
        interval="1d",
        max_workers=6,
    )

    def _daily_chg(sym: str) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        b = daily_bundles.get(sym)
        if not b or b.get("close") is None or b.get("ts_sec") is None:
            return None, None, None
        ts = b["ts_sec"]
        closes = b["close"]
        day_start = ist_epoch_sec(target_day, time(0, 0))
        valid = np.isfinite(closes) & (closes > 0)
        ts_v = ts[valid]
        c_v = closes[valid]
        if len(c_v) < 2:
            return None, None, None
        prior_mask = ts_v < day_start
        on_day_mask = (ts_v >= day_start) & (ts_v < day_start + 86400)
        prev_c = float(c_v[prior_mask][-1]) if prior_mask.any() else float(c_v[-2])
        last_c = float(c_v[on_day_mask][-1]) if on_day_mask.any() else float(c_v[-1])
        if not prior_mask.any() and len(c_v) >= 2:
            prev_c = float(c_v[-2])
            last_c = float(c_v[-1])
        chg = ((last_c - prev_c) / prev_c) * 100.0 if prev_c > 0 else None
        return last_c, prev_c, chg

    _, _, sp_chg = _daily_chg("^GSPC")
    _, _, nq_chg = _daily_chg("^IXIC")
    _, _, brent_chg = _daily_chg("BZ=F")
    _, _, fx_chg = _daily_chg("INR=X")
    nifty_last, nifty_prev, nifty_daily_chg = _daily_chg("^NSEI")
    vix_last, vix_prev, vix_daily_chg = _daily_chg("^INDIAVIX")

    gift_chg: Optional[float] = None
    if all_indices:
        for k in ("GIFT NIFTY", "NIFTY 50"):
            if k in all_indices and k == "GIFT NIFTY":
                gift_chg = _safe_float(all_indices[k].get("percentChange"))
        if nifty_last is None and "NIFTY 50" in all_indices:
            nifty_last = _safe_float(all_indices["NIFTY 50"].get("last"))
            nifty_prev = _safe_float(all_indices["NIFTY 50"].get("previousClose"))
            nifty_daily_chg = _safe_float(all_indices["NIFTY 50"].get("percentChange"))
        if vix_last is None and "INDIA VIX" in all_indices:
            vix_last = _safe_float(all_indices["INDIA VIX"].get("last"))
            vix_prev = _safe_float(all_indices["INDIA VIX"].get("previousClose"))
            vix_daily_chg = _safe_float(all_indices["INDIA VIX"].get("percentChange"))

    # Intraday Nifty 50 & India VIX synced to equity bar resolution (1m within 6d, else 5m)
    use_1m_macro = (datetime.now(IST).date() - target_day).days <= 6
    macro_interval = "1m" if use_1m_macro else "5m"
    macro_period = "7d" if macro_interval == "1m" else "30d"
    intraday_bundles, _ = active_provider.fetch_bars(
        [("^NSEI", macro_period), ("^INDIAVIX", macro_period)],
        interval=macro_interval,
        max_workers=2,
    )
    day_start = ist_epoch_sec(target_day, time(0, 0))
    open_sec = day_start + 9 * 3600 + 15 * 60
    cutoff_sec = day_start + cutoff_time.hour * 3600 + cutoff_time.minute * 60 + cutoff_time.second
    range_cap_sec = min(cutoff_sec, day_start + 10 * 3600)
    range_window_label = "09:15-10:00" if cutoff_time >= time(10, 0) else f"09:15-{cutoff_time.strftime('%H:%M')}"

    if macro_interval == "1m":
        nb_chk = intraday_bundles.get("^NSEI")
        vb_chk = intraday_bundles.get("^INDIAVIX")
        has_n = bool(nb_chk and nb_chk.get("ts_sec") is not None and ((nb_chk["ts_sec"] >= open_sec) & (nb_chk["ts_sec"] <= cutoff_sec)).any())
        has_v = bool(vb_chk and vb_chk.get("ts_sec") is not None and ((vb_chk["ts_sec"] >= open_sec) & (vb_chk["ts_sec"] <= cutoff_sec)).any())
        missing_sym_tasks = [
            (sym, "30d")
            for sym, ok in (("^NSEI", has_n), ("^INDIAVIX", has_v))
            if not ok
        ]
        if missing_sym_tasks:
            fb_macro, _ = active_provider.fetch_bars(missing_sym_tasks, interval="5m", max_workers=2)
            for sym, _ in missing_sym_tasks:
                if fb_macro.get(sym):
                    intraday_bundles[sym] = fb_macro[sym]

    nifty_range_pct: Optional[float] = None
    nifty_intraday_chg: Optional[float] = nifty_daily_chg
    nb = intraday_bundles.get("^NSEI")
    if nb and nb.get("ts_sec") is not None and nb.get("close") is not None:
        ts_n = nb["ts_sec"]
        mask_cur = _intraday_slice_mask_no_future(ts_n, open_sec, cutoff_sec)
        if mask_cur.any():
            c_cur = nb["close"][mask_cur]
            valid_c = c_cur[np.isfinite(c_cur) & (c_cur > 0)]
            if len(valid_c) > 0:
                nifty_last = float(valid_c[-1])
                if nifty_prev and nifty_prev > 0:
                    nifty_intraday_chg = ((nifty_last - nifty_prev) / nifty_prev) * 100.0
        mask_rng = _intraday_slice_mask_no_future(ts_n, open_sec, range_cap_sec)
        if mask_rng.any() and nb.get("high") is not None and nb.get("low") is not None:
            hi_arr = nb["high"][mask_rng]
            lo_arr = nb["low"][mask_rng]
            hi_v = hi_arr[np.isfinite(hi_arr) & (hi_arr > 0)]
            lo_v = lo_arr[np.isfinite(lo_arr) & (lo_arr > 0)]
            if len(hi_v) > 0 and len(lo_v) > 0:
                max_h = float(np.max(hi_v))
                min_l = float(np.min(lo_v))
                if min_l > 0:
                    nifty_range_pct = ((max_h - min_l) / min_l) * 100.0

    vix_intraday_chg: Optional[float] = vix_daily_chg
    vb = intraday_bundles.get("^INDIAVIX")
    if vb and vb.get("ts_sec") is not None and vb.get("close") is not None:
        ts_v = vb["ts_sec"]
        mask_v = _intraday_slice_mask_no_future(ts_v, open_sec, cutoff_sec)
        if mask_v.any():
            cv = vb["close"][mask_v]
            valid_cv = cv[np.isfinite(cv) & (cv > 0)]
            if len(valid_cv) > 0:
                vix_last = float(valid_cv[-1])
                if vix_prev and vix_prev > 0:
                    vix_intraday_chg = ((vix_last - vix_prev) / vix_prev) * 100.0

    snap = MacroSnapshot(
        sp500_chg_pct=round(sp_chg, 2) if sp_chg is not None else None,
        nasdaq_chg_pct=round(nq_chg, 2) if nq_chg is not None else None,
        gift_nifty_chg_pct=round(gift_chg, 2) if gift_chg is not None else None,
        brent_crude_chg_pct=round(brent_chg, 2) if brent_chg is not None else None,
        usdinr_chg_pct=round(fx_chg, 2) if fx_chg is not None else None,
        nifty_ltp=round(nifty_last, 2) if nifty_last is not None else None,
        nifty_prev_close=round(nifty_prev, 2) if nifty_prev is not None else None,
        nifty_chg_pct=round(nifty_intraday_chg, 2) if nifty_intraday_chg is not None else None,
        nifty_range_pct=round(nifty_range_pct, 3) if nifty_range_pct is not None else None,
        nifty_range_window=range_window_label,
        india_vix=round(vix_last, 2) if vix_last is not None else None,
        india_vix_prev_close=round(vix_prev, 2) if vix_prev is not None else None,
        india_vix_chg_pct=round(vix_intraday_chg, 2) if vix_intraday_chg is not None else None,
    )
    return compute_macro_bias(snap)


def _compute_daily_baseline_stats(
    bundle: Optional[ArrayBundle],
    target_day: date,
) -> Dict[str, Optional[float]]:
    """Compute completed-day Wilder ATR(14), ADV(20D), 20D turnover, and prev_close before target_day."""
    if not bundle or bundle.get("ts_sec") is None or bundle.get("close") is None:
        return {"atr_14": None, "adv_20d": 0.0, "turnover_20d_inr": 0.0, "prev_close": 0.0}

    ts = bundle["ts_sec"]
    h = bundle.get("high")
    l = bundle.get("low")
    c = bundle.get("close")
    v = bundle.get("volume")
    if h is None or l is None or c is None:
        return {"atr_14": None, "adv_20d": 0.0, "turnover_20d_inr": 0.0, "prev_close": 0.0}

    day_start = ist_epoch_sec(target_day, time(0, 0))
    prior_mask = (ts < day_start) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c) & (c > 0)
    if not prior_mask.any():
        return {"atr_14": None, "adv_20d": 0.0, "turnover_20d_inr": 0.0, "prev_close": 0.0}

    h_p = h[prior_mask]
    l_p = l[prior_mask]
    c_p = c[prior_mask]
    atr_14 = compute_wilder_atr(h_p, l_p, c_p, period=14)
    prev_close = float(c_p[-1])

    adv_20d = 0.0
    turnover_20d = 0.0
    if v is not None:
        v_p = np.nan_to_num(v[prior_mask], nan=0.0)
        if len(v_p) > 0:
            tail_v = v_p[-20:]
            tail_c = c_p[-len(tail_v) :]
            adv_20d = float(np.mean(tail_v))
            turnover_20d = float(np.mean(tail_v * tail_c))

    return {
        "atr_14": atr_14,
        "adv_20d": adv_20d,
        "turnover_20d_inr": turnover_20d,
        "prev_close": prev_close,
    }


MARKET_15M_BUCKET_STARTS: Tuple[int, ...] = tuple((9 * 3600 + 15 * 60) + i * 900 for i in range(25))


def _prior_day_15m_arrays(
    bundle_15m: Optional[ArrayBundle],
    target_day: date,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Return `(ts_sec, volume)` arrays restricted to positive prior-day 15m bars."""
    if not bundle_15m or bundle_15m.get("ts_sec") is None or bundle_15m.get("volume") is None:
        return None
    ts = bundle_15m["ts_sec"]
    vols = np.nan_to_num(bundle_15m["volume"], nan=0.0)
    day_start = ist_epoch_sec(target_day, time(0, 0))
    prior_mask = (ts < day_start) & (vols > 0)
    if not prior_mask.any():
        return None
    return ts[prior_mask], vols[prior_mask]


def compute_avg_15m_vol_by_bucket(
    bundle_15m: Optional[ArrayBundle],
    target_day: date,
) -> Dict[str, float]:
    """
    Compute 20-day mean volume for each 15-minute IST market bucket (`09:15`–`15:15`),
    falling back per sparse bucket (< 5 samples) to the prior 20-day all-bucket mean.
    """
    arrays = _prior_day_15m_arrays(bundle_15m, target_day)
    if arrays is None:
        return {}
    ts_p, v_p = arrays
    open_sod = MARKET_15M_BUCKET_STARTS[0]
    by_bsec: Dict[int, List[float]] = {}
    for t_sec, vol in zip(ts_p, v_p):
        dt = datetime.fromtimestamp(int(t_sec), IST)
        sec_of_day = dt.hour * 3600 + dt.minute * 60
        idx = round((sec_of_day - open_sod) / 900.0)
        if 0 <= idx < len(MARKET_15M_BUCKET_STARTS):
            b_start = MARKET_15M_BUCKET_STARTS[idx]
            if abs(sec_of_day - b_start) < 300:
                by_bsec.setdefault(b_start, []).append(float(vol))

    global_mean = float(np.mean(v_p[-(20 * 25) :]))
    return {
        str(b_start): round(
            float(np.mean(by_bsec[b_start][-20:])) if len(by_bsec.get(b_start) or ()) >= 5 else global_mean,
            2,
        )
        for b_start in MARKET_15M_BUCKET_STARTS
    }


def compute_weighted_bucket_baseline(
    bucket_map: Optional[Dict[str, float]],
    weights: Optional[Dict[str, float]],
) -> float:
    """Compute weighted 20-day mean volume across overlapping 15-minute clock buckets."""
    if not isinstance(bucket_map, dict) or not bucket_map or not isinstance(weights, dict) or not weights:
        return 0.0
    w_sum = 0.0
    v_sum = 0.0
    for b_key, weight in weights.items():
        w = float(weight or 0.0)
        if w <= 0.0:
            continue
        raw_v = bucket_map.get(str(b_key))
        if raw_v is None:
            try:
                raw_v = bucket_map.get(int(b_key))  # type: ignore[arg-type]
            except (TypeError, ValueError):
                raw_v = None
        if raw_v is not None and float(raw_v) > 0.0:
            v_sum += w * float(raw_v)
            w_sum += w
    return (v_sum / w_sum) if w_sum > 0.0 else 0.0


def compute_sliding_15m_window_stats(
    t_s: np.ndarray,
    v_s: np.ndarray,
    day_start: int,
    open_sec: int,
    step_sec: int,
) -> Tuple[float, Dict[str, float]]:
    """
    Sum volume over the trailing 15-minute window ending at the latest intraday bar
    and return `(sliding_15m_volume, bucket_overlap_weights)` for time-matched 20D baselines.
    """
    if len(t_s) == 0:
        return 0.0, {}
    bar_w = min(300, max(60, int(step_sec)))
    win_end_bar = int(t_s[-1])
    win_start_bar = max(open_sec, win_end_bar - (900 - bar_w))
    win_end_excl = win_end_bar + bar_w
    w_mask = (t_s >= win_start_bar) & (t_s <= win_end_bar)
    raw_vol = float(np.sum(v_s[w_mask])) if w_mask.any() else 0.0

    # Only scale up during the first <15m of market open [09:15..09:28] for apples-to-apples 15m comparison
    covered = max(bar_w, min(900, win_end_excl - win_start_bar))
    sliding_vol = raw_vol * (900.0 / float(covered)) if (win_start_bar == open_sec and covered < 900) else raw_vol

    tot_dur = max(1, win_end_excl - win_start_bar)
    weights: Dict[str, float] = {}
    for b_sod in MARKET_15M_BUCKET_STARTS:
        b0 = day_start + b_sod
        b1 = b0 + 900
        ov = min(win_end_excl, b1) - max(win_start_bar, b0)
        if ov > 0:
            weights[str(b_sod)] = round(ov / float(tot_dur), 6)
    return sliding_vol, weights


def _compute_avg_15m_vol_20d(
    bundle_15m: Optional[ArrayBundle],
    target_day: date,
    bucket_start_sec_of_day: int,
) -> float:
    """
    Compute 20-day mean volume for the matching 15-minute IST clock bucket (default 09:15–09:30),
    falling back to mean 15m bar volume across prior 20 days if the exact bucket is sparse.
    """
    arrays = _prior_day_15m_arrays(bundle_15m, target_day)
    if arrays is None:
        return 0.0
    ts_p, v_p = arrays
    matched_vols: List[float] = []
    for t_sec, vol in zip(ts_p, v_p):
        dt = datetime.fromtimestamp(int(t_sec), IST)
        sec_of_day = dt.hour * 3600 + dt.minute * 60
        if abs(sec_of_day - bucket_start_sec_of_day) < 300:
            matched_vols.append(float(vol))

    if len(matched_vols) >= 5:
        return float(np.mean(matched_vols[-20:]))
    return float(np.mean(v_p[-(20 * 25) :]))


def _extract_intraday_technicals(
    bundle_intra: Optional[ArrayBundle],
    target_day: date,
    cutoff_time: time,
) -> Dict[str, Optional[float]]:
    """
    Extract today's 09:15–09:30 OR_High/OR_Low, cumulative VWAP, latest 5m pullback/bounce,
    current 15m volume (time-matched bucket), and LTP up to `cutoff_time`.
    """
    # Current 15m volume & real-time active bucket pace (for mid-day radar follow-through)
    empty = {
        "ltp": None,
        "day_open": None,
        "or_high": None,
        "or_low": None,
        "vwap": None,
        "pullback_5m_low": None,
        "bounce_5m_high": None,
        "current_15m_volume": 0.0,
        "sliding_15m_volume": 0.0,
        "sliding_15m_weights": {},
        "live_15m_pace_vol": None,
        "live_bucket_sec_of_day": None,
        "active_bucket_sec_of_day": None,
        "today_turnover_inr": 0.0,
        "bucket_sec_of_day": 9 * 3600 + 15 * 60,
    }
    if not bundle_intra or bundle_intra.get("ts_sec") is None or bundle_intra.get("close") is None:
        return empty

    ts = bundle_intra["ts_sec"]
    o = bundle_intra.get("open")
    h = bundle_intra.get("high")
    l = bundle_intra.get("low")
    c = bundle_intra.get("close")
    v = bundle_intra.get("volume")

    day_start = ist_epoch_sec(target_day, time(0, 0))
    open_sec = day_start + 9 * 3600 + 15 * 60
    or_end_sec = day_start + 9 * 3600 + 30 * 60
    cutoff_sec = day_start + cutoff_time.hour * 3600 + cutoff_time.minute * 60 + cutoff_time.second

    mask = (ts >= open_sec) & (ts <= cutoff_sec) & np.isfinite(c) & (c > 0)
    if not mask.any():
        return empty

    t_s = ts[mask]
    c_s = c[mask]
    o_s = o[mask] if o is not None else c_s
    h_s = h[mask] if h is not None else c_s
    l_s = l[mask] if l is not None else c_s
    v_s = np.nan_to_num(v[mask], nan=0.0) if v is not None else np.zeros(len(t_s), dtype=np.float64)

    order = np.argsort(t_s, kind="mergesort")
    t_s, o_s, h_s, l_s, c_s, v_s = t_s[order], o_s[order], h_s[order], l_s[order], c_s[order], v_s[order]

    ltp = float(c_s[-1])
    day_open = float(o_s[0]) if np.isfinite(o_s[0]) and o_s[0] > 0 else float(c_s[0])

    # Opening Range: bars starting within [09:15, 09:30)
    or_mask = t_s < or_end_sec
    or_high: Optional[float] = None
    or_low: Optional[float] = None
    if or_mask.any():
        hv = h_s[or_mask]
        lv = l_s[or_mask]
        hv = hv[np.isfinite(hv) & (hv > 0)]
        lv = lv[np.isfinite(lv) & (lv > 0)]
        if len(hv) > 0 and len(lv) > 0:
            or_high = float(np.max(hv))
            or_low = float(np.min(lv))

    # Cumulative VWAP from 09:15 up to cutoff
    tp = np.where(np.isfinite(h_s) & np.isfinite(l_s), (h_s + l_s + c_s) / 3.0, c_s)
    valid_v = (v_s > 0) & np.isfinite(tp)
    vwap = float(np.sum(tp[valid_v] * v_s[valid_v]) / np.sum(v_s[valid_v])) if valid_v.any() else None
    today_turnover = float(np.sum(tp[valid_v] * v_s[valid_v])) if valid_v.any() else 0.0

    diffs = np.diff(t_s)
    pos_diffs = diffs[diffs > 0]
    step_sec = int(np.min(pos_diffs)) if len(pos_diffs) > 0 else 60

    # Latest valid 5m pullback/bounce low/high (skip 1–2m boundary stubs when prior completed 5m bucket exists)
    buckets_5m: Dict[int, Tuple[float, float, int, int]] = {}
    for ts_val, hi_val, lo_val in zip(t_s, h_s, l_s):
        ts_int = int(ts_val)
        b_id = (ts_int - open_sec) // 300
        if not np.isfinite(hi_val) or not np.isfinite(lo_val):
            continue
        prev = buckets_5m.get(b_id)
        if prev is None:
            buckets_5m[b_id] = (float(hi_val), float(lo_val), ts_int, ts_int)
        else:
            buckets_5m[b_id] = (
                max(prev[0], float(hi_val)),
                min(prev[1], float(lo_val)),
                min(prev[2], ts_int),
                max(prev[3], ts_int),
            )

    pullback_5m_low: Optional[float] = None
    bounce_5m_high: Optional[float] = None
    if buckets_5m:
        sorted_b = sorted(buckets_5m.keys())
        latest_b = sorted_b[-1]
        if len(sorted_b) >= 2 and step_sec < 300:
            _, _, b_min_ts, b_max_ts = buckets_5m[latest_b]
            if (b_max_ts - b_min_ts) < 120:
                latest_b = sorted_b[-2]
        bounce_5m_high, pullback_5m_low, _, _ = buckets_5m[latest_b]

    # Current 15m volume: opening 09:15-09:30 during 09:30-09:44, else latest COMPLETED 15m bucket
    # (prevents comparing a 1-minute stub bar at e.g. 10:15 against a full 15-minute 20D baseline)
    elapsed_from_open = max(0, int(t_s[-1]) - open_sec)
    cur_15m_idx = elapsed_from_open // 900
    live_pace_vol: Optional[float] = None
    live_bucket_sec_of_day: Optional[int] = None
    if cutoff_time <= time(9, 44) or cur_15m_idx == 0:
        target_15m_idx = 0
    else:
        cur_start = open_sec + cur_15m_idx * 900
        # Consider the current 15m bucket complete only when it spans a full 15m bar
        # (~14m for 1m bars, ~10m for 5m bars); otherwise use the prior completed 15m bucket.
        min_complete_span = max(600, 900 - step_sec - 60) if step_sec < 300 else 600
        cur_mask = (t_s >= cur_start) & (t_s < cur_start + 900)
        cur_span_sec = (int(t_s[cur_mask][-1]) - cur_start) if cur_mask.any() else 0
        is_complete = cur_span_sec >= min_complete_span
        target_15m_idx = cur_15m_idx if is_complete else max(0, cur_15m_idx - 1)
        if not is_complete and cur_mask.any() and cur_span_sec >= 180 and step_sec <= 300:
            cur_partial_vol = float(np.sum(v_s[cur_mask]))
            covered_sec = max(60, min(900, cur_span_sec + step_sec))
            live_pace_vol = cur_partial_vol * (900.0 / float(covered_sec))
            live_bucket_sec_of_day = (9 * 3600 + 15 * 60) + cur_15m_idx * 900

    b15_start = open_sec + target_15m_idx * 900
    b15_end = b15_start + 900
    b15_mask = (t_s >= b15_start) & (t_s < b15_end)
    cur_15m_vol = float(np.sum(v_s[b15_mask])) if b15_mask.any() else 0.0
    bucket_sec_of_day = (9 * 3600 + 15 * 60) + target_15m_idx * 900
    active_bucket_sec_of_day = (9 * 3600 + 15 * 60) + cur_15m_idx * 900
    sliding_15m_vol, sliding_15m_weights = compute_sliding_15m_window_stats(
        t_s=t_s,
        v_s=v_s,
        day_start=day_start,
        open_sec=open_sec,
        step_sec=step_sec,
    )

    return {
        "ltp": ltp,
        "day_open": day_open,
        "or_high": or_high,
        "or_low": or_low,
        "vwap": vwap,
        "pullback_5m_low": pullback_5m_low,
        "bounce_5m_high": bounce_5m_high,
        "current_15m_volume": cur_15m_vol,
        "sliding_15m_volume": sliding_15m_vol,
        "sliding_15m_weights": sliding_15m_weights,
        "live_15m_pace_vol": live_pace_vol,
        "live_bucket_sec_of_day": live_bucket_sec_of_day,
        "active_bucket_sec_of_day": active_bucket_sec_of_day,
        "today_turnover_inr": today_turnover,
        "bucket_sec_of_day": bucket_sec_of_day,
    }


def _get_or_start_screener_ws_stream(
    provider: MarketDataProvider,
    syms_ns: List[str],
    auto_start: bool,
) -> Tuple[Any, Optional[str]]:
    """Attach to or start the singleton Upstox/5paisa WebSocket stream for `syms_ns`."""
    prov_id = getattr(provider, "provider_id", "yahoo")
    if prov_id == "upstox":
        tok = str(getattr(provider, "access_token", "") or "").strip()
        if not tok:
            return None, "Upstox access token is missing for Live WSS."
        try:
            _, key_to_sym = resolve_instrument_keys(syms_ns)
        except Exception as exc:
            return None, f"Failed resolving Upstox keys for WSS: {exc}"
        if not key_to_sym:
            return None, "No Upstox instrument keys mapped for WSS."
        return get_or_start_upstox_stream(tok, key_to_sym, auto_start=auto_start), None

    if prov_id == "fivepaisa":
        tok = str(getattr(provider, "access_token", "") or "").strip()
        cc = str(getattr(provider, "client_code", "") or "").strip()
        if not tok or not cc:
            return None, "5paisa access token or client code is missing for Live WSS."
        try:
            _, code_to_sym = resolve_scrip_codes(syms_ns)
        except Exception as exc:
            return None, f"Failed resolving 5paisa scrip codes for WSS: {exc}"
        if not code_to_sym:
            return None, "No 5paisa scrip codes mapped for WSS."
        return get_or_start_fivepaisa_stream(tok, cc, code_to_sym, auto_start=auto_start), None

    return None, None


def _collect_wss_intraday_and_depth(
    provider: MarketDataProvider,
    hist_provider: MarketDataProvider,
    syms_ns: List[str],
    target_day: date,
    now_ist: datetime,
) -> Tuple[Dict[str, ArrayBundle], Dict[str, Dict[str, Optional[float]]], Dict[str, Any], Optional[str]]:
    """
    Seed unseeded symbols into the active Upstox/5paisa WS stream (once per connect)
    and read in-memory 1m OHLCV bundles + live L1 bid/ask quotes.
    """
    wss_active_now = is_wss_active_window(now_ist, background_refresh=True)
    stream, err = _get_or_start_screener_ws_stream(provider, syms_ns, auto_start=wss_active_now)
    if stream is None:
        return {}, {}, {"ws_connected": False, "ws_started": False, "mode": "rest"}, err

    if wss_active_now and now_ist.time() >= time(9, 16):
        unseeded = [s for s in syms_ns if stream.needs_symbol_ohlc_seed(target_day, s)]
        if unseeded:
            seed_bundles, seed_failed = provider.fetch_bars([(s, "1d") for s in unseeded], "1m", 8)
            if seed_failed:
                fb_seed, _ = hist_provider.fetch_bars([(s, "7d") for s in sorted(seed_failed)], "1m", 6)
                seed_bundles.update(fb_seed)
            for s in unseeded:
                b = seed_bundles.get(s)
                if b is not None:
                    stream.seed_symbol_intraday_ohlc(target_day, s, b)

    ws_bundles: Dict[str, ArrayBundle] = {}
    ws_depth: Dict[str, Dict[str, Optional[float]]] = {}
    for ns_sym in syms_ns:
        b = stream.get_minute_ohlc_bundle(ns_sym, target_day)
        if b is not None:
            ws_bundles[ns_sym] = b
        q = stream.get_live_quote(ns_sym)
        if q and (q.get("best_bid") is not None or q.get("best_ask") is not None):
            bid_pos, ask_pos = _sanitize_bid_ask_pair(q.get("best_bid"), q.get("best_ask"))
            if bid_pos is not None or ask_pos is not None:
                ws_depth[_strip_ns(ns_sym)] = {
                    "best_bid": bid_pos,
                    "best_ask": ask_pos,
                }

    status = dict(stream.get_status())
    status["mode"] = "wss" if status.get("ws_connected") else "wss_starting"
    return ws_bundles, ws_depth, status, status.get("error")


def fetch_watchlist_intraday_bars(
    tickers: Sequence[str],
    target_day: date,
    provider: Optional[MarketDataProvider] = None,
    is_replay: bool = False,
) -> Tuple[Dict[str, ArrayBundle], Dict[str, Any]]:
    """
    Lightweight bar fetcher for live auto-refresh monitoring of the 3–5 watchlist picks.
    Uses active in-memory Upstox/5paisa WSS 1m bundles when connected (0 REST calls per tick),
    falling back cleanly to REST only for missing symbols or non-WSS providers.
    """
    syms_ns = [_to_ns(t) for t in tickers if _strip_ns(t)]
    if not syms_ns:
        return {}, {"mode": "idle", "ws_connected": False}

    active_provider = provider if provider is not None else YahooProvider()
    prov_id = getattr(active_provider, "provider_id", "yahoo")
    use_ws = bool(getattr(active_provider, "use_live_ws", False))
    now_ist = datetime.now(IST)
    hist_provider: MarketDataProvider = YahooProvider() if prov_id in ("upstox", "fivepaisa") else active_provider

    if not is_replay and use_ws and prov_id in ("upstox", "fivepaisa"):
        ws_bundles, _, ws_status, _ = _collect_wss_intraday_and_depth(
            provider=active_provider,
            hist_provider=hist_provider,
            syms_ns=syms_ns,
            target_day=target_day,
            now_ist=now_ist,
        )
        missing = [s for s in syms_ns if s not in ws_bundles]
        if missing:
            rest_b, failed = active_provider.fetch_bars([(s, "1d") for s in missing], "1m", 4)
            if failed:
                fb_b, _ = hist_provider.fetch_bars([(s, "7d") for s in sorted(failed)], "1m", 4)
                rest_b.update(fb_b)
            ws_bundles.update(rest_b)
        return ws_bundles, ws_status

    intra_interval = "1m" if (now_ist.date() - target_day).days <= 6 else "5m"
    intra_period = "7d" if intra_interval == "1m" else "30d"
    # Upstox /historical-candle only stores completed prior days; today's replay must query /intraday (start=None)
    use_hist_dates = prov_id in ("upstox", "fivepaisa") and (target_day < now_ist.date())
    intra_start = target_day.isoformat() if use_hist_dates else None
    intra_end = (target_day + timedelta(days=1)).isoformat() if use_hist_dates else None

    bundles, failed = active_provider.fetch_bars(
        [(s, intra_period) for s in syms_ns],
        intra_interval,
        4,
        intra_start,
        intra_end,
    )
    if failed and prov_id in ("upstox", "fivepaisa"):
        fb_b, _ = hist_provider.fetch_bars([(s, intra_period) for s in sorted(failed)], intra_interval, 4)
        bundles.update(fb_b)
    return bundles, {"mode": "replay" if is_replay else "rest", "ws_connected": False}


def _rank_fno_universe_at_cutoff(
    fno_syms: Sequence[str],
    target_day: date,
    cutoff_time: time,
    hist_provider: MarketDataProvider,
    now_ist: datetime,
    max_symbols: int = 45,
    session_cache: Optional[Dict[str, Any]] = None,
) -> Tuple[List[str], Dict[str, Dict[str, Any]], Dict[str, ArrayBundle], Dict[str, ArrayBundle], str]:
    """
    Deterministically rank the full ~218 F&O universe strictly from bars `<= cutoff_time` on `target_day`:
    - Uses prior completed daily bars (< target_day) for `prev_close` & `adv_20d`.
    - Uses point-in-time intraday (`1m` within 6d, else `5m` within 29d) strictly up to `cutoff_sec`,
      excluding uncompleted future >=5m buckets, pacing cumulative volume to full-day pace.
    - Falls back to same-day `1d` bars only when `target_day` has no intraday retention (`>29d` old).
    - Filters `np.isfinite` so `NaN` values can never corrupt Timsort priority.
    Returns `(top_tickers, mover_hints, daily_bundles, intra_bundles, ranking_mode)`.
    """
    if not fno_syms:
        return [], {}, {}, {}, "empty"

    use_cache = isinstance(session_cache, dict)
    cached_daily = session_cache.setdefault("daily_bundles", {}) if use_cache else {}
    missing_daily = [s for s in fno_syms if s not in cached_daily]
    daily_map: Dict[str, ArrayBundle] = {s: cached_daily[s] for s in fno_syms if s in cached_daily}
    if missing_daily:
        fetched_d, _ = hist_provider.fetch_bars([(s, "60d") for s in missing_daily], "1d", 8)
        for k_sym, b_val in fetched_d.items():
            if b_val and b_val.get("ts_sec") is not None and len(b_val["ts_sec"]) > 0:
                daily_map[k_sym] = b_val
                if use_cache:
                    cached_daily[k_sym] = b_val

    days_ago = (now_ist.date() - target_day).days
    intra_interval = "1m" if days_ago <= 6 else "5m"
    intra_period = "7d" if intra_interval == "1m" else "30d"

    day_start_sec = ist_epoch_sec(target_day, time(0, 0))
    day_end_sec = day_start_sec + 86400
    open_sec = day_start_sec + 9 * 3600 + 15 * 60
    cutoff_sec = min(day_end_sec - 1, ist_epoch_sec(target_day, cutoff_time))
    elapsed_min = max(15.0, min(375.0, (cutoff_sec - open_sec) / 60.0))

    intra_map: Dict[str, ArrayBundle] = {}
    cached_rank_intra = session_cache.get("fno_rank_intra") if use_cache else None
    can_reuse_rank_intra = bool(
        isinstance(cached_rank_intra, dict)
        and cached_rank_intra.get("interval") == intra_interval
        and isinstance(cached_rank_intra.get("bundles"), dict)
        and (target_day < now_ist.date() or cutoff_sec <= int(cached_rank_intra.get("captured_sec") or 0))
    )
    if can_reuse_rank_intra:
        intra_map = dict(cached_rank_intra["bundles"])
    elif days_ago <= 29:
        intra_map, _ = hist_provider.fetch_bars([(s, intra_period) for s in fno_syms], intra_interval, 8)
        if use_cache and intra_map:
            max_seen = 0
            for b_val in intra_map.values():
                if b_val and b_val.get("ts_sec") is not None and len(b_val["ts_sec"]) > 0:
                    ts_cand = int(b_val["ts_sec"][-1])
                    if ts_cand > max_seen:
                        max_seen = ts_cand
            session_cache["fno_rank_intra"] = {
                "interval": intra_interval,
                "captured_sec": max_seen,
                "bundles": intra_map,
            }

    # Check whether market-wide intraday bars exist on target_day; only allow 1d EOD fallback when
    # the entire session falls outside intraday retention (>29d old or no intraday bars returned).
    has_any_intra_on_day = False
    for b_val in intra_map.values():
        if b_val and b_val.get("ts_sec") is not None and b_val.get("close") is not None:
            ts_chk = b_val["ts_sec"]
            c_chk = b_val["close"]
            if ((ts_chk >= open_sec) & (ts_chk <= cutoff_sec) & np.isfinite(c_chk) & (c_chk > 0)).any():
                has_any_intra_on_day = True
                break

    scored_fno: List[Tuple[float, str]] = []
    hints: Dict[str, Dict[str, Any]] = {}
    ranking_mode = "intraday_cutoff" if has_any_intra_on_day else "daily_eod_fallback"

    for ns_s in fno_syms:
        tkr = _strip_ns(ns_s)
        d_b = daily_map.get(ns_s)
        if not d_b or d_b.get("ts_sec") is None or d_b.get("close") is None:
            continue
        ts_d = d_b["ts_sec"]
        c_d = d_b["close"]
        v_d = d_b.get("volume")
        prior_d = (ts_d < day_start_sec) & np.isfinite(c_d) & (c_d > 0)
        if not prior_d.any():
            continue
        prev_c = float(c_d[prior_d][-1])
        if not math.isfinite(prev_c) or prev_c <= 0.0:
            continue
        adv_20d = 0.0
        if v_d is not None:
            vp = np.nan_to_num(v_d[prior_d], nan=0.0)
            if len(vp) > 0:
                adv_20d = float(np.mean(vp[-20:]))

        last_c: Optional[float] = None
        vol_ratio = 1.0
        if has_any_intra_on_day:
            ib = intra_map.get(ns_s)
            if ib and ib.get("ts_sec") is not None and ib.get("close") is not None:
                ts_i = ib["ts_sec"]
                c_i = ib["close"]
                v_i = ib.get("volume")
                win_mask = _intraday_slice_mask_no_future(ts_i, open_sec, cutoff_sec)
                valid_i = win_mask & np.isfinite(c_i) & (c_i > 0)
                if valid_i.any():
                    ts_valid = ts_i[valid_i]
                    c_valid = c_i[valid_i]
                    order_last = int(np.argmax(ts_valid))
                    last_c = float(c_valid[order_last])
                    if v_i is not None and adv_20d > 0.0:
                        cum_vol = float(np.sum(np.nan_to_num(v_i[valid_i], nan=0.0)))
                        if cum_vol > 0.0:
                            paced_vol = cum_vol * (375.0 / elapsed_min)
                            vol_ratio = paced_vol / adv_20d
        else:
            on_day_d = (ts_d >= day_start_sec) & (ts_d < day_end_sec) & np.isfinite(c_d) & (c_d > 0)
            if on_day_d.any():
                last_c = float(c_d[on_day_d][-1])
                if v_d is not None and adv_20d > 0.0:
                    vd_day = float(np.nan_to_num(v_d[on_day_d][-1], nan=0.0))
                    if vd_day > 0.0:
                        vol_ratio = vd_day / adv_20d

        if last_c is None or not math.isfinite(last_c) or last_c <= 0.0:
            continue
        pct_chg = ((last_c - prev_c) / prev_c) * 100.0
        if not math.isfinite(pct_chg) or not math.isfinite(vol_ratio):
            continue
        score = abs(pct_chg) * min(5.0, max(0.5, vol_ratio))
        if not math.isfinite(score):
            continue
        scored_fno.append((score, tkr))
        hints[tkr] = {
            "ltp": last_c,
            "prev_close": prev_c,
            "nse_pct_chg": round(pct_chg, 3),
            "mover_sources": [f"fno_{ranking_mode}"],
        }

    scored_fno.sort(key=lambda x: (-x[0], x[1]))
    top_tickers = [t for _, t in scored_fno[:max_symbols]]
    return top_tickers, {t: hints[t] for t in top_tickers if t in hints}, daily_map, intra_map, ranking_mode


def collect_live_screener_inputs(
    target_day: Optional[date] = None,
    cutoff_time: Optional[time] = None,
    provider: Optional[MarketDataProvider] = None,
    universe_mode: str = "NSE Movers & Volume Shockers",
    custom_tickers: Optional[Sequence[str]] = None,
    manual_catalysts: Optional[Dict[str, Dict[str, Any]]] = None,
    upstox_access_token: str = "",
    max_candidates: int = 45,
    is_replay_mode: Optional[bool] = None,
    session_cache: Optional[Dict[str, Any]] = None,
    vol_window_mode: str = "sliding_15m",
) -> Dict[str, Any]:
    """
    Gather all live/replay inputs required by `run_intraday_screener`:
    - Candidate pool (NSE Movers/Volume Shockers, F&O universe, or custom list)
    - Series, ASM/GSM surveillance, Corporate Action Ex-dates, Corporate Announcements
    - Sector mapping & sectoral index % changes
    - Pre-market macro + Nifty 50 / India VIX intraday telemetry
    - 20D daily ATR/ADV/turnover, 20D time-matched 15m volume baseline, 1m/5m intraday bars, L1 depth/circuits

    When `session_cache` (a caller-owned dict, e.g. in `st.session_state`) is provided, immutable
    same-date static NSE master files and historical 60d/15m baselines are reused across intra-day
    rescans so refreshes only fetch live quotes, 1m/WSS bars, and macro indices.
    """
    now_ist = datetime.now(IST)
    holidays_set = get_holidays()
    if target_day is None:
        if now_ist.weekday() >= 5 or now_ist.date() in holidays_set or now_ist.time() < time(9, 16):
            target_day = get_previous_trading_day(now_ist.date())
            is_replay = True
        else:
            target_day = now_ist.date()
            is_replay = False
    else:
        is_replay = bool(is_replay_mode) if is_replay_mode is not None else (target_day < now_ist.date() or cutoff_time is not None)

    eff_cutoff = cutoff_time or (time(15, 30) if is_replay else now_ist.time())
    active_provider = provider if provider is not None else YahooProvider()
    prov_id = getattr(active_provider, "provider_id", "yahoo")
    # Broker REST adapters (Upstox/5paisa) only serve 1m/5m equity bars, not Yahoo indices/1d/15m history
    hist_provider: MarketDataProvider = YahooProvider() if prov_id in ("upstox", "fivepaisa") else active_provider
    feed_warnings: List[str] = []

    use_cache = isinstance(session_cache, dict)
    if use_cache and session_cache.get("date") != target_day.isoformat():
        session_cache.clear()
        session_cache.update(
            {
                "date": target_day.isoformat(),
                "nse_static": None,
                "preopen_map": None,
                "daily_bundles": {},
                "bundles_15m": {},
            }
        )
    cached_static = session_cache.get("nse_static") if use_cache else None
    if not isinstance(cached_static, dict):
        cached_static = {}
    cached_preopen = session_cache.get("preopen_map") if use_cache else None

    # 1. Parallel NSE metadata & index feeds (reusing same-date static tables only when previously fetched error-free)
    with ThreadPoolExecutor(max_workers=7) as pool:
        f_indices = pool.submit(fetch_nse_all_indices)
        f_ann = pool.submit(fetch_nse_corporate_announcements, now_ist)
        f_series = pool.submit(fetch_nse_equity_series_map, target_day) if "series_map" not in cached_static else None
        f_seclist = pool.submit(fetch_nse_sec_list_bands, target_day) if "sec_list_map" not in cached_static else None
        f_surv = pool.submit(fetch_nse_surveillance_blacklist, target_day) if "surveillance" not in cached_static else None
        f_corp = pool.submit(fetch_nse_corp_actions_ex_date, target_day) if "corp_ex_map" not in cached_static else None
        f_pre = pool.submit(fetch_nse_pre_open_equilibrium) if cached_preopen is None else None

        all_indices, idx_err = f_indices.result()
        ann_map, ann_err = f_ann.result()

        if f_series is not None:
            series_map, ser_err = f_series.result()
        else:
            series_map, ser_err = cached_static["series_map"], None

        if f_seclist is not None:
            sec_list_map, sec_list_err = f_seclist.result()
        else:
            sec_list_map, sec_list_err = cached_static["sec_list_map"], None

        if f_surv is not None:
            surveillance, surv_err = f_surv.result()
        else:
            surveillance, surv_err = cached_static["surveillance"], None

        if f_corp is not None:
            corp_ex_map, corp_err = f_corp.result()
        else:
            corp_ex_map, corp_err = cached_static["corp_ex_map"], None

        if use_cache:
            updated_static = dict(cached_static)
            if ser_err is None:
                updated_static["series_map"] = series_map
            if sec_list_err is None:
                updated_static["sec_list_map"] = sec_list_map
            if surv_err is None:
                updated_static["surveillance"] = surveillance
            if corp_err is None:
                updated_static["corp_ex_map"] = corp_ex_map
            session_cache["nse_static"] = updated_static or None

        if cached_preopen is not None:
            preopen_map, pre_err = cached_preopen, None
        else:
            preopen_map, pre_err = f_pre.result()
            if use_cache and preopen_map and (target_day < now_ist.date() or now_ist.time() >= time(9, 10)):
                session_cache["preopen_map"] = preopen_map

    for w in (idx_err, ser_err, sec_list_err, surv_err, corp_err, ann_err, pre_err):
        if w:
            feed_warnings.append(w)

    sector_map, sector_chg_map, sec_warns = fetch_nse_sector_map(target_day, all_indices=all_indices)
    feed_warnings.extend(sec_warns)

    # 2. Candidate ticker selection + deterministic point-in-time F&O ranking at cutoff_time
    fno_syms_all, _ = universe_mod.get_fno_universe(force_refresh=False)
    fno_set = {_strip_ns(s) for s in fno_syms_all}
    mover_hints: Dict[str, Dict[str, Any]] = {}
    pre_daily_bundles: Dict[str, ArrayBundle] = {}
    pre_intra_bundles: Dict[str, ArrayBundle] = {}

    cutoff_dt_naive = datetime.combine(target_day, eff_cutoff)
    now_naive = now_ist.replace(tzinfo=None)
    is_past_calendar_day = target_day < now_ist.date()
    is_historical_cutoff = is_past_calendar_day or (
        cutoff_time is not None and cutoff_dt_naive < (now_naive - timedelta(minutes=2))
    )
    is_explicit_nse_cutoff = (
        cutoff_time is not None
        and universe_mode in ("NSE Movers & Volume Shockers", "NSE F&O Universe")
    )
    pre_depth_map: Dict[str, Dict[str, Optional[float]]] = {}
    tickers: List[str] = []
    need_fno_point_in_time_rank = False

    if custom_tickers:
        tickers = [_strip_ns(s) for s in custom_tickers if _strip_ns(s)][:max_candidates]
    elif is_historical_cutoff or universe_mode == "NSE F&O Universe" or is_explicit_nse_cutoff:
        need_fno_point_in_time_rank = True
    elif universe_mode == "Upstox F&O Smartlist (Live)":
        tickers, mover_hints, up_warns = fetch_upstox_smartlist_movers(
            access_token=upstox_access_token,
            max_symbols=max_candidates,
            fallback_to_fno=False,
        )
        feed_warnings.extend(up_warns)
        if not tickers:
            need_fno_point_in_time_rank = True
    elif universe_mode == "Upstox F&O Batch Rank (All ~218)":
        tickers, mover_hints, pre_depth_map, up_warns = fetch_upstox_fno_batch_ranked_pool(
            fno_syms=fno_syms_all,
            access_token=upstox_access_token,
            max_symbols=max_candidates,
            fallback_to_fno=False,
        )
        feed_warnings.extend(up_warns)
        if not tickers:
            need_fno_point_in_time_rank = True
    else:
        tickers, mover_hints, mover_warns = fetch_nse_movers_pool(
            max_symbols=max_candidates,
            fallback_to_fno=False,
        )
        feed_warnings.extend(mover_warns)
        if not tickers:
            need_fno_point_in_time_rank = True

    if need_fno_point_in_time_rank:
        tickers, mover_hints, pre_daily_bundles, pre_intra_bundles, rank_mode_used = _rank_fno_universe_at_cutoff(
            fno_syms=fno_syms_all,
            target_day=target_day,
            cutoff_time=eff_cutoff,
            hist_provider=hist_provider,
            now_ist=now_ist,
            max_symbols=max_candidates,
            session_cache=session_cache if use_cache else None,
        )
        if tickers:
            if is_historical_cutoff and universe_mode != "NSE F&O Universe":
                feed_warnings.append(
                    f"Point-in-time F&O ranking @ {target_day.isoformat()} {eff_cutoff.strftime('%H:%M')} IST: "
                    f"ranked top {len(tickers)} F&O movers/volume shockers via `{rank_mode_used}` (no live/future lookahead)."
                )
        else:
            tickers = [_strip_ns(s) for s in fno_syms_all[:max_candidates]]

    # 3. Macro + Nifty 50 + India VIX
    macro = fetch_macro_snapshot(
        target_day=target_day,
        cutoff_time=eff_cutoff,
        provider=hist_provider,
        all_indices=all_indices,
    )

    # 4. Fetch 60d daily bars (for Wilder ATR_14 & ADV_20D), 30d 15m bars (Avg_15m_Vol_20D), and 1m intraday bars
    syms_ns = [_to_ns(t) for t in tickers]
    intra_interval = "1m" if (now_ist.date() - target_day).days <= 6 else "5m"
    intra_period = "7d" if intra_interval == "1m" else "30d"
    # Upstox /historical-candle only stores completed prior days; today's replay must query /intraday (start=None)
    use_hist_dates = prov_id in ("upstox", "fivepaisa") and (target_day < now_ist.date())
    intra_start = target_day.isoformat() if use_hist_dates else None
    intra_end = (target_day + timedelta(days=1)).isoformat() if use_hist_dates else None
    use_live_ws = bool(getattr(active_provider, "use_live_ws", False)) and (not is_replay) and prov_id in ("upstox", "fivepaisa")

    ws_status: Dict[str, Any] = {"ws_connected": False, "ws_started": False, "mode": "replay" if is_replay else "rest"}
    ws_bundles: Dict[str, ArrayBundle] = {}
    ws_depth_map: Dict[str, Dict[str, Optional[float]]] = {}
    if use_live_ws:
        ws_bundles, ws_depth_map, ws_status, ws_err = _collect_wss_intraday_and_depth(
            provider=active_provider,
            hist_provider=hist_provider,
            syms_ns=syms_ns,
            target_day=target_day,
            now_ist=now_ist,
        )
        if ws_err:
            feed_warnings.append(ws_err)

    cached_daily = session_cache.get("daily_bundles", {}) if use_cache else {}
    cached_15m = session_cache.get("bundles_15m", {}) if use_cache else {}
    if use_cache and pre_daily_bundles:
        for k_sym, b_val in pre_daily_bundles.items():
            if b_val and b_val.get("ts_sec") is not None and len(b_val["ts_sec"]) > 0:
                cached_daily[k_sym] = b_val

    reuse_pre_intra = (not use_live_ws) and (prov_id not in ("upstox", "fivepaisa")) and bool(pre_intra_bundles)
    pre_intra_seed = {s: pre_intra_bundles[s] for s in syms_ns if reuse_pre_intra and s in pre_intra_bundles}

    missing_daily_syms = [s for s in syms_ns if s not in pre_daily_bundles and s not in cached_daily]
    missing_15m_syms = [s for s in syms_ns if s not in cached_15m]
    missing_intra_syms = [s for s in syms_ns if s not in ws_bundles and s not in pre_intra_seed]
    with ThreadPoolExecutor(max_workers=3) as pool:
        f_daily = (
            pool.submit(hist_provider.fetch_bars, [(s, "60d") for s in missing_daily_syms], "1d", 8)
            if missing_daily_syms
            else None
        )
        f_15m = (
            pool.submit(hist_provider.fetch_bars, [(s, "30d") for s in missing_15m_syms], "15m", 8)
            if missing_15m_syms
            else None
        )
        f_intra = (
            pool.submit(
                active_provider.fetch_bars,
                [(s, intra_period) for s in missing_intra_syms],
                intra_interval,
                8,
                intra_start,
                intra_end,
            )
            if missing_intra_syms
            else None
        )
        daily_bundles = dict(pre_daily_bundles)
        for s in syms_ns:
            if s in cached_daily and s not in daily_bundles:
                daily_bundles[s] = cached_daily[s]
        if f_daily is not None:
            fetched_d, _ = f_daily.result()
            daily_bundles.update(fetched_d)
            if use_cache:
                for k_sym, b_val in fetched_d.items():
                    if b_val and b_val.get("ts_sec") is not None and len(b_val["ts_sec"]) > 0:
                        cached_daily[k_sym] = b_val

        bundles_15m = {s: cached_15m[s] for s in syms_ns if s in cached_15m}
        if f_15m is not None:
            fetched_15m, _ = f_15m.result()
            bundles_15m.update(fetched_15m)
            if use_cache:
                for k_sym, b_val in fetched_15m.items():
                    if b_val and b_val.get("ts_sec") is not None and len(b_val["ts_sec"]) > 0:
                        cached_15m[k_sym] = b_val

        intra_bundles = dict(pre_intra_seed)
        intra_bundles.update(ws_bundles)
        intra_failed: Set[str] = set()
        if f_intra is not None:
            fetched_intra, intra_failed = f_intra.result()
            intra_bundles.update(fetched_intra)

    missing_after_broker = sorted(set(intra_failed) | {s for s in missing_intra_syms if s not in intra_bundles})
    if missing_after_broker and prov_id in ("upstox", "fivepaisa"):
        fb_bundles, _ = hist_provider.fetch_bars(
            [(s, intra_period) for s in missing_after_broker],
            interval=intra_interval,
            max_workers=6,
        )
        intra_bundles.update(fb_bundles)
        prov_err = active_provider.get_last_error()
        if prov_err:
            feed_warnings.append(prov_err)

    # 5. L1 Bid-Ask Depth & Circuit Limits (skip live quotes during Historical Replay to prevent lookahead)
    depth_map: Dict[str, Dict[str, Optional[float]]] = {}
    if not is_replay:
        if pre_depth_map:
            depth_map = dict(pre_depth_map)
        elif (upstox_access_token or "").strip():
            depth_map = _fetch_upstox_depth_and_circuits(syms_ns, upstox_access_token)
        if not depth_map:
            depth_map = _fetch_nse_quote_depth_fallback(tickers, max_calls=12)
        # Merge live WSS L1 bid/ask ticks over REST snapshots cleanly without allowing crossed quotes
        for tkr, ws_q in ws_depth_map.items():
            merged = dict(depth_map.get(tkr) or {})
            w_bid, w_ask = _sanitize_bid_ask_pair(ws_q.get("best_bid"), ws_q.get("best_ask"))
            if w_bid is not None and w_ask is not None:
                merged["best_bid"] = w_bid
                merged["best_ask"] = w_ask
            elif w_bid is not None:
                merged["best_bid"] = w_bid
                if merged.get("best_ask") is not None and float(merged["best_ask"]) < w_bid:
                    merged["best_ask"] = None
            elif w_ask is not None:
                merged["best_ask"] = w_ask
                if merged.get("best_bid") is not None and w_ask < float(merged["best_bid"]):
                    merged["best_bid"] = None
            merged["best_bid"], merged["best_ask"] = _sanitize_bid_ask_pair(
                merged.get("best_bid"), merged.get("best_ask")
            )
            depth_map[tkr] = merged

    manual_cat_norm = {
        _strip_ns(k): v for k, v in (manual_catalysts or {}).items() if isinstance(v, dict)
    }

    eff_vol_mode = "fixed_bucket" if str(vol_window_mode or "").strip().lower() == "fixed_bucket" else "sliding_15m"
    candidates: List[StockCandidate] = []
    avg_15m_vol_by_bucket: Dict[str, Dict[str, float]] = {}
    for tkr in tickers:
        ns_sym = _to_ns(tkr)
        hint = mover_hints.get(tkr, {})
        d_stats = _compute_daily_baseline_stats(daily_bundles.get(ns_sym), target_day)
        intra_stats = _extract_intraday_technicals(intra_bundles.get(ns_sym), target_day, eff_cutoff)
        bucket_sec = int(intra_stats["bucket_sec_of_day"] or (9 * 3600 + 15 * 60))
        b15 = bundles_15m.get(ns_sym)
        b_map = compute_avg_15m_vol_by_bucket(b15, target_day)
        if b_map:
            avg_15m_vol_by_bucket[tkr] = b_map
        avg_15m_20d = _compute_avg_15m_vol_20d(b15, target_day, bucket_sec)
        cur_15m_eval = float(intra_stats["current_15m_volume"] or 0.0)
        if eff_vol_mode == "sliding_15m":
            sl_vol = float(intra_stats.get("sliding_15m_volume") or 0.0)
            if sl_vol > 0.0:
                cur_15m_eval = sl_vol
                sl_avg = compute_weighted_bucket_baseline(b_map, intra_stats.get("sliding_15m_weights"))
                if sl_avg > 0.0:
                    avg_15m_20d = sl_avg
        live_vol_pace_ratio: Optional[float] = None
        live_pace_vol = intra_stats.get("live_15m_pace_vol")
        live_bsec = intra_stats.get("live_bucket_sec_of_day")
        if live_pace_vol is not None and live_bsec is not None:
            avg_live_15m = _compute_avg_15m_vol_20d(b15, target_day, int(live_bsec))
            if avg_live_15m > 0.0:
                live_vol_pace_ratio = round(float(live_pace_vol) / avg_live_15m, 3)

        ltp = float(intra_stats["ltp"] or hint.get("ltp") or 0.0)
        prev_close = float(d_stats["prev_close"] or hint.get("prev_close") or 0.0)
        stock_chg_pct = (
            ((ltp - prev_close) / prev_close) * 100.0
            if ltp > 0.0 and prev_close > 0.0
            else hint.get("nse_pct_chg")
        )

        q_info = depth_map.get(tkr, {})
        sector = sector_map.get(tkr, "UNKNOWN")
        sec_chg = sector_chg_map.get(sector)
        pre_info = preopen_map.get(tkr, {})

        # Merge automatic NSE announcements + manual catalyst overrides
        ann = ann_map.get(tkr, {})
        man = manual_cat_norm.get(tkr, {})
        cat_type = str(man.get("catalyst_type") or ann.get("catalyst_type") or CATALYST_NONE)
        earnings_surp = _safe_float(man.get("earnings_surprise_pct"))
        cat_age = _safe_float(man.get("age_hours")) if "age_hours" in man else _safe_float(ann.get("age_hours"))
        cat_summary = str(man.get("summary") or ann.get("summary") or "")
        has_order_reg = bool(
            man.get("has_material_order_or_reg_catalyst")
            or cat_type == CATALYST_ORDER_WIN_REGULATORY
        )

        sec_entry = sec_list_map.get(tkr, {})
        ser = str(
            q_info.get("series")
            or hint.get("series")
            or sec_entry.get("series")
            or series_map.get(tkr)
            or "EQ"
        ).upper()
        is_fno = bool(q_info["is_fno"]) if q_info.get("is_fno") is not None else (tkr in fno_set)
        static_band = _safe_float(q_info.get("static_band_pct"))
        if static_band is None:
            static_band = _safe_float(sec_entry.get("static_band_pct"))
        today_to = float(intra_stats["today_turnover_inr"] or hint.get("today_turnover_inr") or 0.0)

        candidates.append(
            StockCandidate(
                ticker=tkr,
                sector=sector,
                series=ser,
                is_fno=is_fno,
                in_short_term_asm=tkr in surveillance["st_asm"],
                in_long_term_asm=tkr in surveillance["lt_asm"],
                in_gsm=tkr in surveillance["gsm"],
                has_unadjusted_corp_action_ex_date=tkr in corp_ex_map,
                corp_action_note=corp_ex_map.get(tkr, ""),
                static_band_pct=static_band,
                upper_circuit_limit=_safe_float(q_info.get("upper_circuit")),
                lower_circuit_limit=_safe_float(q_info.get("lower_circuit")),
                adv_20d=float(d_stats["adv_20d"] or 0.0),
                turnover_20d_inr=float(d_stats["turnover_20d_inr"] or 0.0),
                today_turnover_inr=today_to,
                ltp=ltp,
                prev_close=prev_close,
                day_open=float(intra_stats["day_open"] or ltp),
                best_bid=_safe_float(q_info.get("best_bid")),
                best_ask=_safe_float(q_info.get("best_ask")),
                daily_atr_14=d_stats["atr_14"],
                or_high=intra_stats["or_high"],
                or_low=intra_stats["or_low"],
                vwap=intra_stats["vwap"],
                pullback_5m_low=intra_stats["pullback_5m_low"],
                bounce_5m_high=intra_stats["bounce_5m_high"],
                current_15m_volume=cur_15m_eval,
                avg_15m_vol_20d=avg_15m_20d,
                live_vol_pace_ratio=live_vol_pace_ratio,
                stock_chg_pct=round(stock_chg_pct, 3) if stock_chg_pct is not None else None,
                equilibrium_price=pre_info.get("equilibrium_price"),
                gap_pct=pre_info.get("gap_pct"),
                catalyst_type=cat_type,
                earnings_surprise_pct=earnings_surp,
                has_material_order_or_reg_catalyst=has_order_reg,
                catalyst_age_hours=cat_age,
                catalyst_summary=cat_summary,
                sector_index_chg_pct=sec_chg,
            )
        )

    return {
        "target_day": target_day,
        "cutoff_time": eff_cutoff,
        "is_replay": is_replay,
        "intra_interval": intra_interval,
        "macro": macro,
        "candidates": candidates,
        "intra_bundles": intra_bundles,
        "avg_15m_vol_by_bucket": avg_15m_vol_by_bucket,
        "vol_window_mode": eff_vol_mode,
        "sector_chg_map": sector_chg_map,
        "feed_warnings": feed_warnings,
        "ws_status": ws_status,
    }
