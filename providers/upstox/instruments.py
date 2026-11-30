"""
Upstox NSE equity & equity-futures instrument master resolver & daily disk cache.
Maps scanner symbols (e.g. 'RELIANCE.NS' / 'M&M.NS') ->
- Cash equity instrument_key ('NSE_EQ|INE...')
- Active monthly stock futures ('NSE_FO|...') sorted by ascending expiry
"""

from datetime import datetime, time as dtime
import gzip
import json
import threading
from typing import Any, Dict, Iterable, List, Optional, Tuple

from core.utils import CACHE_DIR, IST

try:
    import orjson as _orjson
except ImportError:  # pragma: no cover - optional faster JSON parser
    _orjson = None

UPSTOX_NSE_INSTRUMENTS_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"
INSTRUMENTS_CACHE_FILE = CACHE_DIR / "upstox_nse_instruments.json"

_LOCK = threading.Lock()
_MEM_CACHE: Optional[Dict[str, str]] = None
_MEM_FUT_CACHE: Optional[Dict[str, List[Dict[str, Any]]]] = None
_MEM_CACHE_DATE: Optional[str] = None


def _today_start_ms() -> int:
    now_ist = datetime.now(IST)
    day_start = IST.localize(datetime.combine(now_ist.date(), dtime(0, 0)))
    return int(day_start.timestamp() * 1000)


def _parse_instruments_payload(items: Iterable[dict]) -> Dict[str, str]:
    """Build {trading_symbol: instrument_key} for NSE_EQ equities, strictly preferring instrument_type=='EQ'."""
    eq_map: Dict[str, str] = {}
    fallback_map: Dict[str, str] = {}

    for item in items:
        if not isinstance(item, dict):
            continue
        if item.get("segment") != "NSE_EQ":
            continue
        tsym = str(item.get("trading_symbol") or "").strip().upper()
        ikey = str(item.get("instrument_key") or "").strip()
        if not tsym or not ikey:
            continue
        itype = str(item.get("instrument_type") or "").strip().upper()
        if itype == "EQ":
            eq_map[tsym] = ikey
        elif itype in ("BE", "SM", "ST", "BZ") and tsym not in eq_map and tsym not in fallback_map:
            fallback_map[tsym] = ikey

    if fallback_map:
        for sym, key in fallback_map.items():
            eq_map.setdefault(sym, key)
    return eq_map


def _parse_fut_instruments_payload(
    items: Iterable[dict],
    min_expiry_ms: Optional[int] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Build {underlying_symbol: [{"key": "NSE_FO|...", "expiry": int_ms, "lot_size": int}, ...]}
    for active NSE_FO stock Futures contracts, sorted ascending by expiry.
    """
    cutoff_ms = _today_start_ms() if min_expiry_ms is None else int(min_expiry_ms)
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    seen_keys: Dict[str, set] = {}

    for item in items:
        if not isinstance(item, dict):
            continue
        if item.get("segment") != "NSE_FO":
            continue
        if str(item.get("instrument_type") or "").strip().upper() != "FUT":
            continue
        utype = str(item.get("underlying_type") or item.get("asset_type") or "").strip().upper()
        if utype == "INDEX":
            continue
        usym = str(item.get("underlying_symbol") or item.get("asset_symbol") or "").strip().upper()
        ikey = str(item.get("instrument_key") or "").strip()
        if not usym or not ikey:
            continue
        try:
            exp_ms = int(item.get("expiry") or 0)
        except (TypeError, ValueError):
            exp_ms = 0
        if exp_ms and exp_ms < cutoff_ms:
            continue
        try:
            lot = int(item.get("lot_size") or item.get("minimum_lot") or 0)
        except (TypeError, ValueError):
            lot = 0

        keys_set = seen_keys.setdefault(usym, set())
        if ikey in keys_set:
            continue
        keys_set.add(ikey)
        grouped.setdefault(usym, []).append({"key": ikey, "expiry": exp_ms, "lot_size": lot})

    for entries in grouped.values():
        entries.sort(key=lambda r: (r["expiry"] or 0, r["key"]))
    return grouped


def _fetch_raw_instrument_items(timeout: int = 25) -> List[dict]:
    import requests

    resp = requests.get(UPSTOX_NSE_INSTRUMENTS_URL, timeout=timeout)
    resp.raise_for_status()
    raw_bytes = gzip.decompress(resp.content)
    items = _orjson.loads(raw_bytes) if _orjson is not None else json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(items, list) or not items:
        raise ValueError("Empty Upstox NSE instrument payload")
    return items


def fetch_upstox_nse_instruments(
    timeout: int = 25,
) -> Tuple[Dict[str, str], Dict[str, List[Dict[str, Any]]]]:
    """Download Upstox NSE.json.gz once and parse both NSE_EQ and NSE_FO equity Futures."""
    items = _fetch_raw_instrument_items(timeout=timeout)
    eq_map = _parse_instruments_payload(items)
    if not eq_map:
        raise ValueError("No NSE_EQ equity instruments found in Upstox NSE master")
    fut_map = _parse_fut_instruments_payload(items)
    return eq_map, fut_map


def fetch_upstox_nse_eq_map(timeout: int = 25) -> Dict[str, str]:
    """Download and decompress Upstox's NSE.json.gz instrument master into an equity key map."""
    eq_map, _ = fetch_upstox_nse_instruments(timeout=timeout)
    return eq_map


def _load_disk_map() -> Optional[Tuple[str, Dict[str, str], Optional[Dict[str, List[Dict[str, Any]]]]]]:
    if not INSTRUMENTS_CACHE_FILE.exists():
        return None
    try:
        raw = INSTRUMENTS_CACHE_FILE.read_bytes()
        payload = _orjson.loads(raw) if _orjson is not None else json.loads(raw.decode("utf-8"))
        cached_date = str(payload.get("date") or "")
        mapping = payload.get("eq_by_symbol")
        fut_mapping = payload.get("fut_by_symbol")
        if isinstance(mapping, dict) and mapping:
            eq_clean = {str(k): str(v) for k, v in mapping.items()}
            fut_clean: Optional[Dict[str, List[Dict[str, Any]]]] = None
            if isinstance(fut_mapping, dict) and fut_mapping:
                fut_clean = {
                    str(k): list(v)
                    for k, v in fut_mapping.items()
                    if isinstance(v, list) and v
                }
            return cached_date, eq_clean, fut_clean
    except Exception:
        pass
    return None


def _save_disk_map(
    date_str: str,
    eq_mapping: Dict[str, str],
    fut_mapping: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> None:
    try:
        INSTRUMENTS_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {"date": date_str, "eq_by_symbol": eq_mapping}
        if fut_mapping:
            payload["fut_by_symbol"] = fut_mapping
        if _orjson is not None:
            INSTRUMENTS_CACHE_FILE.write_bytes(_orjson.dumps(payload))
        else:
            INSTRUMENTS_CACHE_FILE.write_text(json.dumps(payload), encoding="utf-8")
    except Exception:
        pass


def get_upstox_nse_eq_map(force_refresh: bool = False) -> Dict[str, str]:
    """Return cached or freshly downloaded {SYMBOL: NSE_EQ|INE...} map for today (IST)."""
    global _MEM_CACHE, _MEM_FUT_CACHE, _MEM_CACHE_DATE
    today_str = datetime.now(IST).date().isoformat()

    with _LOCK:
        if not force_refresh and _MEM_CACHE is not None and _MEM_CACHE_DATE == today_str:
            return dict(_MEM_CACHE)

    if not force_refresh:
        disk = _load_disk_map()
        if disk is not None and disk[0] == today_str:
            with _LOCK:
                _MEM_CACHE_DATE, _MEM_CACHE = disk[0], disk[1]
                if disk[2] is not None:
                    _MEM_FUT_CACHE = disk[2]
            return dict(disk[1])

    try:
        fresh_eq, fresh_fut = fetch_upstox_nse_instruments()
        _save_disk_map(today_str, fresh_eq, fresh_fut)
        with _LOCK:
            _MEM_CACHE_DATE, _MEM_CACHE, _MEM_FUT_CACHE = today_str, fresh_eq, fresh_fut
        return dict(fresh_eq)
    except Exception:
        disk = _load_disk_map()
        if disk is not None:
            with _LOCK:
                _MEM_CACHE_DATE, _MEM_CACHE = disk[0], disk[1]
                if disk[2] is not None:
                    _MEM_FUT_CACHE = disk[2]
            return dict(disk[1])
        raise


def get_upstox_nse_fut_map(force_refresh: bool = False) -> Dict[str, List[Dict[str, Any]]]:
    """Return cached or freshly downloaded {SYMBOL: [{'key','expiry','lot_size'}, ...]} for active stock FUTs."""
    global _MEM_CACHE, _MEM_FUT_CACHE, _MEM_CACHE_DATE
    today_str = datetime.now(IST).date().isoformat()

    with _LOCK:
        if not force_refresh and _MEM_FUT_CACHE is not None and _MEM_CACHE_DATE == today_str:
            return {k: list(v) for k, v in _MEM_FUT_CACHE.items()}

    if not force_refresh:
        disk = _load_disk_map()
        if disk is not None and disk[0] == today_str and disk[2]:
            with _LOCK:
                _MEM_CACHE_DATE, _MEM_CACHE, _MEM_FUT_CACHE = disk[0], disk[1], disk[2]
            return {k: list(v) for k, v in disk[2].items()}

    try:
        fresh_eq, fresh_fut = fetch_upstox_nse_instruments()
        _save_disk_map(today_str, fresh_eq, fresh_fut)
        with _LOCK:
            _MEM_CACHE_DATE, _MEM_CACHE, _MEM_FUT_CACHE = today_str, fresh_eq, fresh_fut
        return {k: list(v) for k, v in fresh_fut.items()}
    except Exception:
        disk = _load_disk_map()
        if disk is not None and disk[2]:
            with _LOCK:
                _MEM_CACHE_DATE, _MEM_CACHE = disk[0], disk[1]
                _MEM_FUT_CACHE = disk[2]
            return {k: list(v) for k, v in disk[2].items()}
        raise


def get_upstox_fno_underlyings(force_refresh: bool = False) -> List[str]:
    """Return sorted active NSE equity F&O .NS symbols derived purely from Upstox master."""
    eq_map = get_upstox_nse_eq_map(force_refresh=force_refresh)
    fut_map = get_upstox_nse_fut_map(force_refresh=False)
    return sorted(f"{sym}.NS" for sym in fut_map.keys() if sym in eq_map)


def resolve_instrument_keys(
    symbols: Iterable[str],
    eq_map: Optional[Dict[str, str]] = None,
) -> tuple[Dict[str, str], Dict[str, str]]:
    """
    Map scanner symbols (e.g. 'RELIANCE.NS') -> Upstox instrument_key.
    Returns ({scanner_sym: instrument_key}, {instrument_key: scanner_sym}).
    """
    resolved_map = get_upstox_nse_eq_map() if eq_map is None else eq_map
    sym_to_key: Dict[str, str] = {}
    key_to_sym: Dict[str, str] = {}
    for sym in symbols:
        base = sym.removesuffix(".NS").removesuffix(".BO").strip().upper()
        ikey = resolved_map.get(base)
        if ikey:
            sym_to_key[sym] = ikey
            key_to_sym[ikey] = sym
    return sym_to_key, key_to_sym


def resolve_fut_keys(
    symbols: Iterable[str],
    fut_map: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> Tuple[Dict[str, List[str]], Dict[str, str]]:
    """
    Map scanner symbols -> active monthly FUT instrument keys.
    Returns ({scanner_sym: [fut_key_1, fut_key_2, ...]}, {fut_key: BASE_SYM}).
    """
    resolved_fut = get_upstox_nse_fut_map() if fut_map is None else fut_map
    sym_to_keys: Dict[str, List[str]] = {}
    key_to_base: Dict[str, str] = {}
    for sym in symbols:
        base = sym.removesuffix(".NS").removesuffix(".BO").strip().upper()
        contracts = resolved_fut.get(base) or []
        keys = [str(c["key"]).strip() for c in contracts if isinstance(c, dict) and c.get("key")]
        if keys:
            sym_to_keys[sym] = keys
            for fkey in keys:
                key_to_base[fkey] = base
    return sym_to_keys, key_to_base
