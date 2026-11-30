"""
5paisa NSE equity ScripMaster resolver & daily disk cache.
Maps scanner symbols (e.g. 'RELIANCE.NS', 'M&M.NS') -> numeric 5paisa ScripCode strings ('2885', '2031').
"""

from __future__ import annotations

import csv
from datetime import datetime
import io
import json
import threading
import time as pytime
from typing import Dict, Iterable, Optional, Tuple

from core.utils import CACHE_DIR, IST

try:
    import orjson as _orjson
except ImportError:  # pragma: no cover - optional faster JSON codec
    _orjson = None

FIVEPAISA_SCRIPMASTER_URLS = (
    "https://Openapi.5paisa.com/VendorsAPI/Service1.svc/ScripMaster/segment/nse_eq",
    "https://Openapi.5paisa.com/VendorsAPI/Service1.svc/ScripMaster/segment/All",
    "https://images.5paisa.com/website/scripmaster-csv-format.csv",
)
FIVEPAISA_FO_SCRIPMASTER_URLS = (
    "https://Openapi.5paisa.com/VendorsAPI/Service1.svc/ScripMaster/segment/nse_fo",
    "https://Openapi.5paisa.com/VendorsAPI/Service1.svc/ScripMaster/segment/All",
    "https://images.5paisa.com/website/scripmaster-csv-format.csv",
)
INSTRUMENTS_CACHE_FILE = CACHE_DIR / "fivepaisa_nse_instruments.json"
FO_INSTRUMENTS_CACHE_FILE = CACHE_DIR / "fivepaisa_nse_fo_instruments.json"
_FALLBACK_COOLDOWN_SEC = 1800.0

# Fallback symbol aliases when static ScripMaster snapshots still carry pre-rename NSE tickers
_LEGACY_SYMBOL_ALIASES: Dict[str, str] = {
    "ACUTAAS": "AMIORG",
    "ETERNAL": "ZOMATO",
    "ICICILIFE": "ICICIPRULI",
    "LTM": "LTIM",
    "TMPV": "TATAMOTORS",
}

_LOCK = threading.Lock()
_MEM_CACHE: Optional[Dict[str, str]] = None
_MEM_CACHE_DATE: Optional[str] = None
_FALLBACK_RETRY_AT: float = 0.0
_FO_MEM_CACHE: Optional[Dict[str, list]] = None
_FO_MEM_CACHE_DATE: Optional[str] = None
_FO_FALLBACK_RETRY_AT: float = 0.0


def _parse_scripmaster_csv(csv_text: str) -> Dict[str, str]:
    """
    Parse 5paisa ScripMaster CSV into {SYMBOL: scrip_code} for NSE cash equities (Exch=N, ExchType=C),
    strictly preferring Series=='EQ' over non-EQ series (BE/SM/ST/BZ).
    """
    eq_map: Dict[str, str] = {}
    fallback_map: Dict[str, str] = {}
    reader = csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff")))

    for row in reader:
        if not isinstance(row, dict):
            continue
        if str(row.get("Exch") or "").strip().upper() != "N":
            continue
        if str(row.get("ExchType") or "").strip().upper() != "C":
            continue

        code_raw = row.get("Scripcode") if row.get("Scripcode") not in (None, "") else row.get("ScripCode")
        code = str(code_raw or "").strip()
        name = str(row.get("Name") or "").strip().upper()
        if not code or not name or not code.isdigit():
            continue

        series = str(row.get("Series") or "").strip().upper()
        if series == "EQ":
            eq_map[name] = code
        elif series in ("BE", "SM", "ST", "BZ", "") and name not in eq_map and name not in fallback_map:
            fallback_map[name] = code

    if fallback_map:
        for sym, code in fallback_map.items():
            eq_map.setdefault(sym, code)
    return eq_map


def _fetch_scripmaster_with_source(timeout: int = 30) -> Tuple[Dict[str, str], str]:
    """Download 5paisa ScripMaster CSV and tag whether it came from live API or static fallback."""
    import requests

    last_exc: Optional[Exception] = None
    for idx, url in enumerate(FIVEPAISA_SCRIPMASTER_URLS):
        try:
            resp = requests.get(url, timeout=timeout)
            resp.raise_for_status()
            text = resp.content.decode("utf-8-sig", errors="replace").strip()
            if not text or "," not in text[:256]:
                raise ValueError(f"Unexpected non-CSV response from {url}")
            eq_map = _parse_scripmaster_csv(text)
            if not eq_map:
                raise ValueError(f"No NSE cash equity scrips parsed from {url}")
            source = "fallback" if idx == len(FIVEPAISA_SCRIPMASTER_URLS) - 1 else "live"
            return eq_map, source
        except Exception as exc:
            last_exc = exc
            continue
    raise ValueError(f"All 5paisa ScripMaster URLs failed ({last_exc})")


def fetch_fivepaisa_nse_eq_map(timeout: int = 30) -> Dict[str, str]:
    """Download 5paisa ScripMaster CSV from live API route or official fallback snapshot."""
    eq_map, _ = _fetch_scripmaster_with_source(timeout=timeout)
    return eq_map


def _load_disk_map() -> Optional[Tuple[str, Dict[str, str], str]]:
    if not INSTRUMENTS_CACHE_FILE.exists():
        return None
    try:
        raw = INSTRUMENTS_CACHE_FILE.read_bytes()
        payload = _orjson.loads(raw) if _orjson is not None else json.loads(raw.decode("utf-8"))
        cached_date = str(payload.get("date") or "")
        source = str(payload.get("source") or "")
        mapping = payload.get("eq_by_symbol")
        if isinstance(mapping, dict) and mapping:
            return cached_date, {str(k): str(v) for k, v in mapping.items()}, source
    except Exception:
        pass
    return None


def _save_disk_map(date_str: str, mapping: Dict[str, str], source: str = "live") -> None:
    try:
        INSTRUMENTS_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        payload = {"date": date_str, "source": source, "eq_by_symbol": mapping}
        if _orjson is not None:
            INSTRUMENTS_CACHE_FILE.write_bytes(_orjson.dumps(payload))
        else:
            INSTRUMENTS_CACHE_FILE.write_text(json.dumps(payload), encoding="utf-8")
    except Exception:
        pass


def get_fivepaisa_nse_eq_map(force_refresh: bool = False) -> Dict[str, str]:
    """Return cached or freshly downloaded {SYMBOL: scrip_code} map for today (IST)."""
    global _MEM_CACHE, _MEM_CACHE_DATE, _FALLBACK_RETRY_AT
    today_str = datetime.now(IST).date().isoformat()
    now_mono = pytime.monotonic()

    with _LOCK:
        if not force_refresh and _MEM_CACHE is not None and _MEM_CACHE_DATE == today_str:
            return dict(_MEM_CACHE)
        retry_at = _FALLBACK_RETRY_AT

    if not force_refresh:
        disk = _load_disk_map()
        if disk is not None and disk[0] == today_str:
            disk_source = disk[2]
            if disk_source == "live" or (disk_source == "fallback" and now_mono < retry_at):
                with _LOCK:
                    _MEM_CACHE_DATE, _MEM_CACHE = disk[0], disk[1]
                return dict(disk[1])

    try:
        fresh, source = _fetch_scripmaster_with_source()
        _save_disk_map(today_str, fresh, source=source)
        with _LOCK:
            _MEM_CACHE_DATE, _MEM_CACHE = today_str, fresh
            _FALLBACK_RETRY_AT = (pytime.monotonic() + _FALLBACK_COOLDOWN_SEC) if source == "fallback" else 0.0
        return dict(fresh)
    except Exception:
        disk = _load_disk_map()
        if disk is not None:
            with _LOCK:
                _MEM_CACHE_DATE, _MEM_CACHE = disk[0], disk[1]
            return dict(disk[1])
        raise


def resolve_scrip_codes(
    symbols: Iterable[str],
    eq_map: Optional[Dict[str, str]] = None,
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """
    Map scanner symbols (e.g. 'RELIANCE.NS') -> numeric 5paisa ScripCode strings.
    Returns ({scanner_sym: scrip_code}, {scrip_code: scanner_sym}).
    """
    resolved_map = get_fivepaisa_nse_eq_map() if eq_map is None else eq_map
    sym_to_code: Dict[str, str] = {}
    code_to_sym: Dict[str, str] = {}

    for sym in symbols:
        base = sym.removesuffix(".NS").removesuffix(".BO").strip().upper()
        code = resolved_map.get(base)
        if not code and base in _LEGACY_SYMBOL_ALIASES:
            code = resolved_map.get(_LEGACY_SYMBOL_ALIASES[base])
        if code:
            sym_to_code[sym] = str(code)
            code_to_sym[str(code)] = sym
    return sym_to_code, code_to_sym


def _parse_fo_scripmaster_csv(
    csv_text: str,
    min_expiry_date: Optional[str] = None,
) -> Dict[str, list]:
    """
    Parse 5paisa ScripMaster CSV for NSE Futures (Exch=='N', ExchType=='D', ScripType=='XX')
    grouped by underlying root symbol and sorted ascending by expiry date.
    """
    cutoff_str = datetime.now(IST).date().isoformat() if min_expiry_date is None else str(min_expiry_date)
    grouped: Dict[str, list] = {}
    seen_codes: Dict[str, set] = {}
    reader = csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff")))

    for row in reader:
        if not isinstance(row, dict):
            continue
        if str(row.get("Exch") or "").strip().upper() != "N":
            continue
        if str(row.get("ExchType") or "").strip().upper() != "D":
            continue
        scrip_type = str(row.get("ScripType") or "").strip().upper()
        if scrip_type != "XX":
            continue
        code_raw = row.get("Scripcode") if row.get("Scripcode") not in (None, "") else row.get("ScripCode")
        code = str(code_raw or "").strip()
        if not code or not code.isdigit():
            continue
        root = str(row.get("SymbolRoot") or "").strip().upper()
        if not root:
            name_val = str(row.get("Name") or "").strip().upper()
            root = name_val.split(" ", 1)[0] if name_val else ""
        if not root:
            continue
        exp_str = str(row.get("Expiry") or "").strip()[:10]
        if exp_str and len(exp_str) == 10 and exp_str[4] == "-" and exp_str < cutoff_str:
            continue
        try:
            lot = int(float(row.get("LotSize") or 0))
        except (TypeError, ValueError):
            lot = 0

        code_set = seen_codes.setdefault(root, set())
        if code in code_set:
            continue
        code_set.add(code)
        grouped.setdefault(root, []).append({"code": code, "expiry": exp_str, "lot_size": lot})

    for entries in grouped.values():
        entries.sort(key=lambda r: (r["expiry"] or "9999-99-99", r["code"]))
    return grouped


def _fetch_fo_scripmaster_with_source(timeout: int = 30) -> Tuple[Dict[str, list], str]:
    import requests

    last_exc: Optional[Exception] = None
    for idx, url in enumerate(FIVEPAISA_FO_SCRIPMASTER_URLS):
        try:
            resp = requests.get(url, timeout=timeout)
            resp.raise_for_status()
            text = resp.content.decode("utf-8-sig", errors="replace").strip()
            if not text or "," not in text[:256]:
                raise ValueError(f"Unexpected non-CSV response from {url}")
            fo_map = _parse_fo_scripmaster_csv(text)
            if not fo_map:
                raise ValueError(f"No NSE Futures scrips parsed from {url}")
            source = "fallback" if idx == len(FIVEPAISA_FO_SCRIPMASTER_URLS) - 1 else "live"
            return fo_map, source
        except Exception as exc:
            last_exc = exc
            continue
    raise ValueError(f"All 5paisa F&O ScripMaster URLs failed ({last_exc})")


def _load_fo_disk_map() -> Optional[Tuple[str, Dict[str, list], str]]:
    if not FO_INSTRUMENTS_CACHE_FILE.exists():
        return None
    try:
        raw = FO_INSTRUMENTS_CACHE_FILE.read_bytes()
        payload = _orjson.loads(raw) if _orjson is not None else json.loads(raw.decode("utf-8"))
        cached_date = str(payload.get("date") or "")
        source = str(payload.get("source") or "")
        mapping = payload.get("fut_by_symbol")
        if isinstance(mapping, dict) and mapping:
            return cached_date, {str(k): list(v) for k, v in mapping.items() if isinstance(v, list)}, source
    except Exception:
        pass
    return None


def _save_fo_disk_map(date_str: str, mapping: Dict[str, list], source: str = "live") -> None:
    try:
        FO_INSTRUMENTS_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        payload = {"date": date_str, "source": source, "fut_by_symbol": mapping}
        if _orjson is not None:
            FO_INSTRUMENTS_CACHE_FILE.write_bytes(_orjson.dumps(payload))
        else:
            FO_INSTRUMENTS_CACHE_FILE.write_text(json.dumps(payload), encoding="utf-8")
    except Exception:
        pass


def get_fivepaisa_nse_fo_map(force_refresh: bool = False) -> Dict[str, list]:
    """Return cached or freshly downloaded {SYMBOL: [{'code','expiry','lot_size'}, ...]} for NSE Futures."""
    global _FO_MEM_CACHE, _FO_MEM_CACHE_DATE, _FO_FALLBACK_RETRY_AT
    today_str = datetime.now(IST).date().isoformat()
    now_mono = pytime.monotonic()

    with _LOCK:
        if not force_refresh and _FO_MEM_CACHE is not None and _FO_MEM_CACHE_DATE == today_str:
            return {k: list(v) for k, v in _FO_MEM_CACHE.items()}
        retry_at = _FO_FALLBACK_RETRY_AT

    if not force_refresh:
        disk = _load_fo_disk_map()
        if disk is not None and disk[0] == today_str:
            disk_source = disk[2]
            if disk_source == "live" or (disk_source == "fallback" and now_mono < retry_at):
                with _LOCK:
                    _FO_MEM_CACHE_DATE, _FO_FO = disk[0], disk[1]
                    _FO_MEM_CACHE = _FO_FO
                return {k: list(v) for k, v in disk[1].items()}

    try:
        fresh, source = _fetch_fo_scripmaster_with_source()
        _save_fo_disk_map(today_str, fresh, source=source)
        with _LOCK:
            _FO_MEM_CACHE_DATE, _FO_MEM_CACHE = today_str, fresh
            _FO_FALLBACK_RETRY_AT = (pytime.monotonic() + _FALLBACK_COOLDOWN_SEC) if source == "fallback" else 0.0
        return {k: list(v) for k, v in fresh.items()}
    except Exception:
        disk = _load_fo_disk_map()
        if disk is not None:
            with _LOCK:
                _FO_MEM_CACHE_DATE, _FO_MEM_CACHE = disk[0], disk[1]
            return {k: list(v) for k, v in disk[1].items()}
        raise


def get_fivepaisa_fno_underlyings(force_refresh: bool = False) -> list[str]:
    """Return sorted active NSE equity F&O .NS symbols derived from 5paisa ScripMaster."""
    eq_map = get_fivepaisa_nse_eq_map(force_refresh=force_refresh)
    fo_map = get_fivepaisa_nse_fo_map(force_refresh=force_refresh)
    rev_aliases = {alias: orig for orig, alias in _LEGACY_SYMBOL_ALIASES.items()}
    syms: set[str] = set()
    for root in fo_map.keys():
        canonical = rev_aliases.get(root, root)
        eq_alias = _LEGACY_SYMBOL_ALIASES.get(canonical, "")
        if (canonical in eq_map) or (root in eq_map) or (eq_alias and eq_alias in eq_map):
            syms.add(f"{canonical}.NS")
    return sorted(syms)


def resolve_fut_scrip_codes(
    symbols: Iterable[str],
    fo_map: Optional[Dict[str, list]] = None,
) -> Tuple[Dict[str, list[str]], Dict[str, str]]:
    """
    Map scanner symbols -> active Futures ScripCodes.
    Returns ({scanner_sym: [code_1, code_2, ...]}, {code: BASE_SYM}).
    """
    resolved_fo = get_fivepaisa_nse_fo_map() if fo_map is None else fo_map
    sym_to_codes: Dict[str, list[str]] = {}
    code_to_base: Dict[str, str] = {}
    for sym in symbols:
        base = sym.removesuffix(".NS").removesuffix(".BO").strip().upper()
        contracts = resolved_fo.get(base)
        if not contracts and base in _LEGACY_SYMBOL_ALIASES:
            contracts = resolved_fo.get(_LEGACY_SYMBOL_ALIASES[base])
        codes = [str(c["code"]).strip() for c in (contracts or []) if isinstance(c, dict) and c.get("code")]
        if codes:
            sym_to_codes[sym] = codes
            for fcode in codes:
                code_to_base[fcode] = base
    return sym_to_codes, code_to_base
