"""
Unified Broker Data Adapter + Open API Fallback Router.

Ensures that when a broker provider (Upstox v3 or 5paisa Xstream) is selected,
OHLCV bars, live quotes/WSS, F&O Open Interest, universe lists, and holidays all
originate from that broker first, falling back to Open APIs (Yahoo Finance / NSE)
only when the broker call fails or cannot supply required baseline fields.
"""

from __future__ import annotations

from datetime import date, datetime, time
import json
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

import core.holidays as _holidays_mod
from core.oi import get_oi_snapshot
import core.universe as _universe_mod
from core.utils import IST
from providers.base import ArrayBundle, MarketDataProvider, OISnapshot, TodaySummary
from providers.yahoo.provider import YahooProvider


def resolve_oi_snapshot(
    provider: Optional[Any],
    symbols: List[str],
    background_refresh: bool = False,
    open_oi_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Fetch F&O OI from the selected broker adapter first, falling back cleanly
    to NSE Open API (`open_oi_fn` / `core.oi.get_oi_snapshot`) only on issues.
    """
    open_fn = open_oi_fn or get_oi_snapshot
    target = getattr(provider, "primary", provider) if provider is not None else None
    prov_id = getattr(target, "provider_id", "yahoo") if target is not None else "yahoo"

    if target is None or prov_id == "yahoo":
        snap = dict(open_fn(background_refresh=background_refresh) or {})
        snap.setdefault("source", "nse")
        snap.setdefault("source_label", "NSE OI")
        return snap

    broker_snap: Optional[Dict[str, Any]] = None
    broker_err: Optional[str] = None
    fetch_oi_fn = getattr(target, "fetch_oi_snapshot", None)
    if callable(fetch_oi_fn):
        try:
            broker_snap = fetch_oi_fn(symbols, background_refresh=background_refresh)
        except Exception as exc:
            broker_err = str(exc)

    if isinstance(broker_snap, dict) and broker_snap.get("by_symbol") and not broker_snap.get("needs_fallback"):
        out = dict(broker_snap)
        out.setdefault("source", prov_id)
        out.setdefault("source_label", f"{getattr(target, 'display_name', prov_id)} FUT OI")
        return out

    reason = (
        broker_err
        or (broker_snap.get("error") if isinstance(broker_snap, dict) else None)
        or (target.get_last_error() if callable(getattr(target, "get_last_error", None)) else None)
        or f"{getattr(target, 'display_name', prov_id)} Futures OI unavailable"
    )

    nse_snap = dict(open_fn(background_refresh=background_refresh) or {})
    if nse_snap.get("by_symbol"):
        nse_snap["source"] = "nse"
        nse_snap["source_label"] = "NSE OI (fallback)"
        nse_snap["fallback_from"] = getattr(target, "display_name", prov_id)
        nse_snap["fallback_reason"] = reason
        return nse_snap

    # If NSE Open API also failed but broker returned partial live FUT OI (e.g. missing prev_oi), keep it
    if isinstance(broker_snap, dict) and broker_snap.get("by_symbol"):
        partial = dict(broker_snap)
        nse_err = nse_snap.get("error")
        if nse_err:
            partial["error"] = f"{reason}; Open API fallback also failed ({nse_err})"
        return partial

    combined_err = "; ".join(p for p in (reason, nse_snap.get("error")) if p)
    nse_snap["source"] = "nse"
    nse_snap["source_label"] = "NSE OI (fallback)"
    nse_snap["fallback_from"] = getattr(target, "display_name", prov_id)
    nse_snap["fallback_reason"] = reason
    if combined_err:
        nse_snap["error"] = combined_err
    return nse_snap


def resolve_fno_universe(
    provider: Optional[Any] = None,
    force_refresh: bool = False,
) -> Tuple[List[str], str]:
    """
    Sync F&O underlyings from the selected broker's instrument master when available,
    falling back cleanly to NSE Open API / cached list only on issues.
    """
    target = getattr(provider, "primary", provider) if provider is not None else None
    prov_id = getattr(target, "provider_id", "yahoo") if target is not None else "yahoo"

    if target is not None and prov_id != "yahoo" and force_refresh:
        fetch_fn = getattr(target, "fetch_fno_universe", None)
        if callable(fetch_fn):
            try:
                syms = fetch_fn()
                if syms:
                    clean_syms = sorted(set(syms))
                    today_str = datetime.now(IST).date().isoformat()
                    try:
                        _universe_mod.CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
                        _universe_mod.CACHE_FILE.write_text(
                            json.dumps({"date": today_str, "symbols": clean_syms}),
                            encoding="utf-8",
                        )
                    except Exception:
                        pass
                    return clean_syms, f"{getattr(target, 'display_name', prov_id)} Live (synced {today_str})"
            except Exception:
                pass
        syms, src = _universe_mod.get_fno_universe(force_refresh=True)
        if syms and "Built-in" not in src and "failed" not in src.lower():
            return syms, f"{src} (Open API fallback)"
        return (syms or list(_universe_mod.FNO_STOCKS)), src

    return _universe_mod.get_fno_universe(force_refresh=force_refresh)


def resolve_holidays(
    provider: Optional[Any] = None,
    force_refresh: bool = False,
    background_refresh: bool = True,
) -> Set[date]:
    """Fetch exchange trading holidays from selected broker first if supported, else NSE/built-in."""
    target = getattr(provider, "primary", provider) if provider is not None else None
    prov_id = getattr(target, "provider_id", "yahoo") if target is not None else "yahoo"

    if target is not None and prov_id != "yahoo" and force_refresh:
        fetch_fn = getattr(target, "fetch_holidays", None)
        if callable(fetch_fn):
            try:
                hols = fetch_fn()
                if hols:
                    return _holidays_mod.update_holidays_cache(hols)
            except Exception:
                pass

    return _holidays_mod.get_holidays(
        force_refresh=force_refresh,
        background_refresh=background_refresh,
    )


class BrokerMarketAdapter:
    """
    Adapter wrapper coordinating a primary broker MarketDataProvider with
    Open API fallback (Yahoo Finance + NSE) only when the broker fails.
    """

    def __init__(
        self,
        primary: MarketDataProvider,
        open_fallback: Optional[MarketDataProvider] = None,
        allow_open_fallback: bool = True,
    ) -> None:
        self.primary = primary
        self.open_fallback: MarketDataProvider = open_fallback if open_fallback is not None else YahooProvider()
        self.allow_open_fallback = bool(allow_open_fallback)
        self.provider_id: str = str(getattr(primary, "provider_id", "yahoo"))
        self.display_name: str = str(getattr(primary, "display_name", self.provider_id))
        self.cache_namespace: str = str(getattr(primary, "cache_namespace", ""))
        self.supports_coalesced_range: bool = bool(getattr(primary, "supports_coalesced_range", True))
        self.supports_replay_coalesced_range: bool = bool(
            getattr(primary, "supports_replay_coalesced_range", False)
        )
        self._fallback_bars_count: int = 0
        self._fallback_reason: Optional[str] = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self.primary, name)

    def _reset_fallback_state(self) -> None:
        self._fallback_bars_count = 0
        self._fallback_reason = None

    def get_last_error(self) -> Optional[str]:
        err = self.primary.get_last_error()
        if err and self._fallback_bars_count > 0:
            return f"{err} (Open API fallback used for {self._fallback_bars_count} symbols)"
        if err:
            return err
        return self._fallback_reason

    def get_adapter_meta(self) -> Dict[str, Any]:
        """Return fallback telemetry so run_scan can surface Open API fallback clearly in UI."""
        if self._fallback_bars_count <= 0 and not self._fallback_reason:
            return {}
        out: Dict[str, Any] = {}
        if self._fallback_bars_count > 0:
            out["fallback_provider"] = getattr(self.open_fallback, "provider_id", "yahoo")
            out["fallback_symbols"] = self._fallback_bars_count
        if self._fallback_reason:
            out["fallback_reason"] = self._fallback_reason
        return out

    def fetch_bars(
        self,
        symbol_periods: Iterable[Tuple[str, Optional[str]]],
        interval: str,
        max_workers: int = 8,
        start: Optional[str] = None,
        end: Optional[str] = None,
        chunk_size: Optional[int] = None,
        symbol_ranges: Optional[Dict[str, Tuple[Optional[str], Optional[str]]]] = None,
    ) -> Tuple[Dict[str, ArrayBundle], Set[str]]:
        tasks = list(symbol_periods)
        self._reset_fallback_state()
        results, failed = self.primary.fetch_bars(
            tasks,
            interval=interval,
            max_workers=max_workers,
            start=start,
            end=end,
            chunk_size=chunk_size,
            symbol_ranges=symbol_ranges,
        )
        if not self.allow_open_fallback or self.provider_id == "yahoo" or not tasks:
            return results, failed

        primary_err = self.primary.get_last_error()
        if primary_err:
            missing_or_failed = [
                (sym, period)
                for sym, period in tasks
                if (sym in failed) or (sym not in results)
            ]
        else:
            missing_or_failed = [
                (sym, period)
                for sym, period in tasks
                if sym in failed
            ]
        if not missing_or_failed:
            return results, failed
        fb_ranges = (
            {sym: symbol_ranges[sym] for sym, _ in missing_or_failed if sym in symbol_ranges}
            if symbol_ranges
            else None
        )
        fb_results, fb_failed = self.open_fallback.fetch_bars(
            missing_or_failed,
            interval=interval,
            max_workers=max_workers,
            start=start,
            end=end,
            chunk_size=chunk_size,
            symbol_ranges=fb_ranges if fb_ranges else None,
        )
        recovered = 0
        for sym, bundle in fb_results.items():
            if sym not in results and bundle is not None:
                results[sym] = bundle
                failed.discard(sym)
                recovered += 1
        failed = (set(failed) - set(fb_results.keys())) | (set(fb_failed) - set(results.keys()))
        if recovered > 0:
            self._fallback_bars_count = recovered
            detail = f" ({primary_err})" if primary_err else ""
            self._fallback_reason = (
                f"Fell back to Open API (Yahoo) for {recovered} symbol(s){detail}."
            )
        return results, failed

    def fetch_today_summaries(
        self,
        symbols: List[str],
        today: date,
        cutoff: time,
        interval: str,
        max_workers: int = 8,
    ) -> Tuple[Optional[Dict[str, TodaySummary]], Dict[str, Any]]:
        self._reset_fallback_state()
        summaries, meta = self.primary.fetch_today_summaries(
            symbols=symbols,
            today=today,
            cutoff=cutoff,
            interval=interval,
            max_workers=max_workers,
        )
        meta_out = dict(meta or {})
        if (
            self.allow_open_fallback
            and self.provider_id != "yahoo"
            and summaries is not None
            and len(summaries) == 0
            and meta_out.get("mode") not in ("closed_cached", "post_close_cached")
        ):
            # Trigger bar-based path -> primary.fetch_bars() -> Yahoo fallback on issues
            meta_out["mode"] = "rest_fallback"
            return None, meta_out
        return summaries, meta_out

    def fetch_oi_snapshot(
        self,
        symbols: List[str],
        background_refresh: bool = False,
        open_oi_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    ) -> OISnapshot:
        return resolve_oi_snapshot(
            self.primary,
            symbols=symbols,
            background_refresh=background_refresh,
            open_oi_fn=open_oi_fn,
        )

    def fetch_fno_universe(self, timeout: int = 20) -> Optional[List[str]]:
        fn = getattr(self.primary, "fetch_fno_universe", None)
        if callable(fn):
            return fn(timeout=timeout)
        return None

    def fetch_holidays(self, timeout: int = 6) -> Optional[Set[date]]:
        fn = getattr(self.primary, "fetch_holidays", None)
        if callable(fn):
            return fn(timeout=timeout)
        return None
