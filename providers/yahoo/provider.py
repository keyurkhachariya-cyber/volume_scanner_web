"""
Yahoo Finance MarketDataProvider wrapping yahoo_client.
"""

from datetime import date, time
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from core.holidays import fetch_nse_holidays
from core.oi import get_oi_snapshot
from core.universe import fetch_nse_fno_universe
from providers.base import ArrayBundle, OISnapshot, TodaySummary
from providers.yahoo import client as yahoo_client


class YahooProvider:
    """Default zero-login Open API market data provider (Yahoo Finance + NSE India)."""

    provider_id: str = "yahoo"
    display_name: str = "Yahoo Finance"
    cache_namespace: str = ""
    supports_coalesced_range: bool = True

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
        return yahoo_client._fetch_market_data(
            symbol_periods,
            interval=interval,
            max_workers=max_workers,
            start=start,
            end=end,
            chunk_size=chunk_size,
            symbol_ranges=symbol_ranges,
        )

    def fetch_today_summaries(
        self,
        symbols: List[str],
        today: date,
        cutoff: time,
        interval: str,
        max_workers: int = 8,
    ) -> Tuple[Optional[Dict[str, TodaySummary]], Dict[str, Any]]:
        return None, {"provider": self.provider_id, "mode": "rest"}

    def fetch_oi_snapshot(
        self,
        symbols: List[str],
        background_refresh: bool = False,
    ) -> Optional[OISnapshot]:
        del symbols
        snap = dict(get_oi_snapshot(background_refresh=background_refresh) or {})
        snap.setdefault("source", "nse")
        snap.setdefault("source_label", "NSE OI")
        return snap

    def fetch_fno_universe(self, timeout: int = 20) -> Optional[List[str]]:
        return fetch_nse_fno_universe(timeout=min(int(timeout), 15))

    def fetch_holidays(self, timeout: int = 6) -> Optional[Set[date]]:
        return fetch_nse_holidays(timeout=timeout)

    def get_last_error(self) -> Optional[str]:
        return None
