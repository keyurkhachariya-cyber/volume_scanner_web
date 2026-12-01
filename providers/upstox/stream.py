"""
Background Upstox v3 WebSocket stream manager (MarketDataStreamerV3 in 'full' mode).
Maintains thread-safe real-time quotes, cumulative volume, exchange ATP (VWAP),
and rolling 1-minute volume buckets per symbol for live Vol_Burst_15m calculations.
"""

from __future__ import annotations

import atexit
from datetime import date, datetime
import ssl
import threading
import time as pytime
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests

from core.utils import IST, decode_json_response
from providers.common.stream_base import (
    BaseMarketStream,
    register_stream_stopper,
    secret_fingerprint as _token_fingerprint,
    to_float as _to_float,
    unregister_stream_stopper,
)

_STREAM_LOCK = threading.Lock()
_ACTIVE_STREAMS: Dict[str, "UpstoxMarketStream"] = {}
_UPSTOX_WS_AUTHORIZE_URL = "https://api.upstox.com/v3/feed/market-data-feed/authorize"
_UPSTOX_WS_FEED_URL = "wss://api.upstox.com/v3/feed/market-data-feed"
_WS_BLOCKED_COOLDOWN_SEC = 120.0
_BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


def _format_ws_error(raw_error: Any, status_code: Optional[int] = None) -> Tuple[str, bool]:
    """Normalize Upstox WS errors and flag fatal 401/403 handshake or token rejections."""
    raw_text = str(raw_error or "").strip()
    head = raw_text.split(" -+-+- ", 1)[0].strip() if " -+-+- " in raw_text else raw_text
    low = head.lower()

    is_401 = (status_code == 401) or ("401" in low) or ("unauthorized" in low) or ("udapi100050" in low)
    is_403 = (status_code == 403) or ("403" in low) or ("forbidden" in low) or ("udapi100067" in low)

    if is_403:
        detail = head or "Handshake status 403 Forbidden"
        if "403" not in detail:
            detail = f"403 Forbidden ({detail})"
        return (
            f"{detail} — close other open Upstox/bot WS streams (max 2 concurrent on standard plans / 5 on Upstox Plus) "
            "or verify a fresh standard OAuth token. Using live Batch Quote REST fallback.",
            True,
        )
    if is_401:
        detail = head or "401 Unauthorized"
        if "401" not in detail:
            detail = f"401 Unauthorized ({detail})"
        return (
            f"{detail} — Upstox access token expired or invalid. Generate a fresh token in the sidebar.",
            True,
        )
    return (head or raw_text, False)


def _safe_decode_json(resp: Any) -> Any:
    """Decode JSON body safely even when edge gateways return non-JSON HTML."""
    try:
        return decode_json_response(resp)
    except Exception:
        return None


def _authorize_ws_feed_url(access_token: str) -> Tuple[str, Dict[str, str], Optional[str], bool]:
    """Fetch a fresh single-use authorized WSS URL from Upstox v3 authorize API, or fall back cleanly."""
    token = (access_token or "").strip()
    ws_browser_headers = {"User-Agent": _BROWSER_USER_AGENT}
    fallback_headers = {"Authorization": f"Bearer {token}", "User-Agent": _BROWSER_USER_AGENT}
    try:
        resp = requests.get(
            _UPSTOX_WS_AUTHORIZE_URL,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/json",
                "User-Agent": _BROWSER_USER_AGENT,
            },
            timeout=(3.0, 4.0),
        )
    except Exception:
        return _UPSTOX_WS_FEED_URL, fallback_headers, None, False

    if resp.status_code == 200:
        payload = _safe_decode_json(resp)
        if isinstance(payload, dict):
            data = payload.get("data")
            if isinstance(data, dict):
                uri = str(
                    data.get("authorizedRedirectUri") or data.get("authorized_redirect_uri") or ""
                ).strip()
                if uri.startswith(("ws://", "wss://")):
                    return uri, ws_browser_headers, None, False
        return _UPSTOX_WS_FEED_URL, fallback_headers, None, False

    if resp.status_code in (401, 403):
        payload = _safe_decode_json(resp)
        detail = f"HTTP {resp.status_code}"
        if isinstance(payload, dict):
            errs = payload.get("errors")
            if isinstance(errs, list) and errs and isinstance(errs[0], dict):
                code = str(errs[0].get("errorCode") or "").strip()
                msg = str(errs[0].get("message") or "").strip()
                joined = ": ".join(p for p in (code, msg) if p)
                if joined:
                    detail = joined
        clean_msg, fatal = _format_ws_error(detail, status_code=resp.status_code)
        return "", {}, clean_msg, fatal

    return _UPSTOX_WS_FEED_URL, fallback_headers, None, False


def _create_market_data_streamer(
    upstox_client_mod: Any,
    api_client: Any,
    keys: List[str],
    authorize_fn: Callable[[], Tuple[str, Dict[str, str], Optional[str], bool]],
) -> Any:
    """Create a MarketDataStreamerV3 that resolves /authorize first when using the real SDK."""
    streamer_cls = getattr(upstox_client_mod, "MarketDataStreamerV3", None)
    feeder_cls = getattr(upstox_client_mod, "MarketDataFeederV3", None)
    if feeder_cls is None:
        try:
            from upstox_client.feeder.market_data_feeder_v3 import MarketDataFeederV3 as _FeederV3

            feeder_cls = _FeederV3
        except Exception:
            feeder_cls = None
    if not (isinstance(streamer_cls, type) and isinstance(feeder_cls, type)):
        return streamer_cls(api_client, keys, "full")

    import websocket

    class _AuthorizedMarketDataFeederV3(feeder_cls):  # type: ignore[misc,valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._authorize_fn = authorize_fn
            super().__init__(*args, **kwargs)

        def connect(self) -> None:
            if self.ws and self.ws.sock:
                return
            ws_url, headers, auth_err, fatal = self._authorize_fn()
            if auth_err and fatal:
                if self.on_error:
                    self.on_error(None, auth_err)
                return
            sslopt = {
                "cert_reqs": ssl.CERT_NONE,
                "check_hostname": False,
            }
            ws_kwargs: Dict[str, Any] = {
                "on_open": self.on_open,
                "on_message": self.on_message,
                "on_error": self.on_error,
                "on_close": self.on_close,
            }
            if headers:
                ws_kwargs["header"] = headers
            self.ws = websocket.WebSocketApp(ws_url, **ws_kwargs)
            threading.Thread(
                target=self.ws.run_forever,
                kwargs={"sslopt": sslopt},
                daemon=True,
            ).start()

        def disconnect(self) -> None:
            if self.ws is not None:
                super().disconnect()

    class _AuthorizedMarketDataStreamerV3(streamer_cls):  # type: ignore[misc,valid-type]
        def connect(self) -> None:
            self.feeder = _AuthorizedMarketDataFeederV3(
                api_client=self.api_client,
                instrumentKeys=self.instrumentKeys,
                mode=self.mode,
                on_open=self.handle_open,
                on_message=self.handle_message,
                on_error=self.handle_error,
                on_close=self.handle_close,
            )
            self.feeder.connect()

    return _AuthorizedMarketDataStreamerV3(api_client, keys, "full")


def _extract_market_ff(feed_entry: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Extract (marketFF_or_equiv, ltpc) cleanly from a MessageToDict Feed entry."""
    full_feed = feed_entry.get("fullFeed")
    if isinstance(full_feed, dict):
        market_ff = full_feed.get("marketFF") or full_feed.get("indexFF") or {}
        if isinstance(market_ff, dict):
            ltpc = market_ff.get("ltpc") if isinstance(market_ff.get("ltpc"), dict) else {}
            return market_ff, ltpc
    flwg = feed_entry.get("firstLevelWithGreeks")
    if isinstance(flwg, dict):
        ltpc = flwg.get("ltpc") if isinstance(flwg.get("ltpc"), dict) else {}
        return flwg, ltpc
    ltpc = feed_entry.get("ltpc") if isinstance(feed_entry.get("ltpc"), dict) else {}
    return {}, ltpc


class UpstoxMarketStream(BaseMarketStream):
    """Thread-safe wrapper around Upstox MarketDataStreamerV3 ('full' mode)."""

    def __init__(self, access_token: str, key_to_sym: Dict[str, str]) -> None:
        super().__init__(key_to_sym)
        self.access_token = access_token.strip()
        self._streamer: Any = None
        self._blocked_until: float = 0.0

    def is_ws_blocked(self) -> bool:
        """Return True while WebSocket reconnects are paused after a 401/403 rejection."""
        with self._state_lock:
            return pytime.monotonic() < self._blocked_until

    def get_status(self) -> Dict[str, Any]:
        """Return stream status including whether 401/403 cooldown is active."""
        status = super().get_status()
        status["ws_blocked"] = self.is_ws_blocked()
        return status

    def _authorize_ws_url(self) -> Tuple[str, Dict[str, str], Optional[str], bool]:
        return _authorize_ws_feed_url(self.access_token)

    def start(self, force: bool = False) -> None:
        """Start MarketDataStreamerV3 in background thread if not already active or blocked."""
        with self._state_lock:
            if self._started and not self._stop_requested:
                return
            if force:
                self._blocked_until = 0.0
            elif pytime.monotonic() < self._blocked_until:
                return
            self._stop_requested = False
            self._last_error = None
            keys = sorted(set(self.key_to_sym.keys()) | set(self._fut_key_to_sym.keys()))
            if not keys:
                self._last_error = "No mapped NSE_EQ instruments to subscribe."
                return

        import upstox_client

        configuration = upstox_client.Configuration()
        configuration.access_token = self.access_token
        api_client = upstox_client.ApiClient(configuration)
        streamer = _create_market_data_streamer(
            upstox_client,
            api_client,
            keys,
            self._authorize_ws_url,
        )
        streamer.auto_reconnect(True, interval=3, retry_count=10)
        streamer.on("open", self._on_open)
        streamer.on("message", self._on_message)
        streamer.on("error", self._on_error)
        streamer.on("close", self._on_close)
        streamer.on("autoReconnectStopped", self._on_reconnect_stopped)

        with self._state_lock:
            self._streamer = streamer
            self._started = True
            self._subscribed_keys.clear()
        streamer.connect()

    def _subscribe_chunks(self, streamer: Any, keys: List[str], batch_size: int = 250) -> None:
        if not keys or streamer is None:
            return
        for idx in range(0, len(keys), batch_size):
            chunk = keys[idx : idx + batch_size]
            try:
                streamer.subscribe(chunk, "full")
                with self._state_lock:
                    self._subscribed_keys.update(chunk)
            except Exception as exc:
                with self._state_lock:
                    self._last_error = f"Subscribe error: {exc}"
                break

    def ensure_instruments(
        self,
        key_to_sym: Dict[str, str],
        fut_key_to_sym: Optional[Dict[str, str]] = None,
    ) -> None:
        """Register additional equity or futures symbol mappings and subscribe any unsubscribed keys if live."""
        pending: List[str] = []
        with self._state_lock:
            for ikey, sym in key_to_sym.items():
                self.key_to_sym[ikey] = sym
            if fut_key_to_sym:
                for fkey, fsym in fut_key_to_sym.items():
                    k = str(fkey).strip()
                    if not k:
                        continue
                    self._fut_key_to_sym[k] = fsym.removesuffix(".NS").removesuffix(".BO").strip().upper()
            streamer = self._streamer
            connected = self._connected
            if connected and streamer is not None:
                all_keys = set(self.key_to_sym.keys()) | set(self._fut_key_to_sym.keys())
                pending = sorted(all_keys - self._subscribed_keys)

        if pending:
            self._subscribe_chunks(streamer, pending)

    def stop(self) -> None:
        """Cleanly disconnect underlying WebSocket and disable reconnect."""
        with self._state_lock:
            self._stop_requested = True
            self._connected = False
            self._started = False
            self._subscribed_keys.clear()
            streamer = self._streamer
            self._streamer = None

        if streamer is not None:
            try:
                streamer.auto_reconnect(False)
            except Exception:
                pass
            try:
                streamer.disconnect()
            except Exception:
                pass

    def _on_open(self, *args: Any) -> None:
        pending: List[str] = []
        with self._state_lock:
            self._started = True
            self._stop_requested = False
            self._connected = True
            self._connect_seq += 1
            self._blocked_until = 0.0
            self._last_error = None
            streamer = self._streamer
            if streamer is not None:
                init_keys = getattr(streamer, "instrumentKeys", None) or []
                self._subscribed_keys = {str(k).strip() for k in init_keys if str(k).strip()}
                all_keys = set(self.key_to_sym.keys()) | set(self._fut_key_to_sym.keys())
                pending = sorted(all_keys - self._subscribed_keys)
        if pending and streamer is not None:
            self._subscribe_chunks(streamer, pending)

    def _on_close(self, *args: Any) -> None:
        with self._state_lock:
            self._connected = False
            self._subscribed_keys.clear()

    def _on_error(self, error: Any) -> None:
        clean_msg, is_fatal = _format_ws_error(error)
        streamer_to_halt: Any = None
        with self._state_lock:
            self._last_error = clean_msg
            if is_fatal:
                self._connected = False
                self._started = False
                self._stop_requested = True
                self._blocked_until = pytime.monotonic() + _WS_BLOCKED_COOLDOWN_SEC
                streamer_to_halt = self._streamer

        if streamer_to_halt is not None:
            try:
                # Prevent Streamer.handle_close() from relaunching auto-reconnect on 401/403
                streamer_to_halt.disconnect_valid = True
            except Exception:
                pass
            try:
                streamer_to_halt.auto_reconnect(False)
            except Exception:
                pass

    def _on_reconnect_stopped(self, reason: Any) -> None:
        with self._state_lock:
            self._connected = False
            self._started = False
            if not self._last_error:
                self._last_error = f"Upstox WS reconnect stopped: {reason}"

    def _on_message(self, message: Dict[str, Any]) -> None:
        if not isinstance(message, dict):
            return
        feeds = message.get("feeds")
        if not isinstance(feeds, dict) or not feeds:
            return
        msg_ts_ms = _to_float(message.get("currentTs"))

        with self._state_lock:
            self._last_msg_mono = pytime.monotonic()
            for ikey, feed_entry in feeds.items():
                if not isinstance(feed_entry, dict):
                    continue
                sym = self.key_to_sym.get(ikey)
                if sym is not None:
                    self._ingest_feed_locked(sym, feed_entry, msg_ts_ms)
                    self._tick_count += 1
                    continue
                if ikey in self._fut_key_to_sym:
                    self._ingest_fut_feed_locked(ikey, feed_entry, msg_ts_ms)
                    self._tick_count += 1

    def _ingest_fut_feed_locked(
        self, fut_key: str, feed_entry: Dict[str, Any], msg_ts_ms: Optional[float]
    ) -> None:
        market_ff, ltpc = _extract_market_ff(feed_entry)
        efd = market_ff.get("eFeedDetails") if isinstance(market_ff.get("eFeedDetails"), dict) else {}
        oi_val = _to_float(market_ff.get("oi"))
        if oi_val is None:
            oi_val = _to_float(efd.get("oi"))
        if oi_val is None:
            return
        ltt_ms = _to_float(ltpc.get("ltt"))
        raw_ts_ms = ltt_ms if (ltt_ms is not None and ltt_ms > 0) else msg_ts_ms
        tick_sec = int(raw_ts_ms // 1000) if (raw_ts_ms is not None and raw_ts_ms > 0) else None
        feed_date = datetime.fromtimestamp(tick_sec, IST).date() if tick_sec is not None else None
        self._apply_fut_oi_tick_locked(fut_key, oi_val, tick_sec=tick_sec, feed_date=feed_date)

    def _ingest_feed_locked(
        self, sym: str, feed_entry: Dict[str, Any], msg_ts_ms: Optional[float]
    ) -> None:
        market_ff, ltpc = _extract_market_ff(feed_entry)
        ltp = _to_float(ltpc.get("ltp"))
        ltt_ms = _to_float(ltpc.get("ltt"))

        # Check proto fields on marketFF directly (plus defensive eFeedDetails fallback)
        efd = market_ff.get("eFeedDetails") if isinstance(market_ff.get("eFeedDetails"), dict) else {}
        atp = _to_float(market_ff.get("atp"))
        if atp is None:
            atp = _to_float(efd.get("atp"))
        vtt = _to_float(market_ff.get("vtt"))
        if vtt is None:
            vtt = _to_float(efd.get("vtt"))

        day_open = day_high = day_low = day_vol_fallback = None
        day_ts_sec: Optional[int] = None
        i1_bars: List[Tuple[int, float]] = []
        i1_ohlc: List[Tuple[int, float, float, float, float, Optional[float]]] = []

        ohlc_wrap = market_ff.get("marketOHLC")
        if isinstance(ohlc_wrap, dict):
            for candle in ohlc_wrap.get("ohlc") or []:
                if not isinstance(candle, dict):
                    continue
                iv = str(candle.get("interval") or "").strip()
                c_ts_ms = _to_float(candle.get("ts"))
                if iv == "1d":
                    day_open = _to_float(candle.get("open"))
                    day_high = _to_float(candle.get("high"))
                    day_low = _to_float(candle.get("low"))
                    day_vol_fallback = _to_float(candle.get("vol"))
                    if c_ts_ms is not None and c_ts_ms > 0:
                        day_ts_sec = int(c_ts_ms // 1000)
                elif iv == "I1" and c_ts_ms is not None and c_ts_ms > 0:
                    c_sec = int(c_ts_ms // 1000)
                    c_vol = _to_float(candle.get("vol"))
                    if c_vol is not None:
                        i1_bars.append((c_sec, c_vol))
                    c_o = _to_float(candle.get("open"))
                    c_h = _to_float(candle.get("high"))
                    c_l = _to_float(candle.get("low"))
                    c_c = _to_float(candle.get("close"))
                    if c_o is not None and c_h is not None and c_l is not None and c_c is not None:
                        i1_ohlc.append((c_sec, c_o, c_h, c_l, c_c, c_vol))

        if vtt is None:
            vtt = day_vol_fallback

        best_bid: Optional[float] = None
        best_ask: Optional[float] = None
        ml = market_ff.get("marketLevel")
        if isinstance(ml, dict):
            quotes = ml.get("bidAskQuote")
            if isinstance(quotes, list) and quotes and isinstance(quotes[0], dict):
                best_bid = _to_float(quotes[0].get("bidP"))
                best_ask = _to_float(quotes[0].get("askP"))

        raw_ts_ms = ltt_ms if (ltt_ms is not None and ltt_ms > 0) else msg_ts_ms
        tick_sec = int(raw_ts_ms // 1000) if (raw_ts_ms is not None and raw_ts_ms > 0) else None
        feed_date: Optional[date] = None
        if day_ts_sec is not None:
            feed_date = datetime.fromtimestamp(day_ts_sec, IST).date()
        elif tick_sec is not None:
            feed_date = datetime.fromtimestamp(tick_sec, IST).date()

        self._apply_quote_tick_locked(
            sym=sym,
            feed_date=feed_date,
            tick_sec=tick_sec,
            ltp=ltp,
            day_open=day_open,
            day_high=day_high,
            day_low=day_low,
            atp=atp,
            vtt=vtt,
            explicit_minute_bars=i1_bars or None,
            explicit_minute_ohlc=i1_ohlc or None,
            best_bid=best_bid,
            best_ask=best_ask,
        )


def get_or_start_upstox_stream(
    access_token: str,
    key_to_sym: Dict[str, str],
    auto_start: bool = True,
    fut_key_to_sym: Optional[Dict[str, str]] = None,
) -> Optional[UpstoxMarketStream]:
    """Return a singleton UpstoxMarketStream for this token, cleanly stopping stale token streams."""
    token = (access_token or "").strip()
    if not token:
        return None
    fp = _token_fingerprint(token)
    stale_streams: List[UpstoxMarketStream] = []

    with _STREAM_LOCK:
        stream = _ACTIVE_STREAMS.get(fp)
        for other_fp, other_stream in list(_ACTIVE_STREAMS.items()):
            if other_fp != fp:
                stale_streams.append(other_stream)
                _ACTIVE_STREAMS.pop(other_fp, None)
        if stream is None:
            stream = UpstoxMarketStream(token, key_to_sym)
            _ACTIVE_STREAMS[fp] = stream

    for stale in stale_streams:
        stale.stop()

    stream.ensure_instruments(key_to_sym, fut_key_to_sym=fut_key_to_sym)
    if auto_start:
        stream.start()
        register_stream_stopper("upstox", stop_upstox_stream)
    else:
        stream.stop()
        with _STREAM_LOCK:
            has_started = any(getattr(s, "_started", False) for s in _ACTIVE_STREAMS.values())
        if not has_started:
            unregister_stream_stopper("upstox")
    return stream


def get_active_upstox_stream(access_token: str) -> Optional[UpstoxMarketStream]:
    """Return active UpstoxMarketStream instance for access_token if registered, else None."""
    token = (access_token or "").strip()
    if not token:
        return None
    fp = _token_fingerprint(token)
    with _STREAM_LOCK:
        return _ACTIVE_STREAMS.get(fp)


def get_upstox_stream_status(access_token: str) -> Optional[Dict[str, Any]]:
    """Return live WebSocket stream status for access_token without starting or hitting network."""
    token = (access_token or "").strip()
    if not token:
        return None
    fp = _token_fingerprint(token)
    with _STREAM_LOCK:
        stream = _ACTIVE_STREAMS.get(fp)
    return stream.get_status() if stream is not None else None


def stop_upstox_stream(access_token: Optional[str] = None) -> None:
    """Stop the stream matching access_token (or all active Upstox streams)."""
    to_stop: List[UpstoxMarketStream] = []
    with _STREAM_LOCK:
        if access_token:
            fp = _token_fingerprint(access_token.strip())
            s = _ACTIVE_STREAMS.pop(fp, None)
            if s is not None:
                to_stop.append(s)
        else:
            to_stop.extend(_ACTIVE_STREAMS.values())
            _ACTIVE_STREAMS.clear()
        empty = not _ACTIVE_STREAMS
    for stream in to_stop:
        stream.stop()
    if empty:
        unregister_stream_stopper("upstox")


atexit.register(stop_upstox_stream)
