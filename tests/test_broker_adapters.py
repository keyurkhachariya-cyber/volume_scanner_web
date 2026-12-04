import json
import os
import sys
import tempfile
import unittest
from datetime import date, datetime, time
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import core.baseline_cache as bc
import core.holidays as h
import core.scanner as scanner
import core.universe as universe
import providers
from providers.adapter import BrokerMarketAdapter, resolve_fno_universe, resolve_holidays, resolve_oi_snapshot
import providers.fivepaisa.instruments as fi_mod
import providers.fivepaisa.provider as fp_mod
import providers.fivepaisa.stream as fs_mod
import providers.upstox.instruments as ui_mod
import providers.upstox.provider as up_mod
import providers.upstox.stream as us_mod


class BrokerAdaptersTest(unittest.TestCase):
    def setUp(self):
        with ui_mod._LOCK:
            ui_mod._MEM_CACHE = None
            ui_mod._MEM_FUT_CACHE = None
            ui_mod._MEM_CACHE_DATE = None
        with fi_mod._LOCK:
            fi_mod._MEM_CACHE = None
            fi_mod._MEM_CACHE_DATE = None
            fi_mod._FO_MEM_CACHE = None
            fi_mod._FO_MEM_CACHE_DATE = None
        with up_mod._OI_CACHE_LOCK:
            up_mod._OI_CACHE.clear()
            up_mod._OI_SEED_CACHE.clear()
            up_mod._OI_BG_INFLIGHT.clear()
        with fp_mod._OI_CACHE_LOCK:
            fp_mod._OI_CACHE.clear()
            fp_mod._OI_SEED_CACHE.clear()
            fp_mod._OI_BG_INFLIGHT.clear()
        with h._STATE_LOCK:
            self._orig_holidays_mem = h._HOLIDAYS_MEMORY
            h._HOLIDAYS_MEMORY = None
        us_mod.stop_upstox_stream()
        fs_mod.stop_fivepaisa_stream()

    def tearDown(self):
        with up_mod._OI_CACHE_LOCK:
            up_mod._OI_CACHE.clear()
            up_mod._OI_SEED_CACHE.clear()
            up_mod._OI_BG_INFLIGHT.clear()
        with fp_mod._OI_CACHE_LOCK:
            fp_mod._OI_CACHE.clear()
            fp_mod._OI_SEED_CACHE.clear()
            fp_mod._OI_BG_INFLIGHT.clear()
        with h._STATE_LOCK:
            h._HOLIDAYS_MEMORY = self._orig_holidays_mem
        us_mod.stop_upstox_stream()
        fs_mod.stop_fivepaisa_stream()

    def test_upstox_fut_master_v3_oi_wss_live_updates_universe_and_holidays(self):
        today_dt = h.IST.localize(datetime(2026, 11, 30, 11, 0))
        today = today_dt.date()
        prev_day = date(2026, 11, 27)
        past_ms = int(h.IST.localize(datetime(2026, 11, 26, 23, 59)).timestamp() * 1000)
        dec_ms = int(h.IST.localize(datetime(2026, 12, 29, 23, 59)).timestamp() * 1000)
        jan_ms = int(h.IST.localize(datetime(2027, 1, 25, 23, 59)).timestamp() * 1000)

        raw_items = [
            {"segment": "NSE_EQ", "trading_symbol": "RELIANCE", "instrument_type": "EQ", "instrument_key": "NSE_EQ|INE002"},
            {"segment": "NSE_EQ", "trading_symbol": "M&M", "instrument_type": "EQ", "instrument_key": "NSE_EQ|INE101"},
            {"segment": "NSE_EQ", "trading_symbol": "CASHONLY", "instrument_type": "EQ", "instrument_key": "NSE_EQ|INE999"},
            {"segment": "NSE_FO", "instrument_type": "FUT", "underlying_type": "EQUITY", "underlying_symbol": "RELIANCE", "instrument_key": "NSE_FO|EXP", "expiry": past_ms, "lot_size": 500},
            {"segment": "NSE_FO", "instrument_type": "FUT", "underlying_type": "EQUITY", "underlying_symbol": "RELIANCE", "instrument_key": "NSE_FO|REL_JAN", "expiry": jan_ms, "lot_size": 500},
            {"segment": "NSE_FO", "instrument_type": "FUT", "underlying_type": "EQUITY", "underlying_symbol": "RELIANCE", "instrument_key": "NSE_FO|REL_DEC", "expiry": dec_ms, "lot_size": 500},
            {"segment": "NSE_FO", "instrument_type": "FUT", "underlying_type": "EQUITY", "underlying_symbol": "M&M", "instrument_key": "NSE_FO|MM_DEC", "expiry": dec_ms, "lot_size": 200},
            {"segment": "NSE_FO", "instrument_type": "FUT", "underlying_type": "INDEX", "underlying_symbol": "NIFTY", "instrument_key": "NSE_FO|NIF_DEC", "expiry": dec_ms, "lot_size": 25},
        ]
        fut_map = ui_mod._parse_fut_instruments_payload(raw_items, min_expiry_ms=past_ms + 86400 * 1000)
        self.assertEqual([c["key"] for c in fut_map["RELIANCE"]], ["NSE_FO|REL_DEC", "NSE_FO|REL_JAN"])
        self.assertNotIn("NIFTY", fut_map)

        # Upstox F&O universe intersection excludes CASHONLY & NIFTY
        with (
            patch.object(ui_mod, "get_upstox_nse_eq_map", return_value={"RELIANCE": "NSE_EQ|INE002", "M&M": "NSE_EQ|INE101", "CASHONLY": "NSE_EQ|INE999"}),
            patch.object(ui_mod, "get_upstox_nse_fut_map", return_value=fut_map),
        ):
            self.assertEqual(ui_mod.get_upstox_fno_underlyings(), ["M&M.NS", "RELIANCE.NS"])

        # Pre-seed active Upstox stream so we also test WSS live FUT OI routing
        stream = us_mod.UpstoxMarketStream("tok_u_oi", {"NSE_EQ|INE002": "RELIANCE.NS"})
        stream._started = True
        stream._connected = True
        with us_mod._STREAM_LOCK:
            us_mod._ACTIVE_STREAMS[us_mod._token_fingerprint("tok_u_oi")] = stream

        v3_payload = {
            "status": "success",
            "data": {
                "NSE_FO:RELIANCE26DECFUT": {
                    "instrument_token": "NSE_FO|REL_DEC",
                    "oi": 1000000,
                    "previous_oi": 800000,
                    "last_trade_time": str(int(today_dt.timestamp() * 1000)),
                },
                "NSE_FO:RELIANCE27JANFUT": {
                    "instrument_token": "NSE_FO|REL_JAN",
                    "oi": 500000,
                    "previous_oi": 400000,
                    "last_trade_time": str(int(today_dt.timestamp() * 1000)),
                },
            },
        }
        up_prov = up_mod.UpstoxProvider("tok_u_oi", use_live_ws=True, eq_map={"RELIANCE": "NSE_EQ|INE002"}, fut_map=fut_map)
        adapter = BrokerMarketAdapter(primary=up_prov)

        fake_store = {
            "version": bc.BASELINE_FORMAT_VERSION,
            "prev_day": prev_day,
            "interval": "1m",
            "times_sec": np.array([10 * 3600 + 59 * 60], dtype=np.int64),
            "symbols": ["RELIANCE.NS"],
            "symbol_to_idx": {"RELIANCE.NS": 0},
            "cumvol": np.array([[20000.0]], dtype=float),
            "prev_close": np.array([1500.0], dtype=float),
            "prev_full_vol": np.array([90000.0], dtype=float),
            "missing_symbols": set(),
        }
        fake_summary = (50000.0, 1545.0, 1510.0, 1550.0, 1508.0, time(10, 59), 1532.0, 1.8)
        cache_key = bc.make_cache_key(prev_day, "1m", "upstox")

        class _FakeDt(datetime):
            @classmethod
            def now(cls, tz=None):
                return today_dt

        with bc._CACHE_LOCK:
            orig_mem = dict(bc._PREV_DAY_MEMORY_CACHE)
            bc._PREV_DAY_MEMORY_CACHE[cache_key] = fake_store
        try:
            with (
                patch.object(scanner, "datetime", _FakeDt),
                patch.object(up_mod, "datetime", _FakeDt),
                patch.object(up_prov, "fetch_today_summaries", return_value=({"RELIANCE.NS": fake_summary}, {"provider": "upstox", "mode": "wss", "ws_connected": True, "ticks": 12})),
                patch.object(up_prov, "_fetch_fut_oi_v3_sync", return_value=(up_mod._parse_upstox_v3_fut_quotes(v3_payload, {"NSE_FO|REL_DEC": "RELIANCE", "NSE_FO|REL_JAN": "RELIANCE"}), True)) as mock_v3,
                patch.object(scanner, "get_oi_snapshot", side_effect=AssertionError("Must NOT call NSE OI when Upstox OI succeeds")),
                patch.object(stream, "ensure_instruments", wraps=stream.ensure_instruments) as mock_sub,
            ):
                df = scanner.run_scan(
                    ["RELIANCE.NS"],
                    min_ratio=0.0,
                    min_volume=0,
                    interval="1m",
                    prev_day=prev_day,
                    include_oi=True,
                    provider=adapter,
                )
        finally:
            with bc._CACHE_LOCK:
                bc._PREV_DAY_MEMORY_CACHE.clear()
                bc._PREV_DAY_MEMORY_CACHE.update(orig_mem)

        self.assertEqual(mock_v3.call_count, 1)
        self.assertGreaterEqual(mock_sub.call_count, 1)
        self.assertEqual(df.iloc[0]["OI"], 1500000)
        self.assertEqual(df.iloc[0]["OI_Prev"], 1200000)
        self.assertEqual(df.iloc[0]["OI_Chg"], 300000)
        self.assertAlmostEqual(df.iloc[0]["OI_Chg_Pct"], 25.0)
        self.assertEqual(df.iloc[0]["OI_Buildup"], "Long Buildup")
        self.assertEqual(df.attrs["oi_meta"]["source"], "upstox")
        self.assertEqual(df.attrs["oi_meta"]["source_label"], "Upstox FUT OI")

        # Now live WebSocket tick arrives on near-month FUT contract -> updates OI to 1,650,000 with 0 REST calls
        live_ts_ms = str(int((today_dt.timestamp() + 30) * 1000))
        stream._on_message(
            {
                "currentTs": live_ts_ms,
                "feeds": {
                    "NSE_FO|REL_DEC": {
                        "fullFeed": {
                            "marketFF": {
                                "ltpc": {"ltp": 1552.0, "ltt": live_ts_ms},
                                "oi": "1150000",
                            }
                        }
                    }
                },
            }
        )
        # Equity quotes must stay untouched by FUT ticks
        self.assertNotIn("NSE_FO|REL_DEC", stream._quotes_by_sym)
        with (
            patch.object(up_prov, "_fetch_fut_oi_v3_sync", side_effect=AssertionError("Connected WSS must serve FUT OI in-memory")),
            patch.object(up_mod, "datetime", _FakeDt),
        ):
            ws_oi = up_prov.fetch_oi_snapshot(["RELIANCE.NS"])
        self.assertEqual(ws_oi["source_label"], "Upstox FUT OI (WSS)")
        self.assertEqual(ws_oi["by_symbol"]["RELIANCE"]["oi"], 1650000.0)
        self.assertEqual(ws_oi["by_symbol"]["RELIANCE"]["oi_prev"], 1200000.0)
        self.assertEqual(ws_oi["by_symbol"]["RELIANCE"]["oi_chg"], 450000.0)

        # Upstox Holidays API adapter test
        hol_resp = MagicMock(status_code=200)
        hol_payload = {
            "status": "success",
            "data": [
                {"date": "2026-10-02", "holiday_type": "TRADING_HOLIDAY", "closed_exchanges": ["NSE", "NFO"]},
                {"date": "2026-11-28", "holiday_type": "SETTLEMENT_HOLIDAY", "closed_exchanges": []},
            ],
        }
        hol_resp.content = json.dumps(hol_payload).encode("utf-8")
        with patch("requests.get", return_value=hol_resp):
            hols = up_prov.fetch_holidays()
        self.assertEqual(hols, {date(2026, 10, 2)})

    def test_fivepaisa_fut_scrip_master_oi_baseline_and_day1_open_api_fallback(self):
        csv_fo = "\n".join(
            [
                "Exch,ExchType,ScripCode,Name,Expiry,ScripType,StrikeRate,Series,SymbolRoot,LotSize",
                "N,D,37278,RELIANCE 29 DEC 2026 CE 1500,2026-12-29,CE,1500,XX,RELIANCE,500",
                "N,D,40001,RELIANCE 26 NOV 2026,2026-11-26,XX,0,XX,RELIANCE,500",
                "N,D,59097,RELIANCE 29 DEC 2026,2026-12-29,XX,0,XX,RELIANCE,500",
                "N,D,55121,RELIANCE 25 JAN 2027,2027-01-25,XX,0,XX,RELIANCE,500",
            ]
        )
        fo_map = fi_mod._parse_fo_scripmaster_csv(csv_fo, min_expiry_date="2026-11-30")
        self.assertEqual([c["code"] for c in fo_map["RELIANCE"]], ["59097", "55121"])

        with tempfile.TemporaryDirectory() as tmpdir:
            baseline_file = Path(tmpdir) / "fivepaisa_fut_oi_baselines.json"
            prev_day = date(2026, 11, 27)
            today_dt = h.IST.localize(datetime(2026, 11, 30, 11, 15))
            fp_prov = fp_mod.FivePaisaProvider(
                "tok_fp_oi", client_code="50011110", use_live_ws=False, eq_map={"RELIANCE": "2885"}, user_key="UKEY", fo_map=fo_map
            )
            mf_payload = {
                "head": {"status": 0},
                "body": {
                    "Status": 0,
                    "Data": [
                        {"ExchType": "D", "ScripCode": 59097, "OpenInterest": 900000, "LastTradedTime": f"/Date({int(today_dt.timestamp()*1000)})/"},
                        {"ExchType": "D", "ScripCode": 55121, "OpenInterest": 300000, "LastTradedTime": f"/Date({int(today_dt.timestamp()*1000)})/"},
                    ],
                },
            }

            class _FakeDt(datetime):
                @classmethod
                def now(cls, tz=None):
                    return today_dt

            with (
                patch.object(fp_mod, "FIVEPAISA_FUT_OI_BASELINE_FILE", baseline_file),
                patch.object(fp_mod, "datetime", _FakeDt),
                patch.object(fp_mod, "get_previous_trading_day", return_value=prev_day),
                patch.object(fp_mod, "is_market_open", return_value=True),
                patch.object(fp_prov, "_fetch_fut_oi_feed_sync", return_value=fp_mod._parse_fivepaisa_fut_oi_feed(mf_payload, {"59097": "RELIANCE", "55121": "RELIANCE"})),
            ):
                # 1. Cold Day 1 (no prev_day baseline on disk) -> signals NSE Open API fallback cleanly
                day1_res = resolve_oi_snapshot(
                    BrokerMarketAdapter(fp_prov),
                    symbols=["RELIANCE.NS"],
                    open_oi_fn=lambda background_refresh=False: {
                        "by_symbol": {"RELIANCE": {"oi": 5000000.0, "oi_prev": 4500000.0, "oi_chg": 500000.0, "oi_chg_pct": 11.11}},
                        "nse_timestamp": "30-Nov-2026 11:15:00",
                    },
                )
                self.assertEqual(day1_res["source_label"], "NSE OI (fallback)")
                self.assertIn("prev_oi baseline unavailable", day1_res["fallback_reason"])

                # 2. Save prev_day 5paisa closing baseline -> clears OI cache -> 100% 5paisa FUT OI (0 NSE calls!)
                fp_mod._save_fut_oi_baseline(prev_day, {"RELIANCE": {"oi": 1000000.0}})
                with fp_mod._OI_CACHE_LOCK:
                    fp_mod._OI_CACHE.clear()
                day2_res = resolve_oi_snapshot(
                    BrokerMarketAdapter(fp_prov),
                    symbols=["RELIANCE.NS"],
                    open_oi_fn=lambda background_refresh=False: (_ for _ in ()).throw(AssertionError("Must NOT call NSE OI once 5paisa baseline exists")),
                )
                self.assertEqual(day2_res["source"], "fivepaisa")
                self.assertEqual(day2_res["source_label"], "5paisa FUT OI")
                self.assertEqual(day2_res["by_symbol"]["RELIANCE"]["oi"], 1200000.0)
                self.assertEqual(day2_res["by_symbol"]["RELIANCE"]["oi_prev"], 1000000.0)
                self.assertAlmostEqual(day2_res["by_symbol"]["RELIANCE"]["oi_chg_pct"], 20.0)

    def test_broker_market_adapter_falls_back_to_open_api_only_on_error(self):
        # 1. Healthy primary bars -> 0 fallback calls
        primary_ok = MagicMock(provider_id="upstox", display_name="Upstox API v3", cache_namespace="upstox", supports_coalesced_range=False)
        primary_ok.fetch_bars.return_value = ({"RELIANCE.NS": {"ts_sec": np.array([1]), "close": np.array([10.0]), "volume": np.array([100.0])}}, set())
        primary_ok.get_last_error.return_value = None
        open_fb = MagicMock(provider_id="yahoo", display_name="Yahoo Finance")
        adapter_ok = BrokerMarketAdapter(primary=primary_ok, open_fallback=open_fb)
        res_ok, fail_ok = adapter_ok.fetch_bars([("RELIANCE.NS", "1d")], interval="1m")
        self.assertIn("RELIANCE.NS", res_ok)
        self.assertEqual(fail_ok, set())
        self.assertEqual(open_fb.fetch_bars.call_count, 0)
        self.assertEqual(adapter_ok.get_adapter_meta(), {})

        # 2. Partial primary failure -> Open API called ONLY for missing/failed symbol
        primary_partial = MagicMock(provider_id="upstox", display_name="Upstox API v3", cache_namespace="upstox", supports_coalesced_range=False)
        primary_partial.fetch_bars.return_value = (
            {"RELIANCE.NS": {"ts_sec": np.array([1]), "close": np.array([10.0]), "volume": np.array([100.0])}},
            {"MISSING.NS"},
        )
        primary_partial.get_last_error.return_value = "HTTP 500 on MISSING.NS"
        open_fb.fetch_bars.return_value = (
            {"MISSING.NS": {"ts_sec": np.array([1]), "close": np.array([20.0]), "volume": np.array([200.0])}},
            set(),
        )
        adapter_fb = BrokerMarketAdapter(primary=primary_partial, open_fallback=open_fb)
        res_fb, fail_fb = adapter_fb.fetch_bars([("RELIANCE.NS", "1d"), ("MISSING.NS", "1d")], interval="1m")
        self.assertEqual(set(res_fb.keys()), {"RELIANCE.NS", "MISSING.NS"})
        self.assertEqual(fail_fb, set())
        self.assertEqual(open_fb.fetch_bars.call_count, 1)
        self.assertEqual(open_fb.fetch_bars.call_args.args[0], [("MISSING.NS", "1d")])
        meta = adapter_fb.get_adapter_meta()
        self.assertEqual(meta["fallback_provider"], "yahoo")
        self.assertEqual(meta["fallback_symbols"], 1)

        # 3. F&O Universe & Holidays adapter delegates to broker first, falling back to Open API only on failure
        primary_ok.fetch_fno_universe.return_value = ["TCS.NS", "RELIANCE.NS"]
        with tempfile.TemporaryDirectory() as tmpdir:
            u_cache = Path(tmpdir) / "fno_universe.json"
            with (
                patch.object(universe, "CACHE_FILE", u_cache),
                patch.object(universe, "get_fno_universe", side_effect=AssertionError("Must use Upstox universe first")),
            ):
                syms, src = resolve_fno_universe(adapter_ok, force_refresh=True)
            self.assertEqual(syms, ["RELIANCE.NS", "TCS.NS"])
            self.assertIn("Upstox API v3 Live", src)

            primary_ok.fetch_fno_universe.side_effect = RuntimeError("Broker master unreachable")
            with patch.object(universe, "get_fno_universe", return_value=(["RELIANCE.NS"], "NSE Live (synced 2026-11-30)")):
                syms_fb, src_fb = resolve_fno_universe(adapter_ok, force_refresh=True)
            self.assertEqual(syms_fb, ["RELIANCE.NS"])
            self.assertIn("Open API fallback", src_fb)

        primary_ok.fetch_holidays.return_value = {date(2026, 12, 25)}
        with tempfile.TemporaryDirectory() as tmpdir_h:
            hol_cache = Path(tmpdir_h) / "nse_holidays.json"
            with (
                patch.object(h, "CACHE_FILE", hol_cache),
                patch.object(h, "get_holidays", side_effect=AssertionError("Must use Upstox holidays first")),
            ):
                hols_broker = resolve_holidays(adapter_ok, force_refresh=True, background_refresh=False)
            self.assertIn(date(2026, 12, 25), hols_broker)
            # Persisted in both memory and disk cache so subsequent get_holidays() reads it without re-fetching
            with (
                patch.object(h, "CACHE_FILE", hol_cache),
                patch.object(h, "fetch_nse_holidays", side_effect=AssertionError("Cached broker holidays must avoid NSE fetch")),
            ):
                self.assertIn(date(2026, 12, 25), h.get_holidays())

        # Clean empty or zero-bar HTTP 200 broker responses MUST NOT sweep into Yahoo Finance fallback
        primary_empty = MagicMock(provider_id="upstox", display_name="Upstox API v3", cache_namespace="upstox", supports_coalesced_range=False)
        primary_empty.fetch_bars.return_value = ({}, set())
        primary_empty.get_last_error.return_value = None
        open_fb_unused = MagicMock(provider_id="yahoo", display_name="Yahoo Finance")
        adapter_empty = BrokerMarketAdapter(primary=primary_empty, open_fallback=open_fb_unused)
        res_e, fail_e = adapter_empty.fetch_bars([("RELIANCE.NS", "1d"), ("TCS.NS", "1d")], interval="1m")
        self.assertEqual(res_e, {})
        self.assertEqual(fail_e, set())
        self.assertEqual(open_fb_unused.fetch_bars.call_count, 0)

        # Unmapped symbol in real broker fetch_bars is marked failed so adapter falls back ONLY for that symbol
        up_unmapped = up_mod.UpstoxProvider("tok_u", use_live_ws=False, eq_map={"RELIANCE": "NSE_EQ|1"})
        res_unm, fail_unm = up_unmapped.fetch_bars([("UNMAPPED_X.NS", "1d")], interval="1m")
        self.assertEqual(res_unm, {})
        self.assertEqual(fail_unm, {"UNMAPPED_X.NS"})

        fp_unmapped = fp_mod.FivePaisaProvider("tok_f", use_live_ws=False, eq_map={"RELIANCE": "2885"})
        res_fp_unm, fail_fp_unm = fp_unmapped.fetch_bars([("UNMAPPED_X.NS", "1d")], interval="1m")
        self.assertEqual(res_fp_unm, {})
        self.assertEqual(fail_fp_unm, {"UNMAPPED_X.NS"})

        # Switching to Yahoo/5paisa sync forwards force_refresh=True to h.get_holidays
        with patch.object(h, "get_holidays", return_value={date(2026, 12, 25)}) as mock_get_hol:
            resolve_holidays(None, force_refresh=True, background_refresh=False)
        mock_get_hol.assert_called_once_with(force_refresh=True, background_refresh=False)

    def test_fivepaisa_legacy_alias_universe_mapping(self):
        eq_map = {"TCS": "11536", "ETERNAL": "5097", "TATAMOTORS": "3456"}
        fo_map = {
            "TCS": [{"code": "50001", "expiry": "2026-12-29", "lot_size": 150}],
            "ZOMATO": [{"code": "50002", "expiry": "2026-12-29", "lot_size": 1000}],
            "TMPV": [{"code": "50003", "expiry": "2026-12-29", "lot_size": 550}],
            "NIFTY": [{"code": "50004", "expiry": "2026-12-29", "lot_size": 25}],
        }
        with (
            patch.object(fi_mod, "get_fivepaisa_nse_eq_map", return_value=eq_map),
            patch.object(fi_mod, "get_fivepaisa_nse_fo_map", return_value=fo_map),
        ):
            syms = fi_mod.get_fivepaisa_fno_underlyings()
        self.assertEqual(syms, ["ETERNAL.NS", "TCS.NS", "TMPV.NS"])

    def test_app_wires_broker_adapter_and_displays_broker_oi_source(self):
        import pandas as pd
        from streamlit.testing.v1 import AppTest

        sample_df = pd.DataFrame(
            [
                {
                    "Symbol": "RELIANCE",
                    "LTP": 1545.0,
                    "Vol_Today": 50000,
                    "Vol_Prev_Same_Time": 20000,
                    "Ratio": 2.5,
                    "Vol_Burst_15m": 1.8,
                    "Pct_Change": 2.1,
                    "From_Open_Pct": 1.4,
                    "VWAP_Dist_Pct": 0.8,
                    "Range_Pos_Pct": 88.0,
                    "Last_Bar_Time": "11:15",
                    "Gap_Pct": 0.4,
                    "VWAP": 1532.0,
                    "Prev_Close": 1513.0,
                    "Day_Open": 1520.0,
                    "Day_High": 1550.0,
                    "Day_Low": 1515.0,
                    "Range_Pct": 2.3,
                    "Vol_Diff": 30000,
                    "Prev_Full_Vol": 90000,
                    "Turnover_Cr": 7.72,
                    "OI": 1500000,
                    "OI_Prev": 1200000,
                    "OI_Chg": 300000,
                    "OI_Chg_Pct": 25.0,
                    "OI_Buildup": "Long Buildup",
                    "Signal": "🟢 Bullish",
                }
            ]
        )
        sample_df.attrs["provider_meta"] = {"provider": "upstox", "mode": "batch_quote", "fallback_reason": "Yahoo fallback for 1 unmapped symbol"}
        sample_df.attrs["oi_meta"] = {"source": "upstox", "source_label": "Upstox FUT OI", "nse_timestamp": "30-Nov-2026 11:15:00"}

        captured = {}

        def _fake_run_scan(*args, **kwargs):
            captured["provider"] = kwargs.get("provider")
            return sample_df

        sync_calls = []

        def _fake_resolve_fno(prov=None, force_refresh=False):
            sync_calls.append((prov, force_refresh))
            return ["RELIANCE.NS"], "Upstox API v3 Live (synced 2026-11-30)"

        app_path = os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), "app.py")
        at = AppTest.from_file(app_path, default_timeout=15)
        with tempfile.TemporaryDirectory() as tmpdir:
            u_cache = Path(tmpdir) / "fno_universe.json"
            h_cache = Path(tmpdir) / "nse_holidays.json"
            with (
                patch.object(universe, "CACHE_FILE", u_cache),
                patch.object(h, "CACHE_FILE", h_cache),
                patch.object(universe, "get_fno_universe", return_value=(["RELIANCE.NS"], "Mock")),
                patch.object(scanner, "run_scan", side_effect=_fake_run_scan),
                patch.object(up_mod.UpstoxProvider, "fetch_fno_universe", return_value=["RELIANCE.NS", "TCS.NS"]) as mock_up_univ,
                patch.object(up_mod.UpstoxProvider, "fetch_holidays", return_value={date(2026, 12, 25)}) as mock_up_hol,
            ):
                at.run()
                [c for c in at.segmented_control if c.label == "Data Source"][0].set_value("Upstox v3").run()
                [t for t in at.text_input if t.label == "Upstox Access Token (Daily)"][0].set_value("TOK_UPSTOX").run()
                [b for b in at.button if "Scan Now" in b.label][0].click().run()
                [b for b in at.button if "Sync NSE" in b.label][0].click().run()

                self.assertEqual(list(at.exception), [])
                prov = captured.get("provider")
                self.assertIsInstance(prov, BrokerMarketAdapter)
                self.assertIsInstance(prov.primary, up_mod.UpstoxProvider)
                self.assertEqual(prov.open_fallback.provider_id, "yahoo")
                self.assertTrue(any("Upstox FUT OI @ 11:15:00" in s.value for s in at.success))
                self.assertTrue(any("Yahoo fallback for 1 unmapped symbol" in w.value for w in at.warning))
                self.assertEqual(mock_up_univ.call_count, 1)
                self.assertEqual(mock_up_hol.call_count, 1)
                self.assertEqual(list(at.session_state.universe_symbols), ["RELIANCE.NS", "TCS.NS"])
                self.assertIn("Upstox API v3 Live", at.session_state.universe_source)

                # Switching away from Upstox must immediately stop this session's Upstox WS stream
                # without touching another session's token stream
                s_user = us_mod.UpstoxMarketStream("TOK_UPSTOX", {"NSE_EQ|1": "RELIANCE.NS"})
                s_other = us_mod.UpstoxMarketStream("TOK_OTHER_USER", {"NSE_EQ|1": "RELIANCE.NS"})
                s_user._started = True
                s_user._connected = True
                s_other._started = True
                s_other._connected = True
                with us_mod._STREAM_LOCK:
                    us_mod._ACTIVE_STREAMS[us_mod._token_fingerprint("TOK_UPSTOX")] = s_user
                    us_mod._ACTIVE_STREAMS[us_mod._token_fingerprint("TOK_OTHER_USER")] = s_other

                [c for c in at.segmented_control if c.label == "Data Source"][0].set_value("5paisa Xstream").run()
                self.assertEqual(list(at.exception), [])
                self.assertIsNone(us_mod.get_upstox_stream_status("TOK_UPSTOX"))
                self.assertIsNotNone(us_mod.get_upstox_stream_status("TOK_OTHER_USER"))

                # Switching away from 5paisa must immediately stop this session's 5paisa WS stream
                at.session_state.fivepaisa_access_token = "TOK_FIVEPAISA"
                at.session_state.fivepaisa_client_code = "50011110"
                fp_user = fs_mod.FivePaisaMarketStream("TOK_FIVEPAISA", "50011110", {"2885": "RELIANCE.NS"})
                fp_other = fs_mod.FivePaisaMarketStream("TOK_FP_OTHER", "50099999", {"2885": "RELIANCE.NS"})
                fp_user._started = True
                fp_user._connected = True
                fp_other._started = True
                fp_other._connected = True
                with fs_mod._STREAM_LOCK:
                    fs_mod._ACTIVE_STREAMS[fs_mod.secret_fingerprint("50011110", "TOK_FIVEPAISA")] = fp_user
                    fs_mod._ACTIVE_STREAMS[fs_mod.secret_fingerprint("50099999", "TOK_FP_OTHER")] = fp_other

                [c for c in at.segmented_control if c.label == "Data Source"][0].set_value("Yahoo Finance").run()
                self.assertEqual(list(at.exception), [])
                self.assertIsNone(fs_mod.get_fivepaisa_stream_status("TOK_FIVEPAISA", "50011110"))
                self.assertIsNotNone(fs_mod.get_fivepaisa_stream_status("TOK_FP_OTHER", "50099999"))

    def test_wss_preopen_fut_subscription_race_and_fut_ticks_gate(self):
        # 1. Pre-open race: ensure_instruments registers FUT keys BEFORE _on_open() fires ->
        #    _on_open() MUST subscribe pending FUT keys rather than losing them
        today_dt = h.IST.localize(datetime(2026, 11, 30, 11, 50))
        dec_ms = int(h.IST.localize(datetime(2026, 12, 29, 23, 59)).timestamp() * 1000)
        fut_map = {"RELIANCE": [{"key": "NSE_FO|REL_DEC", "expiry": dec_ms, "lot_size": 500}]}

        fake_streamer = MagicMock()
        fake_streamer.instrumentKeys = ["NSE_EQ|INE002"]
        stream = us_mod.UpstoxMarketStream("tok_race", {"NSE_EQ|INE002": "RELIANCE.NS"})
        stream._started = True
        stream._connected = False
        stream._streamer = fake_streamer
        with us_mod._STREAM_LOCK:
            us_mod._ACTIVE_STREAMS[us_mod._token_fingerprint("tok_race")] = stream

        # Concurrent OI call seeds FUT keys BEFORE WS opens
        stream.ensure_instruments({}, fut_key_to_sym={"NSE_FO|REL_DEC": "RELIANCE"})
        self.assertEqual(fake_streamer.subscribe.call_count, 0)

        # Now WebSocket opens -> _on_open() detects pending FUT key & subscribes it immediately!
        stream._on_open()
        fake_streamer.subscribe.assert_called_once_with(["NSE_FO|REL_DEC"], "full")
        self.assertIn("NSE_FO|REL_DEC", stream._subscribed_keys)

        # Seed REST previous_oi -> with fut_ticks == 0, fetch_oi_snapshot does NOT falsely claim WSS;
        # it stays on REST until an actual live FUT WS tick increments fut_ticks!
        stream.seed_fut_oi_snapshots([{"key": "NSE_FO|REL_DEC", "oi": 1000000.0, "oi_prev": 900000.0, "ts_sec": int(today_dt.timestamp())}], seed_date=today_dt.date())
        up_prov = up_mod.UpstoxProvider("tok_race", use_live_ws=True, eq_map={"RELIANCE": "NSE_EQ|INE002"}, fut_map=fut_map)
        v3_rest_snaps = [{"key": "NSE_FO|REL_DEC", "oi": 1050000.0, "oi_prev": 900000.0, "ts_sec": int(today_dt.timestamp()) + 10}]

        class _FakeDt(datetime):
            @classmethod
            def now(cls, tz=None):
                return today_dt

        with (
            patch.object(up_mod, "datetime", _FakeDt),
            patch.object(up_mod, "is_market_open", return_value=True),
            patch.object(up_prov, "_fetch_fut_oi_v3_sync", return_value=(v3_rest_snaps, True)) as mock_v3,
        ):
            r_no_fut_ticks = up_prov.fetch_oi_snapshot(["RELIANCE.NS"])
            self.assertEqual(mock_v3.call_count, 1)
            self.assertEqual(r_no_fut_ticks["source_label"], "Upstox FUT OI")
            self.assertEqual(r_no_fut_ticks["by_symbol"]["RELIANCE"]["oi"], 1050000.0)

            # Live FUT tick arrives -> fut_ticks becomes 1 -> switches immediately to 0-REST WSS OI!
            ts_live_ms = str(int((today_dt.timestamp() + 20) * 1000))
            stream._on_message(
                {
                    "currentTs": ts_live_ms,
                    "feeds": {
                        "NSE_FO|REL_DEC": {
                            "fullFeed": {"marketFF": {"ltpc": {"ltp": 1560.0, "ltt": ts_live_ms}, "oi": "1200000"}}
                        }
                    },
                }
            )
            self.assertEqual(stream.get_status()["fut_ticks"], 1)
            r_ws_live = up_prov.fetch_oi_snapshot(["RELIANCE.NS"])
            self.assertEqual(mock_v3.call_count, 1)  # zero extra REST call
            self.assertEqual(r_ws_live["source_label"], "Upstox FUT OI (WSS)")
            self.assertEqual(r_ws_live["by_symbol"]["RELIANCE"]["oi"], 1200000.0)
            self.assertEqual(r_ws_live["by_symbol"]["RELIANCE"]["oi_chg"], 300000.0)

    def test_banner_surfaces_yahoo_open_api_fallback_and_delayed_stream_oi_seed(self):
        import pandas as pd
        from streamlit.testing.v1 import AppTest

        # 1. Status banner distinguishes full Yahoo Open API fallback vs pure Upstox REST
        fb_df = pd.DataFrame(
            [
                {
                    "Symbol": "RELIANCE",
                    "LTP": 1545.0,
                    "Vol_Today": 50000,
                    "Vol_Prev_Same_Time": 20000,
                    "Ratio": 2.5,
                    "Vol_Burst_15m": 1.8,
                    "Pct_Change": 2.1,
                    "From_Open_Pct": 1.4,
                    "VWAP_Dist_Pct": 0.8,
                    "Range_Pos_Pct": 88.0,
                    "Last_Bar_Time": "11:15",
                    "Gap_Pct": 0.4,
                    "VWAP": 1532.0,
                    "Prev_Close": 1513.0,
                    "Day_Open": 1520.0,
                    "Day_High": 1550.0,
                    "Day_Low": 1515.0,
                    "Range_Pct": 2.3,
                    "Vol_Diff": 30000,
                    "Prev_Full_Vol": 90000,
                    "Turnover_Cr": 7.72,
                }
            ]
        )
        fb_df.attrs["provider_meta"] = {
            "provider": "upstox",
            "mode": "rest_fallback",
            "fallback_provider": "yahoo",
            "fallback_symbols": 1,
            "fallback_reason": "Fell back to Open API (Yahoo) for 1 symbol(s).",
        }
        fb_df.attrs["session_meta"] = {"is_replay": False}

        app_path = os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), "app.py")
        at = AppTest.from_file(app_path, default_timeout=15)
        with (
            patch.object(universe, "get_fno_universe", return_value=(["RELIANCE.NS"], "Mock")),
            patch.object(scanner, "run_scan", return_value=fb_df),
        ):
            at.run()
            [c for c in at.segmented_control if c.label == "Data Source"][0].set_value("Upstox v3").run()
            [t for t in at.text_input if t.label == "Upstox Access Token (Daily)"][0].set_value("TOK_FB").run()
            [b for b in at.button if "Scan Now" in b.label][0].click().run()

        self.assertEqual(list(at.exception), [])
        self.assertTrue(any("Upstox → Yahoo Open API" in s.value for s in at.success))
        self.assertFalse(any("Upstox REST" in s.value for s in at.success))

        # 2. Scan #1 REST OI finishes BEFORE stream exists -> Scan #2 inside TTL backfills oi_prev onto
        #    live stream so WSS FUT OI activates immediately instead of waiting for TTL expiry
        today_dt = h.IST.localize(datetime(2026, 11, 30, 11, 30))
        dec_ms = int(h.IST.localize(datetime(2026, 12, 29, 23, 59)).timestamp() * 1000)
        fut_map = {"RELIANCE": [{"key": "NSE_FO|REL_DEC", "expiry": dec_ms, "lot_size": 500}]}
        up_prov = up_mod.UpstoxProvider("tok_delay", use_live_ws=True, eq_map={"RELIANCE": "NSE_EQ|1"}, fut_map=fut_map)
        rest_snaps = [{"key": "NSE_FO|REL_DEC", "oi": 1000000.0, "oi_prev": 850000.0, "ts_sec": int(today_dt.timestamp())}]

        class _FakeDt(datetime):
            @classmethod
            def now(cls, tz=None):
                return today_dt

        with (
            patch.object(up_mod, "datetime", _FakeDt),
            patch.object(up_mod, "is_market_open", return_value=True),
            patch.object(up_prov, "_fetch_fut_oi_v3_sync", return_value=(rest_snaps, True)) as mock_v3,
        ):
            # Stream does not exist yet on Scan #1
            s1 = up_prov.fetch_oi_snapshot(["RELIANCE.NS"])
            self.assertEqual(s1["source_label"], "Upstox FUT OI")
            self.assertEqual(mock_v3.call_count, 1)

            # Now stream starts and receives a live FUT WS tick WITHOUT prior seed
            late_stream = us_mod.UpstoxMarketStream("tok_delay", {"NSE_EQ|1": "RELIANCE.NS"})
            late_stream._started = True
            late_stream._connected = True
            with us_mod._STREAM_LOCK:
                us_mod._ACTIVE_STREAMS[us_mod._token_fingerprint("tok_delay")] = late_stream

            ts_live_ms = str(int((today_dt.timestamp() + 5) * 1000))
            late_stream.ensure_instruments({}, fut_key_to_sym={"NSE_FO|REL_DEC": "RELIANCE"})
            late_stream._on_message(
                {
                    "currentTs": ts_live_ms,
                    "feeds": {
                        "NSE_FO|REL_DEC": {
                            "fullFeed": {"marketFF": {"ltpc": {"ltp": 1560.0, "ltt": ts_live_ms}, "oi": "1100000"}}
                        }
                    },
                }
            )
            self.assertEqual(late_stream.get_status()["fut_ticks"], 1)

            # Scan #2 inside TTL must backfill oi_prev=850000 onto late_stream without overwriting WS oi=1100000
            s2 = up_prov.fetch_oi_snapshot(["RELIANCE.NS"])
            self.assertEqual(mock_v3.call_count, 1)
            self.assertEqual(s2["source_label"], "Upstox FUT OI (WSS)")
            self.assertEqual(s2["by_symbol"]["RELIANCE"]["oi"], 1100000.0)
            self.assertEqual(s2["by_symbol"]["RELIANCE"]["oi_prev"], 850000.0)
            self.assertEqual(s2["by_symbol"]["RELIANCE"]["oi_chg"], 250000.0)

    def test_fivepaisa_oi_baseline_skips_weekend_holiday_and_saves_trading_close(self):
        sat_dt = h.IST.localize(datetime(2026, 11, 28, 16, 0))
        hol_dt = h.IST.localize(datetime(2026, 12, 25, 16, 0))
        mon_close_dt = h.IST.localize(datetime(2026, 11, 30, 15, 40))
        with patch.object(fp_mod, "get_holidays", return_value={date(2026, 12, 25)}):
            with patch.object(fp_mod, "is_market_open", return_value=False):
                self.assertFalse(fp_mod._should_save_closing_oi_baseline(sat_dt, sat_dt.date()))
                self.assertFalse(fp_mod._should_save_closing_oi_baseline(hol_dt, hol_dt.date()))
                self.assertTrue(fp_mod._should_save_closing_oi_baseline(mon_close_dt, mon_close_dt.date()))

        with tempfile.TemporaryDirectory() as tmpdir:
            baseline_file = Path(tmpdir) / "fivepaisa_fut_oi_baselines.json"
            fo_map = {"RELIANCE": [{"code": "59097", "expiry": "2026-12-29", "lot_size": 500}]}
            fp_prov = fp_mod.FivePaisaProvider(
                "tok_fp_wknd", client_code="50011110", use_live_ws=False, eq_map={"RELIANCE": "2885"}, user_key="UKEY", fo_map=fo_map
            )
            mf_payload = {
                "head": {"status": 0},
                "body": {
                    "Status": 0,
                    "Data": [{"ExchType": "D", "ScripCode": 59097, "OpenInterest": 950000, "LastTradedTime": f"/Date({int(sat_dt.timestamp()*1000)})/"}],
                },
            }

            class _SatDt(datetime):
                @classmethod
                def now(cls, tz=None):
                    return sat_dt

            with (
                patch.object(fp_mod, "FIVEPAISA_FUT_OI_BASELINE_FILE", baseline_file),
                patch.object(fp_mod, "datetime", _SatDt),
                patch.object(fp_mod, "get_previous_trading_day", return_value=date(2026, 11, 27)),
                patch.object(fp_mod, "is_market_open", return_value=False),
                patch.object(fp_mod, "get_holidays", return_value={date(2026, 12, 25)}),
                patch.object(fp_prov, "_fetch_fut_oi_feed_sync", return_value=fp_mod._parse_fivepaisa_fut_oi_feed(mf_payload, {"59097": "RELIANCE"})),
            ):
                fp_prov.fetch_oi_snapshot(["RELIANCE.NS"])
            self.assertFalse(baseline_file.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
