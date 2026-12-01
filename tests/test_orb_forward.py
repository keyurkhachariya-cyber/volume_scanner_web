from datetime import date, datetime, time
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import core.orb_backtest as ob
import core.orb_data as od
import core.orb_forward as ofwd
import core.universe as universe
from core.utils import IST, localize_ist
from providers.common.stream_base import BaseMarketStream
import providers.upstox.stream as us_mod


def _build_session_bars(
    session_date: date,
    price_overrides: dict[tuple[int, int], tuple[float, float, float, float]],
    base_price: float = 25000.0,
) -> pd.DataFrame:
    rows = []
    for m in range(9 * 60 + 15, 15 * 60 + 30):
        hh, mm = divmod(m, 60)
        dt = localize_ist(datetime.combine(session_date, time(hh, mm)))
        o, h, l, c = price_overrides.get(
            (hh, mm),
            (base_price, base_price + 5.0, base_price - 5.0, base_price),
        )
        rows.append(
            {
                "ts_sec": int(dt.timestamp()),
                "date": session_date,
                "minute_of_day": m,
                "open": float(o),
                "high": float(h),
                "low": float(l),
                "close": float(c),
                "volume": 0.0,
            }
        )
    return pd.DataFrame(rows)


class _DummyResp:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


class OrbForwardTest(unittest.TestCase):
    def test_live_incremental_entry_then_open_then_sl_exit_and_idempotency(self):
        d1 = date(2026, 11, 30)
        # 60m OR > 0.50%: wide bar sets OR [24950 .. 25150] = 200/25000 = 0.80%
        # Breakout Long at 10:40 close 25175 -> SL at 24950
        # Price moves to 25210 at 10:55 (live MTM check), then stops out at 11:20 close 24930
        bars = _build_session_bars(
            d1,
            {
                (9, 15): (25000.0, 25050.0, 24950.0, 25000.0),
                (9, 45): (25020.0, 25150.0, 24980.0, 25040.0),
                (10, 40): (25140.0, 25180.0, 25135.0, 25175.0),
                (10, 55): (25190.0, 25220.0, 25185.0, 25210.0),
                (11, 20): (24960.0, 24965.0, 24925.0, 24930.0),
            },
        )
        recipe = {
            "id": "nifty_60m_bo",
            "label": "NIFTY · 60m Breakout (> 0.50%)",
            "include": True,
            "symbol": od.NIFTY_SYMBOL,
            "is_nifty": True,
            "spec": ob.SetupSpec("60m Breakout", ob.MECH_BREAKOUT, 60, ob.RANGE_GT, 0.5, cutoff_minute=12 * 60),
            "exit_minute": 15 * 60 + 29,
            "sl_mode": ob.SL_OPPOSITE_BOUNDARY,
            "fixed_sl_pct": 0.5,
            "cost_bps": 0.0,
            "allow_directions": ("Long", "Short"),
            "exclude_dtes": (),
        }
        injected = {od.NIFTY_SYMBOL: (bars, {"data_source": "Mock Intraday", "live_ltp": 25210.0})}

        with tempfile.TemporaryDirectory() as tmpdir:
            log_dir = Path(tmpdir)

            # 1. At 10:10 IST -> OR still forming, zero file writes
            r1 = ofwd.evaluate_and_record_forward_session(
                [recipe],
                target_date=d1,
                as_of_ist=localize_ist(datetime(2026, 11, 30, 10, 10, 0)),
                log_dir=log_dir,
                holidays_set=set(),
                bars_by_symbol=injected,
            )
            self.assertEqual(r1["statuses"][0]["State"], "OR_FORMING")
            self.assertEqual(r1["newly_logged_entries"], [])
            self.assertTrue(r1["trades_df"].empty)
            self.assertTrue(r1["events_df"].empty)

            # 2. At 10:40:20 IST -> 10:40 breakout candle is STILL FORMING, must NOT trigger entry yet
            r2 = ofwd.evaluate_and_record_forward_session(
                [recipe],
                target_date=d1,
                as_of_ist=localize_ist(datetime(2026, 11, 30, 10, 40, 20)),
                log_dir=log_dir,
                holidays_set=set(),
                bars_by_symbol=injected,
            )
            self.assertEqual(r2["statuses"][0]["State"], "WAITING_SIGNAL")
            self.assertEqual(r2["newly_logged_entries"], [])
            self.assertTrue(r2["trades_df"].empty)

            # 3. At 10:41:05 IST -> 10:40 candle closed -> immediately log ENTRY & Status=OPEN
            r3 = ofwd.evaluate_and_record_forward_session(
                [recipe],
                target_date=d1,
                as_of_ist=localize_ist(datetime(2026, 11, 30, 10, 41, 5)),
                log_dir=log_dir,
                holidays_set=set(),
                bars_by_symbol={od.NIFTY_SYMBOL: (bars, {"data_source": "Mock Intraday", "live_ltp": 25175.0})},
            )
            self.assertEqual(len(r3["newly_logged_entries"]), 1)
            self.assertEqual(r3["newly_logged_exits"], [])
            self.assertEqual(r3["statuses"][0]["State"], "OPEN")
            tdf = ofwd.load_forward_trades(log_dir)
            edf = ofwd.load_forward_events(log_dir)
            self.assertEqual(len(tdf), 1)
            self.assertEqual(tdf.iloc[0]["Status"], "OPEN")
            self.assertEqual(tdf.iloc[0]["Entry_Time"], "10:40")
            self.assertAlmostEqual(float(tdf.iloc[0]["Entry_Price"]), 25175.0)
            self.assertAlmostEqual(float(tdf.iloc[0]["SL_Level"]), 24950.0)
            self.assertEqual(len(edf), 1)
            self.assertEqual(edf.iloc[0]["Event_Type"], "ENTRY")
            entry_stamp = tdf.iloc[0]["Entry_Logged_At"]
            self.assertIn("10:41:05", entry_stamp)

            # 4. At 10:56:00 IST -> remains OPEN (no premature EOD exit!) & zero duplicate entries
            r4 = ofwd.evaluate_and_record_forward_session(
                [recipe],
                target_date=d1,
                as_of_ist=localize_ist(datetime(2026, 11, 30, 10, 56, 0)),
                log_dir=log_dir,
                holidays_set=set(),
                bars_by_symbol=injected,
            )
            self.assertEqual(r4["statuses"][0]["State"], "OPEN")
            self.assertAlmostEqual(float(r4["statuses"][0]["Points"]), 35.0)  # 25210 - 25175 live MTM
            self.assertEqual(r4["newly_logged_entries"], [])
            self.assertEqual(r4["newly_logged_exits"], [])

            # 5. At 11:20:30 IST -> SL candle still forming -> still OPEN
            r5 = ofwd.evaluate_and_record_forward_session(
                [recipe],
                target_date=d1,
                as_of_ist=localize_ist(datetime(2026, 11, 30, 11, 20, 30)),
                log_dir=log_dir,
                holidays_set=set(),
                bars_by_symbol=injected,
            )
            self.assertEqual(r5["statuses"][0]["State"], "OPEN")

            # 6. At 11:21:05 IST -> 11:20 SL candle closed -> immediately log EXIT & update Status=CLOSED
            r6 = ofwd.evaluate_and_record_forward_session(
                [recipe],
                target_date=d1,
                as_of_ist=localize_ist(datetime(2026, 11, 30, 11, 21, 5)),
                log_dir=log_dir,
                holidays_set=set(),
                bars_by_symbol=injected,
            )
            self.assertEqual(r6["newly_logged_entries"], [])
            self.assertEqual(len(r6["newly_logged_exits"]), 1)
            self.assertEqual(r6["statuses"][0]["State"], "CLOSED")
            tdf2 = ofwd.load_forward_trades(log_dir)
            edf2 = ofwd.load_forward_events(log_dir)
            self.assertEqual(len(tdf2), 1)
            self.assertEqual(tdf2.iloc[0]["Status"], "CLOSED")
            self.assertEqual(tdf2.iloc[0]["Entry_Logged_At"], entry_stamp)
            self.assertIn("11:21:05", tdf2.iloc[0]["Exit_Logged_At"])
            self.assertEqual(tdf2.iloc[0]["Exit_Time"], "11:20")
            self.assertEqual(tdf2.iloc[0]["Exit_Reason"], "Stop Loss")
            self.assertAlmostEqual(float(tdf2.iloc[0]["Net_Points"]), -245.0)
            self.assertEqual(list(edf2["Event_Type"]), ["ENTRY", "EXIT"])

            # 7. At 15:35:00 IST -> still idempotent
            r7 = ofwd.evaluate_and_record_forward_session(
                [recipe],
                target_date=d1,
                as_of_ist=localize_ist(datetime(2026, 11, 30, 15, 35, 0)),
                log_dir=log_dir,
                holidays_set=set(),
                bars_by_symbol=injected,
            )
            self.assertEqual(r7["newly_logged_entries"], [])
            self.assertEqual(r7["newly_logged_exits"], [])
            self.assertEqual(len(ofwd.load_forward_trades(log_dir)), 1)
            self.assertEqual(len(ofwd.load_forward_events(log_dir)), 2)

    def test_retest_and_reversal_substates_plus_eod_parity_with_backtest(self):
        d1 = date(2025, 9, 9)  # 0 DTE Tuesday
        # 5m OR [24995..25005] -> 1st breakout Long @ 09:22, Reversal Short @ 09:28 -> holds or SL before 15:14
        # 30m OR [24980..25020] (0.16% <= 0.5%) -> 1st breakout Long @ 09:50, pullback @ 10:05, 2nd breakout @ 10:25 -> EOD 15:14
        bars = _build_session_bars(
            d1,
            {
                (9, 15): (25000.0, 25005.0, 24995.0, 25000.0),
                (9, 22): (25003.0, 25015.0, 25001.0, 25012.0),  # 5m init Long (stays clear of lower OR boundary)
                (9, 28): (24996.0, 24997.0, 24985.0, 24988.0),  # 5m Reversal SHORT @ 24988
                (9, 35): (25000.0, 25004.0, 24980.0, 25000.0),  # sets 30m low=24980 without breaching 5m SHORT SL (25005)
                (9, 40): (25010.0, 25020.0, 25000.0, 25010.0),  # 30m high = 25020 (0.16%)
                (9, 50): (25015.0, 25035.0, 25010.0, 25030.0),  # 30m 1st breakout Long @ 09:50
                **{(m // 60, m % 60): (25025.0, 25032.0, 25022.0, 25028.0) for m in range(9 * 60 + 51, 10 * 60 + 5)},
                (10, 5): (25012.0, 25015.0, 24995.0, 25000.0),  # pullback inside [24980..25020]
                **{(m // 60, m % 60): (25010.0, 25018.0, 25005.0, 25012.0) for m in range(10 * 60 + 6, 10 * 60 + 25)},
                (10, 25): (25015.0, 25045.0, 25010.0, 25040.0), # 30m Retest LONG @ 10:25
                (15, 14): (24952.0, 24955.0, 24945.0, 24950.0), # EOD close 24950 at 15:14
            },
        )
        recipes = ofwd.default_nifty_forward_recipes()
        injected = {od.NIFTY_SYMBOL: (bars, {"data_source": "Mock", "live_ltp": 25000.0})}

        with tempfile.TemporaryDirectory() as tmpdir:
            log_dir = Path(tmpdir)

            # At 09:24 -> 5m Reversal sees initial Long @ 09:22 waiting reversal
            s_924 = ofwd.evaluate_and_record_forward_session(
                recipes,
                target_date=d1,
                as_of_ist=localize_ist(datetime(2025, 9, 9, 9, 24, 0)),
                log_dir=log_dir,
                holidays_set=set(),
                bars_by_symbol=injected,
            )
            by_id_924 = {r["Setup"]: r for r in s_924["statuses"]}
            self.assertEqual(by_id_924["5m Reversal"]["State"], "WAITING_SIGNAL")
            self.assertIn("Initial Long breakout @ 09:22", by_id_924["5m Reversal"]["Detail"])

            # At 09:52 -> 30m Retest sees 1st breakout @ 09:50 waiting pullback
            s_952 = ofwd.evaluate_and_record_forward_session(
                recipes,
                target_date=d1,
                as_of_ist=localize_ist(datetime(2025, 9, 9, 9, 52, 0)),
                log_dir=log_dir,
                holidays_set=set(),
                bars_by_symbol=injected,
            )
            by_id_952 = {r["Setup"]: r for r in s_952["statuses"]}
            self.assertEqual(by_id_952["5m Reversal"]["State"], "CLOSED")  # 5m Reversal SL (>25015) hit @ 09:50 (25030)!
            self.assertEqual(by_id_952["30m Retest"]["State"], "WAITING_SIGNAL")
            self.assertIn("Waiting pullback", by_id_952["30m Retest"]["Detail"])

            # At 10:06 -> 30m Retest confirms pullback @ 10:05
            s_1006 = ofwd.evaluate_and_record_forward_session(
                recipes,
                target_date=d1,
                as_of_ist=localize_ist(datetime(2025, 9, 9, 10, 6, 0)),
                log_dir=log_dir,
                holidays_set=set(),
                bars_by_symbol=injected,
            )
            by_id_1006 = {r["Setup"]: r for r in s_1006["statuses"]}
            self.assertIn("Pullback confirmed", by_id_1006["30m Retest"]["Detail"])

            # At 15:30 -> 30m Retest entered @ 10:25 and exited EOD @ 15:29
            s_eod = ofwd.evaluate_and_record_forward_session(
                recipes,
                target_date=d1,
                as_of_ist=localize_ist(datetime(2025, 9, 9, 15, 30, 0)),
                log_dir=log_dir,
                holidays_set=set(),
                bars_by_symbol=injected,
            )
            fwd_trades = s_eod["trades_df"].sort_values("Entry_Time").reset_index(drop=True)
            bt_trades, _ = ob.run_orb_backtest(bars, ob.OrbConfig(cost_bps_roundtrip=0.0), holidays_set=set())
            bt_trades = bt_trades.sort_values("Entry_Time").reset_index(drop=True)

            self.assertEqual(len(fwd_trades), len(bt_trades))
            for col in ("Setup", "Direction", "Entry_Time", "Entry_Price", "SL_Level", "Exit_Time", "Exit_Price", "Exit_Reason", "Net_Points", "Net_Pct"):
                for i in range(len(bt_trades)):
                    self.assertEqual(fwd_trades.loc[i, col], bt_trades.loc[i, col], f"Mismatch in {col} row {i}")

    def test_fetch_intraday_1m_upstox_primary_and_yahoo_fallback(self):
        d_today = datetime.now(IST).date()
        ts_open = int(localize_ist(datetime.combine(d_today, time(9, 15))).timestamp())
        upstox_payload = {
            "status": "success",
            "data": {
                "candles": [
                    [datetime.fromtimestamp(ts_open, IST).isoformat(), 25500.0, 25520.0, 25490.0, 25510.0, 0, 0]
                ]
            },
        }
        dummy_stream = BaseMarketStream({od.NIFTY_INSTRUMENT_KEY: od.NIFTY_SYMBOL})
        dummy_stream._quotes_by_sym[od.NIFTY_SYMBOL] = {
            "feed_date": d_today,
            "ltp": 25555.0,
            "last_ts_sec": ts_open + 30,
        }

        with (
            patch("core.orb_forward.requests.get", return_value=_DummyResp(200, upstox_payload)),
            patch("core.orb_forward.get_active_upstox_stream", return_value=dummy_stream),
        ):
            df_u, meta_u = ofwd.fetch_intraday_1m_bars(od.NIFTY_SYMBOL, target_date=d_today, access_token="valid_tok")
        self.assertEqual(len(df_u), 1)
        self.assertEqual(meta_u["data_source"], "Upstox v3 Intraday")
        self.assertAlmostEqual(float(meta_u["live_ltp"]), 25555.0)

        # Upstox 401 -> clean fallback to Yahoo Open API
        y_df = _build_session_bars(d_today, {}, base_price=25600.0)
        y_bundle = {
            "ts_sec": y_df["ts_sec"].to_numpy(),
            "open": y_df["open"].to_numpy(),
            "high": y_df["high"].to_numpy(),
            "low": y_df["low"].to_numpy(),
            "close": y_df["close"].to_numpy(),
            "volume": y_df["volume"].to_numpy(),
        }
        with (
            patch("core.orb_forward.requests.get", return_value=_DummyResp(401, {})),
            patch("core.orb_forward.YahooProvider.fetch_bars", return_value=({"^NSEI": y_bundle}, set())),
        ):
            df_fb, meta_fb = ofwd.fetch_intraday_1m_bars(od.NIFTY_SYMBOL, target_date=d_today, access_token="expired_tok")
        self.assertEqual(len(df_fb), len(y_df))
        self.assertEqual(meta_fb["data_source"], "Upstox → Yahoo Open API")
        self.assertIn("401", meta_fb["fallback_reason"])

    def test_config_persistence_import_clear_and_cli(self):
        d1 = date(2026, 11, 26)
        bars = _build_session_bars(
            d1,
            {
                (9, 15): (25000.0, 25160.0, 25000.0, 25080.0),
                (10, 20): (25150.0, 25190.0, 25145.0, 25180.0),
                (15, 29): (25220.0, 25230.0, 25210.0, 25225.0),
            },
        )
        recipes = [ofwd.default_nifty_forward_recipes()[0]]
        with tempfile.TemporaryDirectory() as tmpdir:
            log_dir = Path(tmpdir)
            ofwd.save_forward_config(recipes, log_dir=log_dir)
            loaded = ofwd.load_forward_config(log_dir=log_dir)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded[0]["label"], recipes[0]["label"])

            with patch.object(
                ofwd,
                "fetch_intraday_1m_bars",
                return_value=(bars, {"data_source": "Yahoo Finance (Open API)", "live_ltp": 25225.0}),
            ):
                rc = ofwd.main(["--date", d1.isoformat(), "--log-dir", str(log_dir)])
            self.assertEqual(rc, 0)
            t_bytes = (log_dir / ofwd.TRADES_FILENAME).read_bytes()
            e_bytes = (log_dir / ofwd.EVENTS_FILENAME).read_bytes()
            self.assertEqual(len(ofwd.load_forward_trades(log_dir)), 1)
            self.assertEqual(len(ofwd.load_forward_events(log_dir)), 2)

            # Clear date & re-import backup bytes cleanly
            ofwd.clear_forward_logs(log_dir=log_dir, date_filter=d1)
            self.assertTrue(ofwd.load_forward_trades(log_dir).empty)
            n_t, n_e = ofwd.import_forward_logs(trades_bytes=t_bytes, events_bytes=e_bytes, log_dir=log_dir)
            self.assertEqual((n_t, n_e), (1, 2))
            ofwd.clear_forward_logs(log_dir=log_dir)
            self.assertFalse((log_dir / ofwd.TRADES_FILENAME).exists())

    def test_forward_test_workspace_mode_in_apptest(self):
        today_ist = datetime.now(IST).date()
        bars = _build_session_bars(
            today_ist,
            {
                (9, 15): (25000.0, 25160.0, 25000.0, 25090.0),
                (10, 25): (25150.0, 25190.0, 25145.0, 25180.0),
                (15, 14): (25220.0, 25225.0, 25210.0, 25215.0),
            },
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            at = AppTest.from_file("app_pages/orb_backtest.py", default_timeout=25)
            at.session_state["_orb_fwd_log_dir"] = tmpdir
            at.session_state["_orb_fwd_bars_override"] = {
                od.NIFTY_SYMBOL: (bars, {"data_source": "Yahoo Finance (Open API)", "live_ltp": 25215.0})
            }
            at.session_state["_orb_fwd_as_of_override"] = localize_ist(datetime.combine(today_ist, time(10, 30)))

            with (
                patch.object(universe, "get_fno_universe", return_value=(["RELIANCE.NS"], "Mock")),
                patch.object(od, "fetch_upstox_1m_range", return_value=(od.empty_ohlcv_df(), 0, None)),
            ):
                at.run()
                self.assertEqual(list(at.exception), [])
                mode_ctrl = [c for c in at.button_group if getattr(c, "key", "") == "orb_workspace_mode"][0]
                mode_ctrl.set_value("Forward Test (Paper)").run()
                self.assertEqual(list(at.exception), [])

                # Entry documented immediately to CSV + JSONL signal log with Status=OPEN
                t_file = Path(tmpdir) / ofwd.TRADES_FILENAME
                e_file = Path(tmpdir) / ofwd.EVENTS_FILENAME
                s_file = Path(tmpdir) / ofwd.SIGNALS_FILENAME
                self.assertTrue(t_file.exists())
                self.assertTrue(e_file.exists())
                self.assertTrue(s_file.exists())
                tdf = pd.read_csv(t_file)
                self.assertEqual(tdf.iloc[0]["Status"], "OPEN")
                self.assertEqual(tdf.iloc[0]["Entry_Time"], "10:25")

                # Advance simulated clock past 15:14 EOD -> Exit logged to file automatically on Check Now
                at.session_state["_orb_fwd_as_of_override"] = localize_ist(datetime.combine(today_ist, time(15, 16)))
                at.button(key="orb_fwd_check_now").click().run()
                self.assertEqual(list(at.exception), [])
                tdf2 = pd.read_csv(t_file)
                edf2 = pd.read_csv(e_file)
                self.assertEqual(tdf2.iloc[0]["Status"], "CLOSED")
                self.assertEqual(tdf2.iloc[0]["Exit_Time"], "15:14")
                self.assertEqual(tdf2.iloc[0]["Exit_Reason"], "EOD Close")
                self.assertEqual(list(edf2["Event_Type"]), ["ENTRY", "EXIT"])

    def test_live_wss_1m_ohlc_stream_seed_indexff_ltpc_and_reconnect_gap(self):
        with ofwd._SEED_COOLDOWN_LOCK:
            ofwd._SEED_COOLDOWN_UNTIL.clear()

        d_mon = date(2026, 11, 30)  # weekday
        open_sec = int(localize_ist(datetime.combine(d_mon, time(9, 15))).timestamp())
        stream = us_mod.UpstoxMarketStream("tok_ws", {od.NIFTY_INSTRUMENT_KEY: od.NIFTY_SYMBOL})
        stream._connected = True
        stream._connect_seq = 1

        # 1. Seed 09:15 bar via REST, verifying Scanner's needs_intraday_seed() stays True!
        payload_init = {
            "status": "success",
            "data": {
                "candles": [
                    [datetime.fromtimestamp(open_sec, IST).isoformat(), 25000.0, 25140.0, 24990.0, 25050.0, 0, 0]
                ]
            },
        }
        # Ingest live IndexFullFeed I1 09:16 bar (volume=None) + LTPC tick at 09:17
        t_916 = open_sec + 60
        t_917 = open_sec + 120
        stream._on_message(
            {
                "currentTs": str(t_916 * 1000),
                "feeds": {
                    od.NIFTY_INSTRUMENT_KEY: {
                        "fullFeed": {
                            "indexFF": {
                                "ltpc": {"ltp": 25085.0, "ltt": str(t_916 * 1000)},
                                "marketOHLC": {
                                    "ohlc": [
                                        {"interval": "1d", "open": 25000.0, "high": 25140.0, "low": 24990.0, "ts": str(open_sec * 1000)},
                                        {"interval": "I1", "open": 25050.0, "high": 25095.0, "low": 25040.0, "close": 25085.0, "ts": str(t_916 * 1000)},
                                    ]
                                },
                            }
                        }
                    }
                },
            }
        )
        stream._on_message(
            {
                "currentTs": str((t_917 + 15) * 1000),
                "feeds": {
                    od.NIFTY_INSTRUMENT_KEY: {
                        "ltpc": {"ltp": 25120.0, "ltt": str((t_917 + 15) * 1000)}
                    }
                },
            }
        )
        stream._on_message(
            {
                "currentTs": str((t_917 + 30) * 1000),
                "feeds": {
                    od.NIFTY_INSTRUMENT_KEY: {
                        "ltpc": {"ltp": 25110.0, "ltt": str((t_917 + 30) * 1000)}
                    }
                },
            }
        )

        with (
            patch("core.orb_forward.is_wss_active_window", return_value=True),
            patch("core.orb_forward.get_or_start_upstox_stream", return_value=stream),
            patch("core.orb_forward.requests.get", return_value=_DummyResp(200, payload_init)) as mock_rest,
        ):
            df1, meta1 = ofwd.fetch_intraday_1m_bars(
                od.NIFTY_SYMBOL,
                target_date=d_mon,
                access_token="tok_ws",
                use_live_ws=True,
                now_ist=localize_ist(datetime(2026, 11, 30, 9, 17, 35)),
            )
            self.assertEqual(mock_rest.call_count, 1)
            self.assertTrue(stream.needs_intraday_seed(d_mon))  # Scanner's bulk seed NOT shadowed!
            self.assertFalse(stream.needs_symbol_ohlc_seed(d_mon, od.NIFTY_SYMBOL))
            self.assertEqual(meta1["data_source"], "Upstox v3 WSS")
            self.assertTrue(meta1["ws_connected"])
            self.assertAlmostEqual(float(meta1["live_ltp"]), 25110.0)
            self.assertEqual(list(df1["minute_of_day"]), [9 * 60 + 15, 9 * 60 + 16, 9 * 60 + 17])
            self.assertAlmostEqual(float(df1.iloc[1]["high"]), 25095.0)
            self.assertAlmostEqual(float(df1.iloc[2]["high"]), 25120.0)
            self.assertAlmostEqual(float(df1.iloc[2]["close"]), 25110.0)

            # Second poll on same WS connection uses pure RAM -> ZERO additional REST calls!
            df2, meta2 = ofwd.fetch_intraday_1m_bars(
                od.NIFTY_SYMBOL,
                target_date=d_mon,
                access_token="tok_ws",
                use_live_ws=True,
                now_ist=localize_ist(datetime(2026, 11, 30, 9, 17, 45)),
            )
            self.assertEqual(mock_rest.call_count, 1)
            self.assertEqual(len(df2), 3)
            self.assertEqual(meta2["data_source"], "Upstox v3 WSS")

            # Simulated reconnect (_on_open increments _connect_seq) triggers 1 backfill REST call for missed 09:18 bar
            stream._on_open()
            t_918 = open_sec + 180
            payload_reconn = {
                "status": "success",
                "data": {
                    "candles": [
                        [datetime.fromtimestamp(open_sec, IST).isoformat(), 25000.0, 25140.0, 24990.0, 25050.0, 0, 0],
                        [datetime.fromtimestamp(t_918, IST).isoformat(), 25110.0, 25165.0, 25105.0, 25160.0, 0, 0],
                    ]
                },
            }
            mock_rest.return_value = _DummyResp(200, payload_reconn)
            df3, _ = ofwd.fetch_intraday_1m_bars(
                od.NIFTY_SYMBOL,
                target_date=d_mon,
                access_token="tok_ws",
                use_live_ws=True,
                now_ist=localize_ist(datetime(2026, 11, 30, 9, 19, 5)),
            )
            self.assertEqual(mock_rest.call_count, 2)
            self.assertEqual(len(df3), 4)
            self.assertAlmostEqual(float(df3.iloc[3]["close"]), 25160.0)

        # Blocked WS (e.g. 403) falls back cleanly to Intraday REST
        stream._blocked_until = float("inf")
        with (
            patch("core.orb_forward.is_wss_active_window", return_value=True),
            patch("core.orb_forward.get_or_start_upstox_stream", return_value=stream),
            patch("core.orb_forward.requests.get", return_value=_DummyResp(200, payload_init)),
        ):
            df_fb, meta_fb = ofwd.fetch_intraday_1m_bars(
                od.NIFTY_SYMBOL,
                target_date=d_mon,
                access_token="tok_ws",
                use_live_ws=True,
                now_ist=localize_ist(datetime(2026, 11, 30, 9, 20, 0)),
            )
        self.assertTrue(meta_fb["ws_blocked"])
        self.assertEqual(meta_fb["data_source"], "Upstox v3 Intraday")
        self.assertEqual(len(df_fb), 1)

    def test_orb_kinetic_forward_warnings_dead_states_and_signal_jsonl(self):
        d1 = date(2025, 9, 9)
        recipes = ofwd.default_nifty_forward_recipes()
        self.assertTrue(all(int(r["exit_minute"]) == 15 * 60 + 14 for r in recipes))

        # Construct full session:
        # - 5m OR [25040..25070]: 09:25 engulfs both boundaries -> DEAD for 5m Reversal
        # - 30m OR [25000..25090] (0.359% <= 0.50%): 09:50 breaks UP (>25090), 10:00 breaks DOWN (<25000) directly -> DEAD for 30m Retest
        # - 60m OR [24985..25150] (0.659% > 0.50%): 10:30 opens inside OR (25120) & closes 25205 (+55 pts >= 50) ->
        #   waits next bar open -> enters at 10:31 open (25210) with HIGH_SLIPPAGE_WARNING ->
        #   holds until 15:14 where 15:14 bar ALSO breaches SL (<24985) -> exits via EOD Close at 15:14!
        bars_full = _build_session_bars(
            d1,
            {
                (9, 15): (25050.0, 25070.0, 25040.0, 25060.0),
                (9, 25): (25055.0, 25085.0, 25000.0, 25082.0),  # engulfs 5m OR + sets 30m low=25000
                (9, 40): (25070.0, 25090.0, 25050.0, 25060.0),  # 30m OR [25000..25090]
                (9, 50): (25085.0, 25105.0, 25080.0, 25100.0),  # 30m 1st breakout UP
                **{(m // 60, m % 60): (25098.0, 25105.0, 25092.0, 25100.0) for m in range(9 * 60 + 51, 10 * 60)},
                (10, 0): (25010.0, 25012.0, 24985.0, 24990.0),  # 30m opposite-boundary cross -> DEAD; sets 60m low=24985
                (10, 5): (25020.0, 25060.0, 25015.0, 25050.0),  # pullback inside (ignored)
                (10, 10): (25100.0, 25150.0, 25080.0, 25090.0), # sets 60m OR [24985..25150] = 0.659% (>0.50%)
                (10, 20): (25085.0, 25110.0, 25080.0, 25105.0), # 2nd 30m breakout (ignored since DEAD)
                (10, 30): (25120.0, 25210.0, 25115.0, 25205.0), # 60m gap-over breakout (+55 pts >= 50)
                (10, 31): (25210.0, 25220.0, 25200.0, 25205.0), # next bar open executes @ 25210
                (15, 14): (24980.0, 24985.0, 24965.0, 24970.0), # simultaneous SL breach & 15:14 square-off
            },
            base_price=25060.0,
        )
        bars_upto_1030 = bars_full[bars_full["minute_of_day"] <= (10 * 60 + 30)].copy()

        with tempfile.TemporaryDirectory() as tmpdir:
            log_dir = Path(tmpdir)

            # 1. At 10:31:20 BEFORE 10:31 bar arrives -> 5m & 30m are DEAD, 60m awaits next bar open with Warning
            r_wait = ofwd.evaluate_and_record_forward_session(
                recipes,
                target_date=d1,
                as_of_ist=localize_ist(datetime(2025, 9, 9, 10, 31, 20)),
                log_dir=log_dir,
                holidays_set=set(),
                bars_by_symbol={od.NIFTY_SYMBOL: (bars_upto_1030, {"data_source": "Mock", "live_ltp": 25205.0})},
            )
            by_setup_w = {s["Setup"]: s for s in r_wait["statuses"]}
            self.assertEqual(by_setup_w["5m Reversal"]["State"], "DEAD")
            self.assertEqual(by_setup_w["30m Retest"]["State"], "DEAD")
            self.assertEqual(by_setup_w["60m Breakout"]["State"], "WAITING_SIGNAL")
            self.assertEqual(by_setup_w["60m Breakout"]["Warning"], "HIGH_SLIPPAGE_WARNING")
            self.assertIn("awaiting next bar open", by_setup_w["60m Breakout"]["Detail"])
            self.assertEqual(r_wait["newly_logged_entries"], [])
            self.assertEqual(ofwd.load_forward_signals(log_dir), [])

            # 2. At 10:31:25 once 10:31 forming bar arrives -> executes on 10:31 open (25210.0) & writes orb_forward_signals.jsonl
            r_ent = ofwd.evaluate_and_record_forward_session(
                recipes,
                target_date=d1,
                as_of_ist=localize_ist(datetime(2025, 9, 9, 10, 31, 25)),
                log_dir=log_dir,
                holidays_set=set(),
                bars_by_symbol={od.NIFTY_SYMBOL: (bars_full, {"data_source": "Mock WS", "live_ltp": 25215.0})},
            )
            self.assertEqual(len(r_ent["newly_logged_entries"]), 1)
            self.assertEqual(r_ent["newly_logged_entries"][0]["Warning"], "HIGH_SLIPPAGE_WARNING")
            by_setup_e = {s["Setup"]: s for s in r_ent["statuses"]}
            self.assertEqual(by_setup_e["60m Breakout"]["State"], "OPEN")
            self.assertEqual(by_setup_e["60m Breakout"]["Entry_Time"], "10:31")
            self.assertAlmostEqual(float(by_setup_e["60m Breakout"]["Entry_Price"]), 25210.0)
            self.assertEqual(by_setup_e["60m Breakout"]["Warning"], "HIGH_SLIPPAGE_WARNING")

            sigs = ofwd.load_forward_signals(log_dir)
            self.assertEqual(len(sigs), 1)
            self.assertEqual(sigs[0]["strategyMode"], "ORB_60_MOMENTUM")
            self.assertEqual(sigs[0]["action"], "BUY")
            self.assertAlmostEqual(float(sigs[0]["triggerPrice"]), 25210.0)
            self.assertEqual(sigs[0]["squareOffTime"], "15:14:00")
            self.assertEqual(sigs[0]["warnings"], ["HIGH_SLIPPAGE_WARNING"])

            # 3. At 15:15:00 -> simultaneous SL & 15:14 bar resolves to EOD Close @ 15:14
            r_eod = ofwd.evaluate_and_record_forward_session(
                recipes,
                target_date=d1,
                as_of_ist=localize_ist(datetime(2025, 9, 9, 15, 15, 0)),
                log_dir=log_dir,
                holidays_set=set(),
                bars_by_symbol={od.NIFTY_SYMBOL: (bars_full, {"data_source": "Mock WS", "live_ltp": 24970.0})},
            )
            self.assertEqual(len(r_eod["newly_logged_exits"]), 1)
            tdf = ofwd.load_forward_trades(log_dir)
            self.assertEqual(len(tdf), 1)
            self.assertEqual(tdf.iloc[0]["Status"], "CLOSED")
            self.assertEqual(tdf.iloc[0]["Exit_Time"], "15:14")
            self.assertEqual(tdf.iloc[0]["Exit_Reason"], "EOD Close")
            self.assertAlmostEqual(float(tdf.iloc[0]["Exit_Price"]), 24970.0)
            self.assertEqual(tdf.iloc[0]["Warning"], "HIGH_SLIPPAGE_WARNING")


if __name__ == "__main__":
    unittest.main(verbosity=2)
