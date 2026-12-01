from datetime import date, datetime, time
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import core.orb_backtest as ob
import core.orb_data as od
import core.universe as universe
from core.utils import IST


def _build_session_bars(
    session_date: date,
    price_overrides: dict[tuple[int, int], tuple[float, float, float, float]],
    base_price: float = 20000.0,
) -> pd.DataFrame:
    """Create a complete 375-bar 1m regular session (09:15..15:29) with per-minute OHLC overrides."""
    rows = []
    for m in range(9 * 60 + 15, 15 * 60 + 30):
        hh, mm = divmod(m, 60)
        dt = IST.localize(datetime.combine(session_date, time(hh, mm)))
        o, h, l, c = price_overrides.get((hh, mm), (base_price, base_price + 5.0, base_price - 5.0, base_price))
        rows.append(
            {
                "ts_sec": int(dt.timestamp()),
                "date": session_date,
                "minute_of_day": m,
                "open": float(o),
                "high": float(h),
                "low": float(l),
                "close": float(c),
                "volume": 1000.0,
            }
        )
    return pd.DataFrame(rows)


class OrbBacktestTest(unittest.TestCase):
    def test_expiry_and_dte_calendar_handles_thursday_to_tuesday_switch_and_holidays(self):
        hols = {date(2025, 8, 28)}  # Simulated Thursday holiday before switch
        # Pre-Sep 2025: Thursday 2025-08-28 is a holiday -> rolls back to Wed 2025-08-27
        exp, dte = ob.get_expiry_and_dte(date(2025, 8, 25), hols, is_index=True)
        self.assertEqual(exp, date(2025, 8, 27))
        self.assertEqual(dte, 2)  # Tue + Wed

        # First Tuesday expiry after Sep 1, 2025 switch -> Tue 2025-09-02
        exp2, dte2 = ob.get_expiry_and_dte(date(2025, 9, 2), set(), is_index=True)
        self.assertEqual(exp2, date(2025, 9, 2))
        self.assertEqual(dte2, 0)

        # Friday after Tuesday expiry rolls into next week's Tuesday (2025-09-09)
        exp3, dte3 = ob.get_expiry_and_dte(date(2025, 9, 5), set(), is_index=True)
        self.assertEqual(exp3, date(2025, 9, 9))
        self.assertEqual(dte3, 2)  # Mon 8 + Tue 9

        # Monthly stock expiry in Nov 2026 (post-switch last Tuesday = 2026-11-24 if not holiday)
        exp_m, dte_m = ob.get_expiry_and_dte(date(2026, 11, 23), set(), is_index=False)
        self.assertEqual(exp_m, date(2026, 11, 24))
        self.assertEqual(dte_m, 1)

    def test_three_orb_setups_exact_1m_close_rules_cutoffs_and_sl(self):
        d1 = date(2025, 9, 2)   # 0 DTE Tuesday
        d2 = date(2025, 9, 8)   # 1 DTE Monday

        # Session 1:
        # - 5m range: [19995, 20005]. Breaks above at 09:22 (close=20010), fails & closes below 19995 at 09:28 (close=19990 -> SHORT), EOD exit at 15:14 (19900 -> +90 pts)
        # - 30m range: still inside [19980, 20020] (0.2% <= 0.5%). First breakout up at 09:50 (20030), pulls back inside at 10:05 (20000), 2nd breakout at 10:25 (20035 -> LONG), hits EOD 15:14? Let's test separate clean session for 60m & 30m!
        s1_ov = {
            (9, 15): (20000.0, 20010.0, 19990.0, 20000.0),
            (9, 22): (20005.0, 20012.0, 20004.0, 20011.0),  # 5m initial breakout LONG (wicks kept inside 60m bounds)
            (9, 28): (19995.0, 19996.0, 19985.0, 19988.0),  # 5m Reversal SHORT entry @ 19988 (< 19990)
            (9, 50): (20010.0, 20080.0, 20005.0, 20030.0),  # wide 60m high = 20120 later so 60m > 0.5%
            (10, 10): (20050.0, 20120.0, 20000.0, 20020.0), # sets 60m OR [19985..20120] = 135/20000 = 0.675% (>0.5%)
            (10, 40): (20110.0, 20135.0, 20105.0, 20130.0), # 60m Breakout LONG @ 20130 -> hits SL (<19985) at 11:20!
            (11, 20): (19990.0, 19992.0, 19970.0, 19975.0), # 60m LONG stops out @ 19975 (<19985)
            (15, 14): (19950.0, 19955.0, 19945.0, 19950.0), # 5m Reversal EOD exit @ 19950 (+38 pts)
        }
        df_s1 = _build_session_bars(d1, s1_ov, base_price=20000.0)

        # Session 2 (clean narrow 30m OR <= 0.5%):
        # 30m OR = [19980, 20020] (0.20%). Breakout up at 09:50 (20030), pulls back at 10:05 (20000), 2nd breakout at 10:25 (20040 -> LONG), exits 15:14 (20140 -> +100 pts).
        # Also breaks out AFTER 12:00 for 60m check? Narrow 0.2% skips 60m (>0.5%).
        s2_ov = {
            (9, 15): (20000.0, 20020.0, 19980.0, 20000.0),
            (9, 50): (20010.0, 20035.0, 20005.0, 20030.0),  # 1st breakout @ 09:50 (deadline 10:50)
            (10, 5): (20015.0, 20018.0, 19995.0, 20000.0),   # pullback inside [19980, 20020]
            (10, 25): (20015.0, 20045.0, 20010.0, 20040.0),  # retest entry LONG @ 20040 (within 35m <= 60m)
            (15, 14): (20135.0, 20145.0, 20130.0, 20140.0),  # EOD exit @ 20140 (+100 pts)
        }
        df_s2 = _build_session_bars(d2, s2_ov, base_price=20000.0)

        # Session 3 (clean 5m Reversal EOD Win):
        # 5m OR [19995..20005]. Breaks above at 09:22 (20011), reverses below 19995 at 09:28 (19988 -> SHORT), holds until 15:14 (19950 -> +38 pts).
        d3 = date(2025, 9, 9)  # 0 DTE Tuesday next week
        s3_ov = {
            (9, 15): (20000.0, 20005.0, 19995.0, 20000.0),
            (9, 22): (20002.0, 20012.0, 20001.0, 20011.0),
            (9, 28): (19995.0, 19996.0, 19985.0, 19988.0),
            (15, 14): (19952.0, 19955.0, 19945.0, 19950.0),
        }
        df_s3 = _build_session_bars(d3, s3_ov, base_price=20000.0)

        df_all = pd.concat([df_s1, df_s2, df_s3], ignore_index=True)
        cfg = ob.OrbConfig(cost_bps_roundtrip=0.0)
        trades, summary = ob.run_orb_backtest(df_all, config=cfg, holidays_set=set())

        by_key = {(r["Date"], r["Setup"]): r for _, r in trades.iterrows()}
        # 60m Breakout triggered only on d1, stopped out on 11:20 1m close @ 19975
        t_bo = by_key[(d1, ob.SETUP_BREAKOUT_60M)]
        self.assertEqual(t_bo["Direction"], "Long")
        self.assertEqual(t_bo["Entry_Time"], "10:40")
        self.assertEqual(t_bo["Exit_Time"], "11:20")
        self.assertEqual(t_bo["Exit_Reason"], "Stop Loss")
        self.assertAlmostEqual(t_bo["Net_Points"], -155.0)
        self.assertNotIn((d2, ob.SETUP_BREAKOUT_60M), by_key)

        # 5m Reversal on d1 stopped out at 09:50 (20030 > 20010), while on d3 held cleanly to 15:14 EOD (+38 pts)
        t_rev_d1 = by_key[(d1, ob.SETUP_REVERSAL_5M)]
        self.assertEqual(t_rev_d1["Direction"], "Short")
        self.assertEqual(t_rev_d1["Entry_Time"], "09:28")
        self.assertEqual(t_rev_d1["Exit_Time"], "09:50")
        self.assertEqual(t_rev_d1["Exit_Reason"], "Stop Loss")
        self.assertAlmostEqual(t_rev_d1["Net_Points"], -42.0)

        t_rev_d3 = by_key[(d3, ob.SETUP_REVERSAL_5M)]
        self.assertEqual(t_rev_d3["Direction"], "Short")
        self.assertEqual(t_rev_d3["Exit_Time"], "15:14")
        self.assertEqual(t_rev_d3["Exit_Reason"], "EOD Close")
        self.assertAlmostEqual(t_rev_d3["Net_Points"], 38.0)

        # 30m Retest triggered on d2 @ 10:25 (20040 -> 20140 = +100 pts)
        t_ret = by_key[(d2, ob.SETUP_RETEST_30M)]
        self.assertEqual(t_ret["Direction"], "Long")
        self.assertEqual(t_ret["Entry_Time"], "10:25")
        self.assertEqual(t_ret["Exit_Time"], "15:14")
        self.assertAlmostEqual(t_ret["Net_Points"], 100.0)
        self.assertEqual(summary["overall"]["Trades"], len(trades))

        # Test DTE exclusion: excluding DTE=1 (d2) drops d2 trades while keeping d1 & d3
        cfg_no_d1 = ob.OrbConfig(exclude_dtes=(1,))
        trades_excl, summary_excl = ob.run_orb_backtest(df_all, config=cfg_no_d1, holidays_set=set())
        self.assertEqual(summary_excl["eligible_sessions"], 2)
        self.assertFalse((trades_excl["Date"] == d2).any())

    def test_orb_data_loader_incremental_merge_and_csv_upload(self):
        self.assertEqual(
            od.iter_month_ranges(date(2022, 1, 15), date(2022, 3, 5)),
            [
                (date(2022, 1, 15), date(2022, 1, 31)),
                (date(2022, 2, 1), date(2022, 2, 28)),
                (date(2022, 3, 1), date(2022, 3, 5)),
            ],
        )

        # Normalize uploaded CSV (both combined datetime & pre-2022) + stitch with bundled Parquet
        csv_text = "datetime,open,high,low,close,volume\n2021-12-31 09:15:00,17300,17320,17290,17315,0\n2021-12-31 15:29:00,17350,17360,17340,17354,0\n"
        up_df = od.read_uploaded_ohlcv_bytes(csv_text.encode("utf-8"), "pre2022.csv")
        self.assertEqual(len(up_df), 2)
        self.assertEqual(up_df["date"].iloc[0], date(2021, 12, 31))
        self.assertEqual(int(up_df["minute_of_day"].iloc[0]), 9 * 60 + 15)

        with tempfile.TemporaryDirectory() as tmpdir:
            pq_path = Path(tmpdir) / "nifty.parquet"
            d_start = _build_session_bars(date(2022, 1, 3), {}, base_price=17400.0)  # Mon 2022-01-03 (Jan 1-2 weekend trimmed!)
            d_end = _build_session_bars(date(2026, 11, 26), {}, base_price=24000.0)
            od.save_bundled_nifty_1m(pd.concat([d_start, d_end], ignore_index=True), pq_path)

            tail_df = _build_session_bars(date(2026, 11, 27), {}, base_price=24100.0)
            with patch.object(od, "fetch_upstox_1m_range", return_value=(tail_df, 0, None)) as mock_fetch:
                merged, meta = od.load_symbol_1m_dataset(
                    symbol=od.NIFTY_SYMBOL,
                    start_date=date(2021, 12, 31),
                    end_date=date(2026, 11, 29),  # Includes Sat/Sun tail which trims cleanly to Fri 2026-11-27!
                    uploaded_df=up_df,
                    use_bundled_nifty=True,
                    bundled_path=pq_path,
                )

            # Should fetch only trading tail day (2026-11-27), skipping 2022-01-01..02 and 2026-11-28..29 weekends!
            mock_fetch.assert_called_once()
            self.assertEqual(mock_fetch.call_args[0][1], date(2026, 11, 27))
            self.assertEqual(mock_fetch.call_args[0][2], date(2026, 11, 27))
            self.assertEqual(meta["sessions"], 4)
            self.assertFalse(meta["pre_2022_note"])

    def test_multipage_app_renders_scanner_default_and_orb_backtester_page(self):
        # 1. Main entrypoint keeps Volume Scanner as default page for full backwards compatibility
        at_main = AppTest.from_file("app.py", default_timeout=20)
        with patch.object(universe, "get_fno_universe", return_value=(["RELIANCE.NS"], "Mock")):
            at_main.run()
        self.assertEqual(list(at_main.exception), [])
        self.assertTrue(any("Scan Now" in b.label for b in at_main.button))

        # 2. ORB Backtester Mode A page renders decoupled Strategy Lab cleanly & filters 2 DTE
        self.assertTrue(od.BUNDLED_NIFTY_PARQUET.exists())
        at_orb = AppTest.from_file("app_pages/orb_backtest.py", default_timeout=25)
        with (
            patch.object(universe, "get_fno_universe", return_value=(["RELIANCE.NS", "TCS.NS"], "Mock")),
            patch.object(od, "fetch_upstox_1m_range", return_value=(od.empty_ohlcv_df(), 0, None)),
        ):
            at_orb.run()
            self.assertEqual(list(at_orb.exception), [])
            metric_labels = [m.label for m in at_orb.metric]
            self.assertIn("Trades", metric_labels)
            self.assertIn("Profit factor", metric_labels)
            self.assertIn("Max drawdown", metric_labels)
            trades_all = int(at_orb.metric[0].value.replace(",", ""))
            self.assertGreater(trades_all, 300)

            # Exclude 2 DTE pill -> fewer trades immediately in memory
            dte_pills = [c for c in at_orb.button_group if getattr(c, "label", "") == "Exclude DTE (trading days to expiry)"][0]
            dte_pills.set_value([2]).run()
            self.assertEqual(list(at_orb.exception), [])
            trades_excl2 = int(at_orb.metric[0].value.replace(",", ""))
            self.assertLess(trades_excl2, trades_all)

    def test_custom_setup_specs_override_or_window_range_filter_and_timing(self):
        # Day 1: 09:15..09:29 range is 19995..20005 (0.05% narrow), breakout at 10:15
        # Day 2: 09:15..09:44 range is 19980..20020 (0.20%), 1st breakout at 09:45,
        # pullback inside range at 10:30, 2nd breakout at 10:55 (70m after 1st breakout -> passes 90m, fails 60m)
        day1 = date(2025, 9, 3)
        day2 = date(2025, 9, 4)

        df1 = _build_session_bars(
            day1,
            {
                (10, 15): (20000.0, 20030.0, 20000.0, 20025.0),
                (15, 29): (20060.0, 20065.0, 20055.0, 20060.0),
            },
        )
        df2 = _build_session_bars(
            day2,
            {
                (9, 20): (20000.0, 20020.0, 19980.0, 20000.0),
                (9, 45): (20015.0, 20035.0, 20010.0, 20030.0),
                (10, 30): (20010.0, 20015.0, 19995.0, 20005.0),
                (10, 55): (20015.0, 20040.0, 20015.0, 20035.0),
                (15, 29): (20070.0, 20075.0, 20065.0, 20070.0),
            },
        )
        df_both = pd.concat([df1, df2], ignore_index=True)

        # Strict cutoff 10:00 excludes Day 1's 10:15 breakout; 11:00 includes it
        spec_late = ob.SetupSpec("15m Breakout", ob.MECH_BREAKOUT, 15, ob.RANGE_LTE, 0.5, cutoff_minute=11 * 60)
        spec_early = ob.SetupSpec("15m Breakout", ob.MECH_BREAKOUT, 15, ob.RANGE_LTE, 0.5, cutoff_minute=10 * 60)
        spec_retest_60 = ob.SetupSpec("30m Retest", ob.MECH_RETEST, 30, ob.RANGE_LTE, 0.5, cutoff_minute=None, retest_window_mins=60)
        spec_retest_90 = ob.SetupSpec("30m Retest", ob.MECH_RETEST, 30, ob.RANGE_LTE, 0.5, cutoff_minute=None, retest_window_mins=90)

        trades_1, _ = ob.run_orb_backtest(
            df1,
            ob.OrbConfig(setup_specs=(spec_late,)),
        )
        trades_early, _ = ob.run_orb_backtest(
            df1,
            ob.OrbConfig(setup_specs=(spec_early,)),
        )
        self.assertEqual(len(trades_1), 1)
        self.assertEqual(trades_1.iloc[0]["Setup"], "15m Breakout")
        self.assertEqual(trades_1.iloc[0]["Entry_Time"], "10:15")
        self.assertTrue(trades_early.empty)

        trades_both, _ = ob.run_orb_backtest(
            df_both,
            ob.OrbConfig(setup_specs=(spec_late, spec_retest_90)),
        )
        trades_60, _ = ob.run_orb_backtest(
            df2,
            ob.OrbConfig(setup_specs=(spec_retest_60,)),
        )
        self.assertTrue(trades_60.empty)
        self.assertIn("30m Retest", set(trades_both["Setup"]))
        summary = ob.summarize_orb_trades(
            trades_both,
            total_sessions=2,
            setup_order=["15m Breakout", "30m Retest"],
        )
        self.assertEqual(list(summary["by_setup"]["Setup"]), ["15m Breakout", "30m Retest"])

    def test_compare_orb_variants_returns_regimes_cutoffs_or_durations_and_retest_windows(self):
        # Day 1 narrow OR (<=0.5%), Day 2 wide OR (>0.5%)
        d_narrow = date(2025, 9, 3)
        d_wide = date(2025, 9, 4)
        df_narrow = _build_session_bars(
            d_narrow,
            {
                (9, 25): (20000.0, 20030.0, 19980.0, 20000.0),  # 0.25% OR
                (10, 20): (20015.0, 20045.0, 20015.0, 20040.0),
                (15, 29): (20060.0, 20065.0, 20055.0, 20060.0),
            },
        )
        df_wide = _build_session_bars(
            d_wide,
            {
                (9, 25): (20000.0, 20120.0, 19980.0, 20020.0),  # 0.70% OR (>0.5%)
                (10, 20): (20100.0, 20150.0, 20100.0, 20140.0),
                (15, 29): (20180.0, 20185.0, 20175.0, 20180.0),
            },
        )
        df = pd.concat([df_narrow, df_wide], ignore_index=True)

        cmp = ob.compare_orb_variants(
            df,
            ob.OrbConfig(),
            cutoff_minutes=(600, 720, None),
            or_durations=(5, 30, 60),
            retest_windows=(30, 60, 90),
        )
        self.assertEqual(
            set(cmp.keys()),
            {"range_regimes", "cutoff_timings", "or_durations", "retest_windows"},
        )
        reg = cmp["range_regimes"]
        self.assertEqual(
            set(reg["Range_Filter"]),
            {"<= 0.50% (Narrow)", "> 0.50% (Wide)", "All (No Filter)"},
        )
        bo_reg = reg[reg["Setup"] == ob.SETUP_BREAKOUT_60M].set_index("Range_Filter")
        self.assertEqual(int(bo_reg.loc["<= 0.50% (Narrow)", "Trades"]), 1)
        self.assertEqual(int(bo_reg.loc["> 0.50% (Wide)", "Trades"]), 1)
        self.assertEqual(int(bo_reg.loc["All (No Filter)", "Trades"]), 2)

        self.assertEqual(set(cmp["cutoff_timings"]["Cutoff"]), {"< 10:00", "< 12:00", "No Cutoff (15:29)"})
        self.assertEqual(set(cmp["or_durations"]["OR_Window"]), {"5m OR", "30m OR", "60m OR"})
        self.assertEqual(set(cmp["retest_windows"]["Retest_Window"]), {"Within 30m", "Within 60m", "Within 90m"})

    def test_combine_strategy_runs_additive_vs_normalized_weights_and_correlation(self):
        # Day 1: 30m Breakout wins (+0.30%), Day 2: 15m Retest wins (+0.35%)
        d1 = date(2025, 9, 3)
        d2 = date(2025, 9, 4)
        df1 = _build_session_bars(
            d1,
            {
                (9, 25): (20000.0, 20020.0, 19980.0, 20000.0),
                (10, 20): (20015.0, 20035.0, 20010.0, 20030.0),
                (15, 29): (20090.0, 20095.0, 20085.0, 20090.0),
            },
        )
        df2 = _build_session_bars(
            d2,
            {
                (9, 20): (20000.0, 20015.0, 19985.0, 20000.0),
                (9, 45): (20010.0, 20025.0, 20010.0, 20020.0),
                (10, 5): (20010.0, 20012.0, 19995.0, 20000.0),
                (10, 15): (20010.0, 20030.0, 20010.0, 20025.0),
                (15, 29): (20095.0, 20100.0, 20090.0, 20095.0),
            },
        )
        df_both = pd.concat([df1, df2], ignore_index=True)

        spec_bo = ob.SetupSpec("60m Breakout", ob.MECH_BREAKOUT, 60, ob.RANGE_ALL, 0.5, cutoff_minute=12 * 60)
        spec_ret = ob.SetupSpec("30m Retest", ob.MECH_RETEST, 30, ob.RANGE_ALL, 0.5, cutoff_minute=None, retest_window_mins=60)
        t_bo, s_bo = ob.run_orb_backtest(df1, ob.OrbConfig(setup_specs=(spec_bo,)))
        t_ret, s_ret = ob.run_orb_backtest(df_both, ob.OrbConfig(setup_specs=(spec_ret,)))
        self.assertEqual(len(t_bo), 1)
        self.assertEqual(len(t_ret), 1)

        e1 = ob.PortfolioEntry(
            "bo", "NIFTY · Breakout", ob.NIFTY_SYMBOL if hasattr(ob, "NIFTY_SYMBOL") else "^NSEI",
            t_bo, tuple(s_bo["session_dates"]), weight=1.0, total_sessions=s_bo["eligible_sessions"],
        )
        e2 = ob.PortfolioEntry(
            "ret", "NIFTY · Retest", "^NSEI",
            t_ret, tuple(s_ret["session_dates"]), weight=1.0, total_sessions=s_ret["eligible_sessions"],
        )

        # Additive mode sums 1x weights cleanly
        comb_add, p_add = ob.combine_strategy_runs([e1, e2], allocation_mode=ob.ALLOC_ADDITIVE)
        self.assertEqual(p_add["overall"]["Trades"], 2)
        expected_sum_pts = round(float(t_bo["Net_Points"].sum() + t_ret["Net_Points"].sum()), 2)
        self.assertAlmostEqual(p_add["overall"]["Total_Net_Pts"], expected_sum_pts, places=1)
        self.assertEqual(list(p_add["by_strategy"]["Strategy"]), ["NIFTY · Breakout", "NIFTY · Retest", "Portfolio (Combined)"])
        self.assertEqual(p_add["correlation_matrix"].shape, (2, 2))
        self.assertAlmostEqual(float(p_add["correlation_matrix"].iloc[0, 0]), 1.0, places=2)

        # Normalized mode halves equal weights to sum to 100%
        comb_norm, p_norm = ob.combine_strategy_runs([e1, e2], allocation_mode=ob.ALLOC_NORMALIZED)
        self.assertEqual(p_norm["overall"]["Trades"], 2)
        self.assertAlmostEqual(p_norm["overall"]["Total_Net_Pts"], expected_sum_pts * 0.5, places=1)
        self.assertTrue(all(w == 50.0 for w in p_norm["by_strategy"]["Weight"].iloc[:2]))

        # Identical duplicate under normalized mode preserves exact standalone Compounded_Ret_% & Sharpe
        dup_trades, dup_sum = ob.combine_strategy_runs([e1, ob.PortfolioEntry("bo2", "Dup", "^NSEI", t_bo, tuple(s_bo["session_dates"]), 1.0, s_bo["eligible_sessions"])], allocation_mode=ob.ALLOC_NORMALIZED)
        self.assertAlmostEqual(dup_sum["overall"]["Compounded_Ret_%"], s_bo["overall"]["Compounded_Ret_%"], places=2)
        self.assertEqual(len(dup_trades), 2)

        # Empty portfolio handled cleanly
        empty_t, empty_s = ob.combine_strategy_runs([])
        self.assertTrue(empty_t.empty)
        self.assertEqual(empty_s["overall"]["Trades"], 0)

    def test_decoupled_strategy_lab_save_and_portfolio_builder_in_apptest(self):
        at_orb = AppTest.from_file("app_pages/orb_backtest.py", default_timeout=30)
        with (
            patch.object(universe, "get_fno_universe", return_value=(["RELIANCE.NS", "TCS.NS"], "Mock")),
            patch.object(od, "fetch_upstox_1m_range", return_value=(od.empty_ohlcv_df(), 0, None)),
        ):
            at_orb.run()
            self.assertEqual(list(at_orb.exception), [])
            baseline_bo_trades = int(at_orb.metric[0].value.replace(",", ""))

            # 1. Comparison lab on decoupled strategy works across Range, Cutoff, OR Duration & Retest windows
            all_tables = [df.value for df in at_orb.dataframe]
            self.assertTrue(
                any("Range_Filter" in tbl.columns and "<= 0.50% (Narrow)" in set(tbl["Range_Filter"]) for tbl in all_tables)
            )
            cmp_ctrl = [c for c in at_orb.button_group if getattr(c, "key", "") == "orb_cmp_view"][0]
            cmp_ctrl.set_value("Entry cutoff time").run()
            self.assertEqual(list(at_orb.exception), [])
            self.assertTrue(any("Cutoff" in df.value.columns for df in at_orb.dataframe))

            # Switch Lab to Retest -> Retest wait window view appears and evaluates cleanly
            mech_ctrl = [c for c in at_orb.button_group if getattr(c, "key", "") == "orb_lab_mech"][0]
            mech_ctrl.set_value("Retest").run()
            self.assertEqual(list(at_orb.exception), [])
            cmp_ctrl = [c for c in at_orb.button_group if getattr(c, "key", "") == "orb_cmp_view"][0]
            cmp_ctrl.set_value("Retest wait window").run()
            self.assertEqual(list(at_orb.exception), [])
            self.assertTrue(any("Retest_Window" in df.value.columns for df in at_orb.dataframe))

            # Switch back to Breakout, test presets & customize 15m <= Breakout, then Save to Portfolio
            mech_ctrl = [c for c in at_orb.button_group if getattr(c, "key", "") == "orb_lab_mech"][0]
            mech_ctrl.set_value("Breakout").run()
            self.assertEqual(int(at_orb.metric[0].value.replace(",", "")), baseline_bo_trades)

            at_orb.button(key="orb_lab_preset_unf").click().run()
            self.assertEqual(list(at_orb.exception), [])
            self.assertGreater(int(at_orb.metric[0].value.replace(",", "")), baseline_bo_trades)

            at_orb.selectbox(key="orb_lab_or_mins").set_value(15)
            at_orb.selectbox(key="orb_lab_range_op").set_value("At most (<=)")
            at_orb.selectbox(key="orb_lab_cutoff").set_value("11:00 AM")
            at_orb.toggle(key="orb_ov_full").set_value(True).run()
            self.assertEqual(list(at_orb.exception), [])

            # Click Auto-name callback cleanly (must update orb_lab_name before widget draw, zero exception)
            at_orb.button(key="orb_lab_autoname").click().run()
            self.assertEqual(list(at_orb.exception), [])
            self.assertEqual(at_orb.text_input(key="orb_lab_name").value, "NIFTY · 15m Breakout (<= 0.50%)")

            at_orb.text_input(key="orb_lab_name").set_value("Custom 15m BO").run()
            self.assertEqual(list(at_orb.exception), [])
            setup_tables = [df.value for df in at_orb.dataframe if list(df.value.columns[:2]) == ["Setup", "Trades"]]
            self.assertTrue(setup_tables)
            self.assertIn("15m Breakout", set(setup_tables[0]["Setup"]))
            self.assertIn("Expectancy_%", set(setup_tables[0].columns))

            # Save custom strategy to Portfolio Basket
            at_orb.button(key="orb_save_to_portfolio").click().run()
            self.assertEqual(list(at_orb.exception), [])

            # Trigger empty-trade state in Strategy Lab (> 9.9%) safely
            at_orb.selectbox(key="orb_lab_range_op").set_value("Greater than (>)")
            at_orb.number_input(key="orb_lab_thr_idx").set_value(9.9).run()
            self.assertEqual(list(at_orb.exception), [])
            self.assertEqual(int(at_orb.metric[0].value.replace(",", "")), 0)

            # 2. Switch to Portfolio Builder -> combines starter 3 strategies + Custom 15m BO (> 1000 trades!)
            mode_ctrl = [c for c in at_orb.button_group if getattr(c, "key", "") == "orb_workspace_mode"][0]
            mode_ctrl.set_value("Portfolio Builder").run()
            self.assertEqual(list(at_orb.exception), [])
            port_trades_add = int(at_orb.metric[0].value.replace(",", ""))
            self.assertGreater(port_trades_add, 1000)

            scorecards = [df.value for df in at_orb.dataframe if "Strategy" in df.value.columns and "Standalone_Ret_%" in df.value.columns]
            self.assertTrue(scorecards)
            strat_names = set(scorecards[0]["Strategy"])
            self.assertIn("Custom 15m BO", strat_names)
            self.assertIn("Portfolio (Combined)", strat_names)

            # Normalized 100% capital allocation keeps trade count while scaling return
            alloc_ctrl = [c for c in at_orb.button_group if getattr(c, "key", "") == "orb_port_alloc"][0]
            alloc_ctrl.set_value("Capital split (normalize to 100%)").run()
            self.assertEqual(list(at_orb.exception), [])
            self.assertEqual(int(at_orb.metric[0].value.replace(",", "")), port_trades_add)

            # Edit custom strategy loads it back into Strategy Lab cleanly
            at_orb.button(key="orb_pedit_custom_15m_bo").click().run()
            self.assertEqual(list(at_orb.exception), [])
            self.assertEqual(at_orb.text_input(key="orb_lab_name").value, "Custom 15m BO")

            # Switch back and Clear portfolio -> empty portfolio handled with zero exceptions
            mode_ctrl = [c for c in at_orb.button_group if getattr(c, "key", "") == "orb_workspace_mode"][0]
            mode_ctrl.set_value("Portfolio Builder").run()
            at_orb.button(key="orb_port_clear").click().run()
            self.assertEqual(list(at_orb.exception), [])

    def test_orb_kinetic_rules_1514_invalidation_gap_dual_and_sl_priority(self):
        # 1. Default exit_minute == 15:14 and explicit 15:29 override
        self.assertEqual(ob.OrbConfig().exit_minute, 15 * 60 + 14)

        d_gap = date(2025, 9, 2)
        # 60m OR [20000..20120] = 0.60% (>0.50%). 10:30 opens inside OR (20100) and closes +55 pts above (20175) ->
        # executes on next bar 10:31 open (20180) with HIGH_SLIPPAGE_WARNING; 15:14 bar ALSO closes below SL (19980) -> EOD Close wins!
        df_gap = _build_session_bars(
            d_gap,
            {
                (9, 15): (20000.0, 20120.0, 20000.0, 20050.0),
                (10, 30): (20100.0, 20180.0, 20095.0, 20175.0),
                (10, 31): (20180.0, 20190.0, 20170.0, 20185.0),
                (15, 14): (19995.0, 20005.0, 19975.0, 19980.0),  # breaches SL=20000 on exact exit_minute!
                (15, 29): (20240.0, 20250.0, 20230.0, 20245.0),
            },
            base_price=20050.0,
        )
        t_def, _ = ob.run_orb_backtest(
            df_gap,
            config=ob.OrbConfig(setups=(ob.SETUP_BREAKOUT_60M,), cost_bps_roundtrip=0.0),
            holidays_set=set(),
        )
        self.assertEqual(len(t_def), 1)
        row_g = t_def.iloc[0]
        self.assertEqual(row_g["Entry_Time"], "10:31")
        self.assertAlmostEqual(float(row_g["Entry_Price"]), 20180.0)
        self.assertEqual(row_g["Warning"], "HIGH_SLIPPAGE_WARNING")
        self.assertEqual(row_g["Exit_Time"], "15:14")
        self.assertEqual(row_g["Exit_Reason"], "EOD Close")
        self.assertAlmostEqual(float(row_g["Exit_Price"]), 19980.0)

        # With exit_minute=15:29, 15:14 Stop Loss triggers normally (no Time_Square_Off priority until 15:29)
        t_29, _ = ob.run_orb_backtest(
            df_gap,
            config=ob.OrbConfig(setups=(ob.SETUP_BREAKOUT_60M,), exit_minute=15 * 60 + 29, cost_bps_roundtrip=0.0),
            holidays_set=set(),
        )
        self.assertEqual(t_29.iloc[0]["Exit_Time"], "15:14")
        self.assertEqual(t_29.iloc[0]["Exit_Reason"], "Stop Loss")

        # 2. Mode B (30m Retest) opposite-boundary invalidation before pullback -> DEAD (0 trades)
        d_inv = date(2025, 9, 8)
        df_inv = _build_session_bars(
            d_inv,
            {
                (9, 15): (20020.0, 20040.0, 20000.0, 20020.0),  # 30m OR [20000..20040] = 0.20% <= 0.50%
                (9, 50): (20030.0, 20060.0, 20028.0, 20055.0),  # 1st breakout UP (> 20040)
                **{(m // 60, m % 60): (20045.0, 20055.0, 20042.0, 20050.0) for m in range(9 * 60 + 51, 10 * 60)},
                (10, 0): (20030.0, 20035.0, 19980.0, 19985.0),  # crosses opposite boundary 20000 directly (no dual cross) -> DEAD
                (10, 10): (20005.0, 20030.0, 20002.0, 20020.0), # pullback inside (ignored since DEAD)
                (10, 20): (20030.0, 20065.0, 20025.0, 20060.0), # 2nd breakout UP (ignored since DEAD)
            },
            base_price=20020.0,
        )
        t_inv, _ = ob.run_orb_backtest(
            df_inv,
            config=ob.OrbConfig(setups=(ob.SETUP_RETEST_30M,), cost_bps_roundtrip=0.0),
            holidays_set=set(),
        )
        self.assertTrue(t_inv.empty)

        # 3. Dual-boundary single-candle cross before entry invalidates setup -> 0 trades
        d_dual = date(2025, 9, 9)
        df_dual = _build_session_bars(
            d_dual,
            {
                (9, 15): (20000.0, 20020.0, 20000.0, 20010.0),  # 5m OR [20000..20020]
                (9, 25): (20010.0, 20035.0, 19985.0, 20030.0),  # single candle crosses BOTH >20020 and <20000 -> DEAD
                (9, 32): (20005.0, 20010.0, 19975.0, 19980.0),  # subsequent reversal bar must NOT trade
            },
            base_price=20010.0,
        )
        t_dual, _ = ob.run_orb_backtest(
            df_dual,
            config=ob.OrbConfig(setups=(ob.SETUP_REVERSAL_5M,), cost_bps_roundtrip=0.0),
            holidays_set=set(),
        )
        self.assertTrue(t_dual.empty)


if __name__ == "__main__":
    unittest.main(verbosity=2)
