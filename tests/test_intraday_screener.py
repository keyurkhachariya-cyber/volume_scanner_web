import json
import os
import sys
import tempfile
import unittest
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import core.intraday_screener as isc
import core.intraday_screener_feeds as isf
import core.intraday_screener_paper as isp
from core.utils import IST, ist_epoch_sec
from providers.fivepaisa.provider import FivePaisaProvider
from providers.fivepaisa.stream import FivePaisaMarketStream
from providers.upstox.provider import UpstoxProvider
from providers.upstox.stream import UpstoxMarketStream


def _make_valid_candidate(
    ticker: str = "TATAMOTORS",
    sector: str = "AUTO",
    direction_bias: str = "LONG",
    **overrides,
) -> isc.StockCandidate:
    """Create a baseline valid StockCandidate passing all Stages 1–4 for Long or Short."""
    if direction_bias == "LONG":
        defaults = dict(
            ticker=ticker,
            sector=sector,
            series="EQ",
            is_fno=True,
            adv_20d=2_500_000.0,
            turnover_20d_inr=2_500_000_000.0,
            today_turnover_inr=450_000_000.0,
            ltp=985.0,
            prev_close=960.0,  # +2.60%
            day_open=965.0,
            best_bid=984.90,
            best_ask=985.10,  # spread ~0.02% <= 0.10%
            daily_atr_14=24.0,  # Rel ATR = 2.437% in [1.5%, 3.5%]
            upper_circuit_limit=1056.0,
            lower_circuit_limit=864.0,
            or_high=980.0,
            or_low=968.0,  # OR% = 1.24% <= 0.75 * 2.437% = 1.827%
            vwap=975.0,
            pullback_5m_low=974.0,  # >= 975 * 0.9985 = 973.54
            bounce_5m_high=985.5,
            current_15m_volume=600_000.0,
            avg_15m_vol_20d=300_000.0,  # 2.0x >= 1.5x
            stock_chg_pct=2.60,
            catalyst_type=isc.CATALYST_ORDER_WIN_REGULATORY,
            has_material_order_or_reg_catalyst=True,
            catalyst_age_hours=3.0,
            sector_index_chg_pct=0.75,
        )
    else:
        defaults = dict(
            ticker=ticker,
            sector=sector,
            series="EQ",
            is_fno=True,
            adv_20d=2_000_000.0,
            turnover_20d_inr=2_000_000_000.0,
            today_turnover_inr=350_000_000.0,
            ltp=940.0,
            prev_close=965.0,  # -2.59%
            day_open=960.0,
            best_bid=939.80,
            best_ask=940.10,
            daily_atr_14=22.0,  # Rel ATR = 2.34%
            upper_circuit_limit=1061.5,
            lower_circuit_limit=868.5,
            or_high=954.0,
            or_low=942.0,  # OR% = 1.27% <= 0.75 * 2.34% = 1.755%
            vwap=948.0,
            pullback_5m_low=939.0,
            bounce_5m_high=949.0,  # <= 948 * 1.0015 = 949.42
            current_15m_volume=500_000.0,
            avg_15m_vol_20d=250_000.0,  # 2.0x
            stock_chg_pct=-2.59,
            sector_index_chg_pct=-0.65,
        )
    defaults.update(overrides)
    return isc.StockCandidate(**defaults)


def _make_macro(**overrides) -> isc.MacroSnapshot:
    defaults = dict(
        sp500_chg_pct=0.80,
        nasdaq_chg_pct=1.10,
        gift_nifty_chg_pct=0.55,
        brent_crude_chg_pct=-0.40,
        usdinr_chg_pct=-0.10,
        nifty_ltp=24200.0,
        nifty_prev_close=24100.0,
        nifty_chg_pct=0.41,
        nifty_range_pct=0.65,
        nifty_range_window="09:15-10:00",
        india_vix=13.5,
        india_vix_prev_close=13.3,
        india_vix_chg_pct=1.5,
    )
    defaults.update(overrides)
    return isc.MacroSnapshot(**defaults)


class TestIntradayScreenerEngine(unittest.TestCase):
    def test_session_state_machine_ist_windows(self):
        holidays = {date(2026, 12, 25)}
        d = date(2026, 12, 1)  # Tuesday trading day

        cases = [
            (datetime(2026, 12, 1, 8, 45), isc.SESSION_PRE_MARKET_MACRO, True, False, False),
            (datetime(2026, 12, 1, 9, 4), isc.SESSION_PRE_OPEN_COLLECTION, True, False, False),
            (datetime(2026, 12, 1, 9, 10), isc.SESSION_EQUILIBRIUM_PRICE, True, False, False),
            (datetime(2026, 12, 1, 9, 20), isc.SESSION_OPENING_RANGE, True, False, False),
            (datetime(2026, 12, 1, 9, 32), isc.SESSION_PRIMARY_SCREENER, False, True, False),
            (datetime(2026, 12, 1, 11, 0), isc.SESSION_ACTIVE_MONITORING, False, True, False),
            (datetime(2026, 12, 1, 14, 45), isc.SESSION_MANAGE_ONLY, False, False, False),
            (datetime(2026, 12, 1, 15, 15), isc.SESSION_MIS_SQUAREOFF, True, False, True),
            (datetime(2026, 12, 1, 16, 0), isc.SESSION_MARKET_CLOSED, True, False, True),
            (datetime(2026, 12, 25, 10, 0), isc.SESSION_MARKET_CLOSED, True, False, False),
            (datetime(2026, 12, 5, 10, 0), isc.SESSION_MARKET_CLOSED, True, False, False),  # Saturday
        ]
        for dt_naive, exp_state, exp_freeze, exp_entry, exp_sq in cases:
            info = isc.resolve_session_state(dt_naive, holidays_set=holidays)
            self.assertEqual(info.state, exp_state, msg=f"Failed for {dt_naive}")
            self.assertEqual(info.trading_freeze, exp_freeze)
            self.assertEqual(info.allow_new_entries, exp_entry)
            self.assertEqual(info.must_squareoff, exp_sq)
        self.assertEqual(d.weekday(), 1)

    def test_wilder_atr_14(self):
        # 15 constant-range bars with TR = 10 -> ATR_14 == 10.0; bar 16 with TR = 24 -> (10*13 + 24)/14 = 11.0
        closes = [100.0] * 16
        highs = [105.0] * 15 + [112.0]
        lows = [95.0] * 15 + [88.0]  # last bar H-L = 24
        atr = isc.compute_wilder_atr(highs, lows, closes, period=14)
        self.assertIsNotNone(atr)
        self.assertAlmostEqual(atr, 11.0, places=6)
        self.assertIsNone(isc.compute_wilder_atr(highs[:14], lows[:14], closes[:14], period=14))

    def test_stage1_regulatory_exclusions(self):
        cfg = isc.ScreenerConfig()
        ok, reasons, _ = isc.evaluate_stage1_regulatory(_make_valid_candidate(), cfg)
        self.assertTrue(ok)
        self.assertEqual(reasons, [])

        bad_cases = [
            ("BE_series", dict(series="BE"), "SERIES_REJECTED:BE"),
            ("BZ_series", dict(series="BZ"), "SERIES_REJECTED:BZ"),
            ("ST_series", dict(series="ST"), "SERIES_REJECTED:ST"),
            ("XT_series", dict(series="XT"), "SERIES_REJECTED:XT"),
            ("SM_series", dict(series="SM"), "SERIES_REJECTED:SM"),
            ("st_asm", dict(in_short_term_asm=True), "SURVEILLANCE_ST_ASM"),
            ("lt_asm", dict(in_long_term_asm=True), "SURVEILLANCE_LT_ASM"),
            ("gsm", dict(in_gsm=True), "SURVEILLANCE_GSM"),
            ("cash_5pct_band", dict(is_fno=False, static_band_pct=5.0), "STATIC_BAND_LE_5PCT"),
            ("near_upper_circuit", dict(ltp=995.0, upper_circuit_limit=1000.0, daily_atr_14=20.0), "CIRCUIT_PROXIMITY_UPPER"),
            ("near_lower_circuit", dict(ltp=905.0, lower_circuit_limit=900.0, daily_atr_14=20.0), "CIRCUIT_PROXIMITY_LOWER"),
            ("low_adv", dict(adv_20d=99_999.0), "LIQUIDITY_ADV_20D_LOW"),
            ("low_turnover", dict(turnover_20d_inr=49_999_999.0, today_turnover_inr=10_000_000.0), "LIQUIDITY_TURNOVER_LOW"),
            ("ex_date_split", dict(has_unadjusted_corp_action_ex_date=True), "CORP_ACTION_EX_DATE"),
        ]
        for label, kw, exp_code in bad_cases:
            ok, reasons, _ = isc.evaluate_stage1_regulatory(_make_valid_candidate(**kw), cfg)
            self.assertFalse(ok, msg=label)
            self.assertIn(exp_code, reasons, msg=label)

        # Narrow ±3% rolling F&O flex operating band (<9% span) must not falsely reject healthy F&O leaders
        ok_flex, r_flex, _ = isc.evaluate_stage1_regulatory(
            _make_valid_candidate(
                is_fno=True,
                static_band_pct=None,
                ltp=1333.4,
                upper_circuit_limit=1381.6,
                lower_circuit_limit=1301.2,
                daily_atr_14=32.0,
            ),
            cfg,
        )
        self.assertTrue(ok_flex, msg=r_flex)

        # Non-F&O cash stock with narrow band IS still strictly rejected
        ok_cash, r_cash, _ = isc.evaluate_stage1_regulatory(
            _make_valid_candidate(
                is_fno=False,
                static_band_pct=10.0,
                ltp=1333.4,
                upper_circuit_limit=1381.6,
                lower_circuit_limit=1325.0,
                daily_atr_14=32.0,
            ),
            cfg,
        )
        self.assertFalse(ok_cash)
        self.assertIn("CIRCUIT_PROXIMITY_LOWER", r_cash)

    def test_stage2_microstructure_and_statutory_edge(self):
        cfg = isc.ScreenerConfig()
        ok, reasons, m = isc.evaluate_stage2_microstructure(_make_valid_candidate(), cfg)
        self.assertTrue(ok)
        self.assertEqual(reasons, [])
        self.assertGreater(m["statutory_edge_ratio"], 15.0)

        # Wide bid-ask spread > 0.10%
        ok_sp, r_sp, _ = isc.evaluate_stage2_microstructure(
            _make_valid_candidate(best_bid=980.0, best_ask=981.50),
            cfg,
        )
        self.assertFalse(ok_sp)
        self.assertIn("BID_ASK_SPREAD_WIDE", r_sp)

        # Low relative ATR (< 1.50%)
        ok_lo, r_lo, _ = isc.evaluate_stage2_microstructure(_make_valid_candidate(daily_atr_14=10.0), cfg)
        self.assertFalse(ok_lo)
        self.assertIn("REL_ATR_BELOW_MIN", r_lo)

        # High relative ATR (> 3.50%)
        ok_hi, r_hi, _ = isc.evaluate_stage2_microstructure(_make_valid_candidate(daily_atr_14=40.0), cfg)
        self.assertFalse(ok_hi)
        self.assertIn("REL_ATR_ABOVE_MAX", r_hi)

        # Statutory edge ratio < 15.0 when min_rel_atr_pct is lowered
        relaxed_cfg = isc.ScreenerConfig(min_rel_atr_pct=0.5)
        ok_edge, r_edge, m_edge = isc.evaluate_stage2_microstructure(
            _make_valid_candidate(ltp=1000.0, daily_atr_14=6.0),  # 0.6% -> edge ratio = 6 / 0.6 = 10.0 < 15
            relaxed_cfg,
        )
        self.assertFalse(ok_edge)
        self.assertAlmostEqual(m_edge["statutory_edge_ratio"], 10.0, places=2)
        self.assertIn("STATUTORY_EDGE_LOW", r_edge)

    def test_stage3_catalyst_freshness_and_sector_cap(self):
        cfg = isc.ScreenerConfig(max_per_sector=2, max_watchlist_size=5)

        # > 24h old catalyst must score 0 (PRICED_IN)
        stale_cat = isc.evaluate_stage3_catalyst(
            _make_valid_candidate(catalyst_age_hours=24.5, earnings_surprise_pct=8.5),
            direction="LONG",
            cfg=cfg,
        )
        self.assertEqual(stale_cat["catalyst_points"], 0.0)
        self.assertEqual(stale_cat["catalyst_tag"], "PRICED_IN")

        # Fresh earnings surprise >= ±5% scores 100
        fresh_earn = isc.evaluate_stage3_catalyst(
            _make_valid_candidate(catalyst_age_hours=4.0, earnings_surprise_pct=-6.2),
            direction="SHORT",
            cfg=cfg,
        )
        self.assertEqual(fresh_earn["catalyst_points"], 100.0)
        self.assertEqual(fresh_earn["catalyst_tag"], isc.CATALYST_EARNINGS_SURPRISE)

        # Sector diversification cap: 3 AUTO stocks + 3 IT stocks -> max 2 AUTO + 2 IT = 4 selected
        cands = [
            _make_valid_candidate("MARUTI", sector="AUTO", stock_chg_pct=3.5),
            _make_valid_candidate("TATAMOTORS", sector="AUTO", stock_chg_pct=3.1),
            _make_valid_candidate("M&M", sector="AUTO", stock_chg_pct=2.2),  # 3rd AUTO -> capped
            _make_valid_candidate("INFY", sector="IT", stock_chg_pct=3.0),
            _make_valid_candidate("TCS", sector="IT", stock_chg_pct=2.8),
            _make_valid_candidate("WIPRO", sector="IT", stock_chg_pct=2.0),  # 3rd IT -> capped
        ]
        out = isc.run_intraday_screener(
            cands,
            macro=_make_macro(),
            config=cfg,
            now_ist=datetime(2026, 12, 1, 9, 32),
            holidays_set=set(),
        )
        wl = out["payload"]["watchlist"]
        self.assertEqual(out["payload"]["screener_metadata"]["trade_regime"], isc.REGIME_ACTIVE)
        self.assertEqual(len(wl), 4)
        sectors = [item["sector"] for item in wl]
        self.assertEqual(sectors.count("AUTO"), 2)
        self.assertEqual(sectors.count("IT"), 2)
        self.assertNotIn("M&M", [x["ticker"] for x in wl])

    def test_stage4_technicals_long_short_and_exhaustion(self):
        cfg = isc.ScreenerConfig()

        # Valid Short passes
        ok_s, d_s, r_s, _ = isc.evaluate_stage4_technicals(
            _make_valid_candidate("SHORTY", direction_bias="SHORT"),
            nifty_chg_pct=0.40,
            rel_atr_pct=2.34,
            cfg=cfg,
        )
        self.assertTrue(ok_s, msg=r_s)
        self.assertEqual(d_s, "SHORT")

        # ORB Exhaustion > 0.75 * Rel ATR rejects (OR% = 2.04% > 0.75 * 2.4% = 1.80%)
        ok_ex, _, r_ex, _ = isc.evaluate_stage4_technicals(
            _make_valid_candidate(or_low=980.0, or_high=1000.0),
            nifty_chg_pct=0.40,
            rel_atr_pct=2.40,
            cfg=cfg,
        )
        self.assertFalse(ok_ex)
        self.assertIn("ORB_EXHAUSTION_EXCEEDED", r_ex)

        # 5m pullback below VWAP * 0.9985 rejects Long
        ok_vw, _, r_vw, _ = isc.evaluate_stage4_technicals(
            _make_valid_candidate(vwap=1000.0, ltp=1005.0, pullback_5m_low=997.0),
            nifty_chg_pct=0.40,
            rel_atr_pct=2.40,
            cfg=cfg,
        )
        self.assertFalse(ok_vw)
        self.assertIn("VWAP_PULLBACK_TOO_DEEP", r_vw)

        # Low 15m volume surge (< 1.50x) rejects
        ok_vol, _, r_vol, _ = isc.evaluate_stage4_technicals(
            _make_valid_candidate(current_15m_volume=400_000.0, avg_15m_vol_20d=300_000.0),
            nifty_chg_pct=0.40,
            rel_atr_pct=2.40,
            cfg=cfg,
        )
        self.assertFalse(ok_vol)
        self.assertIn("VOL_SURGE_15M_LOW", r_vol)

    def test_stage5_no_trade_triggers_and_json_contract(self):
        cfg = isc.ScreenerConfig()
        cands = [_make_valid_candidate("A", "AUTO"), _make_valid_candidate("B", "IT")]

        # 1. Fewer than 2 passing candidates
        out_one = isc.run_intraday_screener(cands[:1], macro=_make_macro(), config=cfg)
        self.assertEqual(out_one["payload"]["screener_metadata"]["trade_regime"], isc.REGIME_NO_TRADE)
        self.assertEqual(out_one["payload"]["watchlist"], [])

        # 2. Nifty range <= 0.30%
        out_rng = isc.run_intraday_screener(cands, macro=_make_macro(nifty_range_pct=0.28), config=cfg)
        self.assertEqual(out_rng["payload"]["screener_metadata"]["trade_regime"], isc.REGIME_NO_TRADE)
        self.assertEqual(out_rng["payload"]["watchlist"], [])

        # 3. India VIX spike >= +8.0%
        out_vix = isc.run_intraday_screener(cands, macro=_make_macro(india_vix_chg_pct=8.2), config=cfg)
        self.assertEqual(out_vix["payload"]["screener_metadata"]["trade_regime"], isc.REGIME_NO_TRADE)
        self.assertEqual(out_vix["payload"]["watchlist"], [])

        # 4. Active regime JSON contract validation
        out_ok = isc.run_intraday_screener(
            cands,
            macro=_make_macro(),
            config=cfg,
            now_ist=datetime(2026, 12, 1, 9, 32),
            holidays_set=set(),
        )
        payload = out_ok["payload"]
        self.assertEqual(payload["screener_metadata"]["trade_regime"], isc.REGIME_ACTIVE)
        self.assertEqual(payload["screener_metadata"]["macro_bias"], isc.BIAS_BULLISH)
        self.assertEqual(len(payload["watchlist"]), 2)
        ep = payload["watchlist"][0]["execution_parameters"]
        self.assertIn("entry_trigger_price", ep)
        self.assertIn("stop_loss_price", ep)
        self.assertGreater(ep["calculated_quantity"], 0)
        self.assertLessEqual(ep["total_risk_inr"], 1000.0)

    def test_sebi_position_sizer_exact_math_and_guards(self):
        # Exact BRD Section 8 example: entry=980, sl=965, cap=100000 -> qty=51, risk=765
        res_brd = isc.compute_position_size(Decimal("980.00"), Decimal("965.00"), "LONG", Decimal("100000"))
        self.assertTrue(res_brd["valid"])
        self.assertEqual(res_brd["quantity"], 51)
        self.assertAlmostEqual(res_brd["total_risk_inr"], 765.0)

        # Risk-limited case: entry=200, sl=180 -> max_risk=1000/20=50 < cap_qty=50000/200=250 -> qty=50
        res_risk = isc.compute_position_size(Decimal("200.00"), Decimal("180.00"), "LONG", Decimal("100000"))
        self.assertTrue(res_risk["valid"])
        self.assertEqual(res_risk["quantity"], 50)

        # Short trade valid
        res_short = isc.compute_position_size(Decimal("500.00"), Decimal("510.00"), "SHORT", Decimal("100000"))
        self.assertTrue(res_short["valid"])
        self.assertEqual(res_short["quantity"], 100)  # min(1000//10=100, 50000//500=100)

        # Zero-division & wrong-side guards
        res_zero = isc.compute_position_size(Decimal("500.00"), Decimal("500.00"), "LONG")
        self.assertFalse(res_zero["valid"])
        self.assertEqual(res_zero["quantity"], 0)

        res_bad_side = isc.compute_position_size(Decimal("500.00"), Decimal("510.00"), "LONG")
        self.assertFalse(res_bad_side["valid"])
        self.assertEqual(res_bad_side["error"], "LONG_SL_NOT_BELOW_ENTRY")


class TestScreenerFeedsAndPaperSimulation(unittest.TestCase):
    def test_daily_baseline_and_intraday_extraction_no_lookahead(self):
        target_day = date(2026, 12, 1)
        # Build 25 daily bars before target_day + 1 bar ON target_day (must be excluded from ATR/ADV)
        ts_days = []
        highs = []
        lows = []
        closes = []
        vols = []
        for idx in range(26):
            d = date(2026, 11, 1) + timedelta(days=idx)
            ts_days.append(ist_epoch_sec(d, time(9, 15)))
            if idx < 25:
                highs.append(1010.0)
                lows.append(990.0)
                closes.append(1000.0)
                vols.append(200_000.0)
            else:
                # Target day spike that MUST NOT leak into prior ATR_14 or ADV_20D
                ts_days[-1] = ist_epoch_sec(target_day, time(9, 15))
                highs.append(1500.0)
                lows.append(800.0)
                closes.append(1200.0)
                vols.append(9_999_999.0)

        daily_bundle = {
            "ts_sec": np.array(ts_days, dtype=np.int64),
            "high": np.array(highs, dtype=np.float64),
            "low": np.array(lows, dtype=np.float64),
            "close": np.array(closes, dtype=np.float64),
            "volume": np.array(vols, dtype=np.float64),
        }
        stats = isf._compute_daily_baseline_stats(daily_bundle, target_day)
        self.assertAlmostEqual(stats["atr_14"], 20.0, places=5)
        self.assertAlmostEqual(stats["adv_20d"], 200_000.0, places=2)
        self.assertAlmostEqual(stats["prev_close"], 1000.0, places=2)

        # Build 1m intraday bars for target_day from 09:15 to 09:35
        intra_ts = []
        o_l, h_l, l_l, c_l, v_l = [], [], [], [], []
        for m in range(21):
            t = (datetime.combine(target_day, time(9, 15)) + timedelta(minutes=m)).time()
            intra_ts.append(ist_epoch_sec(target_day, t))
            if m < 15:
                o_l.append(1000.0)
                h_l.append(1015.0 if m == 5 else 1010.0)
                l_l.append(995.0 if m == 2 else 1000.0)
                c_l.append(1008.0)
                v_l.append(20_000.0)
            else:
                o_l.append(1008.0)
                h_l.append(1014.0)
                l_l.append(1004.0)
                c_l.append(1012.0)
                v_l.append(10_000.0)

        intra_bundle = {
            "ts_sec": np.array(intra_ts, dtype=np.int64),
            "open": np.array(o_l, dtype=np.float64),
            "high": np.array(h_l, dtype=np.float64),
            "low": np.array(l_l, dtype=np.float64),
            "close": np.array(c_l, dtype=np.float64),
            "volume": np.array(v_l, dtype=np.float64),
        }
        tech = isf._extract_intraday_technicals(intra_bundle, target_day, cutoff_time=time(9, 34))
        self.assertAlmostEqual(tech["or_high"], 1015.0)
        self.assertAlmostEqual(tech["or_low"], 995.0)
        self.assertAlmostEqual(tech["current_15m_volume"], 300_000.0)
        self.assertAlmostEqual(tech["pullback_5m_low"], 1004.0)

        # Verify partial 15m bucket guard: at 10:15 (only 1 bar in 10:15-10:30),
        # must evaluate the completed 10:00-10:15 15m bucket instead of the 1-minute stub.
        ts_1015, o_2, h_2, l_2, c_2, v_2 = [], [], [], [], [], []
        for m in range(61):  # 09:15 through 10:15 inclusive
            t = (datetime.combine(target_day, time(9, 15)) + timedelta(minutes=m)).time()
            ts_1015.append(ist_epoch_sec(target_day, t))
            o_2.append(1000.0)
            h_2.append(1010.0)
            l_2.append(995.0)
            c_2.append(1005.0)
            # 10:00-10:14 (m=45..59) has 25,000/min = 375,000; 10:15 (m=60) stub has 5,000
            v_2.append(5_000.0 if m == 60 else (25_000.0 if 45 <= m < 60 else 10_000.0))
        bundle_1015 = {
            "ts_sec": np.array(ts_1015, dtype=np.int64),
            "open": np.array(o_2, dtype=np.float64),
            "high": np.array(h_2, dtype=np.float64),
            "low": np.array(l_2, dtype=np.float64),
            "close": np.array(c_2, dtype=np.float64),
            "volume": np.array(v_2, dtype=np.float64),
        }
        tech_1015 = isf._extract_intraday_technicals(bundle_1015, target_day, cutoff_time=time(10, 15))
        self.assertAlmostEqual(tech_1015["current_15m_volume"], 375_000.0)
        self.assertEqual(tech_1015["bucket_sec_of_day"], 10 * 3600)

    def test_paper_simulation_entry_sl_mis_squareoff_and_idempotency(self):
        target_day = date(2026, 12, 1)
        payload = {
            "screener_metadata": {"trade_regime": "ACTIVE", "macro_bias": "BULLISH"},
            "watchlist": [
                {
                    "rank": 1,
                    "ticker": "RELIANCE",
                    "sector": "ENERGY",
                    "direction": "LONG",
                    "execution_parameters": {
                        "entry_trigger_price": 1000.0,
                        "stop_loss_price": 985.0,
                        "calculated_quantity": 50,
                    },
                },
                {
                    "rank": 2,
                    "ticker": "INFY",
                    "sector": "IT",
                    "direction": "SHORT",
                    "execution_parameters": {
                        "entry_trigger_price": 1500.0,
                        "stop_loss_price": 1515.0,
                        "calculated_quantity": 30,
                    },
                },
            ],
        }

        # RELIANCE triggers at 10:00 (1000.0) and closes at 15:10 MIS_SQUAREOFF (1020.0) -> +1000 gross
        # INFY triggers at 10:05 (1500.0) and hits SL at 10:30 (1515.0) -> -450 gross
        rel_bars = [
            (time(9, 40), 995.0, 998.0, 994.0, 996.0),
            (time(10, 0), 998.0, 1002.0, 997.0, 1001.0),
            (time(15, 10), 1018.0, 1022.0, 1017.0, 1020.0),
        ]
        infy_bars = [
            (time(10, 5), 1502.0, 1503.0, 1499.0, 1500.0),
            (time(10, 30), 1512.0, 1517.0, 1511.0, 1516.0),
            (time(15, 10), 1520.0, 1522.0, 1518.0, 1519.0),
        ]

        def _to_bundle(bars):
            return {
                "ts_sec": np.array([ist_epoch_sec(target_day, t) for t, *_ in bars], dtype=np.int64),
                "open": np.array([b[1] for b in bars], dtype=np.float64),
                "high": np.array([b[2] for b in bars], dtype=np.float64),
                "low": np.array([b[3] for b in bars], dtype=np.float64),
                "close": np.array([b[4] for b in bars], dtype=np.float64),
            }

        bundles = {"RELIANCE.NS": _to_bundle(rel_bars), "INFY.NS": _to_bundle(infy_bars)}
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            trades_1, events_1 = isp.evaluate_and_record_paper_watchlist(
                payload, bundles, target_day=target_day, cutoff_time=time(15, 15), log_dir=tmp_dir
            )
            self.assertEqual(len(trades_1), 2)
            rel_row = trades_1[trades_1["Ticker"] == "RELIANCE"].iloc[0]
            infy_row = trades_1[trades_1["Ticker"] == "INFY"].iloc[0]

            self.assertEqual(rel_row["Status"], "CLOSED")
            self.assertEqual(rel_row["Exit_Reason"], "MIS_SQUAREOFF")
            self.assertAlmostEqual(float(rel_row["Gross_PnL_INR"]), 1000.0, places=2)
            self.assertLess(float(rel_row["Net_PnL_INR"]), 1000.0)

            self.assertEqual(infy_row["Status"], "CLOSED")
            self.assertEqual(infy_row["Exit_Reason"], "STOP_LOSS")
            self.assertAlmostEqual(float(infy_row["Gross_PnL_INR"]), -450.0, places=2)

            # Second identical evaluation must be strictly idempotent (same row & event count)
            trades_2, events_2 = isp.evaluate_and_record_paper_watchlist(
                payload, bundles, target_day=target_day, cutoff_time=time(15, 15), log_dir=tmp_dir
            )
            self.assertEqual(len(trades_2), len(trades_1))
            self.assertEqual(len(events_2), len(events_1))
            self.assertTrue((tmp_dir / f"watchlist_{target_day.isoformat()}.json").exists())

    def test_nse_archive_and_nextapi_parsers(self):
        reg_csv = "\n".join(
            [
                "ScripCode,Symbol,Nse Exclusive,Status,Series,GSM,Long_Term_Additional_Surveillance_Measure (Long Term ASM),Unsolicited_SMS,Insolvency_Resolution_Process(IRP),Short_Term_Additional_Surveillance_Measure (Short Term ASM)",
                "NA,RELIANCE,N,A,EQ,100,100,100,100,100",
                "NA,AGIIL,N,A,EQ,100,100,100,100,1",
                "NA,BLISSGVS,N,A,EQ,100,4,100,100,100",
                "NA,BLUECHIP,N,A,BE,2,100,100,100,100",
            ]
        )
        surv = isf._parse_reg_ind_surveillance_csv(reg_csv)
        self.assertEqual(surv["st_asm"], {"AGIIL"})
        self.assertEqual(surv["lt_asm"], {"BLISSGVS"})
        self.assertEqual(surv["gsm"], {"BLUECHIP"})
        self.assertNotIn("RELIANCE", surv["st_asm"] | surv["lt_asm"] | surv["gsm"])

        sec_csv = "\n".join(
            [
                "Symbol,Series,Security Name,Band,Remarks",
                "RELIANCE,EQ,RELIANCE INDUSTRIES LIMITED,No Band,-",
                "SMALLCAP,EQ,SMALL CAP LTD,5,-",
            ]
        )
        bands = isf._parse_sec_list_bands(sec_csv)
        self.assertEqual(bands["RELIANCE"]["series"], "EQ")
        self.assertIsNone(bands["RELIANCE"]["static_band_pct"])
        self.assertEqual(bands["SMALLCAP"]["static_band_pct"], 5.0)

        sector_csv = "\n".join(
            [
                "Company Name,Industry,Symbol,Series,ISIN Code",
                "HDFC Bank Ltd.,Financial Services,HDFCBANK,EQ,INE040A01034",
            ]
        )
        self.assertEqual(isf._parse_sector_csv(sector_csv, sector_label="BANKING"), {"HDFCBANK": "BANKING"})
        self.assertEqual(isf._parse_sector_csv(sector_csv, sector_label=None), {"HDFCBANK": "FINANCIAL SERVICES"})

        nextapi_payload = {
            "equityResponse": [
                {
                    "orderBook": {"buyPrice1": 1369.0, "sellPrice1": 1369.5},
                    "metaData": {"series": "EQ"},
                    "priceInfo": {"priceBand": "1245.10-1521.70", "ppriceBand": "No Band"},
                }
            ]
        }
        q_parsed = isf._parse_nextapi_quote_entry(nextapi_payload)
        self.assertIsNotNone(q_parsed)
        self.assertAlmostEqual(q_parsed["best_bid"], 1369.0)
        self.assertAlmostEqual(q_parsed["best_ask"], 1369.5)
        self.assertAlmostEqual(q_parsed["lower_circuit"], 1245.10)
        self.assertAlmostEqual(q_parsed["upper_circuit"], 1521.70)
        self.assertIsNone(q_parsed["static_band_pct"])
        self.assertEqual(q_parsed["series"], "EQ")

    def test_upstox_and_fivepaisa_wss_depth_and_watchlist_bundles(self):
        today = date(2026, 12, 1)
        now_ist = IST.localize(datetime(2026, 12, 1, 10, 5))
        t_ms = str(int(now_ist.timestamp() * 1000))
        t_915_ms = str(int(IST.localize(datetime(2026, 12, 1, 9, 15)).timestamp() * 1000))
        t_1004_ms = str(int(IST.localize(datetime(2026, 12, 1, 10, 4)).timestamp() * 1000))

        # 1. UpstoxMarketStream ingests marketLevel.bidAskQuote L1 depth + I1 1m OHLCV bars
        u_stream = UpstoxMarketStream("tok_wss_test", {"NSE_EQ|INE002": "RELIANCE.NS"})
        u_stream._connected = True
        u_stream._started = True
        u_stream._on_message(
            {
                "currentTs": t_ms,
                "feeds": {
                    "NSE_EQ|INE002": {
                        "fullFeed": {
                            "marketFF": {
                                "ltpc": {"ltp": 1372.5, "ltt": t_ms},
                                "marketLevel": {
                                    "bidAskQuote": [
                                        {"bidP": 1372.4, "bidQ": 120, "askP": 1372.6, "askQ": 85}
                                    ]
                                },
                                "atp": 1370.1,
                                "vtt": 500000,
                                "marketOHLC": {
                                    "ohlc": [
                                        {
                                            "interval": "1d",
                                            "ts": t_915_ms,
                                            "open": 1365.0,
                                            "high": 1375.0,
                                            "low": 1364.0,
                                            "close": 1372.5,
                                            "vol": 500000,
                                        },
                                        {
                                            "interval": "I1",
                                            "ts": t_1004_ms,
                                            "open": 1371.0,
                                            "high": 1373.0,
                                            "low": 1370.5,
                                            "close": 1372.5,
                                            "vol": 12000,
                                        },
                                    ]
                                },
                            }
                        }
                    }
                },
            }
        )
        u_q = u_stream.get_live_quote("RELIANCE.NS")
        self.assertIsNotNone(u_q)
        self.assertAlmostEqual(u_q["best_bid"], 1372.4)
        self.assertAlmostEqual(u_q["best_ask"], 1372.6)
        u_bundle = u_stream.get_minute_ohlc_bundle("RELIANCE.NS", today)
        self.assertIsNotNone(u_bundle)
        self.assertEqual(len(u_bundle["ts_sec"]), 2)

        # 2. FivePaisaMarketStream ingests BidRate / OffRate L1 depth + builds live 1m bar
        fp_stream = FivePaisaMarketStream("fp_tok", "501234", {"2885": "RELIANCE.NS"})
        fp_stream._connected = True
        fp_stream._started = True
        fp_stream._on_message(
            [
                {
                    "Token": 2885,
                    "LastRate": 1372.5,
                    "TotalQty": 510000,
                    "OpenRate": 1365.0,
                    "High": 1375.0,
                    "Low": 1364.0,
                    "AverageRate": 1370.2,
                    "BidRate": 1372.3,
                    "OffRate": 1372.6,
                    "TickDt": f"/Date({int(now_ist.timestamp() * 1000)})/",
                }
            ]
        )
        fp_q = fp_stream.get_live_quote("RELIANCE.NS")
        self.assertIsNotNone(fp_q)
        self.assertAlmostEqual(fp_q["best_bid"], 1372.3)
        self.assertAlmostEqual(fp_q["best_ask"], 1372.6)
        fp_bundle = fp_stream.get_minute_ohlc_bundle("RELIANCE.NS", today)
        self.assertIsNotNone(fp_bundle)
        self.assertGreaterEqual(len(fp_bundle["ts_sec"]), 1)

        # 3. fetch_watchlist_intraday_bars serves in-memory WSS bundles with 0 REST calls once seeded
        u_stream.seed_symbol_intraday_ohlc(
            today,
            "RELIANCE.NS",
            {
                "ts_sec": np.array([ist_epoch_sec(today, time(9, 15))], dtype=np.int64),
                "open": np.array([1365.0]),
                "high": np.array([1368.0]),
                "low": np.array([1364.0]),
                "close": np.array([1367.0]),
                "volume": np.array([15000.0]),
            },
        )
        up_prov = UpstoxProvider(access_token="tok_wss_test", use_live_ws=True)
        fp_prov = FivePaisaProvider(access_token="fp_tok", client_code="501234", use_live_ws=True)
        with (
            patch("core.intraday_screener_feeds.is_wss_active_window", return_value=True),
            patch("core.intraday_screener_feeds.resolve_instrument_keys", return_value=({"RELIANCE.NS": "NSE_EQ|INE002"}, {"NSE_EQ|INE002": "RELIANCE.NS"})),
            patch("core.intraday_screener_feeds.get_or_start_upstox_stream", return_value=u_stream),
            patch("core.intraday_screener_feeds.resolve_scrip_codes", return_value=({"RELIANCE.NS": "2885"}, {"2885": "RELIANCE.NS"})),
            patch("core.intraday_screener_feeds.get_or_start_fivepaisa_stream", return_value=fp_stream),
            patch.object(up_prov, "fetch_bars", side_effect=AssertionError("Connected WSS must not call REST fetch_bars")),
            patch.object(fp_prov, "fetch_bars", return_value=({}, set())),
            patch("core.intraday_screener_feeds.datetime") as mock_dt,
        ):
            mock_dt.now.return_value = now_ist
            mock_dt.fromtimestamp = datetime.fromtimestamp
            ws_b_u, ws_stat_u = isf.fetch_watchlist_intraday_bars(["RELIANCE"], target_day=today, provider=up_prov, is_replay=False)
            self.assertTrue(ws_stat_u["ws_connected"])
            self.assertIn("RELIANCE.NS", ws_b_u)

            ws_b_fp, ws_stat_fp = isf.fetch_watchlist_intraday_bars(["RELIANCE"], target_day=today, provider=fp_prov, is_replay=False)
            self.assertTrue(ws_stat_fp["ws_connected"])
            self.assertIn("RELIANCE.NS", ws_b_fp)

        # 4. _fetch_upstox_depth_and_circuits converts 0.0 post-close depth prices to None
        mock_resp = type("Resp", (), {
            "status_code": 200,
            "content": json.dumps({
                "status": "success",
                "data": {
                    "NSE_EQ:RELIANCE": {
                        "instrument_token": "NSE_EQ|INE002",
                        "upper_circuit_limit": 1414.2,
                        "lower_circuit_limit": 1332.0,
                        "depth": {
                            "buy": [{"price": 1369.1, "quantity": 10}],
                            "sell": [{"price": 0.0, "quantity": 0}],
                        },
                    }
                },
            }).encode("utf-8"),
        })()
        with (
            patch("core.intraday_screener_feeds.resolve_instrument_keys", return_value=({"RELIANCE.NS": "NSE_EQ|INE002"}, {"NSE_EQ|INE002": "RELIANCE.NS"})),
            patch("core.intraday_screener_feeds.requests.get", return_value=mock_resp),
        ):
            parsed_depth = isf._fetch_upstox_depth_and_circuits(["RELIANCE.NS"], "tok_dummy")
            self.assertAlmostEqual(parsed_depth["RELIANCE"]["best_bid"], 1369.1)
            self.assertIsNone(parsed_depth["RELIANCE"]["best_ask"])

    def test_upstox_smartlist_and_batch_rank_pools(self):
        # 1. Upstox Smartlist Futures mover pool mapping
        fut_map = {
            "RELIANCE": [{"key": "NSE_FO|111", "expiry": 999, "lot_size": 250}],
            "INFY": [{"key": "NSE_FO|222", "expiry": 999, "lot_size": 400}],
            "SBIN": [{"key": "NSE_FO|333", "expiry": 999, "lot_size": 750}],
        }

        def _fake_smartlist_get(url, headers=None, timeout=8):
            if "PRICE_GAINERS" in url:
                body = {"status": "success", "data": {"smartlist": [{"instrument_key": "NSE_FO|111", "price": {"change_pct": 3.4}}]}}
            elif "PRICE_LOSERS" in url:
                body = {"status": "success", "data": {"smartlist": [{"instrument_key": "NSE_FO|222", "price": {"change_pct": -2.8}}]}}
            else:
                body = {"status": "success", "data": {"smartlist": [{"instrument_key": "NSE_FO|333", "price": {"change_pct": 1.9}}]}}
            return type("Resp", (), {"status_code": 200, "content": json.dumps(body).encode("utf-8")})()

        with (
            patch("core.intraday_screener_feeds.get_upstox_nse_fut_map", return_value=fut_map),
            patch("core.intraday_screener_feeds.requests.get", side_effect=_fake_smartlist_get),
        ):
            syms, hints, warns = isf.fetch_upstox_smartlist_movers("tok_dummy", max_symbols=10)
            self.assertEqual(set(syms), {"RELIANCE", "INFY", "SBIN"})
            self.assertEqual(warns, [])
            self.assertAlmostEqual(hints["RELIANCE"]["nse_pct_chg"], 3.4)
            self.assertAlmostEqual(hints["INFY"]["nse_pct_chg"], -2.8)

        # 2. Upstox 1-call Batch Rank pool across F&O symbols + reusable depth_map
        batch_payload = {
            "status": "success",
            "data": {
                "NSE_EQ:RELIANCE": {
                    "instrument_token": "NSE_EQ|INE002",
                    "last_price": 1380.0,
                    "net_change": 40.0,  # +2.99%
                    "volume": 5_000_000,
                    "average_price": 1370.0,
                    "upper_circuit_limit": 1500.0,
                    "lower_circuit_limit": 1240.0,
                    "depth": {"buy": [{"price": 1379.9}], "sell": [{"price": 1380.1}]},
                },
                "NSE_EQ:INFY": {
                    "instrument_token": "NSE_EQ|INE009",
                    "last_price": 1800.0,
                    "net_change": -5.0,  # -0.28%
                    "volume": 500_000,
                    "average_price": 1801.0,
                    "upper_circuit_limit": 1980.0,
                    "lower_circuit_limit": 1620.0,
                    "depth": {"buy": [{"price": 1799.8}], "sell": [{"price": 1800.2}]},
                },
            },
        }
        batch_resp = type("Resp", (), {"status_code": 200, "content": json.dumps(batch_payload).encode("utf-8")})()
        with (
            patch(
                "core.intraday_screener_feeds.resolve_instrument_keys",
                return_value=(
                    {"RELIANCE.NS": "NSE_EQ|INE002", "INFY.NS": "NSE_EQ|INE009"},
                    {"NSE_EQ|INE002": "RELIANCE.NS", "NSE_EQ|INE009": "INFY.NS"},
                ),
            ),
            patch("core.intraday_screener_feeds.requests.get", return_value=batch_resp),
        ):
            ranked, b_hints, b_depth, b_warns = isf.fetch_upstox_fno_batch_ranked_pool(
                ["RELIANCE.NS", "INFY.NS"], "tok_dummy", max_symbols=5
            )
            self.assertEqual(ranked, ["RELIANCE", "INFY"])
            self.assertEqual(b_warns, [])
            self.assertAlmostEqual(b_depth["RELIANCE"]["best_bid"], 1379.9)
            self.assertGreater(b_hints["RELIANCE"]["today_turnover_inr"], 6_000_000_000.0)


class TestIntradayScreenerUI(unittest.TestCase):
    def test_streamlit_page_smoke_and_run(self):
        page_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "app_pages", "intraday_screener.py")
        )
        fake_inputs = {
            "target_day": date(2026, 12, 1),
            "cutoff_time": time(10, 15),
            "is_replay": True,
            "intra_interval": "1m",
            "macro": _make_macro(),
            "candidates": [
                _make_valid_candidate("TATAMOTORS", "AUTO"),
                _make_valid_candidate("INFY", "IT"),
            ],
            "intra_bundles": {},
            "feed_warnings": [],
        }

        with tempfile.TemporaryDirectory() as tmp:
            at = AppTest.from_file(page_path, default_timeout=15)
            with (
                patch("core.holidays.get_holidays", return_value=set()),
                patch("core.holidays.get_previous_trading_day", return_value=date(2026, 12, 1)),
                patch("core.intraday_screener_feeds.collect_live_screener_inputs", return_value=fake_inputs),
                patch("core.intraday_screener_paper.DEFAULT_PAPER_DIR", Path(tmp)),
            ):
                at.run()
                self.assertEqual(list(at.exception), [])
                run_btns = [b for b in at.button if b.label == "Run screener"]
                self.assertEqual(len(run_btns), 1)
                run_btns[0].click().run()
                self.assertEqual(list(at.exception), [])
                self.assertIsNotNone(at.session_state.isv2_result)
                self.assertEqual(
                    at.session_state.isv2_result["payload"]["screener_metadata"]["trade_regime"],
                    isc.REGIME_ACTIVE,
                )
                self.assertEqual(len(at.session_state.isv2_result["payload"]["watchlist"]), 2)

    def test_app_navigation_switches_to_new_screener_page(self):
        app_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app.py"))
        at = AppTest.from_file(app_path, default_timeout=15)
        with (
            patch("core.holidays.get_holidays", return_value=set()),
            patch("core.holidays.get_previous_trading_day", return_value=date(2026, 12, 1)),
            patch("core.universe.get_fno_universe", return_value=(["RELIANCE.NS"], "Mock")),
        ):
            at.run()
            self.assertEqual(list(at.exception), [])
            at.switch_page("app_pages/intraday_screener.py").run()
            self.assertEqual(list(at.exception), [])
            self.assertTrue(any("Intraday Stock Screener" in t.value for t in at.title))

    def test_ui_live_wss_auto_arm_and_monitor_refresh(self):
        page_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "app_pages", "intraday_screener.py")
        )
        today = date(2026, 12, 1)
        fake_inputs = {
            "target_day": today,
            "cutoff_time": time(10, 15),
            "is_replay": False,
            "intra_interval": "1m",
            "macro": _make_macro(),
            "candidates": [
                _make_valid_candidate("TATAMOTORS", "AUTO"),
                _make_valid_candidate("INFY", "IT"),
            ],
            "intra_bundles": {},
            "feed_warnings": [],
            "ws_status": {"ws_connected": True, "ws_started": True, "ticks": 42, "mode": "wss"},
        }
        ws_state = {"ws_connected": True, "ws_started": True, "ticks": 42, "symbols_with_ticks": 2}
        mon_bars = {
            "TATAMOTORS.NS": {
                "ts_sec": np.array([ist_epoch_sec(today, time(10, 16))], dtype=np.int64),
                "open": np.array([981.0]),
                "high": np.array([983.0]),
                "low": np.array([980.0]),
                "close": np.array([982.5]),
                "volume": np.array([15000.0]),
            },
            "INFY.NS": {
                "ts_sec": np.array([ist_epoch_sec(today, time(10, 16))], dtype=np.int64),
                "open": np.array([981.0]),
                "high": np.array([984.0]),
                "low": np.array([980.5]),
                "close": np.array([983.0]),
                "volume": np.array([12000.0]),
            },
        }

        with tempfile.TemporaryDirectory() as tmp:
            at = AppTest.from_file(page_path, default_timeout=15)
            with (
                patch("core.holidays.get_holidays", return_value=set()),
                patch("core.holidays.get_previous_trading_day", return_value=today),
                patch("core.holidays.is_wss_active_window", return_value=True),
                patch("providers.get_upstox_stream_status", side_effect=lambda tok: dict(ws_state) if tok else None),
                patch("core.intraday_screener_feeds.collect_live_screener_inputs", return_value=fake_inputs),
                patch("core.intraday_screener_feeds.fetch_watchlist_intraday_bars", return_value=(mon_bars, ws_state)),
                patch("core.intraday_screener_paper.DEFAULT_PAPER_DIR", Path(tmp)),
            ):
                at.session_state.upstox_access_token = "TOK_LIVE_WSS_V2"
                at.run()
                [c for c in at.segmented_control if c.label == "Market data feed"][0].set_value("Upstox v3").run()
                self.assertEqual(list(at.exception), [])
                self.assertTrue(at.session_state.isv2_use_live_ws)
                self.assertTrue(at.session_state.isv2_auto_refresh)

                [b for b in at.button if b.label == "Run screener"][0].click().run()
                self.assertEqual(list(at.exception), [])
                [b for b in at.button if b.label == "Refresh monitor"][0].click().run()
                self.assertEqual(list(at.exception), [])
                trades = at.session_state.isv2_paper_trades
                self.assertIsNotNone(trades)
                self.assertTrue((trades["Status"] == "OPEN").any())

    def test_paper_open_pnl_reconciliation_and_summary(self):
        target_day = date(2026, 12, 1)
        payload = {
            "screener_metadata": {"trade_regime": "ACTIVE", "macro_bias": "BULLISH"},
            "watchlist": [
                {
                    "rank": 1,
                    "ticker": "RELIANCE",
                    "sector": "ENERGY",
                    "direction": "LONG",
                    "execution_parameters": {
                        "entry_trigger_price": 1000.0,
                        "stop_loss_price": 980.0,
                        "calculated_quantity": 20,
                    },
                },
                {
                    "rank": 2,
                    "ticker": "TCS",
                    "sector": "IT",
                    "direction": "SHORT",
                    "execution_parameters": {
                        "entry_trigger_price": 2000.0,
                        "stop_loss_price": 2030.0,
                        "calculated_quantity": 10,
                    },
                },
                {
                    "rank": 3,
                    "ticker": "HDFCBANK",
                    "sector": "FINANCIALS",
                    "direction": "LONG",
                    "execution_parameters": {
                        "entry_trigger_price": 1700.0,
                        "stop_loss_price": 1680.0,
                        "calculated_quantity": 15,
                    },
                },
            ],
        }

        def _bars(rows):
            return {
                "ts_sec": np.array([ist_epoch_sec(target_day, t) for t, *_ in rows], dtype=np.int64),
                "open": np.array([r[1] for r in rows], dtype=np.float64),
                "high": np.array([r[2] for r in rows], dtype=np.float64),
                "low": np.array([r[3] for r in rows], dtype=np.float64),
                "close": np.array([r[4] for r in rows], dtype=np.float64),
            }

        # RELIANCE hits SL at 10:15 -> CLOSED; TCS triggers short at 10:00 and stays OPEN at 11:00; HDFCBANK never triggers
        bundles = {
            "RELIANCE.NS": _bars([(time(9, 45), 999.0, 1002.0, 998.0, 1001.0), (time(10, 15), 982.0, 983.0, 978.0, 979.0)]),
            "TCS.NS": _bars([(time(10, 0), 2002.0, 2004.0, 1998.0, 1999.0), (time(11, 0), 1995.0, 1997.0, 1990.0, 1992.0)]),
            "HDFCBANK.NS": _bars([(time(10, 0), 1690.0, 1695.0, 1688.0, 1691.0)]),
        }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            trades_df, _ = isp.evaluate_and_record_paper_watchlist(
                payload, bundles, target_day=target_day, cutoff_time=time(11, 5), log_dir=tmp_dir
            )
            open_row = trades_df[trades_df["Ticker"] == "TCS"].iloc[0]
            closed_row = trades_df[trades_df["Ticker"] == "RELIANCE"].iloc[0]
            pend_row = trades_df[trades_df["Ticker"] == "HDFCBANK"].iloc[0]

            self.assertEqual(open_row["Status"], "OPEN")
            self.assertGreater(float(open_row["Costs_INR"]), 0.0)
            self.assertAlmostEqual(
                float(open_row["Gross_PnL_INR"]) - float(open_row["Costs_INR"]),
                float(open_row["Net_PnL_INR"]),
                places=2,
            )
            self.assertAlmostEqual(float(open_row["Net_PnL_INR"]), float(open_row["Live_MTM_INR"]), places=2)

            self.assertEqual(closed_row["Status"], "CLOSED")
            self.assertEqual(pend_row["Status"], "PENDING_TRIGGER")
            self.assertAlmostEqual(float(pend_row["Net_PnL_INR"]), 0.0, places=2)

            summary = isp.summarize_paper_pnl(trades_df, date_filter=target_day)
            self.assertEqual(summary["closed_count"], 1)
            self.assertEqual(summary["open_count"], 1)
            self.assertEqual(summary["pending_count"], 1)
            self.assertAlmostEqual(summary["realized_net_inr"], float(closed_row["Net_PnL_INR"]), places=2)
            self.assertAlmostEqual(summary["unrealized_net_inr"], float(open_row["Net_PnL_INR"]), places=2)
            self.assertAlmostEqual(
                summary["total_net_inr"],
                round(summary["realized_net_inr"] + summary["unrealized_net_inr"], 2),
                places=2,
            )
            self.assertAlmostEqual(
                summary["total_gross_inr"] - summary["total_costs_inr"],
                summary["total_net_inr"],
                places=2,
            )

            # Verify legacy CSV with OPEN row missing Costs_INR/Net_PnL_INR auto-reconciles on load
            legacy_df = trades_df.copy()
            legacy_df.loc[legacy_df["Ticker"] == "TCS", "Costs_INR"] = 0.0
            legacy_df.loc[legacy_df["Ticker"] == "TCS", "Net_PnL_INR"] = 0.0
            legacy_df.to_csv(tmp_dir / isp.PAPER_TRADES_FILENAME, index=False)
            reloaded = isp.load_paper_trades(tmp_dir)
            reloaded_open = reloaded[reloaded["Ticker"] == "TCS"].iloc[0]
            self.assertGreater(float(reloaded_open["Costs_INR"]), 0.0)
            self.assertAlmostEqual(float(reloaded_open["Net_PnL_INR"]), float(open_row["Net_PnL_INR"]), places=2)

    def test_paper_replace_date_preserves_other_dates_and_daily_summary(self):
        day1 = date(2026, 11, 28)
        day2 = date(2026, 12, 1)

        def _payload(ticker):
            return {
                "screener_metadata": {"trade_regime": "ACTIVE", "macro_bias": "BULLISH"},
                "watchlist": [
                    {
                        "rank": 1,
                        "ticker": ticker,
                        "sector": "AUTO",
                        "direction": "LONG",
                        "execution_parameters": {
                            "entry_trigger_price": 500.0,
                            "stop_loss_price": 490.0,
                            "calculated_quantity": 20,
                        },
                    }
                ],
            }

        def _bundles(day_d, ticker):
            return {
                f"{ticker}.NS": {
                    "ts_sec": np.array(
                        [ist_epoch_sec(day_d, time(9, 45)), ist_epoch_sec(day_d, time(15, 10))],
                        dtype=np.int64,
                    ),
                    "open": np.array([499.0, 512.0]),
                    "high": np.array([502.0, 515.0]),
                    "low": np.array([498.0, 510.0]),
                    "close": np.array([501.0, 514.0]),
                }
            }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            isp.evaluate_and_record_paper_watchlist(
                _payload("STOCKA"), _bundles(day1, "STOCKA"), target_day=day1, cutoff_time=time(15, 20), log_dir=tmp_dir
            )
            isp.evaluate_and_record_paper_watchlist(
                _payload("STOCKB"), _bundles(day2, "STOCKB"), target_day=day2, cutoff_time=time(15, 20), log_dir=tmp_dir
            )
            # Re-run day2 with replace_date=True -> STOCKB replaced by STOCKC, day1 STOCKA intact
            trades_after, _ = isp.evaluate_and_record_paper_watchlist(
                _payload("STOCKC"),
                _bundles(day2, "STOCKC"),
                target_day=day2,
                cutoff_time=time(15, 20),
                log_dir=tmp_dir,
                replace_date=True,
            )
            self.assertEqual(set(trades_after["Ticker"]), {"STOCKA", "STOCKC"})

            daily = isp.summarize_paper_by_date(trades_after)
            self.assertEqual(list(daily["Date"]), [day2.isoformat(), day1.isoformat()])

            # Scoped clear removes only day2 logs and preserves day1
            isp.clear_paper_logs(tmp_dir, date_filter=day2)
            remaining = isp.load_paper_trades(tmp_dir)
            self.assertEqual(set(remaining["Date"].astype(str)), {day1.isoformat()})

    def test_ui_replay_at_0935_simulates_full_session_and_scoping(self):
        page_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "app_pages", "intraday_screener.py")
        )
        prev_day = date(2026, 11, 28)
        replay_day = date(2026, 11, 30)

        def _mk_bars(day_d, exit_close):
            return {
                "ts_sec": np.array(
                    [
                        ist_epoch_sec(day_d, time(9, 20)),
                        ist_epoch_sec(day_d, time(9, 45)),
                        ist_epoch_sec(day_d, time(15, 10)),
                    ],
                    dtype=np.int64,
                ),
                "open": np.array([972.0, 979.0, 995.0]),
                "high": np.array([978.0, 983.0, exit_close + 2.0]),
                "low": np.array([970.0, 978.0, exit_close - 2.0]),
                "close": np.array([976.0, 982.0, exit_close]),
                "volume": np.array([10000.0, 15000.0, 20000.0]),
            }

        fake_replay_inputs = {
            "target_day": replay_day,
            "cutoff_time": time(9, 35),
            "is_replay": True,
            "intra_interval": "5m",
            "macro": _make_macro(),
            "candidates": [
                _make_valid_candidate("TATAMOTORS", "AUTO"),
                _make_valid_candidate("INFY", "IT"),
            ],
            "intra_bundles": {
                "TATAMOTORS.NS": _mk_bars(replay_day, 1002.0),
                "INFY.NS": _mk_bars(replay_day, 996.0),
            },
            "feed_warnings": [],
            "ws_status": {},
        }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Pre-seed an earlier trading date so both "session" and "all" scopes have data
            isp.evaluate_and_record_paper_watchlist(
                {
                    "screener_metadata": {"trade_regime": "ACTIVE", "macro_bias": "BULLISH"},
                    "watchlist": [
                        {
                            "rank": 1,
                            "ticker": "OLDSTOCK",
                            "sector": "AUTO",
                            "direction": "LONG",
                            "execution_parameters": {
                                "entry_trigger_price": 980.0,
                                "stop_loss_price": 965.0,
                                "calculated_quantity": 10,
                            },
                        }
                    ],
                },
                {"OLDSTOCK.NS": _mk_bars(prev_day, 990.0)},
                target_day=prev_day,
                cutoff_time=time(15, 20),
                log_dir=tmp_dir,
            )

            at = AppTest.from_file(page_path, default_timeout=15)
            with (
                patch("core.holidays.get_holidays", return_value=set()),
                patch("core.holidays.get_previous_trading_day", return_value=replay_day),
                patch("core.holidays.is_wss_active_window", return_value=False),
                patch("core.intraday_screener_feeds.collect_live_screener_inputs", return_value=fake_replay_inputs),
                patch("core.intraday_screener_paper.DEFAULT_PAPER_DIR", tmp_dir),
            ):
                at.run()
                [c for c in at.segmented_control if c.label == "Session mode"][0].set_value("Historical Replay").run()
                self.assertEqual(list(at.exception), [])

                [b for b in at.button if b.label == "Run screener"][0].click().run()
                self.assertEqual(list(at.exception), [])

                meta = at.session_state.isv2_feed_meta
                self.assertEqual(meta["cutoff_time"], "09:35")
                self.assertEqual(meta["paper_cutoff_time"], "15:20")

                trades = at.session_state.isv2_paper_trades
                replay_rows = trades[trades["Date"] == replay_day.isoformat()]
                self.assertEqual(len(replay_rows), 2)
                self.assertTrue((replay_rows["Status"] == "CLOSED").all())
                self.assertTrue((replay_rows["Exit_Reason"] == "MIS_SQUAREOFF").all())

                metric_labels = {m.label for m in at.metric}
                self.assertIn("Realized net (Closed)", metric_labels)
                self.assertIn("Unrealized MTM (Open)", metric_labels)
                self.assertIn("Combined net P&L", metric_labels)
                self.assertIn("Book breakdown", metric_labels)

                # Switch Paper P&L scope from "session" to "all"
                [c for c in at.segmented_control if c.label == "Paper P&L scope"][0].set_value("all").run()
                self.assertEqual(list(at.exception), [])
                self.assertTrue(any("Daily paper P&L summary" in sh.value for sh in at.subheader))


if __name__ == "__main__":
    unittest.main(verbosity=2)
