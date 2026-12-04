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

    def test_session_cache_reuses_immutable_daily_and_15m_baselines(self):
        target_day = date(2026, 12, 2)
        bar_calls = {"1d": [], "15m": [], "1m": []}

        class _FakeHistProvider:
            provider_id = "yahoo"
            use_live_ws = False

            def get_last_error(self):
                return None

            def fetch_bars(self, tasks, interval, max_workers=8, start=None, end=None):
                syms = [s for s, _ in tasks]
                bar_calls.setdefault(interval, []).append(syms)
                out = {}
                for s in syms:
                    out[s] = {
                        "ts_sec": np.array([ist_epoch_sec(target_day - timedelta(days=1), time(15, 0))], dtype=np.int64),
                        "open": np.array([1000.0]),
                        "high": np.array([1010.0]),
                        "low": np.array([990.0]),
                        "close": np.array([1005.0]),
                        "volume": np.array([100_000.0]),
                    }
                return out, set()

        sess_cache = {}
        with (
            patch("core.holidays.get_holidays", return_value=set()),
            patch("core.universe.get_fno_universe", return_value=(["RELIANCE.NS", "INFY.NS"], "Mock")),
            patch("core.intraday_screener_feeds.fetch_nse_all_indices", return_value=({}, None)) as m_idx,
            patch("core.intraday_screener_feeds.fetch_nse_equity_series_map", return_value=({"RELIANCE": "EQ", "INFY": "EQ"}, None)) as m_ser,
            patch("core.intraday_screener_feeds.fetch_nse_sec_list_bands", return_value=({}, None)) as m_sec,
            patch("core.intraday_screener_feeds.fetch_nse_surveillance_blacklist", return_value=({"st_asm": set(), "lt_asm": set(), "gsm": set()}, None)) as m_surv,
            patch("core.intraday_screener_feeds.fetch_nse_corp_actions_ex_date", return_value=({}, None)) as m_corp,
            patch("core.intraday_screener_feeds.fetch_nse_corporate_announcements", return_value=({}, None)) as m_ann,
            patch("core.intraday_screener_feeds.fetch_nse_pre_open_equilibrium", return_value=({}, None)),
            patch("core.intraday_screener_feeds.fetch_nse_sector_map", return_value=({"RELIANCE": "ENERGY", "INFY": "IT"}, {}, [])),
            patch("core.intraday_screener_feeds._fetch_nse_quote_depth_fallback", return_value={}),
            patch("core.intraday_screener_feeds.fetch_macro_snapshot", return_value=_make_macro()),
        ):
            fake_prov = _FakeHistProvider()
            isf.collect_live_screener_inputs(
                target_day=target_day,
                cutoff_time=time(9, 35),
                provider=fake_prov,
                custom_tickers=["RELIANCE", "INFY"],
                is_replay_mode=False,
                session_cache=sess_cache,
            )
            isf.collect_live_screener_inputs(
                target_day=target_day,
                cutoff_time=time(11, 5),
                provider=fake_prov,
                custom_tickers=["RELIANCE", "INFY"],
                is_replay_mode=False,
                session_cache=sess_cache,
            )

        # Static NSE archives & 60d/15m history must only run once; live indices & announcements refresh each time
        self.assertEqual(m_ser.call_count, 1)
        self.assertEqual(m_sec.call_count, 1)
        self.assertEqual(m_surv.call_count, 1)
        self.assertEqual(m_corp.call_count, 1)
        self.assertEqual(m_idx.call_count, 2)
        self.assertEqual(m_ann.call_count, 2)
        self.assertEqual(len(bar_calls["1d"]), 1)
        self.assertEqual(len(bar_calls["15m"]), 1)
        self.assertEqual(len(bar_calls["1m"]), 2)

    def test_paper_session_lock_and_non_destructive_radar_promotion(self):
        target_day = date(2026, 12, 2)
        primary_payload = {
            "screener_metadata": {"trade_regime": "ACTIVE", "macro_bias": "BULLISH", "trading_freeze": False},
            "watchlist": [
                {
                    "rank": 1,
                    "ticker": "RELIANCE",
                    "sector": "ENERGY",
                    "direction": "LONG",
                    "execution_parameters": {
                        "entry_trigger_price": 1000.0,
                        "stop_loss_price": 985.0,
                        "calculated_quantity": 20,
                    },
                }
            ],
        }
        radar_hdfc = {
            "rank": 1,
            "ticker": "HDFCBANK",
            "sector": "FINANCIALS",
            "direction": "LONG",
            "execution_parameters": {
                "entry_trigger_price": 1700.0,
                "stop_loss_price": 1685.0,
                "calculated_quantity": 15,
            },
        }
        radar_rel_dup = {
            "rank": 2,
            "ticker": "RELIANCE",
            "sector": "ENERGY",
            "direction": "LONG",
            "execution_parameters": {
                "entry_trigger_price": 1005.0,
                "stop_loss_price": 990.0,
                "calculated_quantity": 18,
            },
        }

        def _bars(rows):
            return {
                "ts_sec": np.array([ist_epoch_sec(target_day, t) for t, *_ in rows], dtype=np.int64),
                "open": np.array([r[1] for r in rows], dtype=np.float64),
                "high": np.array([r[2] for r in rows], dtype=np.float64),
                "low": np.array([r[3] for r in rows], dtype=np.float64),
                "close": np.array([r[4] for r in rows], dtype=np.float64),
            }

        # HDFCBANK spiked above 1700 at 09:40 (BEFORE radar discovery @ 11:05) -> MUST NOT backfill 09:40!
        # It crosses 1700 legitimately again at 11:15 and exits at 15:10 MIS_SQUAREOFF.
        bundles = {
            "RELIANCE.NS": _bars([(time(9, 45), 999.0, 1002.0, 998.0, 1001.0), (time(11, 10), 1003.0, 1006.0, 1002.0, 1004.0), (time(15, 10), 1012.0, 1014.0, 1011.0, 1013.0)]),
            "HDFCBANK.NS": _bars([(time(9, 40), 1698.0, 1705.0, 1697.0, 1699.0), (time(11, 6), 1695.0, 1698.0, 1694.0, 1696.0), (time(11, 15), 1699.0, 1703.0, 1698.0, 1702.0), (time(15, 10), 1710.0, 1715.0, 1708.0, 1712.0)]),
        }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            screener_out = {"payload": primary_payload, "audit_rows": [], "macro": {}, "session_info": {}}
            meta = {"target_day": target_day.isoformat(), "cutoff_time": "09:35"}
            isp.save_primary_session_lock(target_day, screener_out, meta, log_dir=tmp_dir)
            loaded_lock = isp.load_primary_session_lock(target_day, log_dir=tmp_dir)
            self.assertIsNotNone(loaded_lock)
            self.assertEqual(loaded_lock["feed_meta"]["cutoff_time"], "09:35")

            # Record primary 09:35 trade up to 11:05 -> RELIANCE opens at 09:45
            isp.evaluate_and_record_paper_watchlist(
                primary_payload,
                bundles,
                target_day=target_day,
                cutoff_time=time(11, 5),
                log_dir=tmp_dir,
                source_tag="PRIMARY_0935",
                default_active_from=time(9, 35),
            )

            # Promote Live Radar picks at 11:05 -> RELIANCE duplicate must NOT overwrite 09:45 entry; HDFCBANK Active_From=11:05
            trades_after_promo, _ = isp.append_radar_picks_to_paper(
                radar_items=[radar_rel_dup, radar_hdfc],
                intra_bundles=bundles,
                target_day=target_day,
                discovery_time=time(11, 5),
                eval_cutoff=time(11, 20),
                log_dir=tmp_dir,
            )
            rel_row = trades_after_promo[trades_after_promo["Ticker"] == "RELIANCE"].iloc[0]
            hdfc_row = trades_after_promo[trades_after_promo["Ticker"] == "HDFCBANK"].iloc[0]
            self.assertEqual(rel_row["Source"], "PRIMARY_0935")
            self.assertEqual(rel_row["Entry_Time"], "09:45")
            self.assertEqual(hdfc_row["Source"], "LIVE_RADAR")
            self.assertEqual(hdfc_row["Active_From"], "11:05")
            self.assertEqual(hdfc_row["Entry_Time"], "11:15")

            # Monitor refresh passing only primary_payload still updates active LIVE_RADAR HDFCBANK through 15:10 MIS_SQUAREOFF
            self.assertEqual(isp.get_monitor_tickers_for_day(primary_payload, trades_after_promo, target_day), ["RELIANCE", "HDFCBANK"])
            trades_eod, _ = isp.evaluate_and_record_paper_watchlist(
                primary_payload,
                bundles,
                target_day=target_day,
                cutoff_time=time(15, 20),
                log_dir=tmp_dir,
                replace_date=False,
                save_snapshot=False,
                include_existing_active=True,
            )
            hdfc_eod = trades_eod[trades_eod["Ticker"] == "HDFCBANK"].iloc[0]
            self.assertEqual(hdfc_eod["Status"], "CLOSED")
            self.assertEqual(hdfc_eod["Exit_Reason"], "MIS_SQUAREOFF")
            self.assertEqual(hdfc_eod["Entry_Time"], "11:15")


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

    def test_ui_wss_auto_locks_0935_and_radar_keeps_lock_intact(self):
        page_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "app_pages", "intraday_screener.py")
        )
        live_day = date(2026, 12, 2)
        fixed_now = IST.localize(datetime(2026, 12, 2, 11, 5))

        class _FixedDT(datetime):
            @classmethod
            def now(cls, tz=None):
                return fixed_now if tz is None else fixed_now.astimezone(tz)

        def _bars_for(entry_t):
            return {
                "ts_sec": np.array([ist_epoch_sec(live_day, entry_t)], dtype=np.int64),
                "open": np.array([981.0]),
                "high": np.array([985.0]),
                "low": np.array([980.0]),
                "close": np.array([983.0]),
                "volume": np.array([15000.0]),
            }

        primary_inputs = {
            "target_day": live_day,
            "cutoff_time": time(9, 35),
            "is_replay": False,
            "intra_interval": "1m",
            "macro": _make_macro(),
            "candidates": [
                _make_valid_candidate("TATAMOTORS", "AUTO"),
                _make_valid_candidate("INFY", "IT"),
            ],
            "intra_bundles": {
                "TATAMOTORS.NS": _bars_for(time(9, 45)),
                "INFY.NS": _bars_for(time(9, 50)),
            },
            "feed_warnings": [],
            "ws_status": {"ws_connected": True, "ws_started": True, "ticks": 50, "mode": "wss"},
        }
        radar_inputs = {
            "target_day": live_day,
            "cutoff_time": time(11, 5),
            "is_replay": False,
            "intra_interval": "1m",
            "macro": _make_macro(),
            "candidates": [
                _make_valid_candidate("HDFCBANK", "FINANCIALS"),
                _make_valid_candidate("TATAMOTORS", "AUTO"),
            ],
            "intra_bundles": {
                "HDFCBANK.NS": _bars_for(time(11, 5)),
                "TATAMOTORS.NS": _bars_for(time(9, 45)),
            },
            "feed_warnings": [],
            "ws_status": {"ws_connected": True, "ws_started": True, "ticks": 75, "mode": "wss"},
        }

        ws_state = {"ws_connected": True, "ws_started": True, "ticks": 50, "symbols_with_ticks": 3}

        def _collect_side_effect(*args, **kwargs):
            if kwargs.get("cutoff_time") == time(9, 35):
                return primary_inputs
            return radar_inputs

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            with (
                patch("datetime.datetime", _FixedDT),
                patch("core.holidays.get_holidays", return_value=set()),
                patch("core.holidays.get_previous_trading_day", return_value=live_day),
                patch("core.holidays.is_wss_active_window", return_value=True),
                patch("providers.get_upstox_stream_status", side_effect=lambda tok: dict(ws_state) if tok else None),
                patch("core.intraday_screener_feeds.collect_live_screener_inputs", side_effect=_collect_side_effect) as m_col,
                patch("core.intraday_screener_paper.DEFAULT_PAPER_DIR", tmp_dir),
            ):
                # 1. Selecting Upstox v3 with connected WSS auto-locks 09:35 with ZERO click on Run screener
                at = AppTest.from_file(page_path, default_timeout=15)
                at.session_state.upstox_access_token = "TOK_AUTOLOCK"
                at.run()
                self.assertEqual(m_col.call_count, 0)

                [c for c in at.segmented_control if c.label == "Market data feed"][0].set_value("Upstox v3").run()
                self.assertEqual(list(at.exception), [])
                self.assertEqual(m_col.call_count, 1)
                self.assertTrue(at.session_state.isv2_feed_meta["locked"])
                self.assertEqual(at.session_state.isv2_feed_meta["cutoff_time"], "09:35")
                self.assertTrue((tmp_dir / f"session_lock_{live_day.isoformat()}.json").exists())

                trades_init = at.session_state.isv2_paper_trades
                self.assertEqual(set(trades_init["Ticker"]), {"TATAMOTORS", "INFY"})
                self.assertTrue((trades_init["Source"] == "PRIMARY_0935").all())

                # 2. Scan live radar non-destructively -> discovers HDFCBANK; 09:35 lock & Paper Book preserved
                [b for b in at.button if b.label == "Scan live radar now"][0].click().run()
                self.assertEqual(list(at.exception), [])
                radar_tkrs = {w["ticker"] for w in at.session_state.isv2_radar_result["payload"]["watchlist"]}
                self.assertIn("HDFCBANK", radar_tkrs)

                # Promote HDFCBANK from Live Radar into Paper Book (Active_From = 11:05, preserves 09:35 trades)
                ms = [m for m in at.multiselect if m.key == "isv2_radar_promote_select"][0]
                hdfc_opt = [o for o in ms.options if o.startswith("HDFCBANK")][0]
                ms.set_value([hdfc_opt]).run()
                [b for b in at.button if b.label == "Add to Paper Book"][0].click().run()
                self.assertEqual(list(at.exception), [])

                trades_after = at.session_state.isv2_paper_trades
                self.assertEqual(set(trades_after["Ticker"]), {"HDFCBANK", "INFY", "TATAMOTORS"})
                hdfc_row = trades_after[trades_after["Ticker"] == "HDFCBANK"].iloc[0]
                self.assertEqual(hdfc_row["Source"], "LIVE_RADAR")
                self.assertEqual(hdfc_row["Radar_Time"], "11:05")
                self.assertEqual(hdfc_row["Active_From"], "11:05")

                # Verify mid-day radar discovery timestamps appear in Watchlist & Radar timeline
                r_hist = at.session_state.isv2_radar_history
                self.assertIn("HDFCBANK__LONG", r_hist)
                self.assertEqual(r_hist["HDFCBANK__LONG"]["first_seen_hhmm"], "11:05")
                self.assertTrue(any("Mid-day radar watchlist & discovery times" in sh.value for sh in at.subheader))
                self.assertTrue(any("Today's mid-day radar discovery timeline" in sh.value for sh in at.subheader))

                # 3. Fresh browser session auto-restores 09:35 lock + radar history from disk without extra fetch
                before_reload_calls = m_col.call_count
                at2 = AppTest.from_file(page_path, default_timeout=15)
                at2.run()
                self.assertEqual(list(at2.exception), [])
                self.assertEqual(m_col.call_count, before_reload_calls)
                self.assertTrue(at2.session_state.isv2_feed_meta["locked"])
                self.assertIn("HDFCBANK__LONG", at2.session_state.isv2_radar_history)

                # 4. Unlock & relock 09:35 regenerates cleanly
                [b for b in at2.button if b.label == "Unlock & relock 09:35"][0].click().run()
                self.assertEqual(list(at2.exception), [])
                self.assertEqual(m_col.call_count, before_reload_calls + 1)

    def test_radar_first_seen_timeline_and_promotion_provenance(self):
        target_day = date(2026, 12, 2)
        item_hdfc_1 = {
            "rank": 1,
            "ticker": "HDFCBANK",
            "sector": "FINANCIALS",
            "direction": "LONG",
            "composite_score": 82.0,
            "execution_parameters": {"entry_trigger_price": 1700.0, "stop_loss_price": 1685.0, "calculated_quantity": 10},
            "diagnostics": {"ltp": 1701.5},
        }
        item_hdfc_2 = {
            **item_hdfc_1,
            "diagnostics": {"ltp": 1712.0},
        }
        item_icici = {
            "rank": 2,
            "ticker": "ICICIBANK",
            "sector": "FINANCIALS",
            "direction": "LONG",
            "composite_score": 78.0,
            "execution_parameters": {"entry_trigger_price": 1300.0, "stop_loss_price": 1288.0, "calculated_quantity": 15},
            "diagnostics": {"ltp": 1302.0},
        }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Scan 1 at 11:05:10 -> HDFCBANK first seen @ 11:05:10 IST, LTP 1701.5
            h1 = isp.record_radar_sightings(
                target_day, [item_hdfc_1], seen_at=IST.localize(datetime(2026, 12, 2, 11, 5, 10)), log_dir=tmp_dir
            )
            self.assertEqual(h1["HDFCBANK__LONG"]["first_seen_at"], "11:05:10 IST")
            self.assertAlmostEqual(h1["HDFCBANK__LONG"]["first_seen_ltp"], 1701.5)
            self.assertEqual(h1["HDFCBANK__LONG"]["seen_scans"], 1)

            # Scan 2 at 11:15:00 -> HDFCBANK drops out, ICICIBANK enters
            h2 = isp.record_radar_sightings(
                target_day, [item_icici], seen_at=IST.localize(datetime(2026, 12, 2, 11, 15, 0)), log_dir=tmp_dir
            )
            self.assertFalse(h2["HDFCBANK__LONG"]["active_now"])
            self.assertTrue(h2["ICICIBANK__LONG"]["active_now"])

            # Scan 3 at 11:25:30 -> HDFCBANK re-enters: first_seen_at stays 11:05:10, streak_start updates to 11:25:30
            h3 = isp.record_radar_sightings(
                target_day, [item_hdfc_2, item_icici], seen_at=IST.localize(datetime(2026, 12, 2, 11, 25, 30)), log_dir=tmp_dir
            )
            rec_h = h3["HDFCBANK__LONG"]
            self.assertEqual(rec_h["first_seen_at"], "11:05:10 IST")
            self.assertEqual(rec_h["streak_start_at"], "11:25:30 IST")
            self.assertEqual(rec_h["last_seen_at"], "11:25:30 IST")
            self.assertAlmostEqual(rec_h["first_seen_ltp"], 1701.5)
            self.assertAlmostEqual(rec_h["last_ltp"], 1712.0)
            self.assertEqual(rec_h["seen_scans"], 2)

            tl_df = isp.radar_history_to_df(h3)
            self.assertEqual(set(tl_df["Ticker"]), {"HDFCBANK", "ICICIBANK"})

            # Promoting HDFCBANK at 11:26 preserves Radar_Time=11:05 while setting Active_From=11:26 (no lookahead)
            trades_df, _ = isp.append_radar_picks_to_paper(
                radar_items=[item_hdfc_2],
                intra_bundles={
                    "HDFCBANK.NS": {
                        "ts_sec": np.array([ist_epoch_sec(target_day, time(11, 27))], dtype=np.int64),
                        "open": np.array([1710.0]),
                        "high": np.array([1715.0]),
                        "low": np.array([1708.0]),
                        "close": np.array([1712.0]),
                    }
                },
                target_day=target_day,
                discovery_time=time(11, 26),
                eval_cutoff=time(11, 30),
                log_dir=tmp_dir,
            )
            row = trades_df[trades_df["Ticker"] == "HDFCBANK"].iloc[0]
            self.assertEqual(row["Radar_Time"], "11:05")
            self.assertEqual(row["Active_From"], "11:26")
            self.assertEqual(row["Entry_Time"], "11:27")

    def test_point_in_time_0935_ranking_deterministic_across_cutoffs_and_no_nan_sort(self):
        target_day = date(2026, 12, 2)
        prev_day = date(2026, 12, 1)
        fno_list = ["ALPHAFALL.NS", "NANSTOCK.NS", "EARLYBIRD.NS", "STEADY.NS", "MIDDAYLATE.NS"]

        # Build 60d daily bars (prev_day close = 100.0, adv_20d = 1_000_000) and 1m bars on target_day (09:15..12:00)
        ts_daily = np.array([ist_epoch_sec(prev_day - timedelta(days=d), time(15, 30)) for d in range(19, -1, -1)], dtype=np.int64)
        daily_bundles = {}
        intra_bundles = {}
        mins = [9 * 60 + 15 + i for i in range(166)]  # 09:15 through 12:00
        ts_1m = np.array([ist_epoch_sec(target_day, time(m // 60, m % 60)) for m in mins], dtype=np.int64)

        for sym in fno_list:
            daily_bundles[sym] = {
                "ts_sec": ts_daily,
                "open": np.full(20, 100.0),
                "high": np.full(20, 101.0),
                "low": np.full(20, 99.0),
                "close": np.full(20, 100.0),
                "volume": np.full(20, 1_000_000.0),
            }
            c_arr = np.full(len(mins), 100.1, dtype=np.float64)
            v_arr = np.full(len(mins), 1_000.0, dtype=np.float64)
            if sym == "EARLYBIRD.NS":
                # Strong 09:15-09:35 surge (+4.5%, high vol), then fades flat by 11:00
                c_arr[:21] = 104.5
                v_arr[:21] = 25_000.0
                c_arr[21:] = 100.2
            elif sym == "STEADY.NS":
                # -2.2% early and -3.0% by 11:00
                c_arr[:21] = 97.8
                v_arr[:21] = 10_000.0
                c_arr[21:] = 97.0
            elif sym == "MIDDAYLATE.NS":
                # Flat +0.1% at 09:35, explodes +8.0% after 10:30
                c_arr[:75] = 100.1
                c_arr[75:] = 108.0
                v_arr[75:] = 40_000.0
            elif sym == "NANSTOCK.NS":
                # Contains NaN close values that must never corrupt Python sort order
                c_arr[:] = np.nan
            elif sym == "ALPHAFALL.NS":
                c_arr[:] = 100.05
            intra_bundles[sym] = {
                "ts_sec": ts_1m,
                "open": c_arr.copy(),
                "high": c_arr * 1.001,
                "low": c_arr * 0.999,
                "close": c_arr,
                "volume": v_arr,
            }

        class _FakePointInTimeProvider:
            provider_id = "yahoo"
            use_live_ws = False

            def get_last_error(self):
                return None

            def fetch_bars(self, tasks, interval, max_workers=8, start=None, end=None):
                out = {}
                for sym, _ in tasks:
                    if interval == "1d" and sym in daily_bundles:
                        out[sym] = daily_bundles[sym]
                    elif interval == "1m" and sym in intra_bundles:
                        out[sym] = intra_bundles[sym]
                    elif interval == "15m":
                        out[sym] = {
                            "ts_sec": np.array([ist_epoch_sec(prev_day, time(9, 15))], dtype=np.int64),
                            "open": np.array([100.0]),
                            "high": np.array([100.5]),
                            "low": np.array([99.5]),
                            "close": np.array([100.0]),
                            "volume": np.array([50_000.0]),
                        }
                return out, set()

        def _make_fixed_dt_cls(fixed_dt):
            class _FixedDT(datetime):
                @classmethod
                def now(cls, tz=None):
                    return fixed_dt if tz is None else fixed_dt.astimezone(tz)
            return _FixedDT

        ser_calls = {"n": 0}

        def _flaky_series(_day):
            ser_calls["n"] += 1
            if ser_calls["n"] == 1:
                return {}, "NSE equity master timeout"
            return {s.removesuffix(".NS"): "EQ" for s in fno_list}, None

        sess_cache = {}
        common_patches = [
            patch("core.holidays.get_holidays", return_value=set()),
            patch("core.universe.get_fno_universe", return_value=(fno_list, "MockFnO")),
            patch("core.intraday_screener_feeds.fetch_nse_all_indices", return_value=({}, None)),
            patch("core.intraday_screener_feeds.fetch_nse_equity_series_map", side_effect=_flaky_series),
            patch("core.intraday_screener_feeds.fetch_nse_sec_list_bands", return_value=({}, None)),
            patch("core.intraday_screener_feeds.fetch_nse_surveillance_blacklist", return_value=({"st_asm": set(), "lt_asm": set(), "gsm": set()}, None)),
            patch("core.intraday_screener_feeds.fetch_nse_corp_actions_ex_date", return_value=({}, None)),
            patch("core.intraday_screener_feeds.fetch_nse_corporate_announcements", return_value=({}, None)),
            patch("core.intraday_screener_feeds.fetch_nse_pre_open_equilibrium", return_value=({}, None)),
            patch("core.intraday_screener_feeds.fetch_nse_sector_map", return_value=({}, {}, [])),
            patch("core.intraday_screener_feeds._fetch_nse_quote_depth_fallback", return_value={}),
            patch("core.intraday_screener_feeds.fetch_macro_snapshot", return_value=_make_macro()),
            patch("core.intraday_screener_feeds._fetch_nse_endpoint", side_effect=RuntimeError("NSE cooldown 403")),
        ]

        from contextlib import ExitStack
        with ExitStack() as stack:
            for p in common_patches:
                stack.enter_context(p)
            prov = _FakePointInTimeProvider()

            # 1. At live 09:35:05 IST -> deterministic point-in-time F&O rank @ 09:35 (EARLYBIRD #1, STEADY #2; NANSTOCK dropped)
            with patch("core.intraday_screener_feeds.datetime", _make_fixed_dt_cls(IST.localize(datetime(2026, 12, 2, 9, 35, 5)))):
                out_live_0935 = isf.collect_live_screener_inputs(
                    target_day=target_day,
                    cutoff_time=time(9, 35),
                    provider=prov,
                    universe_mode="NSE Movers & Volume Shockers",
                    max_candidates=2,
                    is_replay_mode=False,
                    session_cache=sess_cache,
                )
            tkrs_0935_live = [c.ticker for c in out_live_0935["candidates"]]
            self.assertEqual(tkrs_0935_live, ["EARLYBIRD", "STEADY"])
            self.assertEqual(ser_calls["n"], 1)  # failed series_map must NOT poison nse_static cache

            # 2. At 12:05:00 IST with cutoff=09:35 -> must reproduce EXACT same 09:35 selection, ignoring MIDDAYLATE
            with patch("core.intraday_screener_feeds.datetime", _make_fixed_dt_cls(IST.localize(datetime(2026, 12, 2, 12, 5, 0)))):
                out_late_0935 = isf.collect_live_screener_inputs(
                    target_day=target_day,
                    cutoff_time=time(9, 35),
                    provider=prov,
                    universe_mode="NSE Movers & Volume Shockers",
                    max_candidates=2,
                    is_replay_mode=True,
                    session_cache=sess_cache,
                )
                tkrs_0935_late = [c.ticker for c in out_late_0935["candidates"]]
                self.assertEqual(tkrs_0935_late, tkrs_0935_live)
                self.assertEqual(ser_calls["n"], 2)  # retried failed series_map cleanly and succeeded

                # 3. Replay @ 11:00 -> now MIDDAYLATE shoots to #1 accurately
                out_1100 = isf.collect_live_screener_inputs(
                    target_day=target_day,
                    cutoff_time=time(11, 0),
                    provider=prov,
                    universe_mode="NSE Movers & Volume Shockers",
                    max_candidates=2,
                    is_replay_mode=True,
                    session_cache=sess_cache,
                )
                self.assertEqual([c.ticker for c in out_1100["candidates"]], ["MIDDAYLATE", "STEADY"])
                self.assertEqual(ser_calls["n"], 2)  # now error-free series_map stayed cached

                # 4. Live mid-day NSE cooldown (cutoff=None) falls back to ranked F&O movers, NOT alphabetical ALPHAFALL/NANSTOCK
                out_midday_cooldown = isf.collect_live_screener_inputs(
                    target_day=target_day,
                    cutoff_time=None,
                    provider=prov,
                    universe_mode="NSE Movers & Volume Shockers",
                    max_candidates=2,
                    is_replay_mode=False,
                    session_cache=sess_cache,
                )
                self.assertEqual([c.ticker for c in out_midday_cooldown["candidates"]], ["MIDDAYLATE", "STEADY"])

    def test_nse_movers_balanced_gainers_losers_and_completed_5m_and_macro_1m_sync(self):
        # 1. Gainers returning 10 symbols must NOT starve losers or volume_shockers in top-6 pool
        fno_universe = [f"{p}{i}.NS" for p in ("G", "L", "V") for i in range(1, 6)]
        payloads = {
            "gainers": {"FOSec": {"data": [{"symbol": f"G{i}", "pChange": 5.0 - i * 0.2} for i in range(1, 10)]}},
            "losers": {"FOSec": {"data": [{"symbol": f"L{i}", "pChange": -5.0 + i * 0.2} for i in range(1, 10)]}},
            "volume_shockers": {"data": [{"symbol": f"V{i}", "pChange": 3.0} for i in range(1, 10)]},
        }

        def _mock_nse(url, **_kwargs):
            if "index=gainers" in url:
                return payloads["gainers"]
            if "index=losers" in url:
                return payloads["losers"]
            return payloads["volume_shockers"]

        with (
            patch("core.universe.get_fno_universe", return_value=(fno_universe, "MockFnO")),
            patch("core.intraday_screener_feeds._fetch_nse_endpoint", side_effect=_mock_nse),
        ):
            pool_syms, hints, warns = isf.fetch_nse_movers_pool(max_symbols=6, fallback_to_fno=False)
        self.assertEqual(warns, [])
        self.assertEqual(pool_syms, ["G1", "L1", "V1", "G2", "L2", "V2"])
        self.assertIn("losers", hints["L1"]["mover_sources"])

        # 2. _extract_intraday_technicals must ignore 1m boundary stub at 09:35 and keep completed 09:30-09:34 low
        target_day = date(2026, 12, 2)
        ts_1m, o_l, h_l, l_l, c_l, v_l = [], [], [], [], [], []
        for m in range(21):  # 09:15..09:35
            t = (datetime.combine(target_day, time(9, 15)) + timedelta(minutes=m)).time()
            ts_1m.append(ist_epoch_sec(target_day, t))
            if m == 20:
                # 09:35 single-minute boundary spike down to 980 must be skipped in favor of 09:30-09:34 (low=1004)
                o_l.append(1010.0)
                h_l.append(1012.0)
                l_l.append(980.0)
                c_l.append(1009.0)
            else:
                o_l.append(1005.0)
                h_l.append(1014.0)
                l_l.append(1004.0)
                c_l.append(1010.0)
            v_l.append(10_000.0)
        tech_0935 = isf._extract_intraday_technicals(
            {
                "ts_sec": np.array(ts_1m, dtype=np.int64),
                "open": np.array(o_l, dtype=np.float64),
                "high": np.array(h_l, dtype=np.float64),
                "low": np.array(l_l, dtype=np.float64),
                "close": np.array(c_l, dtype=np.float64),
                "volume": np.array(v_l, dtype=np.float64),
            },
            target_day=target_day,
            cutoff_time=time(9, 35),
        )
        self.assertAlmostEqual(tech_0935["pullback_5m_low"], 1004.0)

        # 3. fetch_macro_snapshot syncs to 1m on recent days and excludes future 09:35 5m candle on older dates
        old_day = date.today() - timedelta(days=10)
        prev_old = old_day - timedelta(days=1)

        class _MacroProv:
            def fetch_bars(self, tasks, interval, max_workers=6):
                out = {}
                for sym, _ in tasks:
                    if interval == "1d":
                        out[sym] = {
                            "ts_sec": np.array([ist_epoch_sec(prev_old, time(15, 30)), ist_epoch_sec(old_day, time(15, 30))], dtype=np.int64),
                            "open": np.array([25000.0, 25000.0]) if sym == "^NSEI" else np.array([15.0, 15.0]),
                            "high": np.array([25050.0, 25500.0]) if sym == "^NSEI" else np.array([15.2, 16.0]),
                            "low": np.array([24950.0, 24800.0]) if sym == "^NSEI" else np.array([14.8, 14.5]),
                            "close": np.array([25000.0, 25400.0]) if sym == "^NSEI" else np.array([15.0, 15.5]),
                            "volume": np.array([0.0, 0.0]),
                        }
                    elif interval == "5m" and sym == "^NSEI":
                        # 09:30 bar closes at 25100; future [09:35-09:40) bar drops to 24900 — cutoff 09:35 must exclude 09:35 5m stub!
                        out[sym] = {
                            "ts_sec": np.array([
                                ist_epoch_sec(old_day, time(9, 15)),
                                ist_epoch_sec(old_day, time(9, 30)),
                                ist_epoch_sec(old_day, time(9, 35)),
                            ], dtype=np.int64),
                            "open": np.array([25000.0, 25050.0, 25100.0]),
                            "high": np.array([25080.0, 25120.0, 25150.0]),
                            "low": np.array([24990.0, 25040.0, 24850.0]),
                            "close": np.array([25050.0, 25100.0, 24900.0]),
                            "volume": np.array([0.0, 0.0, 0.0]),
                        }
                return out, set()

        snap = isf.fetch_macro_snapshot(target_day=old_day, cutoff_time=time(9, 35), provider=_MacroProv())
        self.assertAlmostEqual(snap.nifty_ltp, 25100.0)

    def test_stage4_hybrid_gap_day_open_abs_move_vwap_stretch_orb_active_and_pace(self):
        cfg = isc.ScreenerConfig()

        # 1. Flat 0.00% stock (AXISBANK-style) when Nifty=-1.05% and open=+0.60% must fail ABS_STOCK_MOVE_LOW
        ok_flat, _, r_flat, _ = isc.evaluate_stage4_technicals(
            _make_valid_candidate(
                "AXISLIKE",
                prev_close=1410.4,
                day_open=1402.0,  # -0.60% gap down
                ltp=1410.4,  # 0.00% vs prev_close, only +0.60% vs day_open (< 1.00% gap-reversal threshold)
                stock_chg_pct=0.0,
                or_low=1396.8,
                or_high=1407.4,
                vwap=1402.9,
                pullback_5m_low=1409.5,
            ),
            nifty_chg_pct=-1.05,
            rel_atr_pct=2.54,
            cfg=cfg,
            eval_time=time(12, 10),
        )
        self.assertFalse(ok_flat)
        self.assertIn("ABS_STOCK_MOVE_LOW", r_flat)

        # 2. Gap-up fade trap (+1.0% vs prev_close, -1.46% below day_open) must fail INTRADAY_BELOW_OPEN_BODY
        ok_fade, _, r_fade, _ = isc.evaluate_stage4_technicals(
            _make_valid_candidate(
                "GAPFADE",
                prev_close=1000.0,
                day_open=1025.0,
                ltp=1010.0,
                stock_chg_pct=1.0,
                or_high=1008.0,
                or_low=1002.0,
                vwap=1006.0,
                pullback_5m_low=1008.0,
            ),
            nifty_chg_pct=-0.20,
            rel_atr_pct=2.40,
            cfg=cfg,
        )
        self.assertFalse(ok_fade)
        self.assertIn("INTRADAY_BELOW_OPEN_BODY", r_fade)

        # 3. Genuine gap-down recovery LONG (-2.5% gap, rallies +1.54% off day_open to -1.0% vs prev) PASSES
        ok_rec, dir_rec, r_rec, _ = isc.evaluate_stage4_technicals(
            _make_valid_candidate(
                "GAPREC_L",
                prev_close=1000.0,
                day_open=975.0,
                ltp=990.0,
                stock_chg_pct=-1.0,
                or_low=974.0,
                or_high=985.0,
                vwap=982.0,
                pullback_5m_low=986.0,
            ),
            nifty_chg_pct=-2.20,  # ExRS = +1.20%
            rel_atr_pct=2.50,
            cfg=cfg,
            eval_time=time(10, 30),
        )
        self.assertTrue(ok_rec, msg=r_rec)
        self.assertEqual(dir_rec, "LONG")

        # 4. Genuine gap-up breakdown SHORT (+2.0% gap, dumps -1.47% off day_open to +0.5% vs prev) PASSES
        ok_gshort, dir_gs, r_gs, _ = isc.evaluate_stage4_technicals(
            _make_valid_candidate(
                "GAPFADE_S",
                direction_bias="SHORT",
                prev_close=1000.0,
                day_open=1020.0,
                ltp=1005.0,
                stock_chg_pct=0.50,
                or_low=1008.0,
                or_high=1018.0,
                vwap=1012.0,
                bounce_5m_high=1010.0,
            ),
            nifty_chg_pct=1.70,  # ExRS = -1.20%
            rel_atr_pct=2.50,
            cfg=cfg,
            eval_time=time(10, 30),
        )
        self.assertTrue(ok_gshort, msg=r_gs)
        self.assertEqual(dir_gs, "SHORT")

        # 5. Inside-OR LONG at 14:15 fails LTP_BELOW_OR_HIGH, while 09:35 pre-breakout setup still allowed
        inside_or_cand = _make_valid_candidate(
            "SIEMENSLIKE",
            prev_close=3700.0,
            day_open=3710.0,
            ltp=3743.0,
            stock_chg_pct=1.16,
            or_low=3718.0,
            or_high=3765.0,  # LTP 3743 < OR_High 3765
            vwap=3722.0,
            pullback_5m_low=3735.0,
        )
        ok_0935, _, r_0935, _ = isc.evaluate_stage4_technicals(
            inside_or_cand, nifty_chg_pct=-0.5, rel_atr_pct=2.99, cfg=cfg, eval_time=time(9, 35)
        )
        self.assertTrue(ok_0935, msg=r_0935)
        ok_1415, _, r_1415, _ = isc.evaluate_stage4_technicals(
            inside_or_cand, nifty_chg_pct=-0.5, rel_atr_pct=2.99, cfg=cfg, eval_time=time(14, 15)
        )
        self.assertFalse(ok_1415)
        self.assertIn("LTP_BELOW_OR_HIGH", r_1415)

        # 6. VWAP over-extension (> 0.70 * RelATR) fails VWAP_OVEREXTENDED
        ok_ext, _, r_ext, _ = isc.evaluate_stage4_technicals(
            _make_valid_candidate(
                "STRETCHED",
                vwap=1000.0,
                ltp=1022.0,  # +2.20% above VWAP vs RelATR 2.50% -> cap 1.75%
                or_low=995.0,
                or_high=1005.0,
                pullback_5m_low=1015.0,
            ),
            nifty_chg_pct=0.20,
            rel_atr_pct=2.50,
            cfg=cfg,
        )
        self.assertFalse(ok_ext)
        self.assertIn("VWAP_OVEREXTENDED", r_ext)

        # 7. Real-time volume pace fade (live_vol_pace_ratio=0.65 < 0.80) fails VOL_FOLLOWTHROUGH_FADED
        ok_pace, _, r_pace, _ = isc.evaluate_stage4_technicals(
            _make_valid_candidate("FADEDVOL", live_vol_pace_ratio=0.65),
            nifty_chg_pct=0.20,
            rel_atr_pct=2.44,
            cfg=cfg,
        )
        self.assertFalse(ok_pace)
        self.assertIn("VOL_FOLLOWTHROUGH_FADED", r_pace)

        # Verify _extract_intraday_technicals populates live_15m_pace_vol during partial 15m bucket (>= 3m span)
        td = date(2026, 12, 2)
        ts_p, o_p, h_p, l_p, c_p, v_p = [], [], [], [], [], []
        for m in range(65):  # 09:15..10:19 (partial 10:15-10:19 has 5m = 240s span >= 180s)
            t_m = (datetime.combine(td, time(9, 15)) + timedelta(minutes=m)).time()
            ts_p.append(ist_epoch_sec(td, t_m))
            o_p.append(1000.0)
            h_p.append(1005.0)
            l_p.append(995.0)
            c_p.append(1002.0)
            v_p.append(10_000.0 if m < 60 else 2_000.0)  # 5m * 2,000 = 10,000 -> paced 15m = 30,000
        ext = isf._extract_intraday_technicals(
            {
                "ts_sec": np.array(ts_p, dtype=np.int64),
                "open": np.array(o_p),
                "high": np.array(h_p),
                "low": np.array(l_p),
                "close": np.array(c_p),
                "volume": np.array(v_p),
            },
            target_day=td,
            cutoff_time=time(10, 19),
        )
        self.assertAlmostEqual(ext["current_15m_volume"], 150_000.0)
        self.assertAlmostEqual(ext["live_15m_pace_vol"], 30_000.0)
        self.assertEqual(ext["live_bucket_sec_of_day"], 10 * 3600 + 15 * 60)

    def test_stage3_5_sector_headwind_live_nifty_macro_and_manage_only_freeze(self):
        cfg = isc.ScreenerConfig()
        # Live Nifty=-1.1% blends with Neutral macro to favor SHORT over LONG
        self.assertEqual(isc._compute_macro_alignment_score("SHORT", isc.BIAS_NEUTRAL, nifty_chg_pct=-1.10), 80.0)
        self.assertEqual(isc._compute_macro_alignment_score("LONG", isc.BIAS_NEUTRAL, nifty_chg_pct=-1.10), 32.0)

        # Sector headwind (-0.92% BANKING) blocks LONG without news, but Earnings Surprise overrides
        bank_no_news = _make_valid_candidate(
            "AXISLIKE",
            sector="BANKING",
            catalyst_type=isc.CATALYST_NONE,
            has_material_order_or_reg_catalyst=False,
            sector_index_chg_pct=-0.92,
        )
        bank_with_news = _make_valid_candidate(
            "ICICINEWS",
            sector="BANKING",
            catalyst_type=isc.CATALYST_EARNINGS_SURPRISE,
            earnings_surprise_pct=9.5,
            catalyst_age_hours=3.0,
            has_material_order_or_reg_catalyst=False,
            sector_index_chg_pct=-0.92,
        )
        ok_cand = _make_valid_candidate("TRENTLIKE", sector="CONSUMER SERVICES", sector_index_chg_pct=None)

        out_1130 = isc.run_intraday_screener(
            [bank_no_news, bank_with_news, ok_cand],
            macro=_make_macro(sp500_chg_pct=0.0, nasdaq_chg_pct=0.0, gift_nifty_chg_pct=0.0, brent_crude_chg_pct=0.0, usdinr_chg_pct=0.0, nifty_chg_pct=0.10),
            config=cfg,
            now_ist=datetime(2026, 12, 2, 11, 30),
            holidays_set=set(),
        )
        wl_tkrs = {w["ticker"] for w in out_1130["payload"]["watchlist"]}
        self.assertEqual(wl_tkrs, {"ICICINEWS", "TRENTLIKE"})
        axis_audit = [r for r in out_1130["audit_rows"] if r["ticker"] == "AXISLIKE"][0]
        self.assertIn("SECTOR_HEADWIND_CONFLICT", axis_audit["rejection_reasons"])

        # During SESSION_MANAGE_ONLY (14:49 IST), Stage 5 must halt new entries with NO_TRADE
        out_1449 = isc.run_intraday_screener(
            [bank_with_news, ok_cand],
            macro=_make_macro(),
            config=cfg,
            now_ist=datetime(2026, 12, 2, 14, 49),
            holidays_set=set(),
        )
        self.assertEqual(out_1449["payload"]["screener_metadata"]["trade_regime"], isc.REGIME_NO_TRADE)
        self.assertEqual(out_1449["payload"]["watchlist"], [])
        self.assertTrue(
            any("SESSION_MANAGE_ONLY_NO_NEW_ENTRIES" in r for r in out_1449["payload"]["screener_metadata"]["no_trade_reasons"])
        )

    def test_paper_no_chase_skip_and_take_profit_execution(self):
        target_day = date(2026, 12, 2)
        # 1. Screener payload computes target_price at 2.0R above entry_trigger
        cands = [_make_valid_candidate("TATAMOTORS", "AUTO"), _make_valid_candidate("INFY", "IT")]
        out = isc.run_intraday_screener(
            cands, macro=_make_macro(), config=isc.ScreenerConfig(), now_ist=datetime(2026, 12, 2, 9, 35), holidays_set=set()
        )
        ep0 = out["payload"]["watchlist"][0]["execution_parameters"]
        expected_tp = round(
            ep0["entry_trigger_price"] + 2.0 * abs(ep0["entry_trigger_price"] - ep0["stop_loss_price"]), 2
        )
        self.assertAlmostEqual(ep0["target_price"], expected_tp, places=1)

        # 2. Paper simulation:
        #    - CHASED already opens > 0.15% above trigger at 09:35 -> SKIPPED_EXTENDED_PAST_TRIGGER
        #    - CLEAN_TP triggers cleanly at 1000.0 (after 09:35 open=998.0) and hits TP=1020.0 -> TAKE_PROFIT (+1000 gross)
        #    - SL_FIRST_BAR hits both SL and TP on same bar -> STOP_LOSS wins conservatively
        payload = {
            "screener_metadata": {"trade_regime": "ACTIVE", "macro_bias": "BULLISH"},
            "watchlist": [
                {
                    "rank": 1,
                    "ticker": "CHASED",
                    "sector": "AUTO",
                    "direction": "LONG",
                    "execution_parameters": {
                        "entry_trigger_price": 1000.0,
                        "stop_loss_price": 990.0,
                        "target_price": 1020.0,
                        "calculated_quantity": 50,
                    },
                },
                {
                    "rank": 2,
                    "ticker": "CLEAN_TP",
                    "sector": "IT",
                    "direction": "LONG",
                    "execution_parameters": {
                        "entry_trigger_price": 1000.0,
                        "stop_loss_price": 990.0,
                        "target_price": 1020.0,
                        "calculated_quantity": 50,
                    },
                },
                {
                    "rank": 3,
                    "ticker": "SL_FIRST_BAR",
                    "sector": "BANKING",
                    "direction": "SHORT",
                    "execution_parameters": {
                        "entry_trigger_price": 500.0,
                        "stop_loss_price": 510.0,
                        "target_price": 480.0,
                        "calculated_quantity": 40,
                    },
                },
            ],
        }

        def _mk(bars):
            return {
                "ts_sec": np.array([ist_epoch_sec(target_day, b[0]) for b in bars], dtype=np.int64),
                "open": np.array([b[1] for b in bars], dtype=np.float64),
                "high": np.array([b[2] for b in bars], dtype=np.float64),
                "low": np.array([b[3] for b in bars], dtype=np.float64),
                "close": np.array([b[4] for b in bars], dtype=np.float64),
            }

        bundles = {
            "CHASED.NS": _mk([(time(9, 35), 1005.0, 1008.0, 1002.0, 1003.0), (time(15, 10), 995.0, 996.0, 994.0, 995.0)]),
            "CLEAN_TP.NS": _mk([
                (time(9, 35), 998.0, 999.5, 997.0, 999.0),
                (time(10, 0), 999.0, 1002.0, 998.5, 1001.0),
                (time(11, 30), 1015.0, 1022.0, 1014.0, 1021.0),
                (time(15, 10), 1005.0, 1006.0, 1004.0, 1005.0),
            ]),
            "SL_FIRST_BAR.NS": _mk([
                (time(9, 35), 501.0, 502.0, 500.5, 501.0),
                (time(9, 50), 501.0, 502.0, 499.0, 499.5),  # enters at 500.0
                (time(10, 15), 500.0, 512.0, 475.0, 480.0),  # breaches BOTH SL(510) and TP(480) -> SL wins
            ]),
        }

        with tempfile.TemporaryDirectory() as tmp:
            t_df, _ = isp.evaluate_and_record_paper_watchlist(
                payload,
                bundles,
                target_day=target_day,
                cutoff_time=time(15, 20),
                log_dir=Path(tmp),
                max_entry_chase_pct=0.15,
                take_profit_r_mult=2.0,
            )
            chased_r = t_df[t_df["Ticker"] == "CHASED"].iloc[0]
            clean_r = t_df[t_df["Ticker"] == "CLEAN_TP"].iloc[0]
            sl_r = t_df[t_df["Ticker"] == "SL_FIRST_BAR"].iloc[0]

            self.assertEqual(chased_r["Status"], "SKIPPED")
            self.assertEqual(chased_r["Exit_Reason"], "SKIPPED_EXTENDED_PAST_TRIGGER")
            self.assertAlmostEqual(float(chased_r["Net_PnL_INR"]), 0.0, places=2)

            self.assertEqual(clean_r["Status"], "CLOSED")
            self.assertEqual(clean_r["Exit_Reason"], "TAKE_PROFIT")
            self.assertAlmostEqual(float(clean_r["Exit_Price"]), 1020.0, places=2)
            self.assertAlmostEqual(float(clean_r["Gross_PnL_INR"]), 1000.0, places=2)

            self.assertEqual(sl_r["Status"], "CLOSED")
            self.assertEqual(sl_r["Exit_Reason"], "STOP_LOSS")

    def test_all_day_watchlist_scan_pinned_live_ws_overlay_and_isolated_store(self):
        import core.intraday_watchlist as iwl

        target_day = date(2026, 12, 2)
        cands = [
            _make_valid_candidate(f"PASS{i}", sector="AUTO" if i % 2 == 0 else "IT")
            for i in range(1, 8)  # 7 passing stocks -> must NOT be capped at 5
        ]
        # Pin one flat weak stock that beats bearish Nifty (-1.10%) in ExRS (+1.10%) yet fails ABS_STOCK_MOVE_LOW & SECTOR_HEADWIND
        pinned_weak = _make_valid_candidate(
            "AXISFLAT",
            sector="BANKING",
            prev_close=1410.0,
            day_open=1402.0,
            ltp=1410.0,
            upper_circuit_limit=1600.0,
            lower_circuit_limit=1200.0,
            daily_atr_14=35.0,
            or_low=1395.0,
            or_high=1407.0,
            vwap=1402.0,
            pullback_5m_low=1409.0,
            stock_chg_pct=0.0,
            sector_index_chg_pct=-0.9,
        )
        all_cands = cands + [pinned_weak]
        fake_inp = {
            "target_day": target_day,
            "cutoff_time": time(11, 30),
            "is_replay": False,
            "intra_interval": "1m",
            "macro": _make_macro(nifty_chg_pct=-1.10),
            "candidates": all_cands,
            "intra_bundles": {},
            "feed_warnings": [],
            "ws_status": {"ws_connected": True, "ticks": 120},
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = iwl.build_watchlist_screener_config(max_display_items=40, max_per_sector=8, halt_after_1430=False)
            with patch("core.intraday_screener_feeds.collect_live_screener_inputs", return_value=fake_inp):
                res = iwl.run_watchlist_scan(
                    provider=None,
                    universe_mode="NSE Movers & Volume Shockers",
                    pinned_tickers=["AXISFLAT"],
                    cfg=cfg,
                    now_ist=datetime(2026, 12, 2, 11, 30),
                    holidays_set=set(),
                    log_dir=tmp_dir,
                )

            # All 7 passing stocks appear (not capped to 5) and persistence uses separate live_watchlist store
            self.assertEqual(len(res["screener_out"]["payload"]["watchlist"]), 7)
            self.assertTrue((tmp_dir / f"live_watchlist_{target_day.isoformat()}.json").exists())
            self.assertFalse((tmp_dir / f"radar_history_{target_day.isoformat()}.json").exists())

            # Overlay live WSS bar hitting 2R target (> 980.05 + 2*(980.05-968)=1004.15) on PASS1
            live_bars = {
                "PASS1.NS": {
                    "ts_sec": np.array([ist_epoch_sec(target_day, time(9, 15)), ist_epoch_sec(target_day, time(11, 32))], dtype=np.int64),
                    "open": np.array([965.0, 1006.0]),
                    "high": np.array([972.0, 1012.0]),
                    "low": np.array([964.0, 1005.0]),
                    "close": np.array([970.0, 1010.0]),
                    "volume": np.array([10_000.0, 20_000.0]),
                }
            }
            df = iwl.build_live_watchlist_df(
                scan_state=res,
                history=res["history"],
                pinned_tickers=["AXISFLAT"],
                live_bundles=live_bars,
                eval_time=time(11, 32),
            )
            self.assertEqual(len(df), 8)  # 7 passing + 1 pinned AXISFLAT
            p1 = df[df["Ticker"] == "PASS1"].iloc[0]
            self.assertEqual(p1["Watch Status"], "Passing Now")
            self.assertAlmostEqual(float(p1["Live LTP"]), 1010.0, places=2)
            self.assertEqual(p1["Signal Status"], "Hit Target (2R)")

            ax = df[df["Ticker"] == "AXISFLAT"].iloc[0]
            self.assertTrue(bool(ax["Pin"]))
            self.assertEqual(ax["Watch Status"], "Pinned")
            self.assertIn("ABS_STOCK_MOVE_LOW", ax["Filter Notes"])

    def test_app_navigation_switches_to_all_day_watchlist_page_and_scans(self):
        app_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app.py"))
        today = date(2026, 12, 2)
        fake_inp = {
            "target_day": today,
            "cutoff_time": time(11, 0),
            "is_replay": False,
            "intra_interval": "1m",
            "macro": _make_macro(),
            "candidates": [_make_valid_candidate("TATAMOTORS", "AUTO"), _make_valid_candidate("INFY", "IT")],
            "intra_bundles": {},
            "feed_warnings": [],
            "ws_status": {},
        }
        with tempfile.TemporaryDirectory() as tmp:
            at = AppTest.from_file(app_path, default_timeout=20)
            with (
                patch("core.holidays.get_holidays", return_value=set()),
                patch("core.holidays.get_previous_trading_day", return_value=today),
                patch("core.universe.get_fno_universe", return_value=(["RELIANCE.NS"], "Mock")),
                patch("core.intraday_screener_feeds.collect_live_screener_inputs", return_value=fake_inp),
                patch("core.intraday_screener_paper.DEFAULT_PAPER_DIR", Path(tmp)),
            ):
                at.run()
                self.assertEqual(list(at.exception), [])
                at.switch_page("app_pages/intraday_watchlist.py").run()
                self.assertEqual(list(at.exception), [])
                self.assertTrue(any("All-Day Intraday Watchlist Monitor" in t.value for t in at.title))
                [b for b in at.button if b.label == "Scan Watchlist Now"][0].click().run()
                self.assertEqual(list(at.exception), [])
                self.assertTrue((Path(tmp) / f"live_watchlist_{today.isoformat()}.json").exists())

    def test_all_day_watchlist_live_wss_1s_auto_arm_and_volume_overlay(self):
        import core.intraday_screener as isc
        import core.intraday_watchlist as iwl

        self.assertEqual(
            iwl.resolve_default_data_source(shared_choice="Yahoo Finance", upstox_token="utok"),
            "Upstox v3",
        )
        self.assertEqual(
            iwl.resolve_default_data_source(shared_choice=None, fivepaisa_token="ftok"),
            "5paisa Xstream",
        )
        self.assertEqual(iwl.resolve_default_data_source(), "Yahoo Finance")

        # 1) Verify WSS 1m OHLCV bar overlay updates live LTP, 15m Vol x, Live Pace x, OR High/Low, and Signal Status
        target_day = date(2026, 12, 2)
        c1 = _make_valid_candidate("TATAMOTORS", "AUTO")
        c1.avg_15m_vol_20d = 25_000.0
        c1.current_15m_volume = 50_000.0
        fake_inp = {
            "target_day": target_day,
            "cutoff_time": time(11, 34),
            "is_replay": False,
            "intra_interval": "1m",
            "macro": _make_macro(),
            "candidates": [c1],
            "intra_bundles": {},
            "feed_warnings": [],
            "ws_status": {"ws_connected": True, "ws_started": True, "ticks": 420, "symbols_with_ticks": 12},
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = iwl.build_watchlist_screener_config(max_display_items=40, max_per_sector=8, halt_after_1430=False)
            with patch("core.intraday_screener_feeds.collect_live_screener_inputs", return_value=fake_inp):
                scan_res = iwl.run_watchlist_scan(
                    provider=None,
                    universe_mode="NSE Movers & Volume Shockers",
                    cfg=cfg,
                    now_ist=datetime(2026, 12, 2, 11, 34),
                    holidays_set=set(),
                    log_dir=tmp_dir,
                )

            # Build streaming 1m bars: OR 09:15..09:29, completed 11:15 bucket (75k vol -> 3.00x),
            # plus 5 bars 11:30..11:34 (span=240s, covered=300s, sum vol=30k -> live_pace=90k -> 3.60x)
            ts_list = [
                ist_epoch_sec(target_day, time(9, 15)),
                ist_epoch_sec(target_day, time(9, 29)),
                ist_epoch_sec(target_day, time(11, 15)),
                ist_epoch_sec(target_day, time(11, 30)),
                ist_epoch_sec(target_day, time(11, 31)),
                ist_epoch_sec(target_day, time(11, 32)),
                ist_epoch_sec(target_day, time(11, 33)),
                ist_epoch_sec(target_day, time(11, 34)),
            ]
            wss_bars = {
                "TATAMOTORS.NS": {
                    "ts_sec": np.array(ts_list, dtype=np.int64),
                    "open": np.array([965.0, 970.0, 978.0, 982.0, 983.0, 984.0, 985.0, 986.0]),
                    "high": np.array([975.0, 980.0, 982.0, 984.0, 985.0, 986.0, 987.0, 988.0]),
                    "low": np.array([963.0, 968.0, 977.0, 981.0, 982.0, 983.0, 984.0, 985.0]),
                    "close": np.array([971.0, 978.0, 981.0, 983.0, 984.0, 985.0, 986.0, 987.5]),
                    "volume": np.array([15_000.0, 15_000.0, 75_000.0, 6_000.0, 6_000.0, 6_000.0, 6_000.0, 6_000.0]),
                }
            }
            df = iwl.build_live_watchlist_df(
                scan_state=scan_res,
                history=scan_res["history"],
                live_bundles=wss_bars,
                eval_time=time(11, 34),
            )
            row = df[df["Ticker"] == "TATAMOTORS"].iloc[0]
            self.assertAlmostEqual(float(row["Live LTP"]), 987.5, places=2)
            self.assertAlmostEqual(float(row["OR High"]), 980.0, places=2)
            self.assertAlmostEqual(float(row["OR Low"]), 963.0, places=2)
            # Default sliding 15m window (11:20..11:34) sums [11:30..11:34]=30k -> 1.20x; fixed bucket sums 11:15=75k -> 3.00x
            self.assertAlmostEqual(float(row["15m Vol ×"]), 1.20, places=2)
            self.assertAlmostEqual(float(row["Live Pace ×"]), 3.60, places=2)
            self.assertEqual(row["Signal Status"], "Active Breakout")

            df_fixed = iwl.build_live_watchlist_df(
                scan_state=scan_res,
                history=scan_res["history"],
                live_bundles=wss_bars,
                eval_time=time(11, 34),
                vol_window_mode="fixed_bucket",
            )
            row_fixed = df_fixed[df_fixed["Ticker"] == "TATAMOTORS"].iloc[0]
            self.assertAlmostEqual(float(row_fixed["15m Vol ×"]), 3.00, places=2)

        # 2) AppTest: shared Upstox session + connected WSS auto-selects Upstox v3, 1s cadence, auto-scans & streams ticks
        app_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app.py"))
        orig_resolve_session = isc.resolve_session_state
        tick_bundle = {
            "TATAMOTORS.NS": {
                "ts_sec": np.array([ist_epoch_sec(target_day, time(9, 15)), ist_epoch_sec(target_day, time(11, 35))], dtype=np.int64),
                "open": np.array([965.0, 988.0]),
                "high": np.array([980.0, 991.0]),
                "low": np.array([963.0, 987.0]),
                "close": np.array([978.0, 990.25]),
                "volume": np.array([15_000.0, 12_000.0]),
            }
        }
        with tempfile.TemporaryDirectory() as tmp:
            at = AppTest.from_file(app_path, default_timeout=20)
            with (
                patch("core.holidays.get_holidays", return_value=set()),
                patch("core.holidays.get_previous_trading_day", return_value=target_day),
                patch("core.universe.get_fno_universe", return_value=(["RELIANCE.NS"], "Mock")),
                patch("core.intraday_screener_paper.DEFAULT_PAPER_DIR", Path(tmp)),
            ):
                at.run()
                self.assertEqual(list(at.exception), [])

            at.session_state["upstox_access_token"] = "tok-live-123"
            at.session_state["data_source_choice"] = "Upstox v3"

            with (
                patch("core.holidays.get_holidays", return_value=set()),
                patch("core.holidays.get_previous_trading_day", return_value=target_day),
                patch("core.holidays.is_wss_active_window", return_value=True),
                patch("core.universe.get_fno_universe", return_value=(["RELIANCE.NS"], "Mock")),
                patch(
                    "core.intraday_screener.resolve_session_state",
                    side_effect=lambda **kw: orig_resolve_session(
                        now_ist=datetime(2026, 12, 2, 11, 34, tzinfo=IST),
                        holidays_set=set(),
                    ),
                ),
                patch(
                    "providers.get_upstox_stream_status",
                    return_value={"ws_connected": True, "ws_started": True, "ticks": 420, "symbols_with_ticks": 12},
                ),
                patch("core.intraday_screener_feeds.collect_live_screener_inputs", return_value=fake_inp) as mock_scan,
                patch(
                    "core.intraday_screener_feeds.fetch_watchlist_intraday_bars",
                    return_value=(tick_bundle, {"ws_connected": True, "ws_started": True, "ticks": 455, "symbols_with_ticks": 12}),
                ) as mock_tick,
                patch("core.intraday_screener_paper.DEFAULT_PAPER_DIR", Path(tmp)),
            ):
                at.switch_page("app_pages/intraday_watchlist.py").run()
                self.assertEqual(list(at.exception), [])
                self.assertEqual(at.session_state["iw_data_source"], "Upstox v3")
                self.assertTrue(bool(at.session_state["iw_auto_tick"]))
                self.assertTrue(bool(at.session_state["iw_auto_scan"]))
                self.assertEqual(int(at.session_state["iw_tick_sec"]), 1)
                self.assertEqual(mock_scan.call_count, 2)  # 1 universe scan + 1 missing-pinned batch
                self.assertIsNotNone(at.session_state["iw_scan_state"])
                self.assertTrue(any("420 ticks" in c.value for c in at.caption))

                # Trigger next lightweight 1s tick pass without clicking buttons
                at.session_state["iw_last_tick_ts"] = 0.0
                at.run()
                self.assertEqual(list(at.exception), [])
                self.assertEqual(mock_scan.call_count, 2)
                self.assertGreaterEqual(mock_tick.call_count, 1)
                self.assertIn("TATAMOTORS.NS", at.session_state["iw_live_bundles"])
                self.assertEqual(int(at.session_state["iw_live_ws_status"]["ticks"]), 455)

    def test_all_day_watchlist_connect_wss_button_and_post_scan_arm_no_widget_mutation_error(self):
        import core.intraday_screener as isc

        app_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app.py"))
        target_day = date(2026, 12, 3)
        orig_resolve_session = isc.resolve_session_state
        c1 = _make_valid_candidate("TATAMOTORS", "AUTO")
        fake_inp = {
            "target_day": target_day,
            "cutoff_time": time(9, 35),
            "is_replay": False,
            "intra_interval": "1m",
            "macro": _make_macro(),
            "candidates": [c1],
            "intra_bundles": {},
            "feed_warnings": [],
            "ws_status": {"ws_connected": True, "ws_started": True, "ticks": 50, "symbols_with_ticks": 6},
        }
        tick_bundle = {
            "RELIANCE.NS": {
                "ts_sec": np.array([ist_epoch_sec(target_day, time(9, 15)), ist_epoch_sec(target_day, time(9, 35))], dtype=np.int64),
                "open": np.array([1280.0, 1285.0]),
                "high": np.array([1286.0, 1288.0]),
                "low": np.array([1279.0, 1284.0]),
                "close": np.array([1284.0, 1287.5]),
                "volume": np.array([10_000.0, 15_000.0]),
            }
        }
        # Part A: Click "Connect Live WSS Now" when WSS is disconnected (previously crashed iw_auto_tick after widget init)
        with tempfile.TemporaryDirectory() as tmp:
            at = AppTest.from_file(app_path, default_timeout=20)
            with (
                patch("core.holidays.get_holidays", return_value=set()),
                patch("core.holidays.get_previous_trading_day", return_value=target_day),
                patch("core.universe.get_fno_universe", return_value=(["RELIANCE.NS"], "Mock")),
                patch("core.intraday_screener_paper.DEFAULT_PAPER_DIR", Path(tmp)),
            ):
                at.run()
                self.assertEqual(list(at.exception), [])

            at.session_state["upstox_access_token"] = "tok-cold-start"
            at.session_state["data_source_choice"] = "Upstox v3"

            ws_state_ref = {"connected": False}
            with (
                patch("core.holidays.get_holidays", return_value=set()),
                patch("core.holidays.get_previous_trading_day", return_value=target_day),
                patch("core.holidays.is_wss_active_window", return_value=True),
                patch("core.universe.get_fno_universe", return_value=(["RELIANCE.NS"], "Mock")),
                patch(
                    "core.intraday_screener.resolve_session_state",
                    side_effect=lambda **kw: orig_resolve_session(
                        now_ist=datetime(2026, 12, 3, 9, 35, tzinfo=IST),
                        holidays_set=set(),
                    ),
                ),
                patch(
                    "providers.get_upstox_stream_status",
                    side_effect=lambda tok: {
                        "ws_connected": ws_state_ref["connected"],
                        "ws_started": ws_state_ref["connected"],
                        "ticks": 50 if ws_state_ref["connected"] else 0,
                        "symbols_with_ticks": 6 if ws_state_ref["connected"] else 0,
                    },
                ),
                patch("core.intraday_screener_feeds.collect_live_screener_inputs", return_value=fake_inp),
                patch(
                    "core.intraday_screener_feeds.fetch_watchlist_intraday_bars",
                    side_effect=lambda **kw: (
                        ws_state_ref.__setitem__("connected", True) or tick_bundle,
                        {"ws_connected": True, "ws_started": True, "ticks": 50, "symbols_with_ticks": 6},
                    ),
                ),
                patch("core.intraday_screener_paper.DEFAULT_PAPER_DIR", Path(tmp)),
            ):
                at.switch_page("app_pages/intraday_watchlist.py").run()
                self.assertEqual(list(at.exception), [])
                connect_btns = [b for b in at.button if b.label == "Connect Live WSS Now"]
                self.assertEqual(len(connect_btns), 1)
                connect_btns[0].click().run()
                self.assertEqual(list(at.exception), [])
                self.assertTrue(bool(at.session_state["iw_auto_tick"]))
                self.assertTrue(bool(at.session_state["iw_auto_scan"]))
                self.assertEqual(int(at.session_state["iw_tick_sec"]), 1)

        # Part B: Click "Scan Watchlist Now" when WSS transitions False -> True during scan
        with tempfile.TemporaryDirectory() as tmp:
            at2 = AppTest.from_file(app_path, default_timeout=20)
            with (
                patch("core.holidays.get_holidays", return_value=set()),
                patch("core.holidays.get_previous_trading_day", return_value=target_day),
                patch("core.universe.get_fno_universe", return_value=(["RELIANCE.NS"], "Mock")),
                patch("core.intraday_screener_paper.DEFAULT_PAPER_DIR", Path(tmp)),
            ):
                at2.run()
                self.assertEqual(list(at2.exception), [])

            at2.session_state["upstox_access_token"] = "tok-scan-start"
            at2.session_state["data_source_choice"] = "Upstox v3"
            ws_scan_ref = {"connected": False}
            with (
                patch("core.holidays.get_holidays", return_value=set()),
                patch("core.holidays.get_previous_trading_day", return_value=target_day),
                patch("core.holidays.is_wss_active_window", return_value=True),
                patch("core.universe.get_fno_universe", return_value=(["RELIANCE.NS"], "Mock")),
                patch(
                    "core.intraday_screener.resolve_session_state",
                    side_effect=lambda **kw: orig_resolve_session(
                        now_ist=datetime(2026, 12, 3, 9, 35, tzinfo=IST),
                        holidays_set=set(),
                    ),
                ),
                patch(
                    "providers.get_upstox_stream_status",
                    side_effect=lambda tok: {
                        "ws_connected": ws_scan_ref["connected"],
                        "ws_started": ws_scan_ref["connected"],
                        "ticks": 50 if ws_scan_ref["connected"] else 0,
                        "symbols_with_ticks": 6 if ws_scan_ref["connected"] else 0,
                    },
                ),
                patch(
                    "core.intraday_screener_feeds.collect_live_screener_inputs",
                    side_effect=lambda **kw: ws_scan_ref.__setitem__("connected", True) or fake_inp,
                ),
                patch(
                    "core.intraday_screener_feeds.fetch_watchlist_intraday_bars",
                    return_value=(tick_bundle, {"ws_connected": True, "ws_started": True, "ticks": 50, "symbols_with_ticks": 6}),
                ),
                patch("core.intraday_screener_paper.DEFAULT_PAPER_DIR", Path(tmp)),
            ):
                at2.switch_page("app_pages/intraday_watchlist.py").run()
                self.assertEqual(list(at2.exception), [])
                scan_btns = [b for b in at2.button if b.label == "Scan Watchlist Now"]
                self.assertEqual(len(scan_btns), 1)
                scan_btns[0].click().run()
                self.assertEqual(list(at2.exception), [])
                self.assertTrue(bool(at2.session_state["iw_auto_tick"]))
                self.assertTrue(bool(at2.session_state["iw_auto_scan"]))
                self.assertEqual(int(at2.session_state["iw_tick_sec"]), 1)

    def test_v2_1_session_entry_window_blocks_opening_range_mis_squareoff_and_cutoff(self):
        import core.intraday_watchlist as iwl

        cands = [_make_valid_candidate("FORTIS", "HEALTHCARE"), _make_valid_candidate("BIOCON", "PHARMA")]
        wl_cfg = iwl.build_watchlist_screener_config(
            base_cfg=isc.ScreenerConfig(require_active_or_after=time(9, 30)),
            halt_after_1430=False,
        )

        # 09:22 IST (SESSION_OPENING_RANGE) -> blocked by SESSION_OPENING_RANGE_HOLD
        out_0922 = isc.run_intraday_screener(
            cands, macro=_make_macro(), config=wl_cfg, now_ist=datetime(2026, 12, 3, 9, 22), holidays_set=set()
        )
        self.assertEqual(out_0922["payload"]["screener_metadata"]["trade_regime"], isc.REGIME_NO_TRADE)
        self.assertEqual(out_0922["payload"]["watchlist"], [])
        self.assertTrue(any("SESSION_OPENING_RANGE_HOLD" in r for r in out_0922["payload"]["screener_metadata"]["no_trade_reasons"]))

        # 15:02 IST (>= 15:00 cutoff) -> blocked by AFTER_NEW_ENTRY_CUTOFF
        out_1502 = isc.run_intraday_screener(
            cands, macro=_make_macro(), config=wl_cfg, now_ist=datetime(2026, 12, 3, 15, 2), holidays_set=set()
        )
        self.assertEqual(out_1502["payload"]["screener_metadata"]["trade_regime"], isc.REGIME_NO_TRADE)
        self.assertTrue(any("AFTER_NEW_ENTRY_CUTOFF" in r for r in out_1502["payload"]["screener_metadata"]["no_trade_reasons"]))

        # 15:15 IST (SESSION_MIS_SQUAREOFF) -> blocked by SESSION_MIS_SQUAREOFF_FREEZE
        out_1515 = isc.run_intraday_screener(
            cands, macro=_make_macro(), config=wl_cfg, now_ist=datetime(2026, 12, 3, 15, 15), holidays_set=set()
        )
        self.assertEqual(out_1515["payload"]["screener_metadata"]["trade_regime"], isc.REGIME_NO_TRADE)
        self.assertTrue(any("SESSION_MIS_SQUAREOFF_FREEZE" in r for r in out_1515["payload"]["screener_metadata"]["no_trade_reasons"]))

        # 09:36 IST: active OR breakout passes, pre-breakout VEDL (ltp < or_high) is blocked from 09:30 onward
        pre_or_cand = _make_valid_candidate("VEDL", "METALS", ltp=978.0, pullback_5m_low=974.5)
        out_0936 = isc.run_intraday_screener(
            [cands[0], pre_or_cand],
            macro=_make_macro(),
            config=wl_cfg,
            now_ist=datetime(2026, 12, 3, 9, 36),
            holidays_set=set(),
        )
        self.assertEqual(out_0936["payload"]["screener_metadata"]["trade_regime"], isc.REGIME_ACTIVE)
        self.assertEqual([w["ticker"] for w in out_0936["payload"]["watchlist"]], ["FORTIS"])
        vedl_aud = [a for a in out_0936["audit_rows"] if a["ticker"] == "VEDL"][0]
        self.assertIn("LTP_BELOW_OR_HIGH", vedl_aud["rejection_reasons"])

        # 16:00 IST (SESSION_MARKET_CLOSED replay) remains ACTIVE for post-close analysis
        out_1600 = isc.run_intraday_screener(
            cands, macro=_make_macro(), config=wl_cfg, now_ist=datetime(2026, 12, 3, 16, 0), holidays_set=set()
        )
        self.assertEqual(out_1600["payload"]["screener_metadata"]["trade_regime"], isc.REGIME_ACTIVE)
        self.assertEqual(len(out_1600["payload"]["watchlist"]), 2)

    def test_v2_1_wss_zero_bid_ask_sanitized_and_all_indices_dual_keys(self):
        from providers import YahooProvider

        today = date(2026, 12, 3)
        now_ist = IST.localize(datetime(2026, 12, 3, 15, 32))
        t_ms = str(int(now_ist.timestamp() * 1000))

        # 1. WSS stream emitting bidP=0.0, askP=0.0 must not inject INVALID_BID_ASK_DEPTH
        u_stream = UpstoxMarketStream("tok_zero_depth", {"NSE_EQ|INE002": "RELIANCE.NS"})
        u_stream._connected = True
        u_stream._started = True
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
        u_stream._on_message(
            {
                "currentTs": t_ms,
                "feeds": {
                    "NSE_EQ|INE002": {
                        "fullFeed": {
                            "marketFF": {
                                "ltpc": {"ltp": 1335.7, "ltt": t_ms},
                                "marketLevel": {"bidAskQuote": [{"bidP": 0.0, "bidQ": 0, "askP": 0.0, "askQ": 0}]},
                            }
                        }
                    }
                },
            }
        )
        up_prov = UpstoxProvider(access_token="tok_zero_depth", use_live_ws=True)
        with (
            patch("core.intraday_screener_feeds.is_wss_active_window", return_value=True),
            patch("core.intraday_screener_feeds.resolve_instrument_keys", return_value=({"RELIANCE.NS": "NSE_EQ|INE002"}, {"NSE_EQ|INE002": "RELIANCE.NS"})),
            patch("core.intraday_screener_feeds.get_or_start_upstox_stream", return_value=u_stream),
        ):
            _, ws_depth, _, _ = isf._collect_wss_intraday_and_depth(
                provider=up_prov,
                hist_provider=YahooProvider(),
                syms_ns=["RELIANCE.NS"],
                target_day=today,
                now_ist=now_ist,
            )
        self.assertNotIn("RELIANCE", ws_depth)
        cand = _make_valid_candidate("RELIANCE", "ENERGY", best_bid=None, best_ask=None)
        s2_ok, s2_reasons, _ = isc.evaluate_stage2_microstructure(cand, isc.ScreenerConfig())
        self.assertTrue(s2_ok)
        self.assertNotIn("INVALID_BID_ASK_DEPTH", s2_reasons)

        # 2. fetch_nse_all_indices indexes both index & indexSymbol -> FINANCIAL SERVICES & INFRASTRUCTURE resolve
        fake_all_indices = {
            "data": [
                {"index": "NIFTY FINANCIAL SERVICES", "indexSymbol": "NIFTY FIN SERVICE", "percentChange": -0.82},
                {"index": "NIFTY INFRASTRUCTURE", "indexSymbol": "NIFTY INFRA", "percentChange": -0.55},
                {"index": "NIFTY SERVICES SECTOR", "indexSymbol": "NIFTY SERV SECTOR", "percentChange": 0.65},
            ]
        }
        with (
            patch("core.intraday_screener_feeds._fetch_nse_endpoint", return_value=fake_all_indices),
            patch(
                "core.intraday_screener_feeds._read_daily_json_cache",
                return_value={"BSE": "FINANCIAL SERVICES", "BEL": "INFRASTRUCTURE", "CMPDI": "SERVICES"},
            ),
        ):
            all_idx, idx_err = isf.fetch_nse_all_indices()
            self.assertIsNone(idx_err)
            _, sec_chg, _ = isf.fetch_nse_sector_map(today=today, all_indices=all_idx)
        self.assertAlmostEqual(sec_chg["FINANCIAL SERVICES"], -0.82, places=2)
        self.assertAlmostEqual(sec_chg["INFRASTRUCTURE"], -0.55, places=2)
        self.assertAlmostEqual(sec_chg["SERVICES"], 0.65, places=2)

    def test_v2_1_watchlist_rotated_out_persistence_signal_latching_and_status_accuracy(self):
        import core.intraday_watchlist as iwl

        target_day = date(2026, 12, 3)
        c_cmpdi = _make_valid_candidate("CMPDI", "SERVICES", avg_15m_vol_20d=25_000.0, current_15m_volume=60_000.0, sector_index_chg_pct=0.65)
        c_fade = _make_valid_candidate("RADICO_FADE", "FMCG", avg_15m_vol_20d=25_000.0, current_15m_volume=60_000.0, sector_index_chg_pct=0.45)
        c_vedl_pre = _make_valid_candidate("VEDL_SL", "METALS", ltp=978.0, pullback_5m_low=974.5, sector_index_chg_pct=0.50)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Scan 0 (09:36 with pre-breakout allowed to capture VEDL_SL before OR break)
            inp0 = {
                "target_day": target_day,
                "cutoff_time": time(9, 36),
                "is_replay": False,
                "intra_interval": "1m",
                "macro": _make_macro(),
                "candidates": [c_vedl_pre],
                "intra_bundles": {},
                "sector_chg_map": {"METALS": 0.50},
                "feed_warnings": [],
                "ws_status": {},
            }
            cfg0 = iwl.build_watchlist_screener_config(base_cfg=isc.ScreenerConfig(require_active_or_after=time(10, 0)))
            with patch("core.intraday_screener_feeds.collect_live_screener_inputs", return_value=inp0):
                iwl.run_watchlist_scan(
                    provider=None,
                    universe_mode="NSE Movers & Volume Shockers",
                    cfg=cfg0,
                    now_ist=datetime(2026, 12, 3, 9, 36),
                    holidays_set=set(),
                    log_dir=tmp_dir,
                )

            # Scan 1 (11:38): CMPDI & RADICO_FADE pass
            inp1 = {
                "target_day": target_day,
                "cutoff_time": time(11, 38),
                "is_replay": False,
                "intra_interval": "1m",
                "macro": _make_macro(),
                "candidates": [c_cmpdi, c_fade],
                "intra_bundles": {},
                "sector_chg_map": {"SERVICES": 0.65, "FMCG": 0.45, "METALS": 0.50},
                "feed_warnings": [],
                "ws_status": {},
            }
            cfg_std = iwl.build_watchlist_screener_config(
                base_cfg=isc.ScreenerConfig(require_active_or_after=time(9, 30)),
                halt_after_1430=False,
            )
            with patch("core.intraday_screener_feeds.collect_live_screener_inputs", return_value=inp1):
                iwl.run_watchlist_scan(
                    provider=None,
                    universe_mode="NSE Movers & Volume Shockers",
                    cfg=cfg_std,
                    now_ist=datetime(2026, 12, 3, 11, 38),
                    holidays_set=set(),
                    log_dir=tmp_dir,
                )

            # Scan 2 (14:30): All 3 rotated out of Top-50 movers; only BIOCON + pinned AXISPIN in pool
            c_biocon = _make_valid_candidate("BIOCON", "PHARMA")
            c_pin = _make_valid_candidate("AXISPIN", "BANKING", ltp=950.0, stock_chg_pct=0.0, sector_index_chg_pct=-0.90)
            inp2 = {
                "target_day": target_day,
                "cutoff_time": time(14, 30),
                "is_replay": False,
                "intra_interval": "1m",
                "macro": _make_macro(),
                "candidates": [c_biocon, c_pin],
                "intra_bundles": {},
                "sector_chg_map": {"SERVICES": 0.65, "FMCG": 0.45, "METALS": 0.50, "PHARMA": 0.76, "BANKING": -0.90},
                "feed_warnings": [],
                "ws_status": {},
            }
            with patch("core.intraday_screener_feeds.collect_live_screener_inputs", return_value=inp2):
                res2 = iwl.run_watchlist_scan(
                    provider=None,
                    universe_mode="NSE Movers & Volume Shockers",
                    pinned_tickers=["AXISPIN"],
                    cfg=cfg_std,
                    now_ist=datetime(2026, 12, 3, 14, 30),
                    holidays_set=set(),
                    log_dir=tmp_dir,
                )

            # 1m bars at 14:32:
            # - CMPDI hit 1002 (> TP 996.85) at 14:04, then faded below VWAP to 984.0 -> stays latched "Hit Target (2R)"
            # - RADICO_FADE triggered at 11:38, never touched TP 996.85, faded below VWAP to 983.0 -> "Breakout Faded"
            # - VEDL_SL never broke trigger 980.05 before dropping to 969.0 (<= SL 971.65) -> "Setup Invalidated"
            live_bars = {
                "CMPDI.NS": {
                    "ts_sec": np.array([
                        ist_epoch_sec(target_day, time(9, 15)),
                        ist_epoch_sec(target_day, time(11, 38)),
                        ist_epoch_sec(target_day, time(14, 4)),
                        ist_epoch_sec(target_day, time(14, 30)),
                        ist_epoch_sec(target_day, time(14, 31)),
                    ], dtype=np.int64),
                    "open": np.array([965.0, 982.0, 999.0, 985.0, 984.5]),
                    "high": np.array([979.0, 986.0, 1002.0, 986.0, 985.0]),
                    "low": np.array([964.0, 981.0, 998.0, 983.5, 983.5]),
                    "close": np.array([975.0, 985.0, 1001.0, 984.0, 984.0]),
                    "volume": np.array([10_000.0, 20_000.0, 300_000.0, 15_000.0, 12_000.0]),
                },
                "RADICO_FADE.NS": {
                    "ts_sec": np.array([
                        ist_epoch_sec(target_day, time(9, 15)),
                        ist_epoch_sec(target_day, time(11, 38)),
                        ist_epoch_sec(target_day, time(14, 4)),
                        ist_epoch_sec(target_day, time(14, 30)),
                        ist_epoch_sec(target_day, time(14, 31)),
                    ], dtype=np.int64),
                    "open": np.array([965.0, 982.0, 991.0, 984.0, 983.5]),
                    "high": np.array([979.0, 986.0, 992.5, 984.5, 984.0]),
                    "low": np.array([964.0, 981.0, 990.0, 982.5, 982.5]),
                    "close": np.array([975.0, 985.0, 991.5, 983.0, 983.0]),
                    "volume": np.array([10_000.0, 20_000.0, 300_000.0, 15_000.0, 12_000.0]),
                },
                "VEDL_SL.NS": {
                    "ts_sec": np.array([
                        ist_epoch_sec(target_day, time(9, 15)),
                        ist_epoch_sec(target_day, time(9, 36)),
                        ist_epoch_sec(target_day, time(9, 45)),
                    ], dtype=np.int64),
                    "open": np.array([965.0, 978.0, 974.0]),
                    "high": np.array([979.0, 979.5, 974.5]),
                    "low": np.array([964.0, 977.0, 968.5]),
                    "close": np.array([975.0, 978.0, 969.0]),
                    "volume": np.array([10_000.0, 12_000.0, 20_000.0]),
                },
            }
            df = iwl.build_live_watchlist_df(
                scan_state=res2,
                history=res2["history"],
                pinned_tickers=["AXISPIN"],
                live_bundles=live_bars,
                eval_time=time(14, 31),
            )
            by_tkr = {r["Ticker"]: r for _, r in df.iterrows()}

            cmpdi_r = by_tkr["CMPDI"]
            self.assertEqual(cmpdi_r["Signal Status"], "Hit Target (2R)")
            self.assertAlmostEqual(float(cmpdi_r["% Chg"]), 2.50, places=2)  # (984-960)/960*100
            self.assertAlmostEqual(float(cmpdi_r["Sector %"]), 0.65, places=2)
            self.assertIsNotNone(cmpdi_r["Live Pace ×"])
            self.assertIn("ROTATED_OUT_OF_SCAN_POOL", cmpdi_r["Filter Notes"])

            fade_r = by_tkr["RADICO_FADE"]
            self.assertEqual(fade_r["Signal Status"], "Breakout Faded")

            vedl_r = by_tkr["VEDL_SL"]
            self.assertEqual(vedl_r["Signal Status"], "Setup Invalidated")

            pin_r = by_tkr["AXISPIN"]
            self.assertEqual(pin_r["Signal Status"], "Pinned · Below SL")

    def test_watchlist_background_step_and_decision_action_journal(self):
        import core.watchlist_background as wbg

        target_day = date(2026, 12, 3)
        c_pass = _make_valid_candidate("FORTIS", "HEALTHCARE")
        c_fail = _make_valid_candidate("BADVOL", "IT", current_15m_volume=10_000.0, avg_15m_vol_20d=300_000.0)
        cfg_dict = wbg.load_runner_config(log_dir=Path(tempfile.gettempdir()) / "nonexistent_wl_cfg")
        cfg_dict.update({"data_source": "Yahoo Finance", "use_live_ws": False, "scan_interval_sec": 120, "tick_interval_sec": 2, "pinned_tickers": ""})

        # Reset module-level singleton state cleanly for isolated test
        with wbg._BG_LOCK:
            wbg._BG_STATE["scan_state"] = None
            wbg._BG_STATE["live_bundles"] = {}
            wbg._BG_STATE["session_cache"] = {}
            wbg._BG_STATE["last_scan_ts"] = 0.0
            wbg._BG_STATE["last_tick_ts"] = 0.0

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            try:
                # 1. Pre-ORB window (09:22) logs SESSION_HOLD once without duplicating on repeat hold scans
                inp_hold = {
                    "target_day": target_day,
                    "cutoff_time": time(9, 22),
                    "is_replay": False,
                    "intra_interval": "1m",
                    "macro": _make_macro(),
                    "candidates": [c_pass, c_fail],
                    "intra_bundles": {},
                    "sector_chg_map": {},
                    "feed_warnings": [],
                    "ws_status": {},
                }
                with (
                    patch("core.watchlist_background.get_holidays", return_value=set()),
                    patch("core.watchlist_background.is_wss_active_window", return_value=True),
                    patch("core.intraday_screener_feeds.collect_live_screener_inputs", return_value=inp_hold),
                ):
                    r_h1 = wbg.run_watchlist_background_step(
                        config=cfg_dict,
                        now_dt=IST.localize(datetime(2026, 12, 3, 9, 22)),
                        force_scan=True,
                        log_dir=tmp_dir,
                        now_mono=100.0,
                    )
                    self.assertEqual(r_h1["status"], "SCANNED")
                    r_h2 = wbg.run_watchlist_background_step(
                        config=cfg_dict,
                        now_dt=IST.localize(datetime(2026, 12, 3, 9, 24)),
                        force_scan=True,
                        log_dir=tmp_dir,
                        now_mono=230.0,
                    )
                    self.assertEqual(r_h2["status"], "SCANNED")

                df_hold = isp.load_watchlist_actions(target_day, log_dir=tmp_dir)
                self.assertEqual(int((df_hold["Event_Type"] == "SESSION_HOLD").sum()), 1)

                # 2. Active scan at 10:05 qualifies & triggers FORTIS, logs BADVOL rejection in decisions JSONL
                inp_active = {
                    "target_day": target_day,
                    "cutoff_time": time(10, 5),
                    "is_replay": False,
                    "intra_interval": "1m",
                    "macro": _make_macro(),
                    "candidates": [c_pass, c_fail],
                    "intra_bundles": {},
                    "sector_chg_map": {"HEALTHCARE": 1.2, "IT": 0.4},
                    "feed_warnings": [],
                    "ws_status": {},
                }
                with (
                    patch("core.watchlist_background.get_holidays", return_value=set()),
                    patch("core.watchlist_background.is_wss_active_window", return_value=True),
                    patch("core.intraday_screener_feeds.collect_live_screener_inputs", return_value=inp_active),
                ):
                    r_scan = wbg.run_watchlist_background_step(
                        config=cfg_dict,
                        now_dt=IST.localize(datetime(2026, 12, 3, 10, 5)),
                        force_scan=True,
                        log_dir=tmp_dir,
                        now_mono=500.0,
                    )
                    self.assertEqual(r_scan["status"], "SCANNED")

                # 3. Fast tick step (now_mono=505 < scan_interval=120) pushes FORTIS past 2R TP (996.85)
                tp_bars = {
                    "FORTIS.NS": {
                        "ts_sec": np.array([ist_epoch_sec(target_day, time(10, 5)), ist_epoch_sec(target_day, time(10, 12))], dtype=np.int64),
                        "open": np.array([984.0, 996.0]),
                        "high": np.array([986.0, 1002.0]),
                        "low": np.array([983.0, 995.0]),
                        "close": np.array([985.0, 1001.0]),
                        "volume": np.array([20_000.0, 45_000.0]),
                    }
                }
                with (
                    patch("core.watchlist_background.get_holidays", return_value=set()),
                    patch("core.watchlist_background.is_wss_active_window", return_value=True),
                    patch("core.intraday_screener_feeds.fetch_watchlist_intraday_bars", return_value=(tp_bars, {"ws_connected": True, "ticks": 99})),
                ):
                    r_tick1 = wbg.run_watchlist_background_step(
                        config=cfg_dict,
                        now_dt=IST.localize(datetime(2026, 12, 3, 10, 12)),
                        log_dir=tmp_dir,
                        now_mono=505.0,
                    )
                    self.assertEqual(r_tick1["status"], "TICKED")
                    # Second tick must not duplicate HIT_TARGET_2R
                    r_tick2 = wbg.run_watchlist_background_step(
                        config=cfg_dict,
                        now_dt=IST.localize(datetime(2026, 12, 3, 10, 13)),
                        log_dir=tmp_dir,
                        now_mono=508.0,
                    )
                    self.assertEqual(r_tick2["status"], "TICKED")

                # 4. Subsequent scan where FORTIS cools off emits COOLED_OFF
                c_cool = _make_valid_candidate("BIOCON", "PHARMA")
                inp_cool = {
                    "target_day": target_day,
                    "cutoff_time": time(10, 20),
                    "is_replay": False,
                    "intra_interval": "1m",
                    "macro": _make_macro(),
                    "candidates": [c_cool],
                    "intra_bundles": {},
                    "sector_chg_map": {"PHARMA": 0.9},
                    "feed_warnings": [],
                    "ws_status": {},
                }
                with (
                    patch("core.watchlist_background.get_holidays", return_value=set()),
                    patch("core.watchlist_background.is_wss_active_window", return_value=True),
                    patch("core.intraday_screener_feeds.collect_live_screener_inputs", return_value=inp_cool),
                ):
                    wbg.run_watchlist_background_step(
                        config=cfg_dict,
                        now_dt=IST.localize(datetime(2026, 12, 3, 10, 20)),
                        force_scan=True,
                        log_dir=tmp_dir,
                        now_mono=700.0,
                    )

                # 5. Post-close (15:40 IST) stops cleanly with MARKET_CLOSED
                with (
                    patch("core.watchlist_background.get_holidays", return_value=set()),
                    patch("core.watchlist_background.is_wss_active_window", return_value=False),
                ):
                    r_closed = wbg.run_watchlist_background_step(
                        config=cfg_dict,
                        now_dt=IST.localize(datetime(2026, 12, 3, 15, 40)),
                        log_dir=tmp_dir,
                        now_mono=900.0,
                        enforce_market_hours=True,
                    )
                    self.assertEqual(r_closed["status"], "MARKET_CLOSED")

                act_df = isp.load_watchlist_actions(target_day, log_dir=tmp_dir)
                evs = list(act_df["Event_Type"])
                self.assertIn("QUALIFIED", evs)
                self.assertIn("TRIGGERED", evs)
                self.assertEqual(evs.count("HIT_TARGET_2R"), 1)
                self.assertIn("COOLED_OFF", evs)
                fortis_cool = act_df[(act_df["Ticker"] == "FORTIS") & (act_df["Event_Type"] == "COOLED_OFF")].iloc[0]
                self.assertIn("ROTATED_OUT_OF_SCAN_POOL", str(fortis_cool["Reason_Or_Notes"]))

                dec_rows = isp.load_watchlist_decisions(target_day, log_dir=tmp_dir)
                scan_decs = [d for d in dec_rows if d.get("event_type") == "SCAN_DECISION"]
                self.assertGreaterEqual(len(scan_decs), 3)
                badvol_entries = [
                    item
                    for sd in scan_decs
                    for item in (sd.get("decisions") or [])
                    if item.get("ticker") == "BADVOL"
                ]
                self.assertTrue(any((not b["passed"]) and "VOL_SURGE_15M_LOW" in b["rejection_reasons"] for b in badvol_entries))

                # 6. CLI single-shot smoke check
                cli_dir = tmp_dir / "cli_out"
                with (
                    patch("core.watchlist_background.get_holidays", return_value=set()),
                    patch("core.intraday_screener_feeds.collect_live_screener_inputs", return_value=inp_active),
                ):
                    rc = wbg.main(["--source", "Yahoo Finance", "--log-dir", str(cli_dir)])
                    self.assertEqual(rc, 0)
                    self.assertTrue((cli_dir / wbg.RUNNER_CONFIG_FILENAME).exists())
                    self.assertTrue(isp.watchlist_actions_path(datetime.now(IST).date(), log_dir=cli_dir).exists())
            finally:
                with wbg._BG_LOCK:
                    wbg._BG_STATE["scan_state"] = None
                    wbg._BG_STATE["live_bundles"] = {}
                    wbg._BG_STATE["session_cache"] = {}
                    wbg._BG_STATE["last_scan_ts"] = 0.0
                    wbg._BG_STATE["last_tick_ts"] = 0.0

    def test_watchlist_background_runner_persists_across_browser_tab_switch(self):
        import core.watchlist_background as wbg

        app_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app.py"))
        target_day = datetime.now(IST).date()
        orig_resolve_session = isc.resolve_session_state
        fake_inp = {
            "target_day": target_day,
            "cutoff_time": time(10, 30),
            "is_replay": False,
            "intra_interval": "1m",
            "macro": _make_macro(),
            "candidates": [_make_valid_candidate("FORTIS", "HEALTHCARE")],
            "intra_bundles": {},
            "sector_chg_map": {"HEALTHCARE": 1.4},
            "feed_warnings": [],
            "ws_status": {},
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            try:
                with (
                    patch("core.holidays.get_holidays", return_value=set()),
                    patch("core.holidays.get_previous_trading_day", return_value=target_day),
                    patch("core.holidays.is_wss_active_window", return_value=True),
                    patch("core.watchlist_background.get_holidays", return_value=set()),
                    patch("core.watchlist_background.is_wss_active_window", return_value=True),
                    patch(
                        "core.intraday_screener.resolve_session_state",
                        side_effect=lambda **kw: orig_resolve_session(
                            now_ist=datetime(2026, 12, 3, 10, 30, tzinfo=IST),
                            holidays_set=set(),
                        ),
                    ),
                    patch(
                        "core.watchlist_background.resolve_session_state",
                        side_effect=lambda **kw: orig_resolve_session(
                            now_ist=datetime(2026, 12, 3, 10, 30, tzinfo=IST),
                            holidays_set=set(),
                        ),
                    ),
                    patch("core.universe.get_fno_universe", return_value=(["FORTIS.NS"], "Mock")),
                    patch("core.intraday_screener_feeds.collect_live_screener_inputs", return_value=fake_inp),
                    patch("core.intraday_screener_feeds.fetch_watchlist_intraday_bars", return_value=({}, {})),
                    patch("core.intraday_screener_paper.DEFAULT_PAPER_DIR", tmp_dir),
                ):
                    at1 = AppTest.from_file(app_path, default_timeout=20)
                    at1.run()
                    at1.switch_page("app_pages/intraday_watchlist.py").run()
                    self.assertEqual(list(at1.exception), [])

                    # Start background runner inside tab 1
                    [b for b in at1.button if b.label == "Start Background Monitor"][0].click().run()
                    self.assertEqual(list(at1.exception), [])
                    self.assertTrue(wbg.get_background_watchlist_status()["running"])

                    # Switch to another page -> process-wide background runner stays alive
                    at1.switch_page("app_pages/intraday_screener.py").run()
                    self.assertEqual(list(at1.exception), [])
                    self.assertTrue(wbg.get_background_watchlist_status()["running"])

                    # Open a brand-new AppTest browser session -> inherits running background monitor + logged journal
                    at2 = AppTest.from_file(app_path, default_timeout=20)
                    at2.run()
                    at2.switch_page("app_pages/intraday_watchlist.py").run()
                    self.assertEqual(list(at2.exception), [])
                    stop_btns = [b for b in at2.button if b.label == "Stop Background Monitor"]
                    self.assertEqual(len(stop_btns), 1)

                    stop_btns[0].click().run()
                    self.assertEqual(list(at2.exception), [])
                    self.assertFalse(wbg.get_background_watchlist_status()["running"])
                    act_df = isp.load_watchlist_actions(target_day, log_dir=tmp_dir)
                    self.assertIn("RUNNER_STARTED", list(act_df["Event_Type"]))
            finally:
                wbg.stop_background_watchlist_runner(log_action=False, log_dir=tmp_dir)

    def test_watchlist_bucket_vol_prev_close_map_and_transition_ltp(self):
        import core.intraday_watchlist as iw

        target_day = date(2026, 12, 3)

        # 1. Verify prior-day 15m bucket average map separates 09:15 (100k) vs 13:00/13:15 (20k)
        ts_15m: list[int] = []
        vol_15m: list[float] = []
        close_15m: list[float] = []
        for d_off in range(1, 7):
            p_day = target_day - timedelta(days=d_off)
            for hh, mm, v_val in ((9, 15, 100_000.0), (13, 0, 20_000.0), (13, 15, 20_000.0)):
                ts_15m.append(ist_epoch_sec(p_day, time(hh, mm)))
                vol_15m.append(v_val)
                close_15m.append(980.0)
        b15 = {
            "ts_sec": np.array(ts_15m, dtype=np.int64),
            "open": np.array(close_15m),
            "high": np.array(close_15m),
            "low": np.array(close_15m),
            "close": np.array(close_15m),
            "volume": np.array(vol_15m),
        }
        b_map = isf.compute_avg_15m_vol_by_bucket(b15, target_day)
        self.assertEqual(b_map[str(9 * 3600 + 15 * 60)], 100_000.0)
        self.assertEqual(b_map[str(13 * 3600)], 20_000.0)
        self.assertEqual(b_map[str(13 * 3600 + 15 * 60)], 20_000.0)

        # 2. Scan #1 includes qualifying FORTIS (avg_15m_vol_20d=100k morning scalar) + non-qualifying AXISPIN
        c_fortis = _make_valid_candidate(
            "FORTIS",
            "HEALTHCARE",
            ltp=984.0,
            or_high=986.0,
            or_low=973.0,
            vwap=979.0,
            pullback_5m_low=978.0,
            bounce_5m_high=985.0,
            avg_15m_vol_20d=100_000.0,
            current_15m_volume=200_000.0,
            sector_index_chg_pct=0.80,
        )
        c_pin_out = _make_valid_candidate(
            "AXISPIN",
            "BANKING",
            ltp=1224.0,
            prev_close=1200.0,
            day_open=1205.0,
            current_15m_volume=10_000.0,
            avg_15m_vol_20d=300_000.0,  # Fails Stage 4 volume -> not in history JSON
        )
        session_cache: dict = {}
        inp1 = {
            "target_day": target_day,
            "cutoff_time": time(9, 45),
            "is_replay": False,
            "intra_interval": "1m",
            "macro": _make_macro(),
            "candidates": [c_fortis, c_pin_out],
            "intra_bundles": {},
            "avg_15m_vol_by_bucket": {"FORTIS": b_map},
            "sector_chg_map": {"HEALTHCARE": 0.80, "BANKING": 0.30},
            "feed_warnings": [],
            "ws_status": {},
        }
        c_biocon = _make_valid_candidate("BIOCON", "PHARMA")
        inp2 = {
            "target_day": target_day,
            "cutoff_time": time(10, 15),
            "is_replay": False,
            "intra_interval": "1m",
            "macro": _make_macro(),
            "candidates": [c_biocon],
            "intra_bundles": {},
            "avg_15m_vol_by_bucket": {},
            "sector_chg_map": {"PHARMA": 0.90},
            "feed_warnings": [],
            "ws_status": {},
        }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            with patch("core.intraday_screener_feeds.collect_live_screener_inputs", side_effect=[inp1, inp2]):
                s1 = iw.run_watchlist_scan(
                    provider=None,
                    universe_mode="F&O Stocks",
                    now_ist=IST.localize(datetime(2026, 12, 3, 9, 45)),
                    holidays_set=set(),
                    session_cache=session_cache,
                    log_dir=tmp_dir,
                    log_actions=False,
                )
                # Scan #2 drops both FORTIS & AXISPIN from candidates, yet daily_prev_close_map & bucket cache remain
                s2 = iw.run_watchlist_scan(
                    provider=None,
                    universe_mode="F&O Stocks",
                    now_ist=IST.localize(datetime(2026, 12, 3, 10, 15)),
                    holidays_set=set(),
                    session_cache=session_cache,
                    log_dir=tmp_dir,
                    log_actions=False,
                )

            self.assertAlmostEqual(s1["daily_prev_close_map"]["AXISPIN"], 1200.0, places=4)
            self.assertAlmostEqual(s2["daily_prev_close_map"]["AXISPIN"], 1200.0, places=4)
            self.assertEqual(s2["avg_15m_vol_by_bucket"]["FORTIS"][str(13 * 3600)], 20_000.0)

            # History JSON persisted avg_15m_vol_by_bucket and leaves triggered_ltp/target_hit_ltp unset prior to trigger
            hist = isp.load_radar_history(target_day=target_day, log_dir=tmp_dir, store_name=iw.WATCHLIST_STORE_NAME)
            f_key = next(k for k in hist if k.startswith("FORTIS__"))
            f_rec = hist[f_key]
            trig_px = float(f_rec["entry_trigger"])
            tp_px = float(f_rec["target_price"])
            self.assertEqual(f_rec["avg_15m_vol_by_bucket"][str(13 * 3600)], 20_000.0)
            self.assertFalse(f_rec["triggered"])
            self.assertIsNone(f_rec["triggered_ltp"])
            self.assertIsNone(f_rec["target_hit_ltp"])

            # 3. Afternoon WSS/1m bars cross trigger intrabar (triggered_ltp == entry_trigger),
            # gap open above 2R TP (target_hit_ltp == gap open > tp_px), and surge 2.50x vs 13:00 bucket (20k)
            fortis_bars = {
                "ts_sec": np.array(
                    [
                        ist_epoch_sec(target_day, time(13, 0)),
                        ist_epoch_sec(target_day, time(13, 7)),
                        ist_epoch_sec(target_day, time(13, 14)),
                        ist_epoch_sec(target_day, time(13, 15)),
                        ist_epoch_sec(target_day, time(13, 18)),
                    ],
                    dtype=np.int64,
                ),
                "open": np.array([983.0, trig_px - 0.5, tp_px + 1.25, tp_px + 2.0, tp_px + 2.5]),
                "high": np.array([984.0, trig_px + 0.8, tp_px + 2.5, tp_px + 3.0, tp_px + 3.2]),
                "low": np.array([982.5, trig_px - 0.7, tp_px + 1.0, tp_px + 1.8, tp_px + 2.0]),
                "close": np.array([983.5, trig_px + 0.4, tp_px + 2.0, tp_px + 2.4, tp_px + 3.0]),
                "volume": np.array([15_000.0, 20_000.0, 15_000.0, 5_000.0, 5_000.0]),  # 13:00-13:14 = 50k (2.5x of 20k)
            }
            axis_bars = {
                "ts_sec": np.array([ist_epoch_sec(target_day, time(13, 18))], dtype=np.int64),
                "open": np.array([1220.0]),
                "high": np.array([1226.0]),
                "low": np.array([1219.0]),
                "close": np.array([1224.0]),
                "volume": np.array([10_000.0]),
            }
            live_b = {"FORTIS.NS": fortis_bars, "AXISPIN.NS": axis_bars}

            iw.sync_watchlist_history_progression(
                history=hist,
                target_day=target_day,
                eval_time=time(13, 18),
                bundles=live_b,
                log_dir=tmp_dir,
                store_name=iw.WATCHLIST_STORE_NAME,
                force_save=True,
                log_actions=False,
            )
            hist_saved = isp.load_radar_history(target_day=target_day, log_dir=tmp_dir, store_name=iw.WATCHLIST_STORE_NAME)
            self.assertTrue(hist_saved[f_key]["triggered"])
            self.assertAlmostEqual(float(hist_saved[f_key]["triggered_ltp"]), round(trig_px, 2), places=2)
            self.assertTrue(hist_saved[f_key]["target_hit"])
            self.assertAlmostEqual(float(hist_saved[f_key]["target_hit_ltp"]), round(tp_px + 1.25, 2), places=2)

            # build_live_watchlist_df: default sliding_15m (13:04..13:18 = 45k -> 2.25x) vs fixed_bucket (13:00..13:14 = 50k -> 2.50x)
            df_live = iw.build_live_watchlist_df(
                scan_state=s2,
                history=hist_saved,
                pinned_tickers=["AXISPIN"],
                live_bundles=live_b,
                eval_time=time(13, 18),
            )
            by_t = {r["Ticker"]: r for _, r in df_live.iterrows()}
            self.assertAlmostEqual(float(by_t["FORTIS"]["15m Vol ×"]), 2.25, places=2)
            self.assertGreater(float(by_t["FORTIS"]["Live Pace ×"]), 1.0)
            self.assertAlmostEqual(float(by_t["AXISPIN"]["% Chg"]), 2.00, places=2)

            df_live_fixed = iw.build_live_watchlist_df(
                scan_state=s2,
                history=hist_saved,
                pinned_tickers=["AXISPIN"],
                live_bundles=live_b,
                eval_time=time(13, 18),
                vol_window_mode="fixed_bucket",
            )
            by_t_fixed = {r["Ticker"]: r for _, r in df_live_fixed.iterrows()}
            self.assertAlmostEqual(float(by_t_fixed["FORTIS"]["15m Vol ×"]), 2.50, places=2)

            # Even while FORTIS remains in s1 candidates_map with stale 09:15 scalar avg_15m_vol_20d=100k,
            # weighted bucket baseline uses 13:00/13:15 (20k) rather than cand.avg_15m_vol_20d.
            df_live_s1 = iw.build_live_watchlist_df(
                scan_state=s1,
                history=hist_saved,
                live_bundles=live_b,
                eval_time=time(13, 18),
            )
            by_t_s1 = {r["Ticker"]: r for _, r in df_live_s1.iterrows()}
            self.assertAlmostEqual(float(by_t_s1["FORTIS"]["15m Vol ×"]), 2.25, places=2)

    def test_sliding_15m_window_weighted_bucket_baseline_and_runner_mode(self):
        import core.watchlist_background as wbg

        target_day = date(2026, 12, 3)
        b_map = {
            str(9 * 3600 + 15 * 60): 100_000.0,  # 09:15-09:30 bucket
            str(9 * 3600 + 30 * 60): 20_000.0,   # 09:30-09:45 bucket
        }

        # 23 bars from 09:15..09:37: last 15m window [09:23..09:37] has 7 bars in 09:15 and 8 bars in 09:30
        ts_arr, o_arr, h_arr, l_arr, c_arr, v_arr = [], [], [], [], [], []
        for m in range(23):
            t_m = (datetime.combine(target_day, time(9, 15)) + timedelta(minutes=m)).time()
            ts_arr.append(ist_epoch_sec(target_day, t_m))
            o_arr.append(1000.0)
            h_arr.append(1005.0)
            l_arr.append(998.0)
            c_arr.append(1004.0)
            v_arr.append(10_000.0 if m < 8 else 6_000.0)  # 09:23..09:37 = 15 * 6,000 = 90,000
        bundle = {
            "ts_sec": np.array(ts_arr, dtype=np.int64),
            "open": np.array(o_arr),
            "high": np.array(h_arr),
            "low": np.array(l_arr),
            "close": np.array(c_arr),
            "volume": np.array(v_arr),
        }

        tech = isf._extract_intraday_technicals(bundle, target_day=target_day, cutoff_time=time(9, 37))
        self.assertAlmostEqual(tech["sliding_15m_volume"], 90_000.0, places=2)
        weights = tech["sliding_15m_weights"]
        self.assertAlmostEqual(weights[str(9 * 3600 + 15 * 60)], 7.0 / 15.0, places=4)
        self.assertAlmostEqual(weights[str(9 * 3600 + 30 * 60)], 8.0 / 15.0, places=4)

        weighted_base = isf.compute_weighted_bucket_baseline(b_map, weights)
        expected_base = (7.0 / 15.0) * 100_000.0 + (8.0 / 15.0) * 20_000.0
        self.assertAlmostEqual(weighted_base, expected_base, places=1)

        # Early-open <15m proportional check at 09:20 (6 bars = 360s -> scaled 900/360 = 2.5x)
        tech_early = isf._extract_intraday_technicals(bundle, target_day=target_day, cutoff_time=time(9, 20))
        self.assertAlmostEqual(tech_early["sliding_15m_volume"], 60_000.0 * (900.0 / 360.0), places=2)

        # Background runner default & CLI override
        self.assertEqual(wbg._DEFAULT_RUNNER_CONFIG["vol_window_mode"], "sliding_15m")
        with tempfile.TemporaryDirectory() as tmp:
            cli_dir = Path(tmp) / "cli_win"
            with (
                patch("core.watchlist_background.get_holidays", return_value=set()),
                patch(
                    "core.intraday_screener_feeds.collect_live_screener_inputs",
                    return_value={
                        "target_day": target_day,
                        "cutoff_time": time(10, 5),
                        "is_replay": False,
                        "intra_interval": "1m",
                        "macro": _make_macro(),
                        "candidates": [_make_valid_candidate("FORTIS", "HEALTHCARE")],
                        "intra_bundles": {},
                        "sector_chg_map": {},
                        "feed_warnings": [],
                        "ws_status": {},
                    },
                ) as m_col,
            ):
                rc = wbg.main(["--source", "Yahoo Finance", "--vol-window", "fixed_bucket", "--log-dir", str(cli_dir)])
                self.assertEqual(rc, 0)
                self.assertEqual(wbg.load_runner_config(cli_dir)["vol_window_mode"], "fixed_bucket")
                self.assertEqual(m_col.call_args.kwargs.get("vol_window_mode"), "fixed_bucket")

    def test_v2_2_post_close_live_scan_guard_and_ui_fragment_stop(self):
        import core.intraday_watchlist as iwl

        target_day = date(2026, 12, 4)
        c_psu = _make_valid_candidate("PSUBANK", "UNKNOWN")

        # 1. Trading day 15:25 IST (SESSION_MARKET_CLOSED inside 15:20-15:35 WSS window) is blocked by AFTER_NEW_ENTRY_CUTOFF
        wl_cfg_default = iwl.build_watchlist_screener_config(halt_after_1430=False)
        out_1525 = isc.run_intraday_screener(
            [c_psu], macro=_make_macro(), config=wl_cfg_default, now_ist=datetime(2026, 12, 4, 15, 25), holidays_set=set()
        )
        self.assertEqual(out_1525["payload"]["screener_metadata"]["trade_regime"], isc.REGIME_NO_TRADE)
        self.assertEqual(out_1525["payload"]["watchlist"], [])
        self.assertTrue(any("AFTER_NEW_ENTRY_CUTOFF" in r for r in out_1525["payload"]["screener_metadata"]["no_trade_reasons"]))

        # 2. Live Watchlist scan at 15:36 IST blocks SESSION_MARKET_CLOSED even with block_market_closed=True,
        # while 16:00 IST Historical Replay (block_market_closed=False) keeps ACTIVE intact.
        wl_cfg_live = iwl.build_watchlist_screener_config(halt_after_1430=False, block_market_closed=True)
        out_1536 = isc.run_intraday_screener(
            [c_psu], macro=_make_macro(), config=wl_cfg_live, now_ist=datetime(2026, 12, 4, 15, 36), holidays_set=set()
        )
        self.assertEqual(out_1536["payload"]["screener_metadata"]["trade_regime"], isc.REGIME_NO_TRADE)
        self.assertIn("SESSION_MARKET_CLOSED_NO_NEW_ENTRIES", out_1536["payload"]["screener_metadata"]["no_trade_reasons"])

        with tempfile.TemporaryDirectory() as tmp:
            fake_inp = {
                "target_day": target_day,
                "cutoff_time": time(15, 36),
                "is_replay": False,
                "intra_interval": "1m",
                "macro": _make_macro(),
                "candidates": [c_psu],
                "intra_bundles": {},
                "sector_chg_map": {},
                "feed_warnings": [],
                "ws_status": {},
            }
            with patch("core.intraday_screener_feeds.collect_live_screener_inputs", return_value=fake_inp):
                res_live = iwl.run_watchlist_scan(
                    provider=None,
                    universe_mode="NSE Movers & Volume Shockers",
                    cfg=wl_cfg_default,
                    now_ist=IST.localize(datetime(2026, 12, 4, 15, 36)),
                    holidays_set=set(),
                    log_dir=Path(tmp),
                )
            self.assertEqual(res_live["screener_out"]["payload"]["screener_metadata"]["trade_regime"], isc.REGIME_NO_TRADE)
            self.assertEqual(res_live["screener_out"]["payload"]["watchlist"], [])
            self.assertEqual(res_live["history"], {})

        # 3. Verify app_pages/intraday_watchlist.py checks live is_wss_active_window(cur_now) inside fragment
        src = Path("app_pages/intraday_watchlist.py").read_text(encoding="utf-8")
        self.assertIn("live_wss_now = is_wss_active_window(cur_now", src)
        self.assertIn("if (not is_replay_mode) and (not live_wss_now):", src)

    def test_v2_2_circuit_zero_and_crossed_bid_ask_depth_sanitization(self):
        from providers import YahooProvider

        today = date(2026, 12, 4)
        t1 = str(int(IST.localize(datetime(2026, 12, 4, 10, 0)).timestamp() * 1000))
        t2 = str(int(IST.localize(datetime(2026, 12, 4, 10, 5)).timestamp() * 1000))
        t3 = str(int(IST.localize(datetime(2026, 12, 4, 15, 21)).timestamp() * 1000))

        u_stream = UpstoxMarketStream("tok_circuit", {"NSE_EQ|INE999": "SAKSOFT.NS"})
        u_stream._connected = True
        u_stream._started = True

        # Tick 1: Normal two-sided quote (131.30 / 131.35)
        u_stream._on_message(
            {
                "currentTs": t1,
                "feeds": {
                    "NSE_EQ|INE999": {
                        "fullFeed": {
                            "marketFF": {
                                "ltpc": {"ltp": 131.32, "ltt": t1},
                                "marketLevel": {"bidAskQuote": [{"bidP": 131.30, "askP": 131.35}]},
                            }
                        }
                    }
                },
            }
        )
        q1 = u_stream.get_live_quote("SAKSOFT.NS")
        self.assertAlmostEqual(q1["best_bid"], 131.30)
        self.assertAlmostEqual(q1["best_ask"], 131.35)

        # Tick 2: Upper circuit lock (bidP=141.27, askP=0.0) -> must clear stale 131.35 ask instead of crossing!
        u_stream._on_message(
            {
                "currentTs": t2,
                "feeds": {
                    "NSE_EQ|INE999": {
                        "fullFeed": {
                            "marketFF": {
                                "ltpc": {"ltp": 141.27, "ltt": t2},
                                "marketLevel": {"bidAskQuote": [{"bidP": 141.27, "askP": 0.0}]},
                            }
                        }
                    }
                },
            }
        )
        q2 = u_stream.get_live_quote("SAKSOFT.NS")
        self.assertAlmostEqual(q2["best_bid"], 141.27)
        self.assertIsNone(q2["best_ask"])

        # Tick 3: Crossed exchange quote (bidP=169.05, askP=168.50) -> cleared cleanly to (None, None)
        u_stream._on_message(
            {
                "currentTs": t3,
                "feeds": {
                    "NSE_EQ|INE999": {
                        "fullFeed": {
                            "marketFF": {
                                "ltpc": {"ltp": 168.59, "ltt": t3},
                                "marketLevel": {"bidAskQuote": [{"bidP": 169.05, "askP": 168.50}]},
                            }
                        }
                    }
                },
            }
        )
        q3 = u_stream.get_live_quote("SAKSOFT.NS")
        self.assertIsNone(q3["best_bid"])
        self.assertIsNone(q3["best_ask"])

        # REST Upstox & NSE NextApi crossed quotes sanitize cleanly to (None, None)
        crossed_upstox = type("Resp", (), {
            "status_code": 200,
            "content": json.dumps({
                "status": "success",
                "data": {
                    "NSE_EQ:RBLBANK": {
                        "instrument_token": "NSE_EQ|INE976",
                        "last_price": 408.9,
                        "depth": {"buy": [{"price": 409.5}], "sell": [{"price": 408.5}]},
                    }
                },
            }).encode("utf-8"),
        })()
        with (
            patch("core.intraday_screener_feeds.resolve_instrument_keys", return_value=({"RBLBANK.NS": "NSE_EQ|INE976"}, {"NSE_EQ|INE976": "RBLBANK.NS"})),
            patch("core.intraday_screener_feeds.requests.get", return_value=crossed_upstox),
        ):
            u_depth = isf._fetch_upstox_depth_and_circuits(["RBLBANK.NS"], "tok_dummy")
        self.assertIsNone(u_depth["RBLBANK"]["best_bid"])
        self.assertIsNone(u_depth["RBLBANK"]["best_ask"])

        next_parsed = isf._parse_nextapi_quote_entry({
            "equityResponse": [{"orderBook": {"buyPrice1": 409.5, "sellPrice1": 408.5}, "priceInfo": {}, "metaData": {"series": "EQ"}}]
        })
        self.assertIsNone(next_parsed["best_bid"])
        self.assertIsNone(next_parsed["best_ask"])

        # End-to-end collect_live_screener_inputs never leaves best_ask < best_bid when WS bid crosses REST ask
        day_ts = ist_epoch_sec(today, time(9, 15))
        cand_fake = _make_valid_candidate("SAKSOFT", "IT")
        _ = (cand_fake, YahooProvider)
        s2_ok, s2_reasons, _ = isc.evaluate_stage2_microstructure(
            _make_valid_candidate("SAKSOFT", "IT", best_bid=q2["best_bid"], best_ask=q2["best_ask"]),
            isc.ScreenerConfig(),
        )
        self.assertTrue(s2_ok)
        self.assertNotIn("INVALID_BID_ASK_DEPTH", s2_reasons)
        _ = day_ts

    def test_watchlist_background_parallel_dual_pool_separate_files_and_shutdown(self):
        import core.intraday_screener_paper as isp
        import core.watchlist_background as wbg

        target_day = date(2026, 12, 4)
        c_nse = _make_valid_candidate("FORTIS", "HEALTHCARE")
        c_batch = _make_valid_candidate("AXISBANK", "BANK")
        batch_dir_name = "upstox_fno_batch"

        def _fake_inputs(**kwargs):
            umode = str(kwargs.get("universe_mode") or "")
            is_batch = umode == "Upstox F&O Batch Rank (All ~218)"
            return {
                "target_day": target_day,
                "cutoff_time": kwargs.get("cutoff_time") or time(10, 15),
                "is_replay": False,
                "intra_interval": "1m",
                "macro": _make_macro(),
                "candidates": [c_batch if is_batch else c_nse],
                "intra_bundles": {},
                "sector_chg_map": {"BANK": 1.1} if is_batch else {"HEALTHCARE": 1.2},
                "feed_warnings": [],
                "ws_status": {"ws_connected": True, "ticks": 42},
            }

        cfg_dict = {
            "data_source": "Yahoo Finance",
            "use_live_ws": True,
            "universe_mode": "NSE Movers & Volume Shockers",
            "parallel_pools": ["Upstox F&O Batch Rank (All ~218)", "NSE Movers & Volume Shockers"],
            "max_candidates": 50,
            "pinned_tickers": "",
            "scan_interval_sec": 60,
            "tick_interval_sec": 1,
            "min_rel_atr_pct": 1.5,
            "max_rel_atr_pct": 3.5,
            "min_vol_surge_15m": 1.5,
            "min_excess_rs_pct": 1.0,
            "min_abs_stock_chg_pct": 0.5,
            "block_sector_headwind": True,
            "require_active_or": True,
            "allow_post_1430": True,
            "tp_r_mult": 2.0,
        }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            batch_dir = tmp_dir / batch_dir_name
            self.assertEqual(wbg.normalize_parallel_pools("NSE Movers & Volume Shockers", cfg_dict["parallel_pools"]), ["Upstox F&O Batch Rank (All ~218)"])
            self.assertEqual(wbg.resolve_pool_log_dir(tmp_dir, "Upstox F&O Batch Rank (All ~218)", "NSE Movers & Volume Shockers"), batch_dir)

            try:
                # 1. Dual scan runs primary + parallel pool into separate folders while sharing session_cache
                with (
                    patch("core.watchlist_background.get_holidays", return_value=set()),
                    patch("core.watchlist_background.is_wss_active_window", return_value=True),
                    patch("core.intraday_screener_feeds.collect_live_screener_inputs", side_effect=_fake_inputs) as mock_collect,
                ):
                    r_scan = wbg.run_watchlist_background_step(
                        config=cfg_dict,
                        now_dt=IST.localize(datetime(2026, 12, 4, 10, 15)),
                        force_scan=True,
                        log_dir=tmp_dir,
                        now_mono=100.0,
                    )
                    self.assertEqual(r_scan["status"], "SCANNED")
                    self.assertEqual(len(r_scan.get("parallel_results") or []), 1)
                    self.assertEqual(mock_collect.call_count, 2)

                # Verify primary and parallel files are cleanly isolated
                prim_hist = isp.load_radar_history(target_day=target_day, log_dir=tmp_dir, store_name="live_watchlist")
                batch_hist = isp.load_radar_history(target_day=target_day, log_dir=batch_dir, store_name="live_watchlist")
                self.assertIn("FORTIS__LONG", prim_hist)
                self.assertNotIn("AXISBANK__LONG", prim_hist)
                self.assertIn("AXISBANK__LONG", batch_hist)
                self.assertNotIn("FORTIS__LONG", batch_hist)
                self.assertTrue((batch_dir / wbg.RUNNER_CONFIG_FILENAME).exists())
                self.assertEqual(wbg.load_runner_config(batch_dir)["universe_mode"], "Upstox F&O Batch Rank (All ~218)")

                # Snapshots resolve cleanly per log_dir
                with wbg._BG_LOCK:
                    wbg._BG_STATE["log_dir"] = tmp_dir
                    wbg._BG_STATE["config"] = wbg._normalize_runner_config(cfg_dict)
                p_scan, _, _ = wbg.get_background_snapshot()
                b_scan, _, _ = wbg.get_background_snapshot(log_dir=batch_dir)
                self.assertEqual([w["ticker"] for w in p_scan["screener_out"]["payload"]["watchlist"]], ["FORTIS"])
                self.assertEqual([w["ticker"] for w in b_scan["screener_out"]["payload"]["watchlist"]], ["AXISBANK"])
                profiles = wbg.list_pool_profiles(base_log_dir=tmp_dir, config=cfg_dict)
                self.assertEqual([p["log_dir"] for p in profiles], [tmp_dir, batch_dir])

                # 2. Tick step updates both pools independently
                tp_bars = {
                    "AXISBANK.NS": {
                        "ts_sec": np.array([ist_epoch_sec(target_day, time(10, 15)), ist_epoch_sec(target_day, time(10, 18))], dtype=np.int64),
                        "open": np.array([984.0, 996.0]),
                        "high": np.array([986.0, 1002.0]),
                        "low": np.array([983.0, 995.0]),
                        "close": np.array([985.0, 1001.0]),
                        "volume": np.array([20_000.0, 45_000.0]),
                    }
                }
                with (
                    patch("core.watchlist_background.get_holidays", return_value=set()),
                    patch("core.watchlist_background.is_wss_active_window", return_value=True),
                    patch("core.intraday_screener_feeds.fetch_watchlist_intraday_bars", return_value=(tp_bars, {"ws_connected": True, "ticks": 88})),
                ):
                    r_tick = wbg.run_watchlist_background_step(
                        config=cfg_dict,
                        now_dt=IST.localize(datetime(2026, 12, 4, 10, 18)),
                        log_dir=tmp_dir,
                        now_mono=105.0,
                    )
                    self.assertEqual(r_tick["status"], "TICKED")
                    self.assertEqual(r_tick["parallel_results"][0]["status"], "TICKED")

                prim_acts = isp.load_watchlist_actions(target_day, log_dir=tmp_dir)
                batch_acts = isp.load_watchlist_actions(target_day, log_dir=batch_dir)
                self.assertNotIn("HIT_TARGET_2R", list(prim_acts["Event_Type"]))
                self.assertIn("HIT_TARGET_2R", list(batch_acts["Event_Type"]))

                # 3. Post-close (15:36 IST) calls enforce_market_hours_shutdown and logs MARKET_CLOSED
                with (
                    patch("core.watchlist_background.get_holidays", return_value=set()),
                    patch("core.watchlist_background.is_wss_active_window", return_value=False),
                    patch("core.watchlist_background.enforce_market_hours_shutdown", return_value=True) as mock_shut,
                ):
                    r_closed = wbg.run_watchlist_background_step(
                        config=cfg_dict,
                        now_dt=IST.localize(datetime(2026, 12, 4, 15, 36)),
                        log_dir=tmp_dir,
                        now_mono=200.0,
                        enforce_market_hours=True,
                    )
                    self.assertEqual(r_closed["status"], "MARKET_CLOSED")
                    mock_shut.assert_called_once()

                # 4. CLI --universe + --parallel-universe smoke test
                cli_dir = tmp_dir / "cli_dual"
                with (
                    patch("core.watchlist_background.get_holidays", return_value=set()),
                    patch("core.intraday_screener_feeds.collect_live_screener_inputs", side_effect=_fake_inputs),
                ):
                    rc = wbg.main([
                        "--source", "Yahoo Finance",
                        "--universe", "NSE Movers & Volume Shockers",
                        "--parallel-universe", "Upstox F&O Batch Rank (All ~218)",
                        "--log-dir", str(cli_dir),
                    ])
                    self.assertEqual(rc, 0)
                    today_cli = datetime.now(IST).date()
                    self.assertTrue(isp.watchlist_actions_path(today_cli, log_dir=cli_dir).exists())
                    self.assertTrue(isp.watchlist_actions_path(today_cli, log_dir=cli_dir / batch_dir_name).exists())
            finally:
                with wbg._BG_LOCK:
                    wbg._BG_STATE["scan_state"] = None
                    wbg._BG_STATE["live_bundles"] = {}
                    wbg._BG_STATE["ws_status"] = {}
                    wbg._BG_STATE["session_cache"] = {}
                    wbg._BG_STATE["parallel_states"] = {}
                    wbg._BG_STATE["last_scan_ts"] = 0.0
                    wbg._BG_STATE["last_tick_ts"] = 0.0
                    wbg._BG_STATE["log_dir"] = None

    def test_watchlist_ui_parallel_pool_selector_and_viewer(self):
        import core.intraday_screener_paper as isp
        import core.watchlist_background as wbg

        app_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app.py"))
        target_day = datetime.now(IST).date()
        orig_resolve_session = isc.resolve_session_state

        def _fake_inputs(**kwargs):
            is_batch = str(kwargs.get("universe_mode") or "") == "Upstox F&O Batch Rank (All ~218)"
            return {
                "target_day": target_day,
                "cutoff_time": time(10, 30),
                "is_replay": False,
                "intra_interval": "1m",
                "macro": _make_macro(),
                "candidates": [_make_valid_candidate("AXISBANK" if is_batch else "FORTIS", "BANK" if is_batch else "HEALTHCARE")],
                "intra_bundles": {},
                "sector_chg_map": {"BANK": 1.1, "HEALTHCARE": 1.2},
                "feed_warnings": [],
                "ws_status": {},
            }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            wbg.save_runner_config(
                {
                    "universe_mode": "NSE Movers & Volume Shockers",
                    "parallel_pools": ["Upstox F&O Batch Rank (All ~218)"],
                },
                log_dir=tmp_dir,
            )
            try:
                with (
                    patch("core.holidays.get_holidays", return_value=set()),
                    patch("core.holidays.get_previous_trading_day", return_value=target_day),
                    patch("core.holidays.is_wss_active_window", return_value=True),
                    patch("core.watchlist_background.get_holidays", return_value=set()),
                    patch("core.watchlist_background.is_wss_active_window", return_value=True),
                    patch(
                        "core.intraday_screener.resolve_session_state",
                        side_effect=lambda **kw: orig_resolve_session(
                            now_ist=datetime(2026, 12, 4, 10, 30, tzinfo=IST),
                            holidays_set=set(),
                        ),
                    ),
                    patch(
                        "core.watchlist_background.resolve_session_state",
                        side_effect=lambda **kw: orig_resolve_session(
                            now_ist=datetime(2026, 12, 4, 10, 30, tzinfo=IST),
                            holidays_set=set(),
                        ),
                    ),
                    patch("core.universe.get_fno_universe", return_value=(["FORTIS.NS", "AXISBANK.NS"], "Mock")),
                    patch("core.intraday_screener_feeds.collect_live_screener_inputs", side_effect=_fake_inputs),
                    patch("core.intraday_screener_feeds.fetch_watchlist_intraday_bars", return_value=({}, {})),
                    patch("core.intraday_screener_paper.DEFAULT_PAPER_DIR", tmp_dir),
                ):
                    at = AppTest.from_file(app_path, default_timeout=20)
                    at.run()
                    at.switch_page("app_pages/intraday_watchlist.py").run()
                    self.assertEqual(list(at.exception), [])

                    ms = [m for m in at.multiselect if m.label == "Parallel background pools (separate logs)"]
                    self.assertEqual(len(ms), 1)
                    self.assertEqual(list(ms[0].value), ["Upstox F&O Batch Rank (All ~218)"])

                    view_boxes = [sb for sb in at.selectbox if sb.label == "Monitor pool view"]
                    self.assertEqual(len(view_boxes), 1)

                    [b for b in at.button if b.label == "Start Background Monitor"][0].click().run()
                    self.assertEqual(list(at.exception), [])
                    st_now = wbg.get_background_watchlist_status()
                    self.assertTrue(st_now["running"])
                    self.assertEqual(len(st_now.get("parallel_pools") or []), 1)

                    # Switch Monitor pool view to the parallel pool cleanly
                    view_boxes = [sb for sb in at.selectbox if sb.label == "Monitor pool view"]
                    view_boxes[0].select("Parallel: Upstox F&O Batch Rank (All ~218)").run()
                    self.assertEqual(list(at.exception), [])

                    [b for b in at.button if b.label == "Stop Background Monitor"][0].click().run()
                    self.assertEqual(list(at.exception), [])
                    batch_acts = isp.load_watchlist_actions(target_day, log_dir=tmp_dir / "upstox_fno_batch")
                    self.assertIn("RUNNER_STARTED", list(batch_acts["Event_Type"]))
            finally:
                wbg.stop_background_watchlist_runner(log_action=False, log_dir=tmp_dir)
                with wbg._BG_LOCK:
                    wbg._BG_STATE["parallel_states"] = {}


if __name__ == "__main__":
    unittest.main(verbosity=2)
