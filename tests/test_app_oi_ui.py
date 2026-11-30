import base64
from datetime import date
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import core.scanner as scanner
import core.universe as universe


def _build_sample_df(include_buildup: bool = True) -> pd.DataFrame:
    rows = [
        {
            "Symbol": "RELIANCE",
            "LTP": 1500.0,
            "Vol_Today": 5000000,
            "Vol_Prev_Same_Time": 2000000,
            "Ratio": 2.5,
            "Pct_Change": 2.1,
            "Last_Bar_Time": "14:05",
            "Gap_Pct": 0.2,
            "Prev_Close": 1469.0,
            "Day_Open": 1472.0,
            "Day_High": 1505.0,
            "Day_Low": 1468.0,
            "Range_Pct": 2.52,
            "Vol_Diff": 3000000,
            "Prev_Full_Vol": 8000000,
            "Turnover_Cr": 750.0,
            "OI": 1200,
            "OI_Prev": 1000,
            "OI_Chg": 200,
            "OI_Chg_Pct": 20.0,
            "Vol_Burst_15m": 1.85,
            "From_Open_Pct": 1.9,
            "VWAP_Dist_Pct": 0.95,
            "Range_Pos_Pct": 92.0,
            "VWAP": 1485.8,
        },
        {
            "Symbol": "HDFCBANK",
            "LTP": 1700.0,
            "Vol_Today": 4000000,
            "Vol_Prev_Same_Time": 1000000,
            "Ratio": 4.0,
            "Pct_Change": -1.8,
            "Last_Bar_Time": "14:05",
            "Gap_Pct": -0.1,
            "Prev_Close": 1731.0,
            "Day_Open": 1729.0,
            "Day_High": 1732.0,
            "Day_Low": 1695.0,
            "Range_Pct": 2.18,
            "Vol_Diff": 3000000,
            "Prev_Full_Vol": 6000000,
            "Turnover_Cr": 680.0,
            "OI": 750,
            "OI_Prev": 1000,
            "OI_Chg": -250,
            "OI_Chg_Pct": -25.0,
            "Vol_Burst_15m": 1.5,
            "From_Open_Pct": -1.68,
            "VWAP_Dist_Pct": -0.8,
            "Range_Pos_Pct": 13.5,
            "VWAP": 1713.7,
        },
        {
            "Symbol": "INFY",
            "LTP": 1850.0,
            "Vol_Today": 3000000,
            "Vol_Prev_Same_Time": 1500000,
            "Ratio": 2.0,
            "Pct_Change": 1.2,
            "Last_Bar_Time": "14:05",
            "Gap_Pct": 0.1,
            "Prev_Close": 1828.0,
            "Day_Open": 1860.0,  # Gap faded: +1.2% vs prev close, but -0.54% below Day Open!
            "Day_High": 1875.0,
            "Day_Low": 1825.0,
            "Range_Pct": 2.74,
            "Vol_Diff": 1500000,
            "Prev_Full_Vol": 5000000,
            "Turnover_Cr": 555.0,
            "OI": 900,
            "OI_Prev": 1000,
            "OI_Chg": -100,
            "OI_Chg_Pct": -10.0,
            "Vol_Burst_15m": 0.4,  # Stale morning spike
            "From_Open_Pct": -0.54,
            "VWAP_Dist_Pct": -0.3,
            "Range_Pos_Pct": 50.0,
            "VWAP": 1855.5,
        },
        {
            "Symbol": "TCS",
            "LTP": 4000.0,
            "Vol_Today": 2000000,
            "Vol_Prev_Same_Time": 1000000,
            "Ratio": 2.0,
            "Pct_Change": -1.0,
            "Last_Bar_Time": "14:05",
            "Gap_Pct": 0.0,
            "Prev_Close": 4040.0,
            "Day_Open": 4040.0,
            "Day_High": 4050.0,
            "Day_Low": 3990.0,
            "Range_Pct": 1.5,
            "Vol_Diff": 1000000,
            "Prev_Full_Vol": 4000000,
            "Turnover_Cr": 800.0,
            "OI": 1040,
            "OI_Prev": 1000,
            "OI_Chg": 40,
            "OI_Chg_Pct": 4.0,
            "Vol_Burst_15m": 0.7,
            "From_Open_Pct": -0.99,
            "VWAP_Dist_Pct": -0.4,
            "Range_Pos_Pct": 16.7,
            "VWAP": 4016.0,
        },
        {
            "Symbol": "SBIN",
            "LTP": 780.0,
            "Vol_Today": 6000000,
            "Vol_Prev_Same_Time": 3333333,
            "Ratio": 1.8,
            "Pct_Change": -2.2,
            "Last_Bar_Time": "14:05",
            "Gap_Pct": -0.2,
            "Prev_Close": 797.5,
            "Day_Open": 796.0,
            "Day_High": 798.0,
            "Day_Low": 779.0,
            "Range_Pct": 2.44,
            "Vol_Diff": 2666667,
            "Prev_Full_Vol": 9000000,
            "Turnover_Cr": 468.0,
            "OI": 1140,
            "OI_Prev": 1000,
            "OI_Chg": 140,
            "OI_Chg_Pct": 14.0,
            "Vol_Burst_15m": 1.6,
            "From_Open_Pct": -2.01,
            "VWAP_Dist_Pct": -1.1,
            "Range_Pos_Pct": 5.3,
            "VWAP": 788.7,
        },
        {
            "Symbol": "NONFNO",
            "LTP": 500.0,
            "Vol_Today": 1500000,
            "Vol_Prev_Same_Time": 500000,
            "Ratio": 3.0,
            "Pct_Change": 0.9,
            "Last_Bar_Time": "14:05",
            "Gap_Pct": 0.0,
            "Prev_Close": 495.5,
            "Day_Open": 495.5,
            "Day_High": 502.0,
            "Day_Low": 495.0,
            "Range_Pct": 1.41,
            "Vol_Diff": 1000000,
            "Prev_Full_Vol": 2000000,
            "Turnover_Cr": 75.0,
            "OI": None,
            "OI_Prev": None,
            "OI_Chg": None,
            "OI_Chg_Pct": None,
            "Vol_Burst_15m": 1.1,
            "From_Open_Pct": 0.91,
            "VWAP_Dist_Pct": 0.25,
            "Range_Pos_Pct": 71.4,
            "VWAP": 498.75,
        },
    ]
    if include_buildup:
        tags = ["Long Buildup", "Long Unwinding", "Short Covering", "Short Buildup", "Short Buildup", None]
        sigs = ["🟢 Bullish", "—", "—", "—", "🔴 Bearish", None]
        for row, tag, sig in zip(rows, tags, sigs):
            row["OI_Buildup"] = tag
            if sig is not None:
                row["Signal"] = sig
            else:
                row["Signal"] = "—"
    df = pd.DataFrame(rows)
    df.attrs["oi_meta"] = {
        "nse_timestamp": "26-Nov-2026 14:05:00",
        "from_cache": False,
        "cooldown_seconds": 0.0,
        "error": None,
    }
    return df


class AppOiUiTest(unittest.TestCase):
    def test_default_columns_oi_filters_buildup_and_sorting(self):
        sample_df = _build_sample_df(include_buildup=True)
        at = AppTest.from_file(os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), "app.py"), default_timeout=15)

        with (
            patch.object(scanner, "run_scan", return_value=sample_df) as mock_scan,
            patch.object(universe, "get_fno_universe", return_value=(["RELIANCE.NS", "HDFCBANK.NS"], "Mock")),
        ):
            at.run()
            scan_btn = [b for b in at.button if "Scan Now" in b.label][0]
            scan_btn.click().run()
            self.assertEqual(mock_scan.call_count, 1)
            self.assertEqual(list(at.exception), [])
            rendered_df = at.dataframe[0].value
            self.assertEqual(
                list(rendered_df.columns),
                [
                    "Signal",
                    "Symbol",
                    "LTP",
                    "Ratio",
                    "Vol_Burst_15m",
                    "Pct_Change",
                    "From_Open_Pct",
                    "VWAP_Dist_Pct",
                    "Range_Pos_Pct",
                    "OI_Chg_Pct",
                    "OI_Buildup",
                ],
            )
            import ui.table_config as table_config

            for hidden_col in ("Vol_Today", "Vol_Prev_Same_Time", "OI", "OI_Chg", "Last_Bar_Time", "Chart"):
                self.assertNotIn(hidden_col, rendered_df.columns)
                self.assertIn(hidden_col, table_config.ALL_COLUMNS)
            for removed_col in ("OI_Prev", "VWAP", "Prev_Close", "Day_Open", "Day_High", "Day_Low", "Vol_Diff", "Prev_Full_Vol"):
                self.assertNotIn(removed_col, table_config.ALL_COLUMNS)
            self.assertEqual(len(table_config.ALL_COLUMNS), 20)
            self.assertEqual(list(rendered_df["Symbol"]), ["HDFCBANK", "NONFNO", "RELIANCE", "INFY", "TCS", "SBIN"])
            self.assertTrue(any("🟢 Bullish" in m.value and "**1**" in m.value for m in at.markdown))

            # Enable Momentum Quality Filters -> filters out INFY (red candle/below VWAP/low burst), TCS (low burst), NONFNO (burst 1.1 < 1.2)
            mom_chk = [c for c in at.checkbox if c.label == "Momentum Quality Filters"][0]
            mom_chk.set_value(True).run()
            self.assertEqual(mock_scan.call_count, 1)  # Pure in-memory filter
            self.assertEqual(set(at.dataframe[0].value["Symbol"]), {"RELIANCE", "HDFCBANK", "SBIN"})
            mom_chk = [c for c in at.checkbox if c.label == "Momentum Quality Filters"][0]
            mom_chk.set_value(False).run()

            # Sort by Signal (Bullish / Bearish first) -> RELIANCE (🟢) then SBIN (🔴) at top
            sort_sb = [s for s in at.selectbox if s.label == "Sort results by"][0]
            sort_sb.set_value("Signal (Bullish / Bearish first)").run()
            self.assertEqual(list(at.dataframe[0].value["Symbol"])[:2], ["RELIANCE", "SBIN"])

            # Quick-toggle segmented_control to 🔴 Bearish -> only SBIN and status count stays synced
            sig_pills = [c for c in at.segmented_control if c.label == "Quick Signal Filter"][0]
            sig_pills.set_value("🔴 Bearish").run()
            self.assertEqual(mock_scan.call_count, 1)
            self.assertEqual(list(at.dataframe[0].value["Symbol"]), ["SBIN"])
            self.assertTrue(any("Showing **1** 🔴 Bearish of **6** matching" in s.value for s in at.success))
            [c for c in at.segmented_control if c.label == "Quick Signal Filter"][0].set_value("All").run()

            # Sort by largest |OI Chg %| Day moves -> HDFCBANK (-25%) then RELIANCE (+20%) then SBIN (+14%)
            sort_sb = [s for s in at.selectbox if s.label == "Sort results by"][0]
            sort_sb.set_value("|OI Chg %| Day (Largest Moves)").run()
            self.assertEqual(mock_scan.call_count, 1)  # Pure in-memory sort, no re-scan
            rendered_sorted = at.dataframe[0].value
            self.assertEqual(
                list(rendered_sorted["Symbol"]),
                ["HDFCBANK", "RELIANCE", "SBIN", "INFY", "TCS", "NONFNO"],
            )

            # Filter by Min OI Chg % (Day) = 5.0 -> RELIANCE (20.0) & SBIN (14.0) pass
            oi_min_input = [n for n in at.number_input if n.label == "Min OI Chg % (Day)"][0]
            oi_min_input.set_value(5.0).run()
            self.assertEqual(set(at.dataframe[0].value["Symbol"]), {"RELIANCE", "SBIN"})

            # Clear Min OI Chg % and filter by OI Buildup -> Long Buildup & Short Covering
            oi_min_input = [n for n in at.number_input if n.label == "Min OI Chg % (Day)"][0]
            oi_min_input.set_value(None).run()
            buildup_ms = [m for m in at.multiselect if m.label == "OI Buildup (Price Δ vs OI Δ)"][0]
            buildup_ms.set_value(["Long Buildup", "Short Covering"]).run()
            self.assertEqual(set(at.dataframe[0].value["Symbol"]), {"RELIANCE", "INFY"})

            # Uncheck Include NSE OI -> OI & Signal controls disappear cleanly without re-scanning, Ratio sort applies
            oi_chk = [c for c in at.checkbox if c.label == "Include NSE OI"][0]
            oi_chk.set_value(False).run()
            self.assertEqual(mock_scan.call_count, 1)
            self.assertTrue(at.session_state._last_filter_state[6] is False)
            self.assertEqual(list(at.exception), [])
            self.assertFalse(any(n.label == "Min OI Chg % (Day)" for n in at.number_input))

    def test_momentum_filter_allows_flat_prev_close_with_intraday_recovery(self):
        from ui.screener_filters import filter_and_sort_results
        from ui.table_config import SORT_OPTIONS

        df = pd.DataFrame(
            [
                {
                    "Symbol": "FLATREC",
                    "Ratio": 2.2,
                    "Vol_Today": 120000,
                    "Pct_Change": 0.0,
                    "From_Open_Pct": 1.8,
                    "VWAP_Dist_Pct": 0.6,
                    "Range_Pos_Pct": 91.0,
                    "Vol_Burst_15m": 1.5,
                },
                {
                    "Symbol": "DEADFLAT",
                    "Ratio": 2.0,
                    "Vol_Today": 120000,
                    "Pct_Change": 0.0,
                    "From_Open_Pct": 0.0,
                    "VWAP_Dist_Pct": 0.0,
                    "Range_Pos_Pct": 50.0,
                    "Vol_Burst_15m": 1.5,
                },
            ]
        )
        out = filter_and_sort_results(
            raw_df=df,
            min_ratio=1.5,
            min_volume=50000,
            exclude_gap_up=False,
            exclude_gap_down=False,
            gap_threshold=0.5,
            include_oi=False,
            min_oi_chg_pct=None,
            oi_buildup_filter=(),
            sort_by="Ratio (High → Low)",
            sort_options=SORT_OPTIONS,
            momentum_filter_state=(True, True, 30, 1.2),
        )[0]
        self.assertEqual(list(out["Symbol"]), ["FLATREC"])

    def test_sort_by_oi_chg_lots_and_lazy_signal_and_buildup_backfill(self):
        stale_df = _build_sample_df(include_buildup=False)
        at = AppTest.from_file(os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), "app.py"), default_timeout=15)

        with (
            patch.object(scanner, "run_scan", return_value=stale_df),
            patch.object(universe, "get_fno_universe", return_value=(["RELIANCE.NS"], "Mock")),
        ):
            at.run()
            [b for b in at.button if "Scan Now" in b.label][0].click().run()
            self.assertIn("Signal", at.dataframe[0].value.columns)
            [c for c in at.segmented_control if c.label == "Quick Signal Filter"][0].set_value("🟢 Bullish").run()
            self.assertEqual(list(at.dataframe[0].value["Symbol"]), ["RELIANCE"])
            [c for c in at.segmented_control if c.label == "Quick Signal Filter"][0].set_value("All").run()
            sort_sb = [s for s in at.selectbox if s.label == "Sort results by"][0]
            sort_sb.set_value("OI Chg Lots Day (High → Low)").run()
            self.assertEqual(list(at.exception), [])
            buildup_ms = [m for m in at.multiselect if m.label == "OI Buildup (Price Δ vs OI Δ)"][0]
            buildup_ms.set_value(["Short Covering"]).run()
            self.assertEqual(list(at.dataframe[0].value["Symbol"]), ["INFY"])

    def test_upstox_and_fivepaisa_data_source_sidebar_controls(self):
        at = AppTest.from_file(os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), "app.py"), default_timeout=15)
        with patch.object(universe, "get_fno_universe", return_value=(["RELIANCE.NS"], "Mock")):
            at.run()
            src_ctrl = [c for c in at.segmented_control if c.label == "Data Source"][0]
            src_ctrl.set_value("Upstox v3").run()
            self.assertEqual(list(at.exception), [])
            self.assertTrue(any(t.label == "Upstox Access Token (Daily)" for t in at.text_input))
            self.assertTrue(any(c.label.startswith("Stream Live WSS") for c in at.checkbox))
            self.assertFalse(any(s.label == "Parallel download threads" for s in at.slider))

            src_ctrl = [c for c in at.segmented_control if c.label == "Data Source"][0]
            src_ctrl.set_value("5paisa Xstream").run()
            self.assertEqual(list(at.exception), [])
            self.assertTrue(any(t.label == "5paisa Access Token (Daily)" for t in at.text_input))
            self.assertTrue(any(t.label == "5paisa Client Code" for t in at.text_input))
            self.assertTrue(any(c.label == "Stream Live WSS (MarketFeedV3)" for c in at.checkbox))
            self.assertTrue(any(b.label == "Login via TOTP & Save Token" for b in at.button))

    def test_empty_state_card_and_optional_chart_link_column(self):
        sample_df = _build_sample_df(include_buildup=True)
        at = AppTest.from_file(os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), "app.py"), default_timeout=15)
        with (
            patch.object(scanner, "run_scan", return_value=sample_df),
            patch.object(universe, "get_fno_universe", return_value=(["RELIANCE.NS"], "Mock")),
        ):
            at.run()
            self.assertTrue(any("Ready to scan" in m.value for m in at.markdown))
            [b for b in at.button if "Scan Now" in b.label][0].click().run()
            col_ms = [m for m in at.multiselect if m.label.startswith("Visible columns")][0]
            col_ms.set_value(["Symbol", "Chart", "Range_Pos_Pct"]).run()
            self.assertEqual(list(at.exception), [])
            rendered = at.dataframe[0].value
            self.assertEqual(list(rendered.columns), ["Symbol", "Chart", "Range_Pos_Pct"])
            self.assertTrue(all(str(u).startswith("https://in.tradingview.com/chart/?symbol=NSE%3A") for u in rendered["Chart"]))

    def test_auth_helpers_extract_oauth_param_and_jwt_status(self):
        from ui.auth_helpers import extract_oauth_param, inspect_fivepaisa_jwt

        self.assertEqual(
            extract_oauth_param("https://my-app.streamlit.app/?code=AUTH123&state=xyz", ("code",)),
            "AUTH123",
        )
        self.assertEqual(
            extract_oauth_param("?requesttoken=REQ999&clientcode=500111", ("RequestToken", "requesttoken")),
            "REQ999",
        )
        self.assertEqual(extract_oauth_param("  BARE_CODE  ", ("code",)), "BARE_CODE")

        def _make_jwt(claims: dict) -> str:
            hdr = base64.urlsafe_b64encode(b'{"alg":"HS256"}').decode("ascii").rstrip("=")
            body = base64.urlsafe_b64encode(json.dumps(claims).encode("utf-8")).decode("ascii").rstrip("=")
            return f"{hdr}.{body}.sig"

        valid_jwt = _make_jwt({"ClientCode": "50011110", "exp": 2000000000})
        valid_info = inspect_fivepaisa_jwt(valid_jwt, now_ts=1900000000.0)
        self.assertTrue(valid_info["is_jwt"])
        self.assertEqual(valid_info["client_code"], "50011110")
        self.assertFalse(valid_info["is_expired"])
        self.assertTrue(valid_info["exp_label"].endswith("IST"))

        expired_info = inspect_fivepaisa_jwt(valid_jwt, now_ts=2100000000.0)
        self.assertTrue(expired_info["is_expired"])

        plain_info = inspect_fivepaisa_jwt("opaque-token")
        self.assertFalse(plain_info["is_jwt"])
        self.assertFalse(plain_info["is_expired"])
        self.assertEqual(plain_info["client_code"], "")

    def test_sidebar_token_url_paste_clear_jwt_expiry_and_query_params(self):
        import providers

        def _make_jwt(claims: dict) -> str:
            hdr = base64.urlsafe_b64encode(b'{"alg":"HS256"}').decode("ascii").rstrip("=")
            body = base64.urlsafe_b64encode(json.dumps(claims).encode("utf-8")).decode("ascii").rstrip("=")
            return f"{hdr}.{body}.sig"

        at = AppTest.from_file(os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), "app.py"), default_timeout=15)
        with (
            patch.object(universe, "get_fno_universe", return_value=(["RELIANCE.NS"], "Mock")),
            patch.object(providers, "exchange_upstox_auth_code", return_value=("UP_TOK_NEW", None)) as mock_exch,
        ):
            at.run()
            [c for c in at.segmented_control if c.label == "Data Source"][0].set_value("Upstox v3").run()
            self.assertTrue(any("Access token required" in c.value for c in at.caption))

            [t for t in at.text_input if t.label == "API Key (client_id)"][0].set_value("CID1").run()
            [t for t in at.text_input if t.label == "API Secret"][0].set_value("CSEC1").run()
            [t for t in at.text_input if t.label == "2️⃣ Auth Code or Full Redirect URL"][0].set_value(
                "http://localhost:8501/?code=AUTH_XYZ&state=ok"
            ).run()
            [b for b in at.button if b.label == "Exchange Code for Token"][0].click().run()

            mock_exch.assert_called_once_with("AUTH_XYZ", "CID1", "CSEC1", "http://localhost:8501")
            self.assertEqual(list(at.exception), [])
            self.assertEqual(at.session_state.upstox_access_token, "UP_TOK_NEW")
            self.assertEqual(
                [t for t in at.text_input if t.label == "Upstox Access Token (Daily)"][0].value,
                "UP_TOK_NEW",
            )
            self.assertTrue(any("Upstox token saved" in s.value for s in at.success))

            # Clear button resets token cleanly without stale widget text
            with patch.object(providers, "stop_upstox_stream"):
                [b for b in at.button if b.label == "✕"][0].click().run()
            self.assertEqual(at.session_state.upstox_access_token, "")
            self.assertEqual(
                [t for t in at.text_input if t.label == "Upstox Access Token (Daily)"][0].value,
                "",
            )

            # Switch to 5paisa Xstream: test auto ClientCode extraction & expired JWT warning
            [c for c in at.segmented_control if c.label == "Data Source"][0].set_value("5paisa Xstream").run()
            valid_jwt = _make_jwt({"ClientCode": "55667788", "exp": 4102444800})
            [t for t in at.text_input if t.label == "5paisa Access Token (Daily)"][0].set_value(valid_jwt).run()
            self.assertEqual(
                [t for t in at.text_input if t.label == "5paisa Client Code"][0].value,
                "55667788",
            )
            self.assertTrue(any("JWT loaded · valid until" in c.value for c in at.caption))

            expired_jwt = _make_jwt({"ClientCode": "55667788", "exp": 1700000000})
            [t for t in at.text_input if t.label == "5paisa Access Token (Daily)"][0].set_value(expired_jwt).run()
            self.assertTrue(any("5paisa JWT expired" in w.value for w in at.warning))

        # Verify ?code=... OAuth callback query parameter auto-switches to Upstox v3 & captures code
        at_qp = AppTest.from_file(os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), "app.py"), default_timeout=15)
        at_qp.query_params["code"] = "AUTO_CODE_77"
        with patch.object(universe, "get_fno_universe", return_value=(["RELIANCE.NS"], "Mock")):
            at_qp.run()
        self.assertEqual(list(at_qp.exception), [])
        self.assertEqual(at_qp.session_state.data_source_choice, "Upstox v3")
        self.assertEqual(
            [t for t in at_qp.text_input if t.label == "2️⃣ Auth Code or Full Redirect URL"][0].value,
            "AUTO_CODE_77",
        )
        self.assertNotIn("code", at_qp.query_params)

    def test_cross_tab_oauth_state_handoff_and_local_token_persistence(self):
        from urllib.parse import parse_qs, urlparse
        import providers
        import ui.auth_helpers as auth_helpers

        # 1. Cross-tab OAuth state handoff WITHOUT st.secrets or local disk store
        at_a = AppTest.from_file(os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), "app.py"), default_timeout=15)
        with patch.object(universe, "get_fno_universe", return_value=(["RELIANCE.NS"], "Mock")):
            at_a.run()
            [c for c in at_a.segmented_control if c.label == "Data Source"][0].set_value("Upstox v3").run()
            [t for t in at_a.text_input if t.label == "API Key (client_id)"][0].set_value("CID_TAB").run()
            [t for t in at_a.text_input if t.label == "API Secret"][0].set_value("CSEC_TAB").run()

            login_url = providers.build_upstox_login_url(
                "CID_TAB",
                "http://localhost:8501",
                state=at_a.session_state._u_oauth_nonce,
            )
            state_nonce = parse_qs(urlparse(login_url).query)["state"][0]

        at_b = AppTest.from_file(os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), "app.py"), default_timeout=15)
        at_b.query_params["code"] = "REDIR_CODE_55"
        at_b.query_params["state"] = state_nonce
        with (
            patch.object(universe, "get_fno_universe", return_value=(["RELIANCE.NS"], "Mock")),
            patch.object(providers, "exchange_upstox_auth_code", return_value=("TOK_CROSS_TAB", None)) as mock_exch,
        ):
            at_b.run()

        mock_exch.assert_called_once_with("REDIR_CODE_55", "CID_TAB", "CSEC_TAB", "http://localhost:8501")
        self.assertEqual(at_b.session_state.upstox_access_token, "TOK_CROSS_TAB")
        self.assertIsNone(auth_helpers.pop_oauth_handoff(state_nonce))

        # Original tab (at_a) automatically picks up TOK_CROSS_TAB via completed handoff nonce
        with patch.object(universe, "get_fno_universe", return_value=(["RELIANCE.NS"], "Mock")):
            at_a.run()
        self.assertEqual(at_a.session_state.upstox_access_token, "TOK_CROSS_TAB")
        self.assertEqual(
            [t for t in at_a.text_input if t.label == "Upstox Access Token (Daily)"][0].value,
            "TOK_CROSS_TAB",
        )
        self.assertTrue(any("synced automatically" in s.value for s in at_a.success))
        self.assertIsNone(auth_helpers.pop_completed_oauth_token(state_nonce))

        # 2. Local token/key store preserves today's token, expires yesterday's token, and checks localhost host
        self.assertTrue(auth_helpers.is_local_host_request({"Host": "localhost:8501"}))
        self.assertTrue(auth_helpers.is_local_host_request({"Host": "127.0.0.1:8501"}))
        self.assertFalse(auth_helpers.is_local_host_request({"Host": "myscanner.streamlit.app"}))

        with tempfile.TemporaryDirectory() as tmpdir:
            tok_file = Path(tmpdir) / "broker_tokens.json"
            with patch.object(auth_helpers, "LOCAL_TOKENS_FILE", tok_file):
                today_d = date(2026, 11, 28)
                yesterday_d = date(2026, 11, 27)
                auth_helpers.save_local_broker_auth(
                    "upstox",
                    {"access_token": "TOK_TODAY", "client_id": "CID_L", "client_secret": "CSEC_L"},
                    today=today_d,
                )
                loaded_today = auth_helpers.load_local_broker_auth("upstox", today=today_d)
                self.assertEqual(loaded_today["access_token"], "TOK_TODAY")
                self.assertEqual(loaded_today["client_id"], "CID_L")

                # Expired relative to next day -> access_token cleared while API keys stay saved
                loaded_tomorrow = auth_helpers.load_local_broker_auth("upstox", today=date(2026, 11, 29))
                self.assertEqual(loaded_tomorrow["access_token"], "")
                self.assertEqual(loaded_tomorrow["client_id"], "CID_L")

                auth_helpers.save_local_broker_auth("upstox", {}, clear_token=True, today=yesterday_d)
                cleared = auth_helpers.load_local_broker_auth("upstox", today=today_d)
                self.assertEqual(cleared["access_token"], "")
                self.assertEqual(cleared["client_id"], "CID_L")

    def test_detect_default_redirect_uri_and_secrets_override_in_session(self):
        import streamlit as st
        import ui.auth_helpers as auth_helpers

        self.assertEqual(
            auth_helpers.detect_default_redirect_uri("https://fno-vol.streamlit.app/?code=123", {}),
            "https://fno-vol.streamlit.app",
        )
        self.assertEqual(
            auth_helpers.detect_default_redirect_uri("https://fno-vol.streamlit.app/", {}),
            "https://fno-vol.streamlit.app",
        )
        self.assertEqual(
            auth_helpers.detect_default_redirect_uri(None, {"Host": "fno-vol.streamlit.app", "X-Forwarded-Proto": "https"}),
            "https://fno-vol.streamlit.app",
        )
        self.assertEqual(
            auth_helpers.detect_default_redirect_uri(None, {"Host": "localhost:8501"}),
            "http://localhost:8501",
        )
        self.assertEqual(auth_helpers.detect_default_redirect_uri(None, {}), "http://localhost:8501")

        # Hosted app URL auto-populates Redirect URI and updated st.secrets overrides stale session default
        at = AppTest.from_file(os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), "app.py"), default_timeout=15)
        with (
            patch.object(universe, "get_fno_universe", return_value=(["RELIANCE.NS"], "Mock")),
            patch.object(type(st.context), "url", new="https://hosted-scanner.streamlit.app/"),
        ):
            at.run()
            [c for c in at.segmented_control if c.label == "Data Source"][0].set_value("Upstox v3").run()
            self.assertEqual(
                [t for t in at.text_input if t.label == "Redirect URI"][0].value,
                "https://hosted-scanner.streamlit.app",
            )
            at.secrets["upstox"] = {
                "client_id": "CID_CLOUD",
                "client_secret": "CSEC_CLOUD",
                "redirect_uri": "https://custom-cloud.streamlit.app",
            }
            at.run()
            self.assertEqual(at.session_state._u_redirect_uri, "https://custom-cloud.streamlit.app")
            self.assertTrue(
                any("https://custom-cloud.streamlit.app" in c.value for c in at.caption)
            )
            html_links = at.get("html")
            self.assertTrue(html_links)
            body = html_links[0].body
            self.assertIn('id="upstox_same_tab_login"', body)
            self.assertIn("https%3A%2F%2Fcustom-cloud.streamlit.app", body)
            self.assertIn('setAttribute("target", "_top")', body)

    def test_memoized_filter_and_csv_on_pure_ui_reruns(self):
        import ui.screener_filters as screener_filters

        sample_df = _build_sample_df(include_buildup=True)
        at = AppTest.from_file(os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), "app.py"), default_timeout=15)
        with (
            patch.object(universe, "get_fno_universe", return_value=(["RELIANCE.NS", "HDFCBANK.NS"], "Mock")),
            patch.object(scanner, "run_scan", return_value=sample_df),
            patch.object(
                screener_filters,
                "filter_and_sort_results",
                wraps=screener_filters.filter_and_sort_results,
            ) as mock_filter,
        ):
            at.run()
            [b for b in at.button if "Scan Now" in b.label][0].click().run()
            calls_after_scan = mock_filter.call_count
            self.assertGreaterEqual(calls_after_scan, 1)

            # Toggling signal pills or visible columns reuses memoized filter result without recomputing
            [c for c in at.segmented_control if c.label == "Quick Signal Filter"][0].set_value("🔴 Bearish").run()
            [m for m in at.multiselect if m.label.startswith("Visible columns")][0].set_value(["Symbol", "Ratio"]).run()
            self.assertEqual(mock_filter.call_count, calls_after_scan)
            self.assertEqual(list(at.dataframe[0].value.columns), ["Symbol", "Ratio"])

    def test_fivepaisa_user_key_wired_to_provider_in_app(self):
        sample_df = _build_sample_df(include_buildup=True)
        captured = {}

        def _fake_run_scan(*args, **kwargs):
            captured["provider"] = kwargs.get("provider")
            return sample_df

        at = AppTest.from_file(os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), "app.py"), default_timeout=15)
        at.secrets["fivepaisa"] = {
            "user_key": "UKEY_SECRET_5P",
            "encryption_key": "EKEY_5P",
            "user_id": "UID_5P",
            "client_code": "50011110",
        }
        with (
            patch.object(universe, "get_fno_universe", return_value=(["RELIANCE.NS"], "Mock")),
            patch.object(scanner, "run_scan", side_effect=_fake_run_scan),
        ):
            at.run()
            [c for c in at.segmented_control if c.label == "Data Source"][0].set_value("5paisa Xstream").run()
            [t for t in at.text_input if t.label == "5paisa Access Token (Daily)"][0].set_value("JWT_TOK_5P").run()
            [b for b in at.button if "Scan Now" in b.label][0].click().run()

        self.assertEqual(list(at.exception), [])
        prov = captured.get("provider")
        self.assertIsNotNone(prov)
        self.assertEqual(prov.user_key, "UKEY_SECRET_5P")
        self.assertEqual(prov.client_code, "50011110")

    def test_holiday_weekend_auto_replay_ui_banner_and_run_scan_args(self):
        from datetime import time

        sample_df = _build_sample_df(include_buildup=True)
        captured = {}

        def _fake_run_scan(*args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = dict(kwargs)
            df = sample_df.copy()
            df.attrs["session_meta"] = {
                "target_day": "2026-11-27",
                "prev_day": "2026-11-26",
                "cutoff": "15:30",
                "is_replay": True,
            }
            df.attrs["provider_meta"] = {"provider": "yahoo", "mode": "replay"}
            return df

        at = AppTest.from_file("app.py", default_timeout=20)
        with (
            patch.object(universe, "get_fno_universe", return_value=(["RELIANCE.NS", "HDFCBANK.NS"], "Mock")),
            patch.object(
                scanner,
                "resolve_scan_session",
                return_value=(date(2026, 11, 27), date(2026, 11, 26), time(15, 30), True),
            ),
            patch.object(scanner, "run_scan", side_effect=_fake_run_scan),
        ):
            at.run()
            if "kwargs" not in captured:
                [b for b in at.button if "Scan Now" in b.label][0].click().run()

        self.assertEqual(list(at.exception), [])
        kwargs = captured.get("kwargs", {})
        self.assertEqual(kwargs.get("target_day"), date(2026, 11, 27))
        self.assertEqual(kwargs.get("prev_day"), date(2026, 11, 26))
        self.assertEqual(kwargs.get("cutoff_time"), time(15, 30))

        metric_pairs = {m.label: m.value for m in at.metric}
        self.assertIn("Last Session (vs Baseline)", metric_pairs)
        self.assertEqual(metric_pairs["Last Session (vs Baseline)"], "27-Nov vs 26-Nov")

        success_msgs = " ".join(s.value for s in at.success)
        caption_msgs = " ".join(c.value for c in at.caption)
        self.assertIn("Last Session", success_msgs)
        self.assertIn("2026-11-27", success_msgs)
        self.assertIn("2026-11-26", success_msgs)
        self.assertTrue(len(caption_msgs) > 0)

    def test_live_wss_instant_1s_updates_auto_arm_and_cadence_tolerance(self):
        from datetime import datetime, timedelta
        from core.holidays import IST
        import providers
        import ui.screener_filters as screener_filters

        # 1. Verify sub-second cadence tolerance for 1s WSS vs standard 60s REST
        base_dt = datetime(2026, 11, 30, 10, 15, 0, tzinfo=IST)
        self.assertFalse(
            screener_filters.should_auto_scan(
                now=base_dt + timedelta(seconds=0.4),
                last_scan_dt=base_dt,
                refresh_seconds=1,
                market_open=True,
                holidays_set=set(),
                skip_auto_scan=False,
            )
        )
        self.assertTrue(
            screener_filters.should_auto_scan(
                now=base_dt + timedelta(seconds=0.75),
                last_scan_dt=base_dt,
                refresh_seconds=1,
                market_open=True,
                holidays_set=set(),
                skip_auto_scan=False,
            )
        )
        self.assertFalse(
            screener_filters.should_auto_scan(
                now=base_dt + timedelta(seconds=58.5),
                last_scan_dt=base_dt,
                refresh_seconds=60,
                market_open=True,
                holidays_set=set(),
                skip_auto_scan=False,
            )
        )

        # 2. Verify connected Upstox WSS auto-arms 1s auto-refresh, passes oi_background_refresh=True on warm ticks,
        # skips idle seconds when tick count is unchanged in the same minute, and respects manual pause.
        sample_df = _build_sample_df(include_buildup=True)
        scan_calls = []
        ws_state = {"ws_connected": True, "ws_started": True, "ticks": 100}

        def _fake_run_scan(*args, **kwargs):
            scan_calls.append(dict(kwargs))
            df = sample_df.copy()
            df.attrs["provider_meta"] = {"provider": "upstox", "mode": "wss", **ws_state}
            return df

        at = AppTest.from_file(
            os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), "app.py"),
            default_timeout=15,
        )
        with (
            patch.object(universe, "get_fno_universe", return_value=(["RELIANCE.NS"], "Mock")),
            patch.object(providers, "get_upstox_stream_status", side_effect=lambda tok: dict(ws_state) if tok else None),
            patch("core.holidays.is_market_open", return_value=True),
            patch.object(scanner, "run_scan", side_effect=_fake_run_scan),
        ):
            at.run()
            [c for c in at.segmented_control if c.label == "Data Source"][0].set_value("Upstox v3").run()
            [t for t in at.text_input if t.label == "Upstox Access Token (Daily)"][0].set_value("TOK_LIVE_1S").run()

            self.assertEqual(list(at.exception), [])
            self.assertTrue(at.session_state.auto_refresh_enabled)
            interval_sb = [s for s in at.selectbox if s.label == "Auto-refresh interval"][0]
            self.assertEqual(
                list(interval_sb.options),
                ["1 second (Instant WSS)", "2 seconds", "5 seconds", "10 seconds", "30 seconds", "1 minute"],
            )
            self.assertEqual(interval_sb.value, 1)
            self.assertTrue(any("Live WSS streaming" in c.value for c in at.caption))
            self.assertEqual(len(scan_calls), 1)
            self.assertFalse(scan_calls[0].get("oi_background_refresh"))

            # Idle 1s tick (same minute, ticks still == 100) -> skips redundant run_scan
            anchor_now = datetime.now(IST)
            at.session_state.scan_times_by_interval["1m__upstox"] = anchor_now
            at.session_state._scan_started_by_interval["1m__upstox"] = anchor_now - timedelta(seconds=2)
            at.run()
            self.assertEqual(len(scan_calls), 1)

            # New WSS ticks arrive (ticks: 100 -> 145) -> immediately updates with oi_background_refresh=True
            ws_state["ticks"] = 145
            at.session_state._scan_started_by_interval["1m__upstox"] = datetime.now(IST) - timedelta(seconds=2)
            at.run()
            self.assertEqual(len(scan_calls), 2)
            self.assertTrue(scan_calls[-1].get("oi_background_refresh"))

            # Unchecking Auto-refresh manually stays paused cleanly
            [c for c in at.checkbox if c.label == "Auto-refresh"][0].set_value(False).run()
            self.assertFalse(at.session_state.auto_refresh_enabled)

        # Stream status lookup helpers return None when inactive (unpatched real functions)
        self.assertIsNone(providers.get_upstox_stream_status("missing_tok_test"))
        self.assertIsNone(providers.get_fivepaisa_stream_status("missing_tok_test", "0000"))

    def test_rows_reshuffle_on_live_value_changes_and_freeze_toggle(self):
        from datetime import datetime, timedelta
        from core.holidays import IST
        import providers
        import ui.screener_filters as screener_filters
        import ui.table_config as table_config

        # 1. Deterministic tie-breaking: equal Ratio ties break alphabetically by Symbol cleanly
        tie_df = pd.DataFrame(
            [
                {"Symbol": "WIPRO", "Ratio": 2.0, "Vol_Today": 100000, "Pct_Change": 1.0},
                {"Symbol": "AXISBANK", "Ratio": 2.0, "Vol_Today": 100000, "Pct_Change": 1.0},
            ]
        )
        sorted_ties = screener_filters.filter_and_sort_results(
            raw_df=tie_df,
            min_ratio=0.0,
            min_volume=0,
            exclude_gap_up=False,
            exclude_gap_down=False,
            gap_threshold=0.5,
            include_oi=False,
            min_oi_chg_pct=None,
            oi_buildup_filter=(),
            sort_by="Ratio (High → Low)",
            sort_options=table_config.SORT_OPTIONS,
        )[0]
        self.assertEqual(list(sorted_ties["Symbol"]), ["AXISBANK", "WIPRO"])

        # 2. Live WSS updates dynamically reshuffle rows when values overtake higher-ranked symbols,
        # and toggling Auto-reshuffle OFF freezes symbol order while values still update live.
        ws_state = {"ws_connected": True, "ws_started": True, "ticks": 10}
        scan_step = [0]

        def _dynamic_scan(*args, **kwargs):
            df = _build_sample_df(include_buildup=True)
            step = scan_step[0]
            if step == 1:
                # Tick 2: SBIN surges above HDFCBANK on Ratio (1.8 -> 6.5) and Biggest Mover (Pct -4.2%)
                df.loc[df["Symbol"] == "SBIN", "Ratio"] = 6.5
                df.loc[df["Symbol"] == "SBIN", "Pct_Change"] = -4.2
            elif step >= 2:
                # Tick 3: SBIN remains 6.5, RELIANCE surges to Ratio 9.9!
                df.loc[df["Symbol"] == "SBIN", "Ratio"] = 6.5
                df.loc[df["Symbol"] == "SBIN", "Pct_Change"] = -4.2
                df.loc[df["Symbol"] == "RELIANCE", "Ratio"] = 9.9
            df.attrs["provider_meta"] = {"provider": "upstox", "mode": "wss", **ws_state}
            return df

        at = AppTest.from_file(
            os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), "app.py"),
            default_timeout=15,
        )
        with (
            patch.object(universe, "get_fno_universe", return_value=(["RELIANCE.NS", "HDFCBANK.NS", "SBIN.NS"], "Mock")),
            patch.object(providers, "get_upstox_stream_status", side_effect=lambda tok: dict(ws_state) if tok else None),
            patch("core.holidays.is_market_open", return_value=True),
            patch.object(scanner, "run_scan", side_effect=_dynamic_scan),
        ):
            at.run()
            [c for c in at.segmented_control if c.label == "Data Source"][0].set_value("Upstox v3").run()
            [t for t in at.text_input if t.label == "Upstox Access Token (Daily)"][0].set_value("TOK_RESHUFFLE").run()

            # Initial order by Ratio (High -> Low): HDFCBANK (4.0) first, SBIN (1.8) last
            syms_0 = list(at.dataframe[0].value["Symbol"])
            self.assertEqual(syms_0[0], "HDFCBANK")
            self.assertEqual(syms_0[-1], "SBIN")

            # Live WSS update step 1: SBIN jumps to Ratio 6.5 -> reshuffles automatically to #1!
            scan_step[0] = 1
            ws_state["ticks"] = 25
            at.session_state._scan_started_by_interval["1m__upstox"] = datetime.now(IST) - timedelta(seconds=2)
            at.run()
            self.assertEqual(list(at.exception), [])
            syms_1 = list(at.dataframe[0].value["Symbol"])
            self.assertEqual(syms_1[0], "SBIN")
            self.assertEqual(syms_1[1], "HDFCBANK")

            # Also verify new Biggest Movers sort option reshuffles cleanly
            [s for s in at.selectbox if s.label == "Sort results by"][0].set_value("|Price % Chg| (Biggest Movers)").run()
            self.assertEqual(list(at.dataframe[0].value["Symbol"])[0], "SBIN")  # |-4.2%| is largest
            [s for s in at.selectbox if s.label == "Sort results by"][0].set_value("Ratio (High → Low)").run()

            # Turn OFF Auto-reshuffle -> order locks at syms_1 while RELIANCE Ratio surges to 9.9!
            [t for t in at.toggle if t.label == "Auto-reshuffle rows (live sort)"][0].set_value(False).run()
            scan_step[0] = 2
            ws_state["ticks"] = 50
            at.session_state._scan_started_by_interval["1m__upstox"] = datetime.now(IST) - timedelta(seconds=2)
            at.run()
            frozen_df = at.dataframe[0].value
            self.assertEqual(list(frozen_df["Symbol"]), syms_1)  # SBIN stays #1
            self.assertEqual(float(frozen_df.loc[frozen_df["Symbol"] == "RELIANCE", "Ratio"].iloc[0]), 9.9)

            # Turn Auto-reshuffle back ON -> RELIANCE immediately snaps to #1!
            [t for t in at.toggle if t.label == "Auto-reshuffle rows (live sort)"][0].set_value(True).run()
            self.assertEqual(list(at.exception), [])
            self.assertEqual(list(at.dataframe[0].value["Symbol"])[0], "RELIANCE")

    def test_anti_flicker_styler_uuid_deferred_csv_and_no_empty_resets(self):
        from datetime import datetime, timedelta
        import pandas as pd
        from streamlit.elements.arrow import marshall_styler
        from streamlit.proto.ArrowData_pb2 import ArrowData
        from core.holidays import IST
        import providers
        import ui.screener_filters as sf

        # 1. style_scanner_df skips Styler overhead when no rows have signals,
        #    and uses a fixed deterministic UUID when signals are present
        df_plain = pd.DataFrame({"Symbol": ["RELIANCE"], "LTP": [1500.0], "Signal": [""]})
        out_plain = sf.style_scanner_df(df_plain, df_plain["Signal"])
        self.assertIsInstance(out_plain, pd.DataFrame)

        df_sig_1 = pd.DataFrame({"Symbol": ["RELIANCE"], "LTP": [1500.0], "Signal": ["🟢 Bullish"]})
        df_sig_2 = pd.DataFrame({"Symbol": ["RELIANCE"], "LTP": [1505.0], "Signal": ["🟢 Bullish"]})
        p1, p2 = ArrowData(), ArrowData()
        marshall_styler(p1, sf.style_scanner_df(df_sig_1, df_sig_1["Signal"]), "fallback")
        marshall_styler(p2, sf.style_scanner_df(df_sig_2, df_sig_2["Signal"]), "fallback")
        self.assertEqual(p1.styler.uuid, "scanner_tbl")
        self.assertEqual(p1.styler.uuid, p2.styler.uuid)
        self.assertEqual(p1.styler.styles, p2.styler.styles)

        # 2. render_scanner avoids EmptyProto layout wipes (col2.empty / info_slot = st.empty)
        root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        app_path = os.path.join(root_dir, "app.py")
        scanner_page_path = os.path.join(root_dir, "app_pages", "scanner.py")
        target_src_path = scanner_page_path if os.path.exists(scanner_page_path) else app_path
        with open(target_src_path, encoding="utf-8") as f:
            scanner_src = f.read()
        self.assertNotIn("prev_day_slot = col2.empty()", scanner_src)
        self.assertNotIn("info_slot = st.empty()", scanner_src)
        self.assertIn("info_slot = st.container()", scanner_src)

        # 3. Deferred CSV payload + monotonic table height during live auto-refresh ticks
        sample_df = _build_sample_df(include_buildup=True)
        ws_state = {"ws_connected": True, "ws_started": True, "ticks": 10}
        step = [0]

        def _tick_scan(*args, **kwargs):
            df = sample_df.copy()
            if step[0] == 1:
                df = df.iloc[:1].copy()
            df.attrs["provider_meta"] = {"provider": "upstox", "mode": "wss", **ws_state}
            return df

        at = AppTest.from_file(app_path, default_timeout=15)
        with (
            patch.object(universe, "get_fno_universe", return_value=(["RELIANCE.NS", "HDFCBANK.NS"], "Mock")),
            patch.object(providers, "get_upstox_stream_status", side_effect=lambda tok: dict(ws_state) if tok else None),
            patch("core.holidays.is_market_open", return_value=True),
            patch.object(scanner, "run_scan", side_effect=_tick_scan),
        ):
            at.run()
            [c for c in at.segmented_control if c.label == "Data Source"][0].set_value("Upstox v3").run()
            [t for t in at.text_input if t.label == "Upstox Access Token (Daily)"][0].set_value("TOK_ANTIFLICK").run()
            self.assertEqual(list(at.exception), [])
            dl_btns = at.get("download_button")
            self.assertEqual(len(dl_btns), 1)
            self.assertFalse(dl_btns[0].disabled)
            h_before = at.session_state._live_table_height_state[1]

            step[0] = 1
            ws_state["ticks"] = 20
            at.session_state._scan_started_by_interval["1m__upstox"] = datetime.now(IST) - timedelta(seconds=2)
            at.run()
            self.assertEqual(list(at.exception), [])
            # Table height does not shrink/jitter during live auto-refresh
            self.assertGreaterEqual(at.session_state._live_table_height_state[1], h_before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
