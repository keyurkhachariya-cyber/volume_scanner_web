"""
NSE Market Suite — Multi-Page Entrypoint:
1. F&O Relative Volume Scanner (app_pages/scanner.py)
2. ORB Strategy Backtester — Mode A (app_pages/orb_backtest.py)
"""

import os
from pathlib import Path
import runpy
import streamlit as st

from core.baseline_cache import prune_cache
from core.holidays import get_holidays
import core.universe as universe_mod
from ui.auth_helpers import (
    detect_default_redirect_uri,
    extract_oauth_param,
    is_local_host_request,
    load_local_broker_auth,
    pop_completed_oauth_token,
    pop_oauth_handoff,
)
from ui.screener_filters import should_auto_scan as _should_auto_scan  # noqa: F401 - kept for test compatibility
from ui.table_config import ALL_COLUMNS, DEFAULT_COLUMNS

st.set_page_config(
    page_title="F&O Relative Volume Scanner & ORB Backtester",
    page_icon="📈",
    layout="wide",
)

st.markdown(
    """
    <style>
        [data-testid="stMainBlockContainer"] { padding-top: 2.2rem; padding-bottom: 1rem; }
        [data-stale="true"],
        [data-testid="stMainBlockContainer"] [data-stale="true"],
        [data-testid="stSidebar"] [data-stale="true"],
        [data-testid="stExpander"],
        [data-testid="stExpander"] > summary,
        [data-testid="stTab"] {
            opacity: 1 !important;
            transition: none !important;
        }
        [data-testid="stSidebarUserContent"] { padding-top: 1.25rem; }
        [data-testid="stMetricLabel"] { margin-bottom: 0.1rem; }
        [data-testid="stMetricValue"] { font-size: 1.45rem; line-height: 1.2; }
        [data-testid="stSidebar"] [data-testid="stButtonGroup"] { flex-wrap: wrap; gap: 0.25rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def _run_startup_housekeeping() -> bool:
    """Prune stale/legacy cache files and warm holiday calendar asynchronously once per server lifecycle."""
    prune_cache()
    get_holidays(background_refresh=True)
    return True


_run_startup_housekeeping()

if "universe_symbols" not in st.session_state:
    syms, src = universe_mod.get_fno_universe(force_refresh=False)
    st.session_state.universe_symbols = syms
    st.session_state.universe_source = src


def _get_broker_secret(
    section: str,
    field: str,
    default: str = "",
    local_auth: dict[str, str] | None = None,
) -> str:
    """Safely read broker config from st.secrets, env vars, or optional local same-day store."""
    env_key = f"{section.upper()}_{field.upper()}"
    try:
        secrets_obj = getattr(st, "secrets", None)
        if secrets_obj is not None and section in secrets_obj:
            val = secrets_obj[section].get(field)
            if isinstance(val, str) and val.strip():
                return val.strip()
    except Exception:
        pass
    env_val = (os.environ.get(env_key) or "").strip()
    if env_val:
        return env_val
    if local_auth:
        local_val = (local_auth.get(field) or "").strip()
        if local_val:
            return local_val
    return default.strip()


def _detect_local_browser() -> bool:
    try:
        return is_local_host_request(st.context.headers)
    except Exception:
        return False


def _default_redirect_uri() -> str:
    try:
        ctx = st.context
        return detect_default_redirect_uri(
            context_url=getattr(ctx, "url", None),
            headers=getattr(ctx, "headers", None),
        )
    except Exception:
        return "http://localhost:8501"


if "results_by_interval" not in st.session_state:
    st.session_state.results_by_interval = {}
if "scan_times_by_interval" not in st.session_state:
    st.session_state.scan_times_by_interval = {}
if "selected_columns" not in st.session_state:
    st.session_state.selected_columns = DEFAULT_COLUMNS.copy()
else:
    st.session_state.selected_columns = [
        c for c in st.session_state.selected_columns if c in ALL_COLUMNS
    ]
if "_skip_auto_scan_once" not in st.session_state:
    st.session_state._skip_auto_scan_once = False
if "_last_filter_state" not in st.session_state:
    st.session_state._last_filter_state = None
if "_post_close_attempts_by_interval" not in st.session_state:
    st.session_state._post_close_attempts_by_interval = {}
if "_last_scan_empty_by_interval" not in st.session_state:
    st.session_state._last_scan_empty_by_interval = {}
if "_cached_prev_day" not in st.session_state:
    st.session_state._cached_prev_day = None
if "_last_interval" not in st.session_state:
    st.session_state._last_interval = None
if "_scan_started_by_interval" not in st.session_state:
    st.session_state._scan_started_by_interval = {}
if "_last_ws_ticks_by_interval" not in st.session_state:
    st.session_state._last_ws_ticks_by_interval = {}
if "_ws_auto_armed_key" not in st.session_state:
    st.session_state._ws_auto_armed_key = None
st.session_state.setdefault("auto_refresh_enabled", False)
st.session_state.setdefault("auto_refresh_sec_wss", 1)
st.session_state.setdefault("auto_refresh_sec_rest", 60)
st.session_state.setdefault("auto_reshuffle_rows", True)
if "_locked_symbol_order" not in st.session_state:
    st.session_state._locked_symbol_order = []
if "_locked_sort_key" not in st.session_state:
    st.session_state._locked_sort_key = None
if "_local_persist_enabled" not in st.session_state:
    st.session_state._local_persist_enabled = _detect_local_browser()
if "_upstox_cleared_explicitly" not in st.session_state:
    st.session_state._upstox_cleared_explicitly = False
if "_fivepaisa_cleared_explicitly" not in st.session_state:
    st.session_state._fivepaisa_cleared_explicitly = False

_need_local_auth_init = (
    st.session_state._local_persist_enabled
    and (
        "upstox_access_token" not in st.session_state
        or "fivepaisa_access_token" not in st.session_state
        or (
            st.session_state.get("data_source_choice") == "Upstox v3"
            and not st.session_state.get("upstox_access_token")
            and not st.session_state._upstox_cleared_explicitly
        )
        or (
            st.session_state.get("data_source_choice") == "5paisa Xstream"
            and not st.session_state.get("fivepaisa_access_token")
            and not st.session_state._fivepaisa_cleared_explicitly
        )
    )
)
_init_local_up = (
    load_local_broker_auth("upstox")
    if (_need_local_auth_init and not st.session_state._upstox_cleared_explicitly)
    else {}
)
_init_local_fp = (
    load_local_broker_auth("fivepaisa")
    if (_need_local_auth_init and not st.session_state._fivepaisa_cleared_explicitly)
    else {}
)

if "upstox_access_token" not in st.session_state:
    st.session_state.upstox_access_token = _get_broker_secret("upstox", "access_token", local_auth=_init_local_up)
elif (
    st.session_state._local_persist_enabled
    and not st.session_state.upstox_access_token
    and not st.session_state._upstox_cleared_explicitly
    and _init_local_up.get("access_token")
):
    st.session_state.upstox_access_token = _init_local_up["access_token"]
    st.session_state._w_upstox_token = _init_local_up["access_token"]

if "fivepaisa_access_token" not in st.session_state:
    st.session_state.fivepaisa_access_token = _get_broker_secret("fivepaisa", "access_token", local_auth=_init_local_fp)
elif (
    st.session_state._local_persist_enabled
    and not st.session_state.fivepaisa_access_token
    and not st.session_state._fivepaisa_cleared_explicitly
    and _init_local_fp.get("access_token")
):
    st.session_state.fivepaisa_access_token = _init_local_fp["access_token"]
    st.session_state._w_fivepaisa_token = _init_local_fp["access_token"]

if "fivepaisa_client_code" not in st.session_state:
    st.session_state.fivepaisa_client_code = _get_broker_secret("fivepaisa", "client_code", local_auth=_init_local_fp)
if "data_source_choice" not in st.session_state:
    st.session_state.data_source_choice = "Yahoo Finance"

_detected_redirect_uri = _default_redirect_uri()

for _sk, _wk, _sec, _fld, _dft, _loc in (
    ("_u_client_id", "_w_u_client_id", "upstox", "client_id", "", _init_local_up),
    ("_u_client_secret", "_w_u_client_secret", "upstox", "client_secret", "", _init_local_up),
    ("_u_redirect_uri", "_w_u_redirect_uri", "upstox", "redirect_uri", _detected_redirect_uri, _init_local_up),
    ("_u_auth_code", "_w_u_auth_code", "", "", "", None),
    ("_fp_user_key", "_w_fp_user_key", "fivepaisa", "user_key", "", _init_local_fp),
    ("_fp_enc_key", "_w_fp_enc_key", "fivepaisa", "encryption_key", "", _init_local_fp),
    ("_fp_user_id", "_w_fp_user_id", "fivepaisa", "user_id", "", _init_local_fp),
    ("_fp_redirect_uri", "_w_fp_redirect_uri", "fivepaisa", "redirect_uri", _detected_redirect_uri, _init_local_fp),
    ("_fp_totp_pin", "_w_fp_totp_pin", "fivepaisa", "pin", "", None),
    ("_fp_totp_secret", "_w_fp_totp_secret", "fivepaisa", "totp_secret", "", None),
    ("_fp_req_token", "_w_fp_req_token", "", "", "", None),
):
    _explicit_sec = _get_broker_secret(_sec, _fld, "") if _sec else ""
    _snap_key = f"_secret_snap_{_sk}"
    if _sk not in st.session_state:
        st.session_state[_snap_key] = _explicit_sec
        st.session_state[_sk] = _explicit_sec or (
            _get_broker_secret(_sec, _fld, _dft, local_auth=_loc) if _sec else _dft
        )
    elif _sec and _explicit_sec and _explicit_sec != st.session_state.get(_snap_key, ""):
        st.session_state[_snap_key] = _explicit_sec
        st.session_state[_sk] = _explicit_sec
        st.session_state[_wk] = _explicit_sec


def _consume_origin_tab_oauth(provider: str, nonce: str) -> bool:
    """Pull a completed cross-tab OAuth token into pending session updates if ready."""
    if not nonce:
        return False
    done = pop_completed_oauth_token(nonce)
    if not done or not done.get("access_token"):
        return False
    if provider == "upstox":
        st.session_state._pending_upstox_token = done["access_token"]
        st.session_state._upstox_login_notice = "Upstox token synced automatically from browser login."
        st.session_state.pop("_u_oauth_nonce", None)
        st.session_state.pop("_u_oauth_snap", None)
    else:
        st.session_state._pending_fivepaisa_auth = (done["access_token"], done.get("client_code", ""))
        st.session_state._fivepaisa_login_notice = "5paisa token synced automatically from browser login."
        st.session_state.pop("_fp_oauth_nonce", None)
        st.session_state.pop("_fp_oauth_snap", None)
    return True


def _apply_pending_auth_updates() -> None:
    """Apply token/code updates from previous button clicks or cross-tab OAuth sync before sidebar widgets mount."""
    if not st.session_state.get("upstox_access_token") and st.session_state.get("_u_oauth_nonce"):
        _consume_origin_tab_oauth("upstox", st.session_state["_u_oauth_nonce"])
    if not st.session_state.get("fivepaisa_access_token") and st.session_state.get("_fp_oauth_nonce"):
        _consume_origin_tab_oauth("fivepaisa", st.session_state["_fp_oauth_nonce"])

    if "_pending_upstox_token" in st.session_state:
        tok_val = str(st.session_state.pop("_pending_upstox_token") or "").strip()
        st.session_state.upstox_access_token = tok_val
        st.session_state._w_upstox_token = tok_val
        st.session_state._upstox_cleared_explicitly = not bool(tok_val)
        st.session_state._u_auth_code = ""
        st.session_state._w_u_auth_code = ""

    if "_pending_fivepaisa_auth" in st.session_state:
        fp_tok, fp_cc = st.session_state.pop("_pending_fivepaisa_auth")
        clean_tok = str(fp_tok or "").strip()
        clean_cc = str(fp_cc or "").strip()
        st.session_state.fivepaisa_access_token = clean_tok
        st.session_state._w_fivepaisa_token = clean_tok
        st.session_state._fivepaisa_cleared_explicitly = not bool(clean_tok)
        if clean_cc:
            st.session_state.fivepaisa_client_code = clean_cc
            st.session_state._w_fivepaisa_client_code = clean_cc
            st.session_state._w_fp_totp_cc = clean_cc
        st.session_state._fp_req_token = ""
        st.session_state._w_fp_req_token = ""


def _capture_oauth_redirect_params() -> None:
    """Capture ?code= (Upstox) or ?RequestToken= (5paisa) and optional state handoff from OAuth callbacks."""
    qp = getattr(st, "query_params", None)
    if qp is None:
        return
    try:
        keys = list(qp.keys())
    except Exception:
        return
    if not keys or not all(isinstance(k, str) for k in keys):
        return

    def _pop_qp(*names: str) -> str:
        found = ""
        lowered = {k.lower(): k for k in list(qp.keys()) if isinstance(k, str)}
        for name in names:
            actual = name if name in lowered.values() else lowered.get(name.lower())
            if not actual:
                continue
            raw = qp.get(actual)
            if isinstance(raw, list):
                raw = raw[0] if raw else ""
            if isinstance(raw, str) and raw.strip() and not found:
                found = raw.strip()
            try:
                del qp[actual]
            except Exception:
                pass
        return found

    up_code = _pop_qp("code")
    if up_code:
        oauth_state = _pop_qp("state")
        if oauth_state:
            st.session_state._active_up_oauth_state = oauth_state
        handoff = pop_oauth_handoff(oauth_state)
        if handoff:
            for dst_state, dst_widget, src_key in (
                ("_u_client_id", "_w_u_client_id", "client_id"),
                ("_u_client_secret", "_w_u_client_secret", "client_secret"),
                ("_u_redirect_uri", "_w_u_redirect_uri", "redirect_uri"),
            ):
                if handoff.get(src_key):
                    st.session_state[dst_state] = handoff[src_key]
                    st.session_state[dst_widget] = handoff[src_key]
        extracted = extract_oauth_param(up_code, ("code",))
        st.session_state._u_auth_code = extracted
        st.session_state._w_u_auth_code = extracted
        st.session_state.data_source_choice = "Upstox v3"
        st.session_state._auto_exchange_upstox = True
        for extra in ("error", "error_description"):
            _pop_qp(extra)
        return

    fp_req = _pop_qp("RequestToken", "request_token", "requesttoken")
    if fp_req:
        oauth_state = _pop_qp("state")
        if oauth_state:
            st.session_state._active_fp_oauth_state = oauth_state
        handoff = pop_oauth_handoff(oauth_state)
        if handoff:
            for dst_state, dst_widget, src_key in (
                ("_fp_user_key", "_w_fp_user_key", "user_key"),
                ("_fp_enc_key", "_w_fp_enc_key", "encryption_key"),
                ("_fp_user_id", "_w_fp_user_id", "user_id"),
                ("_fp_redirect_uri", "_w_fp_redirect_uri", "redirect_uri"),
            ):
                if handoff.get(src_key):
                    st.session_state[dst_state] = handoff[src_key]
                    st.session_state[dst_widget] = handoff[src_key]
        extracted = extract_oauth_param(fp_req, ("RequestToken", "requesttoken", "request_token"))
        st.session_state._fp_req_token = extracted
        st.session_state._w_fp_req_token = extracted
        fp_cc = _pop_qp("ClientCode", "clientcode", "client_code")
        if fp_cc and not st.session_state.get("fivepaisa_client_code"):
            st.session_state.fivepaisa_client_code = fp_cc
            st.session_state._w_fivepaisa_client_code = fp_cc
        st.session_state.data_source_choice = "5paisa Xstream"
        st.session_state._auto_exchange_fivepaisa = True
        for extra in ("error", "error_description"):
            _pop_qp(extra)
        return

    oauth_err = _pop_qp("error_description", "error")
    if oauth_err:
        st.session_state._oauth_error_notice = f"OAuth login error: {oauth_err}"


_apply_pending_auth_updates()
_capture_oauth_redirect_params()

_SCANNER_PAGE_PATH = str(Path(__file__).resolve().parent / "app_pages" / "scanner.py")
_ORB_PAGE_PATH = str(Path(__file__).resolve().parent / "app_pages" / "orb_backtest.py")
_SCREENER_V2_PAGE_PATH = str(Path(__file__).resolve().parent / "app_pages" / "intraday_screener.py")
_WATCHLIST_V2_PAGE_PATH = str(Path(__file__).resolve().parent / "app_pages" / "intraday_watchlist.py")

if type(st).__module__.startswith("unittest.mock"):
    runpy.run_path(_SCANNER_PAGE_PATH, run_name="__main__")
else:
    nav_page = st.navigation(
        [
            st.Page(
                _SCANNER_PAGE_PATH,
                title="F&O Volume Scanner",
                icon=":material/candlestick_chart:",
                default=True,
            ),
            st.Page(
                _ORB_PAGE_PATH,
                title="ORB Backtester",
                icon=":material/analytics:",
            ),
            st.Page(
                _SCREENER_V2_PAGE_PATH,
                title="Intraday Screener (v2)",
                icon=":material/radar:",
            ),
            st.Page(
                _WATCHLIST_V2_PAGE_PATH,
                title="All-Day Watchlist (v2)",
                icon=":material/visibility:",
            ),
        ],
        position="top",
    )
    nav_page.run()
