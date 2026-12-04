"""
Process-Level Background Daemon & Standalone CLI Runner for All-Day Watchlist (v2.1).

Runs independently of Streamlit browser tabs / user sessions (`st.session_state`), so
switching tabs or closing the browser keeps live scanning, WSS progression tracking,
and decision/action journaling active throughout market hours until 15:35 IST close.
"""

from __future__ import annotations

import argparse
import atexit
from datetime import date, datetime, time
import json
import os
from pathlib import Path
import re
import threading
import time as pytime
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from core.holidays import get_holidays, is_wss_active_window
from core.intraday_screener import ScreenerConfig, VOL_WINDOW_FIXED, VOL_WINDOW_SLIDING, resolve_session_state
import core.intraday_screener_feeds as screener_feeds
import core.intraday_screener_paper as screener_paper
import core.intraday_watchlist as watchlist_mod
from core.utils import IST
from providers.common.stream_base import enforce_market_hours_shutdown

RUNNER_CONFIG_FILENAME = "watchlist_runner_config.json"

_POOL_DIR_SLUGS: Dict[str, str] = {
    "NSE Movers & Volume Shockers": "nse_movers",
    "Upstox F&O Batch Rank (All ~218)": "upstox_fno_batch",
    "Upstox F&O Smartlist (Live)": "upstox_fno_smartlist",
    "NSE F&O Universe": "nse_fno_universe",
    "Custom / Pinned Tickers Only": "custom_pinned",
}

_DEFAULT_RUNNER_CONFIG: Dict[str, Any] = {
    "data_source": "Yahoo Finance",
    "use_live_ws": True,
    "universe_mode": "NSE Movers & Volume Shockers",
    "parallel_pools": [],
    "max_candidates": 50,
    "pinned_tickers": "RELIANCE, HDFCBANK, ICICIBANK, TCS, INFY, TRENT",
    "scan_interval_sec": 180,
    "tick_interval_sec": 2,
    "min_rel_atr_pct": 1.50,
    "max_rel_atr_pct": 3.50,
    "min_vol_surge_15m": 1.50,
    "vol_window_mode": VOL_WINDOW_SLIDING,
    "min_excess_rs_pct": 1.00,
    "min_abs_stock_chg_pct": 0.50,
    "block_sector_headwind": True,
    "require_active_or": True,
    "allow_post_1430": True,
    "tp_r_mult": 2.0,
}

_BG_LOCK = threading.RLock()
_BG_THREAD: Optional[threading.Thread] = None
_BG_STOP_EVENT = threading.Event()
_BG_STATE: Dict[str, Any] = {
    "running": False,
    "started_at": None,
    "stopped_at": None,
    "stop_reason": "",
    "last_scan_ts": 0.0,
    "last_tick_ts": 0.0,
    "last_scan_at": None,
    "last_tick_at": None,
    "scans_completed": 0,
    "ticks_completed": 0,
    "actions_logged": 0,
    "last_error": None,
    "config": dict(_DEFAULT_RUNNER_CONFIG),
    "credentials": {},
    "session_cache": {},
    "scan_state": None,
    "live_bundles": {},
    "ws_status": {},
    "parallel_states": {},
    "log_dir": None,
}


def _resolve_log_dir(log_dir: Optional[Path] = None) -> Path:
    return log_dir if log_dir is not None else screener_paper.DEFAULT_PAPER_DIR


def normalize_parallel_pools(primary_mode: str, raw_pools: Any) -> List[str]:
    """Normalize parallel shadow pool list, preserving order and excluding the primary mode."""
    prim = str(primary_mode or "").strip()
    if isinstance(raw_pools, str):
        items: Sequence[Any] = [p.strip() for p in raw_pools.split(",")]
    elif isinstance(raw_pools, (list, tuple, set)):
        items = list(raw_pools)
    else:
        return []
    out: List[str] = []
    seen: set[str] = set()
    for item in items:
        mode = str(item or "").strip()
        if not mode or mode == prim or mode in seen:
            continue
        seen.add(mode)
        out.append(mode)
    return out


def resolve_pool_log_dir(primary_log_dir: Path, universe_mode: str, primary_universe_mode: str = "") -> Path:
    """Return isolated directory for a pool (`primary_log_dir` for primary, deterministic subfolder otherwise)."""
    mode = str(universe_mode or "").strip()
    if primary_universe_mode and mode == str(primary_universe_mode).strip():
        return primary_log_dir
    slug = _POOL_DIR_SLUGS.get(mode)
    if not slug:
        slug = re.sub(r"[^a-z0-9]+", "_", mode.lower()).strip("_") or "parallel_pool"
    return primary_log_dir / slug


def list_pool_profiles(
    base_log_dir: Optional[Path] = None,
    config: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """List primary plus any configured or previously logged parallel pool directories."""
    eff_dir = _resolve_log_dir(base_log_dir)
    eff_cfg = dict(config) if config is not None else load_runner_config(eff_dir)
    primary_mode = str(eff_cfg.get("universe_mode") or _DEFAULT_RUNNER_CONFIG["universe_mode"])
    profiles: List[Dict[str, Any]] = [
        {
            "id": "primary",
            "universe_mode": primary_mode,
            "label": f"Primary: {primary_mode}",
            "log_dir": eff_dir,
            "is_primary": True,
        }
    ]
    seen_dirs: set[Path] = {eff_dir.resolve()}

    for p_mode in normalize_parallel_pools(primary_mode, eff_cfg.get("parallel_pools")):
        sub_dir = resolve_pool_log_dir(eff_dir, p_mode, primary_mode)
        seen_dirs.add(sub_dir.resolve())
        profiles.append(
            {
                "id": sub_dir.name,
                "universe_mode": p_mode,
                "label": f"Parallel: {p_mode}",
                "log_dir": sub_dir,
                "is_primary": False,
            }
        )

    if eff_dir.exists():
        for child in sorted(eff_dir.iterdir()):
            if not child.is_dir():
                continue
            r_child = child.resolve()
            if r_child in seen_dirs:
                continue
            has_logs = (child / RUNNER_CONFIG_FILENAME).exists() or any(
                child.glob("live_watchlist_*.json")
            ) or any(child.glob("watchlist_actions_*.csv")) or any(child.glob("watchlist_decisions_*.jsonl"))
            if not has_logs:
                continue
            child_cfg = load_runner_config(child)
            c_mode = str(child_cfg.get("universe_mode") or child.name)
            seen_dirs.add(r_child)
            profiles.append(
                {
                    "id": child.name,
                    "universe_mode": c_mode,
                    "label": f"Parallel: {c_mode}",
                    "log_dir": child,
                    "is_primary": False,
                }
            )
    return profiles


def _normalize_runner_config(config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    merged = dict(_DEFAULT_RUNNER_CONFIG)
    if isinstance(config, dict):
        for k in _DEFAULT_RUNNER_CONFIG:
            if k in config:
                merged[k] = config[k]
    merged["parallel_pools"] = normalize_parallel_pools(
        str(merged.get("universe_mode") or _DEFAULT_RUNNER_CONFIG["universe_mode"]),
        merged.get("parallel_pools"),
    )
    return merged


def load_runner_config(log_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Load non-secret Watchlist background runner parameters from disk."""
    cfg_path = _resolve_log_dir(log_dir) / RUNNER_CONFIG_FILENAME
    raw: Optional[Dict[str, Any]] = None
    if cfg_path.exists():
        try:
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                raw = loaded
        except Exception:
            pass
    return _normalize_runner_config(raw)


def save_runner_config(config: Dict[str, Any], log_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Atomically save non-secret Watchlist background runner configuration."""
    eff_dir = _resolve_log_dir(log_dir)
    merged = _normalize_runner_config(config)
    with _BG_LOCK:
        eff_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = eff_dir / RUNNER_CONFIG_FILENAME
        tmp_path = cfg_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
        os.replace(tmp_path, cfg_path)
    return merged


def _build_configs(cfg_dict: Dict[str, Any]) -> Tuple[ScreenerConfig, List[str]]:
    pinned_list = watchlist_mod.parse_ticker_csv(str(cfg_dict.get("pinned_tickers") or ""))
    tp_mult = float(cfg_dict.get("tp_r_mult") if cfg_dict.get("tp_r_mult") is not None else 2.0)
    base_cfg = ScreenerConfig(
        min_rel_atr_pct=float(cfg_dict.get("min_rel_atr_pct") or 1.50),
        max_rel_atr_pct=float(cfg_dict.get("max_rel_atr_pct") or 3.50),
        min_vol_surge_15m=float(cfg_dict.get("min_vol_surge_15m") or 1.50),
        vol_window_mode=(
            VOL_WINDOW_FIXED
            if str(cfg_dict.get("vol_window_mode") or "").strip().lower() == VOL_WINDOW_FIXED
            else VOL_WINDOW_SLIDING
        ),
        min_excess_rs_pct=float(cfg_dict.get("min_excess_rs_pct") or 1.00),
        min_abs_stock_chg_pct=float(cfg_dict.get("min_abs_stock_chg_pct") if cfg_dict.get("min_abs_stock_chg_pct") is not None else 0.50),
        block_sector_headwind=bool(cfg_dict.get("block_sector_headwind", True)),
        require_active_or_after=(time(9, 30) if bool(cfg_dict.get("require_active_or", True)) else None),
        take_profit_r_mult=(tp_mult if tp_mult > 0.0 else None),
    )
    wl_cfg = watchlist_mod.build_watchlist_screener_config(
        base_cfg=base_cfg,
        max_display_items=int(cfg_dict.get("max_candidates") or 50),
        max_per_sector=8,
        halt_after_1430=(not bool(cfg_dict.get("allow_post_1430", True))),
        block_opening_range=True,
        block_mis_squareoff=True,
        block_market_closed=True,
        entry_cutoff_time=time(15, 0),
    )
    return wl_cfg, pinned_list


def _log_lifecycle_event(
    *,
    now_dt: datetime,
    event_type: str,
    note: str,
    log_dir: Path,
    source: str = "BACKGROUND",
) -> None:
    target_day = now_dt.date()
    action_at = f"{now_dt.strftime('%H:%M:%S')} IST"
    row = watchlist_mod._make_action_row(
        action_at=action_at,
        target_day=target_day,
        event_type=event_type,
        reason_or_notes=note,
        source=source,
    )
    screener_paper.append_watchlist_actions(target_day, [row], log_dir=log_dir)
    screener_paper.append_watchlist_decision(
        target_day,
        {"event_type": event_type, "action_at": action_at, "date": target_day.isoformat(), "note": note, "source": source},
        log_dir=log_dir,
    )
    with _BG_LOCK:
        _BG_STATE["actions_logged"] = int(_BG_STATE.get("actions_logged") or 0) + 1


def _resolve_credentials(creds: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    src = creds or {}
    return {
        "upstox_token": str(src.get("upstox_token") or os.environ.get("UPSTOX_ACCESS_TOKEN") or "").strip(),
        "fivepaisa_token": str(src.get("fivepaisa_token") or os.environ.get("FIVEPAISA_ACCESS_TOKEN") or "").strip(),
        "fivepaisa_client_code": str(src.get("fivepaisa_client_code") or os.environ.get("FIVEPAISA_CLIENT_CODE") or "").strip(),
        "fivepaisa_user_key": str(src.get("fivepaisa_user_key") or os.environ.get("FIVEPAISA_USER_KEY") or "").strip(),
    }


def _log_lifecycle_for_all_pools(
    *,
    now_dt: datetime,
    event_type: str,
    note: str,
    primary_dir: Path,
    cfg_dict: Dict[str, Any],
    source: str = "BACKGROUND",
) -> None:
    _log_lifecycle_event(now_dt=now_dt, event_type=event_type, note=note, log_dir=primary_dir, source=source)
    primary_mode = str(cfg_dict.get("universe_mode") or _DEFAULT_RUNNER_CONFIG["universe_mode"])
    for p_mode in normalize_parallel_pools(primary_mode, cfg_dict.get("parallel_pools")):
        sub_dir = resolve_pool_log_dir(primary_dir, p_mode, primary_mode)
        _log_lifecycle_event(
            now_dt=now_dt,
            event_type=event_type,
            note=f"[{p_mode}] {note}",
            log_dir=sub_dir,
            source=source,
        )


def _sync_parallel_pool_configs(primary_dir: Path, cfg_dict: Dict[str, Any]) -> List[Tuple[str, Path, Dict[str, Any]]]:
    """Ensure every enabled parallel pool has its own clean `watchlist_runner_config.json` on disk."""
    primary_mode = str(cfg_dict.get("universe_mode") or _DEFAULT_RUNNER_CONFIG["universe_mode"])
    out: List[Tuple[str, Path, Dict[str, Any]]] = []
    for p_mode in normalize_parallel_pools(primary_mode, cfg_dict.get("parallel_pools")):
        sub_dir = resolve_pool_log_dir(primary_dir, p_mode, primary_mode)
        sub_cfg = _normalize_runner_config({**cfg_dict, "universe_mode": p_mode, "parallel_pools": []})
        cfg_file = sub_dir / RUNNER_CONFIG_FILENAME
        existing = load_runner_config(sub_dir) if cfg_file.exists() else None
        if existing != sub_cfg:
            sub_cfg = save_runner_config(sub_cfg, log_dir=sub_dir)
        out.append((p_mode, sub_dir, sub_cfg))
    return out


def _execute_pool_iteration(
    *,
    pool_cfg_dict: Dict[str, Any],
    pool_creds: Dict[str, str],
    provider: Any,
    pool_dir: Path,
    eff_now: datetime,
    eff_mono: float,
    holidays_set: Any,
    force_scan: bool,
    enforce_market_hours: bool,
    state_holder: Dict[str, Any],
    shared_session_cache: Dict[str, Any],
    is_primary: bool,
) -> Dict[str, Any]:
    wl_cfg, pinned_list = _build_configs(pool_cfg_dict)
    scan_cadence = max(30, int(pool_cfg_dict.get("scan_interval_sec") or 180))
    tick_cadence = max(1, int(pool_cfg_dict.get("tick_interval_sec") or 2))
    universe_mode = str(pool_cfg_dict.get("universe_mode") or _DEFAULT_RUNNER_CONFIG["universe_mode"])
    max_cands = int(pool_cfg_dict.get("max_candidates") or 50)

    with _BG_LOCK:
        last_scan_ts = float(state_holder.get("last_scan_ts") or 0.0)
        last_tick_ts = float(state_holder.get("last_tick_ts") or 0.0)
        cur_scan_state = state_holder.get("scan_state")

    if force_scan or cur_scan_state is None or (eff_mono - last_scan_ts) >= scan_cadence:
        custom_only = pinned_list if universe_mode == "Custom / Pinned Tickers Only" else None
        res = watchlist_mod.run_watchlist_scan(
            provider=provider,
            universe_mode=("Custom Ticker List" if universe_mode == "Custom / Pinned Tickers Only" else universe_mode),
            custom_tickers=custom_only,
            pinned_tickers=pinned_list,
            upstox_access_token=pool_creds["upstox_token"],
            max_candidates=max_cands,
            target_day=eff_now.date() if (not enforce_market_hours) else None,
            cutoff_time=eff_now.time() if (not enforce_market_hours) else None,
            is_replay_mode=False,
            cfg=wl_cfg,
            now_ist=eff_now,
            holidays_set=holidays_set,
            session_cache=shared_session_cache,
            log_dir=pool_dir,
            action_source="BACKGROUND",
            log_actions=True,
            vol_window_mode=wl_cfg.vol_window_mode,
        )
        with _BG_LOCK:
            state_holder["scan_state"] = res
            state_holder["live_bundles"] = dict(res.get("intra_bundles") or {})
            state_holder["ws_status"] = dict(res.get("ws_status") or {})
            state_holder["last_scan_ts"] = eff_mono
            state_holder["last_tick_ts"] = eff_mono
            state_holder["last_error"] = None
            _BG_STATE["actions_logged"] = int(_BG_STATE.get("actions_logged") or 0) + int(res.get("actions_logged") or 0)
            if is_primary:
                _BG_STATE["last_scan_at"] = res.get("scanned_at")
                _BG_STATE["last_tick_at"] = res.get("scanned_at")
                _BG_STATE["scans_completed"] = int(_BG_STATE.get("scans_completed") or 0) + 1
        return {"status": "SCANNED", "did_scan": True, "did_tick": False, "scan_state": res, "universe_mode": universe_mode, "log_dir": str(pool_dir)}

    if (eff_mono - last_tick_ts) >= tick_cadence:
        target_day: date = cur_scan_state["target_day"]
        hist = screener_paper.load_radar_history(target_day=target_day, log_dir=pool_dir, store_name=watchlist_mod.WATCHLIST_STORE_NAME)
        wl_rows = ((cur_scan_state.get("screener_out") or {}).get("payload") or {}).get("watchlist") or []
        tracked = list(dict.fromkeys(
            [str(w.get("ticker")).upper() for w in wl_rows if w.get("ticker")]
            + [str(r.get("ticker")).upper() for r in hist.values() if isinstance(r, dict) and r.get("ticker")]
            + pinned_list
        ))
        if tracked:
            live_b, live_ws_s = screener_feeds.fetch_watchlist_intraday_bars(
                tickers=tracked,
                target_day=target_day,
                provider=provider,
                is_replay=False,
            )
            nifty_chg = ((cur_scan_state.get("screener_out") or {}).get("payload") or {}).get("screener_metadata", {}).get("nifty_chg_pct")
            with _BG_LOCK:
                merged_b = dict(state_holder.get("live_bundles") or {})
                if live_b:
                    merged_b.update(live_b)
                state_holder["live_bundles"] = merged_b
            _, tick_actions_n = watchlist_mod.sync_watchlist_history_progression(
                history=hist,
                target_day=target_day,
                eval_time=eff_now.time(),
                bundles=merged_b,
                candidates_map=cur_scan_state.get("candidates_map"),
                log_dir=pool_dir,
                store_name=watchlist_mod.WATCHLIST_STORE_NAME,
                force_save=False,
                log_actions=True,
                action_source="BACKGROUND",
                nifty_chg_pct=nifty_chg,
                return_action_count=True,
            )
            with _BG_LOCK:
                if live_ws_s:
                    state_holder["ws_status"] = dict(live_ws_s)
                state_holder["last_tick_ts"] = eff_mono
                state_holder["last_error"] = None
                _BG_STATE["actions_logged"] = int(_BG_STATE.get("actions_logged") or 0) + int(tick_actions_n)
                if is_primary:
                    _BG_STATE["last_tick_at"] = f"{eff_now.strftime('%H:%M:%S')} IST"
                    _BG_STATE["ticks_completed"] = int(_BG_STATE.get("ticks_completed") or 0) + 1
            return {"status": "TICKED", "did_scan": False, "did_tick": True, "actions_logged": int(tick_actions_n), "universe_mode": universe_mode, "log_dir": str(pool_dir)}

    return {"status": "IDLE", "did_scan": False, "did_tick": False, "universe_mode": universe_mode, "log_dir": str(pool_dir)}


def run_watchlist_background_step(
    *,
    config: Optional[Dict[str, Any]] = None,
    credentials: Optional[Dict[str, str]] = None,
    now_dt: Optional[datetime] = None,
    force_scan: bool = False,
    log_dir: Optional[Path] = None,
    now_mono: Optional[float] = None,
    enforce_market_hours: bool = True,
) -> Dict[str, Any]:
    """
    Execute one deterministic iteration of the background watchlist worker:
    full v2 filter scan on cadence, or fast WSS/1m tick progression update in between,
    running any configured parallel pools into isolated subdirectories within the same process.
    """
    eff_now = now_dt or datetime.now(IST)
    eff_mono = float(now_mono) if now_mono is not None else pytime.monotonic()
    eff_dir = _resolve_log_dir(log_dir)
    holidays_set = get_holidays(background_refresh=True)
    session_info = resolve_session_state(now_ist=eff_now, holidays_set=holidays_set)
    wss_active = is_wss_active_window(eff_now, background_refresh=True)

    if enforce_market_hours and ((not session_info.is_trading_day) or (not wss_active)):
        if (not session_info.is_trading_day) or eff_now.time() > time(15, 35):
            try:
                enforce_market_hours_shutdown()
            except Exception:
                pass
            return {"status": "MARKET_CLOSED", "did_scan": False, "did_tick": False}
        return {"status": "WAITING_MARKET_OPEN", "did_scan": False, "did_tick": False}

    with _BG_LOCK:
        eff_cfg_dict = dict(config if config is not None else _BG_STATE.get("config") or _DEFAULT_RUNNER_CONFIG)
        eff_creds = _resolve_credentials(credentials if credentials is not None else _BG_STATE.get("credentials"))
        sess_cache = _BG_STATE.setdefault("session_cache", {})
        parallel_states = _BG_STATE.setdefault("parallel_states", {})

    data_source = str(eff_cfg_dict.get("data_source") or "Yahoo Finance")
    use_live_ws = bool(eff_cfg_dict.get("use_live_ws", True))
    provider = watchlist_mod.build_screener_provider(
        data_source,
        upstox_token=eff_creds["upstox_token"],
        fivepaisa_token=eff_creds["fivepaisa_token"],
        fivepaisa_client_code=eff_creds["fivepaisa_client_code"],
        fivepaisa_user_key=eff_creds["fivepaisa_user_key"],
        use_live_ws=use_live_ws,
    )

    primary_res = _execute_pool_iteration(
        pool_cfg_dict=eff_cfg_dict,
        pool_creds=eff_creds,
        provider=provider,
        pool_dir=eff_dir,
        eff_now=eff_now,
        eff_mono=eff_mono,
        holidays_set=holidays_set,
        force_scan=force_scan,
        enforce_market_hours=enforce_market_hours,
        state_holder=_BG_STATE,
        shared_session_cache=sess_cache,
        is_primary=True,
    )

    parallel_configs = _sync_parallel_pool_configs(eff_dir, eff_cfg_dict)
    if parallel_configs:
        p_results: List[Dict[str, Any]] = []
        for p_mode, sub_dir, sub_cfg in parallel_configs:
            sub_key = str(sub_dir.resolve())
            with _BG_LOCK:
                sub_state = parallel_states.setdefault(
                    sub_key,
                    {
                        "universe_mode": p_mode,
                        "log_dir": sub_dir,
                        "scan_state": None,
                        "live_bundles": {},
                        "ws_status": {},
                        "last_scan_ts": 0.0,
                        "last_tick_ts": 0.0,
                        "last_error": None,
                    },
                )
            try:
                p_res = _execute_pool_iteration(
                    pool_cfg_dict=sub_cfg,
                    pool_creds=eff_creds,
                    provider=provider,
                    pool_dir=sub_dir,
                    eff_now=eff_now,
                    eff_mono=eff_mono,
                    holidays_set=holidays_set,
                    force_scan=force_scan,
                    enforce_market_hours=enforce_market_hours,
                    state_holder=sub_state,
                    shared_session_cache=sess_cache,
                    is_primary=False,
                )
                p_results.append(p_res)
            except Exception as exc:
                with _BG_LOCK:
                    sub_state["last_error"] = str(exc)
                p_results.append({"status": "ERROR", "did_scan": False, "did_tick": False, "universe_mode": p_mode, "log_dir": str(sub_dir), "error": str(exc)})
        primary_res["parallel_results"] = p_results

    return primary_res


def _background_loop(now_fn: Optional[Callable[[], datetime]] = None) -> None:
    while not _BG_STOP_EVENT.is_set():
        with _BG_LOCK:
            eff_dir = _BG_STATE.get("log_dir") or _resolve_log_dir()
            cfg = dict(_BG_STATE.get("config") or _DEFAULT_RUNNER_CONFIG)
            tick_sleep = max(1.0, float(cfg.get("tick_interval_sec") or 2))
        try:
            cur_now = now_fn() if now_fn is not None else datetime.now(IST)
            step_res = run_watchlist_background_step(
                now_dt=cur_now,
                log_dir=eff_dir,
                enforce_market_hours=True,
            )
            if step_res.get("status") == "MARKET_CLOSED":
                _log_lifecycle_for_all_pools(
                    now_dt=cur_now,
                    event_type="RUNNER_STOPPED",
                    note="Auto-stopped cleanly after market close (15:35 IST / non-trading day).",
                    primary_dir=eff_dir,
                    cfg_dict=cfg,
                )
                with _BG_LOCK:
                    _BG_STATE["running"] = False
                    _BG_STATE["stopped_at"] = f"{cur_now.strftime('%H:%M:%S')} IST"
                    _BG_STATE["stop_reason"] = "MARKET_CLOSED"
                break
        except Exception as exc:
            with _BG_LOCK:
                _BG_STATE["last_error"] = str(exc)
        _BG_STOP_EVENT.wait(min(tick_sleep, 5.0))


def start_background_watchlist_runner(
    config: Optional[Dict[str, Any]] = None,
    *,
    upstox_token: str = "",
    fivepaisa_token: str = "",
    fivepaisa_client_code: str = "",
    fivepaisa_user_key: str = "",
    log_dir: Optional[Path] = None,
    now_fn: Optional[Callable[[], datetime]] = None,
) -> Dict[str, Any]:
    """Start or reconfigure the singleton process-wide Watchlist background daemon."""
    global _BG_THREAD
    eff_dir = _resolve_log_dir(log_dir)
    saved_cfg = save_runner_config(config if config is not None else load_runner_config(eff_dir), log_dir=eff_dir)
    synced_parallel = _sync_parallel_pool_configs(eff_dir, saved_cfg)
    active_p_keys = {str(sub_dir.resolve()) for _, sub_dir, _ in synced_parallel}
    cur_now = now_fn() if now_fn is not None else datetime.now(IST)
    creds = {
        "upstox_token": str(upstox_token or "").strip(),
        "fivepaisa_token": str(fivepaisa_token or "").strip(),
        "fivepaisa_client_code": str(fivepaisa_client_code or "").strip(),
        "fivepaisa_user_key": str(fivepaisa_user_key or "").strip(),
    }

    already_alive = False
    with _BG_LOCK:
        _BG_STATE["config"] = saved_cfg
        _BG_STATE["credentials"] = creds
        _BG_STATE["log_dir"] = eff_dir
        _BG_STATE["stop_reason"] = ""
        _BG_STATE["last_error"] = None
        cur_p_states = _BG_STATE.setdefault("parallel_states", {})
        for old_k in [k for k in list(cur_p_states.keys()) if k not in active_p_keys]:
            cur_p_states.pop(old_k, None)
        if _BG_THREAD is not None and _BG_THREAD.is_alive():
            already_alive = True
            _BG_STATE["running"] = True
        else:
            _BG_STOP_EVENT.clear()
            _BG_STATE["running"] = True
            _BG_STATE["started_at"] = f"{cur_now.strftime('%H:%M:%S')} IST"
            _BG_STATE["stopped_at"] = None
            _BG_STATE["last_scan_ts"] = 0.0
            _BG_STATE["last_tick_ts"] = 0.0
            _BG_THREAD = threading.Thread(
                target=_background_loop,
                kwargs={"now_fn": now_fn},
                name="watchlist_v2_background_runner",
                daemon=True,
            )
            _BG_THREAD.start()

    parallel_suffix = (
        f", parallel={len(synced_parallel)}" if synced_parallel else ""
    )
    note = (
        f"Updated running background config ({saved_cfg['data_source']}, scan={saved_cfg['scan_interval_sec']}s, tick={saved_cfg['tick_interval_sec']}s{parallel_suffix})"
        if already_alive
        else f"Started background runner ({saved_cfg['data_source']}, scan={saved_cfg['scan_interval_sec']}s, tick={saved_cfg['tick_interval_sec']}s{parallel_suffix})"
    )
    _log_lifecycle_for_all_pools(
        now_dt=cur_now,
        event_type="RUNNER_STARTED",
        note=note,
        primary_dir=eff_dir,
        cfg_dict=saved_cfg,
    )
    return get_background_watchlist_status()


def stop_background_watchlist_runner(
    *,
    log_action: bool = True,
    log_dir: Optional[Path] = None,
    now_dt: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Stop the process-wide background Watchlist daemon cleanly."""
    global _BG_THREAD
    _BG_STOP_EVENT.set()
    with _BG_LOCK:
        th = _BG_THREAD
        was_running = bool(_BG_STATE.get("running"))
        eff_dir = _resolve_log_dir(log_dir or _BG_STATE.get("log_dir"))
        cfg = dict(_BG_STATE.get("config") or _DEFAULT_RUNNER_CONFIG)
    if th is not None and th.is_alive() and th is not threading.current_thread():
        th.join(timeout=3.0)
    cur_now = now_dt or datetime.now(IST)
    with _BG_LOCK:
        _BG_STATE["running"] = False
        _BG_STATE["stopped_at"] = f"{cur_now.strftime('%H:%M:%S')} IST"
        _BG_STATE["stop_reason"] = "MANUAL_STOP"
        if _BG_THREAD is th and (th is None or not th.is_alive()):
            _BG_THREAD = None
    if log_action and was_running:
        _log_lifecycle_for_all_pools(
            now_dt=cur_now,
            event_type="RUNNER_STOPPED",
            note="Stopped manually by user.",
            primary_dir=eff_dir,
            cfg_dict=cfg,
        )
    return get_background_watchlist_status()


def get_background_watchlist_status() -> Dict[str, Any]:
    """Return lightweight telemetry snapshot of the process-wide background runner."""
    with _BG_LOCK:
        alive = bool(_BG_THREAD is not None and _BG_THREAD.is_alive())
        p_states = _BG_STATE.get("parallel_states") or {}
        parallel_summary = [
            {
                "universe_mode": ps.get("universe_mode"),
                "log_dir": str(ps.get("log_dir")),
                "scanned_at": (ps.get("scan_state") or {}).get("scanned_at") if ps.get("scan_state") else None,
                "last_error": ps.get("last_error"),
            }
            for ps in p_states.values()
            if isinstance(ps, dict)
        ]
        return {
            "running": bool(_BG_STATE.get("running") and alive),
            "thread_alive": alive,
            "started_at": _BG_STATE.get("started_at"),
            "stopped_at": _BG_STATE.get("stopped_at"),
            "stop_reason": _BG_STATE.get("stop_reason") or "",
            "last_scan_ts": float(_BG_STATE.get("last_scan_ts") or 0.0),
            "last_tick_ts": float(_BG_STATE.get("last_tick_ts") or 0.0),
            "last_scan_at": _BG_STATE.get("last_scan_at"),
            "last_tick_at": _BG_STATE.get("last_tick_at"),
            "scans_completed": int(_BG_STATE.get("scans_completed") or 0),
            "ticks_completed": int(_BG_STATE.get("ticks_completed") or 0),
            "actions_logged": int(_BG_STATE.get("actions_logged") or 0),
            "last_error": _BG_STATE.get("last_error"),
            "ws_status": dict(_BG_STATE.get("ws_status") or {}),
            "config": dict(_BG_STATE.get("config") or {}),
            "parallel_pools": parallel_summary,
        }


def get_background_snapshot(
    log_dir: Optional[Path] = None,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    """Return `(scan_state, live_bundles, ws_status)` for primary or a matching parallel pool `log_dir`."""
    with _BG_LOCK:
        if log_dir is not None:
            prim_dir = _resolve_log_dir(_BG_STATE.get("log_dir"))
            req_resolved = Path(log_dir).resolve()
            if req_resolved != prim_dir.resolve():
                p_state = (_BG_STATE.get("parallel_states") or {}).get(str(req_resolved))
                if isinstance(p_state, dict):
                    return (
                        p_state.get("scan_state"),
                        dict(p_state.get("live_bundles") or {}),
                        dict(p_state.get("ws_status") or {}),
                    )
                return (None, {}, {})
        return (
            _BG_STATE.get("scan_state"),
            dict(_BG_STATE.get("live_bundles") or {}),
            dict(_BG_STATE.get("ws_status") or {}),
        )


def _atexit_stop() -> None:
    if _BG_THREAD is not None and _BG_THREAD.is_alive():
        stop_background_watchlist_runner(log_action=False)


atexit.register(_atexit_stop)


def main(argv: Optional[List[str]] = None) -> int:
    """Headless Watchlist background CLI (`--once` or `--watch`), independent of browser sessions."""
    parser = argparse.ArgumentParser(description="All-Day Intraday Watchlist Background Runner & Decision Logger")
    parser.add_argument("--watch", action="store_true", help="Continuously scan & monitor until 15:35 IST close.")
    parser.add_argument("--scan-interval", type=int, default=180, help="Seconds between full v2 filter scans.")
    parser.add_argument("--tick-interval", type=int, default=2, help="Seconds between WSS/1m tick checks.")
    parser.add_argument("--source", type=str, default="Yahoo Finance", choices=["Yahoo Finance", "Upstox v3", "5paisa Xstream"])
    parser.add_argument("--universe", type=str, default=None, help="Primary candidate pool override.")
    parser.add_argument(
        "--parallel-universe",
        action="append",
        default=None,
        help="Additional candidate pool(s) to scan concurrently into separate subfolders (repeatable).",
    )
    parser.add_argument("--upstox-token", type=str, default=os.environ.get("UPSTOX_ACCESS_TOKEN", ""))
    parser.add_argument("--fivepaisa-token", type=str, default=os.environ.get("FIVEPAISA_ACCESS_TOKEN", ""))
    parser.add_argument("--fivepaisa-client-code", type=str, default=os.environ.get("FIVEPAISA_CLIENT_CODE", ""))
    parser.add_argument("--vol-window", type=str, default=None, choices=[VOL_WINDOW_SLIDING, VOL_WINDOW_FIXED], help="15m volume window mode (sliding_15m or fixed_bucket).")
    parser.add_argument("--log-dir", type=str, default=str(screener_paper.DEFAULT_PAPER_DIR))
    args = parser.parse_args(argv)

    eff_dir = Path(args.log_dir)
    cfg = load_runner_config(eff_dir)
    cfg["data_source"] = args.source
    cfg["scan_interval_sec"] = max(30, int(args.scan_interval))
    cfg["tick_interval_sec"] = max(1, int(args.tick_interval))
    if args.universe:
        cfg["universe_mode"] = args.universe
    if args.parallel_universe is not None:
        cfg["parallel_pools"] = args.parallel_universe
    if args.vol_window:
        cfg["vol_window_mode"] = args.vol_window
    cfg = save_runner_config(cfg, log_dir=eff_dir)
    _sync_parallel_pool_configs(eff_dir, cfg)
    creds = {
        "upstox_token": args.upstox_token,
        "fivepaisa_token": args.fivepaisa_token,
        "fivepaisa_client_code": args.fivepaisa_client_code,
    }
    now_dt = datetime.now(IST)
    _log_lifecycle_for_all_pools(
        now_dt=now_dt,
        event_type="RUNNER_STARTED",
        note=f"CLI watch={args.watch} source={args.source}",
        primary_dir=eff_dir,
        cfg_dict=cfg,
        source="CLI",
    )

    while True:
        cur_dt = datetime.now(IST)
        res = run_watchlist_background_step(
            config=cfg,
            credentials=creds,
            now_dt=cur_dt,
            force_scan=(not args.watch),
            log_dir=eff_dir,
            enforce_market_hours=bool(args.watch),
        )
        status = res.get("status")
        if res.get("did_scan"):
            sm = ((res.get("scan_state") or {}).get("screener_out") or {}).get("payload", {}).get("screener_metadata", {})
            p_tag = f" (+{len(res['parallel_results'])} parallel)" if res.get("parallel_results") else ""
            print(f"[{cur_dt.strftime('%H:%M:%S IST')}] SCAN {sm.get('trade_regime')} | Passing {sm.get('watchlist_count', 0)}/{sm.get('candidates_evaluated', 0)}{p_tag}")
        elif res.get("did_tick") and res.get("actions_logged"):
            print(f"[{cur_dt.strftime('%H:%M:%S IST')}] TICK actions logged: {res['actions_logged']}")
        if not args.watch:
            break
        if status == "MARKET_CLOSED":
            _log_lifecycle_for_all_pools(
                now_dt=cur_dt,
                event_type="RUNNER_STOPPED",
                note="Market closed cleanly.",
                primary_dir=eff_dir,
                cfg_dict=cfg,
                source="CLI",
            )
            print(f"[{cur_dt.strftime('%H:%M:%S IST')}] Market closed; exiting --watch cleanly.")
            break
        pytime.sleep(min(float(cfg["tick_interval_sec"]), 5.0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
