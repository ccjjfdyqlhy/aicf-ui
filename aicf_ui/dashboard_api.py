# aicf_ui/dashboard_api.py
"""AICF 统一控制台仪表盘 API —— 跨应用部署状态、GPU 显存组分剖析、模型运行追踪与历史遥测。

核心能力：
  1. GPU 进程级显存采集与归因：
     通过 `nvidia-smi -q -x`（或降级到 `--query-compute-apps`）读取每张卡上的
     真实计算/图形进程 PID 与显存占用（MiB），结合 psutil 进程树、监听端口、
     各 AICF 应用注册表（aicf.infra.observability.instances）及本机微调作业，
     将显存拆分为可读的组分：
       - 按应用（dsn_ui / dsn_study / dsn / coding_agent / 外部进程）
       - 按模型或外周服务（llama-server / Strata / ASR / TTS / VLM / Finetune）
       - 系统/图形与未归因显存 + 空闲显存
  2. 跨 AICF 应用部署发现：
     聚合三方数据源：
       - `.split/aicf-ui/apps.yaml` 静态清单（或内置 AICF 应用目录）
       - `aicf.infra.observability.instances.list_active_instances()` 运行态心跳
       - 本机 systemd user/system 单元与已知端口探测（含 `/admin/status` 聚合）
  3. 统一模型追踪视图：
     汇总所有 AICF 应用持有的模型 + 外周资源（ASR/TTS/VLM/Decision），标明
     归属 App、实测显存、端口、PID、状态、参数（ctx / ngl / kv_offload）。
  4. 历史遥测环形缓冲：
     保留最近 150 个采样点（约 5 分钟 @ 2s），供前端绘制 GPU 显存与利用率趋势图。
"""

from __future__ import annotations

import asyncio
from collections import deque
import logging
import os
import re
import shutil
import socket
import subprocess
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Optional

import psutil
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse

logger = logging.getLogger("DSNUIServer")

_GPU_PROCESS_CACHE_TTL_S = 1.0
_gpu_proc_cache: Optional[tuple[float, dict[str, Any]]] = None
_gpu_proc_lock = threading.Lock()

_SYSTEMD_CACHE_TTL_S = 5.0
_systemd_cache: Optional[tuple[float, dict[str, dict[str, Any]]]] = None

_HISTORY_MAX_POINTS = 150
_telemetry_history: deque[dict[str, Any]] = deque(maxlen=_HISTORY_MAX_POINTS)
_history_lock = threading.Lock()
_last_history_ts = 0.0

#: 已知 AICF 应用元数据（与 launcher.py / apps.yaml 对齐）
KNOWN_AICF_APPS: dict[str, dict[str, Any]] = {
    "dsn_ui": {
        "display_name": "DSN UI 控制台",
        "pkg": "aicf_ui",
        "repo": "aicf-ui",
        "default_port": 8888,
        "systemd_units": ["dsn-ui-user.service", "dsn-ui.service"],
        "log_candidates": [
            "~/.aicf/ui/logs/dsn_ui.log",
            "logs/dsn_ui.log",
        ],
    },
    "dsn_study": {
        "display_name": "DSN 学习助手",
        "pkg": "aicf_study",
        "repo": "aicf-study",
        "default_port": 5000,
        "admin_path": "/admin/status",
        "systemd_units": ["dsn-study.service"],
        "log_candidates": [
            "logs/dsn_study.service.log",
            "~/.aicf/study/logs/dsn_study.log",
        ],
    },
    "dsn": {
        "display_name": "DSN 语音陪伴",
        "pkg": "aicf_dsn",
        "repo": "aicf-dsn",
        "default_port": 5000,
        "admin_path": "/admin/status",
        "systemd_units": ["dsn.service"],
        "log_candidates": [
            "logs/dsn.log",
            "~/.aicf/dsn/logs/dsn.log",
        ],
    },
    "coding_agent": {
        "display_name": "Coding Agent",
        "pkg": "aicf_code",
        "repo": "aicf-code",
        "default_port": None,
        "systemd_units": [],
        "log_candidates": [],
    },
}

_PERIPHERAL_SYSTEMD_UNITS = {
    "asr": "dsn-asr.service",
    "tts": "dsn-tts.service",
}

_APP_COLOR_PALETTE = {
    "dsn_ui": "#3b82f6",       # blue-500
    "dsn_study": "#8b5cf6",    # violet-500
    "dsn": "#ec4899",          # pink-500
    "coding_agent": "#10b981", # emerald-500
    "peripheral": "#06b6d4",   # cyan-500
    "finetune": "#f59e0b",     # amber-500
    "system": "#64748b",       # slate-500
    "external": "#f97316",     # orange-500
}


def _parse_mib(raw: str | None) -> float:
    if not raw:
        return 0.0
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)", raw)
    return float(m.group(1)) if m else 0.0


def query_gpu_snapshot_detailed() -> dict[str, Any]:
    """读取 GPU 卡级信息 + 每个 GPU 进程显存明细（带 1s 缓存）。

    优先使用 `nvidia-smi -q -x`（同时包含 Compute 与 Graphics 进程，以及每张卡的
    显存总量/已用/剩余/温度/利用率/UUID）；若失败或不支持 XML，则降级到 CSV 查询。
    """
    global _gpu_proc_cache

    with _gpu_proc_lock:
        now = time.monotonic()
        if _gpu_proc_cache is not None and (now - _gpu_proc_cache[0]) < _GPU_PROCESS_CACHE_TTL_S:
            return _gpu_proc_cache[1]

        gpus: list[dict[str, Any]] = []
        processes: list[dict[str, Any]] = []

        if shutil.which("nvidia-smi"):
            parsed_ok = False
            try:
                res = subprocess.run(
                    ["nvidia-smi", "-q", "-x"],
                    capture_output=True,
                    text=True,
                    timeout=3.0,
                )
                if res.returncode == 0 and res.stdout.strip().startswith("<"):
                    root = ET.fromstring(res.stdout)
                    for idx, gpu_el in enumerate(root.findall("gpu")):
                        uuid = (gpu_el.findtext("uuid") or "").strip()
                        name = (gpu_el.findtext("product_name") or f"GPU {idx}").strip()
                        fb = gpu_el.find("fb_memory_usage")
                        total_mb = _parse_mib(fb.findtext("total") if fb is not None else "0")
                        used_mb = _parse_mib(fb.findtext("used") if fb is not None else "0")
                        free_mb = _parse_mib(fb.findtext("free") if fb is not None else "0")
                        reserved_mb = _parse_mib(fb.findtext("reserved") if fb is not None else "0")
                        temp_el = gpu_el.find("temperature")
                        temp = _parse_mib(temp_el.findtext("gpu_temp") if temp_el is not None else "0")
                        util_el = gpu_el.find("utilization")
                        util = _parse_mib(util_el.findtext("gpu_util") if util_el is not None else "0")
                        mem_util = _parse_mib(util_el.findtext("memory_util") if util_el is not None else "0")
                        power_el = gpu_el.find("gpu_power_readings")
                        if power_el is None:
                            power_el = gpu_el.find("power_readings")
                        power_w = _parse_mib(power_el.findtext("power_draw") if power_el is not None else "0")

                        gpus.append({
                            "index": idx,
                            "uuid": uuid,
                            "name": name,
                            "total_mb": total_mb,
                            "used_mb": used_mb,
                            "free_mb": free_mb,
                            "reserved_mb": reserved_mb,
                            "percent": round((used_mb / total_mb) * 100, 1) if total_mb > 0 else 0.0,
                            "temperature": temp,
                            "utilization": util,
                            "memory_utilization": mem_util,
                            "power_draw_w": power_w,
                        })

                        procs_el = gpu_el.find("processes")
                        if procs_el is not None:
                            for p_el in procs_el.findall("process_info"):
                                pid_txt = (p_el.findtext("pid") or "").strip()
                                try:
                                    pid = int(pid_txt)
                                except ValueError:
                                    continue
                                ptype = (p_el.findtext("type") or "C").strip()
                                pname = (p_el.findtext("process_name") or "").strip()
                                pmem = _parse_mib(p_el.findtext("used_memory") or "0")
                                processes.append({
                                    "gpu_index": idx,
                                    "gpu_uuid": uuid,
                                    "pid": pid,
                                    "type": ptype,
                                    "process_name": pname,
                                    "used_mb": pmem,
                                })
                    parsed_ok = len(gpus) > 0
            except Exception as e:
                logger.debug("nvidia-smi -q -x 解析失败，尝试 CSV 降级: %s", e)

            if not parsed_ok:
                try:
                    res = subprocess.run(
                        [
                            "nvidia-smi",
                            "--query-gpu=index,uuid,name,memory.total,memory.used,memory.free,temperature.gpu,utilization.gpu",
                            "--format=csv,noheader,nounits",
                        ],
                        capture_output=True,
                        text=True,
                        timeout=2.0,
                    )
                    uuid_to_idx: dict[str, int] = {}
                    if res.returncode == 0:
                        for line in res.stdout.strip().splitlines():
                            parts = [p.strip() for p in line.split(",")]
                            if len(parts) >= 8:
                                idx = int(parts[0])
                                uuid = parts[1]
                                uuid_to_idx[uuid] = idx
                                total_mb = float(parts[3])
                                used_mb = float(parts[4])
                                free_mb = float(parts[5])
                                gpus.append({
                                    "index": idx,
                                    "uuid": uuid,
                                    "name": parts[2],
                                    "total_mb": total_mb,
                                    "used_mb": used_mb,
                                    "free_mb": free_mb,
                                    "reserved_mb": 0.0,
                                    "percent": round((used_mb / total_mb) * 100, 1) if total_mb > 0 else 0.0,
                                    "temperature": float(parts[6]),
                                    "utilization": float(parts[7]),
                                })
                    res_p = subprocess.run(
                        [
                            "nvidia-smi",
                            "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
                            "--format=csv,noheader,nounits",
                        ],
                        capture_output=True,
                        text=True,
                        timeout=2.0,
                    )
                    if res_p.returncode == 0:
                        for line in res_p.stdout.strip().splitlines():
                            parts = [p.strip() for p in line.split(",")]
                            if len(parts) >= 4:
                                uuid = parts[0]
                                try:
                                    pid = int(parts[1])
                                    pmem = float(parts[3])
                                except ValueError:
                                    continue
                                processes.append({
                                    "gpu_index": uuid_to_idx.get(uuid, 0),
                                    "gpu_uuid": uuid,
                                    "pid": pid,
                                    "type": "C",
                                    "process_name": parts[2],
                                    "used_mb": pmem,
                                })
                except Exception as e:
                    logger.debug("nvidia-smi CSV 降级失败: %s", e)

        snap = {"gpus": gpus, "processes": processes}
        _gpu_proc_cache = (now, snap)
        return snap


def _read_process_info(pid: int) -> dict[str, Any]:
    """安全采集进程的 cmdline、ppid、监听端口与存活信息。"""
    info: dict[str, Any] = {
        "pid": pid,
        "name": "",
        "cmdline": "",
        "ppid": None,
        "ports": [],
        "rss_mb": 0.0,
    }
    try:
        proc = psutil.Process(pid)
        with proc.oneshot():
            info["name"] = proc.name()
            try:
                cmd = proc.cmdline()
                info["cmdline"] = " ".join(cmd) if cmd else proc.name()
            except Exception:
                info["cmdline"] = proc.name()
            try:
                info["ppid"] = proc.ppid()
            except Exception:
                pass
            try:
                info["rss_mb"] = round(proc.memory_info().rss / (1024 * 1024), 1)
            except Exception:
                pass
        try:
            conns = proc.net_connections(kind="inet") if hasattr(proc, "net_connections") else proc.connections(kind="inet")
            ports = sorted({c.laddr.port for c in conns if c.status == psutil.CONN_LISTEN and c.laddr})
            info["ports"] = ports
        except Exception:
            pass
    except (psutil.NoSuchProcess, psutil.AccessDenied, Exception):
        pass
    return info


def _pid_ancestors(pid: int, max_depth: int = 4) -> set[int]:
    """获取进程及其祖先 PID 集合，用于把 conda/bash 包裹的子进程归因到父服务。"""
    ancestors: set[int] = {pid}
    cur = pid
    for _ in range(max_depth):
        try:
            ppid = psutil.Process(cur).ppid()
            if ppid <= 1 or ppid in ancestors:
                break
            ancestors.add(ppid)
            cur = ppid
        except Exception:
            break
    return ancestors


def _load_apps_registry() -> dict[str, dict[str, Any]]:
    """合并内置 KNOWN_AICF_APPS 与 apps.yaml 中的应用定义。"""
    apps: dict[str, dict[str, Any]] = {k: dict(v) for k, v in KNOWN_AICF_APPS.items()}
    yaml_candidates = [
        Path(__file__).resolve().parents[1] / "apps.yaml",
        Path.cwd() / "apps.yaml",
        Path.cwd() / ".split" / "aicf-ui" / "apps.yaml",
    ]
    for yp in yaml_candidates:
        if not yp.is_file():
            continue
        try:
            import yaml

            raw = yaml.safe_load(yp.read_text(encoding="utf-8")) or {}
            if isinstance(raw, dict):
                for name, cfg in raw.items():
                    if not isinstance(cfg, dict):
                        continue
                    entry_mod = str(cfg.get("entry") or "")
                    pkg = entry_mod.split(".")[0] if entry_mod else apps.get(name, {}).get("pkg", "")
                    cur = apps.setdefault(name, {
                        "display_name": name,
                        "pkg": pkg,
                        "repo": pkg.replace("_", "-") if pkg else name,
                        "default_port": None,
                        "systemd_units": [],
                        "log_candidates": [],
                    })
                    if cfg.get("description"):
                        cur["description"] = str(cfg["description"])
                    if pkg:
                        cur["pkg"] = pkg
                    if cfg.get("default"):
                        cur["is_default"] = True
            break
        except Exception as e:
            logger.debug("读取 apps.yaml 失败 (%s): %s", yp, e)
    return apps


def _is_pkg_installed(pkg_name: str) -> bool:
    if not pkg_name:
        return False
    try:
        import importlib.util
        return importlib.util.find_spec(pkg_name) is not None
    except Exception:
        return False


def _query_systemd_units(unit_names: list[str]) -> dict[str, dict[str, Any]]:
    """只读批量查询 systemd user/system 单元状态（带 5s 缓存，缺 systemctl 时优雅空返回）。"""
    global _systemd_cache
    now = time.monotonic()
    if _systemd_cache is not None and (now - _systemd_cache[0]) < _SYSTEMD_CACHE_TTL_S:
        return _systemd_cache[1]

    result: dict[str, dict[str, Any]] = {}
    if not shutil.which("systemctl") or not unit_names:
        _systemd_cache = (now, result)
        return result

    def _probe_scope(scope_args: list[str], scope: str) -> None:
        try:
            cmd = [
                "systemctl",
                *scope_args,
                "show",
                *unit_names,
                "--property=Id,LoadState,ActiveState,SubState,MainPID",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=1.5)
            if res.returncode not in (0, 1, 4):
                return
            for block in res.stdout.strip().split("\n\n"):
                kv: dict[str, str] = {}
                for line in block.splitlines():
                    if "=" in line:
                        k, v = line.split("=", 1)
                        kv[k.strip()] = v.strip()
                uid = kv.get("Id")
                if not uid or kv.get("LoadState") == "not-found":
                    continue
                if uid in result and result[uid].get("active_state") == "active":
                    continue
                try:
                    main_pid = int(kv.get("MainPID") or 0) or None
                except ValueError:
                    main_pid = None
                result[uid] = {
                    "unit": uid,
                    "scope": scope,
                    "load_state": kv.get("LoadState", "unknown"),
                    "active_state": kv.get("ActiveState", "unknown"),
                    "sub_state": kv.get("SubState", "unknown"),
                    "main_pid": main_pid,
                }
        except Exception:
            pass

    _probe_scope(["--user"], "user")
    _probe_scope([], "system")
    _systemd_cache = (now, result)
    return result


def _scan_running_aicf_processes(apps_meta: dict[str, dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """兜底扫描本机正在运行但尚未写心跳文件的 AICF 进程。"""
    found: dict[str, list[dict[str, Any]]] = {}
    pkg_to_app = {
        meta["pkg"]: app_name
        for app_name, meta in apps_meta.items()
        if meta.get("pkg")
    }
    pkg_to_app["apps.dsn_ui"] = "dsn_ui"
    pkg_to_app["apps.dsn_study"] = "dsn_study"
    pkg_to_app["apps.dsn"] = "dsn"
    pkg_to_app["apps.coding_agent"] = "coding_agent"

    try:
        for proc in psutil.process_iter(["pid", "name", "cmdline", "create_time"]):
            try:
                cmdline = proc.info.get("cmdline") or []
                if not cmdline:
                    continue
                joined = " ".join(cmdline)
                if "python" not in (proc.info.get("name") or "").lower() and "python" not in joined.lower():
                    continue
                matched_app: Optional[str] = None
                for key, app_name in pkg_to_app.items():
                    if re.search(rf"(?:^|\s|-m\s+|/){re.escape(key)}(?:\b|/|\.py)", joined):
                        matched_app = app_name
                        break
                if not matched_app:
                    continue
                ports: list[int] = []
                try:
                    conns = proc.net_connections(kind="inet") if hasattr(proc, "net_connections") else proc.connections(kind="inet")
                    ports = sorted({c.laddr.port for c in conns if c.status == psutil.CONN_LISTEN and c.laddr})
                except Exception:
                    pass
                found.setdefault(matched_app, []).append({
                    "pid": proc.info["pid"],
                    "cmdline": joined,
                    "ports": ports,
                    "started_at": proc.info.get("create_time"),
                })
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
    except Exception:
        pass
    return found


def _build_local_ui_snapshot(engine: Any) -> dict[str, Any]:
    """提取当前 dsn_ui 进程自身的模型与外周资源快照。"""
    models: list[dict[str, Any]] = []
    peripherals: list[dict[str, Any]] = []
    orch_snap: dict[str, Any] = {}

    if engine is not None and getattr(engine, "orchestrator", None) is not None:
        try:
            orch_snap = engine.orchestrator.status()
            for m in orch_snap.get("models", []):
                is_api = m.get("source_type") == "api_openai"
                entry = dict(m)
                entry["is_api_model"] = is_api
                entry["always_ready"] = is_api
                if is_api:
                    try:
                        spec = engine.orchestrator.get_model_spec(m.get("name"))
                        entry["provider_label"] = getattr(spec, "provider_label", None)
                    except Exception:
                        pass
                models.append(entry)
        except Exception as e:
            logger.debug("读取 orchestrator 状态失败: %s", e)

    pool = getattr(engine, "resource_pool", None) if engine is not None else None
    if pool is not None:
        try:
            peripherals = list(pool.list_resources() or [])
        except Exception:
            pass

    return {
        "orchestrator": orch_snap,
        "models": models,
        "peripherals": peripherals,
    }


def _get_finetune_snapshot() -> list[dict[str, Any]]:
    """安全读取微调作业与活跃 PID。"""
    try:
        from aicf_ui.finetune_api import get_manager
        mgr = get_manager()
        active = mgr.active_pids() if hasattr(mgr, "active_pids") else {}
        out: list[dict[str, Any]] = []
        for j in mgr.list_jobs(limit=20):
            d = j.to_dict() if hasattr(j, "to_dict") else {}
            jid = d.get("id") or getattr(j, "id", "")
            d["pid"] = active.get(jid)
            out.append(d)
        return out
    except Exception:
        return []


def collect_dashboard_overview(
    engine: Any = None,
    *,
    ui_port: Optional[int] = None,
    ui_host: str = "0.0.0.0",
    stream_registry: Any = None,
    record_history: bool = True,
) -> dict[str, Any]:
    """聚合全系统仪表盘全景数据（跨 App 部署 + 显存组分 + 模型追踪 + 遥测趋势）。"""
    global _last_history_ts

    from aicf.infra.observability.instances import list_active_instances

    apps_meta = _load_apps_registry()
    all_units: list[str] = list(_PERIPHERAL_SYSTEMD_UNITS.values())
    for meta in apps_meta.values():
        all_units.extend(meta.get("systemd_units") or [])
    systemd_info = _query_systemd_units(all_units)

    active_instances = list_active_instances(prune_dead=True)
    scanned_procs = _scan_running_aicf_processes(apps_meta)
    local_ui = _build_local_ui_snapshot(engine)
    finetune_jobs = _get_finetune_snapshot()

    # 若当前 dsn_ui 尚未通过心跳表暴露（如刚启动或单测环境），构造本地实时视图
    my_pid = os.getpid()
    has_my_instance = any(int(inst.get("pid") or 0) == my_pid for inst in active_instances)
    if not has_my_instance and engine is not None:
        active_instances.append({
            "app": "dsn_ui",
            "instance_id": f"dsn_ui-{my_pid}",
            "display_name": "DSN UI 控制台",
            "pid": my_pid,
            "mode": "web",
            "host": ui_host,
            "port": ui_port,
            "url": f"http://127.0.0.1:{ui_port}" if ui_port else "",
            "status": "running",
            "models": local_ui["models"],
            "peripherals": local_ui["peripherals"],
            "finetune_jobs": [j for j in finetune_jobs if j.get("state") in ("running", "queued")],
            "stats": {},
            "alive": True,
            "uptime_seconds": None,
        })

    # ── 1. GPU 进程级显存采样与归因映射 ──
    gpu_raw = query_gpu_snapshot_detailed()
    gpus = gpu_raw["gpus"]
    gpu_procs = gpu_raw["processes"]

    # 构建匹配索引：PID -> 归因对象；Port -> 归因对象
    pid_index: dict[int, dict[str, Any]] = {}
    port_index: dict[int, dict[str, Any]] = {}

    for inst in active_instances:
        app_id = str(inst.get("app") or "unknown")
        app_label = str(inst.get("display_name") or app_id)
        for m in inst.get("models") or []:
            if not m.get("loaded") and not m.get("is_loading"):
                continue
            attr = {
                "category": "model",
                "app": app_id,
                "app_label": app_label,
                "name": m.get("name"),
                "engine": m.get("engine") or m.get("source_type"),
                "port": m.get("port"),
                "resident": bool(m.get("resident")),
                "status": m.get("status") or ("loaded" if m.get("loaded") else "unloaded"),
                "ctx_size": m.get("ctx_size"),
                "no_kv_offload": m.get("no_kv_offload"),
            }
            if m.get("pid"):
                pid_index[int(m["pid"])] = attr
            if m.get("port"):
                port_index[int(m["port"])] = attr

        for r in inst.get("peripherals") or []:
            if not r.get("loaded"):
                continue
            attr = {
                "category": "peripheral",
                "app": app_id,
                "app_label": app_label,
                "name": r.get("display_name") or r.get("name"),
                "resource_name": r.get("name"),
                "kind": r.get("kind"),
                "engine": r.get("engine") or r.get("kind"),
                "port": r.get("port"),
                "resident": bool(r.get("resident")),
                "status": "loaded",
            }
            if r.get("pid"):
                # 如果它是进程内资源且共享了主进程 PID，仅在没有更精确归属时写入
                pid_index.setdefault(int(r["pid"]), attr)
            if r.get("port"):
                port_index[int(r["port"])] = attr

    for job in finetune_jobs:
        jpid = job.get("pid")
        if jpid:
            pid_index[int(jpid)] = {
                "category": "finetune",
                "app": "finetune",
                "app_label": "模型工坊微调",
                "name": f"finetune:{job.get('id')}",
                "engine": "sft",
                "port": None,
                "resident": False,
                "status": job.get("state", "running"),
            }

    # 如果某模型/外周在本地实例里没记录 PID，反查本机监听端口
    gpu_proc_details: list[dict[str, Any]] = []
    # 用于反哺给模型/外周列表：{ (app, name) -> {gpu_indices, vram_mb, pid} }
    model_vram_map: dict[tuple[str, str], dict[str, Any]] = {}
    peripheral_vram_map: dict[str, dict[str, Any]] = {}

    for gp in gpu_procs:
        pid = int(gp["pid"])
        pinfo = _read_process_info(pid)
        ptype = gp.get("type", "C")
        ancestors = _pid_ancestors(pid)
        cmdline = pinfo["cmdline"] or gp.get("process_name") or ""

        matched: Optional[dict[str, Any]] = None
        for anc in ancestors:
            if anc in pid_index:
                matched = pid_index[anc]
                break
        if matched is None:
            for listen_port in pinfo["ports"]:
                if listen_port in port_index:
                    matched = port_index[listen_port]
                    break

        # 启发式识别常见本地模型/语音子进程（即使未通过注册表匹配到）
        if matched is None:
            low = cmdline.lower()
            if "llama-server" in low or "llama_server" in low:
                m_alias = re.search(r"--alias\s+(\S+)", cmdline)
                m_model = re.search(r"(?:--model|-m)\s+(\S+)", cmdline)
                m_port = re.search(r"--port\s+(\d+)", cmdline)
                fallback_name = Path(m_model.group(1)).stem if m_model else "llama-server"
                matched = {
                    "category": "model",
                    "app": "external",
                    "app_label": "独立推理进程",
                    "name": m_alias.group(1) if m_alias else fallback_name,
                    "engine": "llama_cpp",
                    "port": int(m_port.group(1)) if m_port else (pinfo["ports"][0] if pinfo["ports"] else None),
                    "resident": False,
                    "status": "loaded",
                }
            elif "asr_server.py" in low or "funasr" in low:
                matched = {
                    "category": "peripheral",
                    "app": "peripheral",
                    "app_label": "外周语音服务",
                    "name": "FunASR 语音识别",
                    "resource_name": "asr",
                    "kind": "asr",
                    "engine": "funasr",
                    "port": pinfo["ports"][0] if pinfo["ports"] else None,
                    "resident": True,
                    "status": "loaded",
                }
            elif "tts/api.py" in low or "gptsovits" in low:
                matched = {
                    "category": "peripheral",
                    "app": "peripheral",
                    "app_label": "外周语音服务",
                    "name": "GPT-SoVITS 语音合成",
                    "resource_name": "tts",
                    "kind": "tts",
                    "engine": "gpt-sovits",
                    "port": pinfo["ports"][0] if pinfo["ports"] else None,
                    "resident": True,
                    "status": "loaded",
                }
            elif ptype == "G" or any(x in low for x in ("xorg", "wayland", "gnome-shell", "kwin", "mutter", "gnome-remote")):
                short_name = Path(gp.get("process_name") or pinfo["name"] or "GUI").name.split()[0]
                matched = {
                    "category": "system",
                    "app": "system",
                    "app_label": "系统 / 桌面图形",
                    "name": short_name,
                    "engine": "graphics",
                    "port": None,
                    "resident": False,
                    "status": "running",
                }
            else:
                short_name = Path(gp.get("process_name") or pinfo["name"] or f"pid-{pid}").name.split()[0]
                matched = {
                    "category": "external",
                    "app": "external",
                    "app_label": "外部计算进程",
                    "name": short_name,
                    "engine": "cuda",
                    "port": pinfo["ports"][0] if pinfo["ports"] else None,
                    "resident": False,
                    "status": "running",
                }

        entry = {
            "gpu_index": gp["gpu_index"],
            "pid": pid,
            "type": ptype,
            "used_mb": round(float(gp["used_mb"]), 1),
            "rss_mb": pinfo["rss_mb"],
            "process_name": gp.get("process_name") or pinfo["name"],
            "cmdline": cmdline[:240],
            "ports": pinfo["ports"],
            **matched,
            "color": _APP_COLOR_PALETTE.get(
                "finetune" if matched["category"] == "finetune"
                else ("peripheral" if matched["category"] == "peripheral" and matched["app"] in ("peripheral", "external")
                      else matched["app"]),
                "#6366f1",
            ),
        }
        gpu_proc_details.append(entry)

        if matched["category"] == "model":
            key = (str(matched["app"]), str(matched["name"]))
            rec = model_vram_map.setdefault(key, {"vram_mb": 0.0, "gpus": set(), "pids": set()})
            rec["vram_mb"] += float(gp["used_mb"])
            rec["gpus"].add(int(gp["gpu_index"]))
            rec["pids"].add(pid)
        elif matched["category"] == "peripheral":
            rkey = (str(matched["app"]), str(matched.get("resource_name") or matched.get("kind") or matched["name"]))
            rec = peripheral_vram_map.setdefault(rkey, {"vram_mb": 0.0, "gpus": set(), "pids": set()})
            rec["vram_mb"] += float(gp["used_mb"])
            rec["gpus"].add(int(gp["gpu_index"]))
            rec["pids"].add(pid)

    # ── 2. 为每张 GPU 组装堆叠显存组分 ──
    gpu_cards: list[dict[str, Any]] = []
    total_vram_mb = 0.0
    total_used_vram_mb = 0.0
    for gpu in gpus:
        gidx = gpu["index"]
        gtotal = float(gpu["total_mb"] or 0.0)
        gused = float(gpu["used_mb"] or 0.0)
        gfree = float(gpu["free_mb"] or max(0.0, gtotal - gused))
        total_vram_mb += gtotal
        total_used_vram_mb += gused

        gprocs = [p for p in gpu_proc_details if p["gpu_index"] == gidx]
        # 同名组分按 (app, category, name) 聚合
        grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
        attributed_sum = 0.0
        for p in gprocs:
            attributed_sum += p["used_mb"]
            gkey = (p["app"], p["category"], str(p["name"]))
            if gkey not in grouped:
                grouped[gkey] = {
                    "app": p["app"],
                    "app_label": p["app_label"],
                    "category": p["category"],
                    "name": p["name"],
                    "engine": p.get("engine"),
                    "used_mb": 0.0,
                    "pids": [],
                    "ports": list(p.get("ports") or []),
                    "color": p["color"],
                }
            grouped[gkey]["used_mb"] = round(grouped[gkey]["used_mb"] + p["used_mb"], 1)
            grouped[gkey]["pids"].append(p["pid"])

        segments = sorted(grouped.values(), key=lambda x: x["used_mb"], reverse=True)
        for seg in segments:
            seg["percent"] = round((seg["used_mb"] / gtotal) * 100, 1) if gtotal > 0 else 0.0

        # 驱动/CUDA 上下文与未归因显存差额
        unaccounted_mb = round(max(0.0, gused - attributed_sum), 1)
        if unaccounted_mb >= 4.0:
            segments.append({
                "app": "driver",
                "app_label": "CUDA 上下文 / 驱动保留",
                "category": "system",
                "name": "Driver / Context Overhead",
                "engine": "cuda",
                "used_mb": unaccounted_mb,
                "percent": round((unaccounted_mb / gtotal) * 100, 1) if gtotal > 0 else 0.0,
                "pids": [],
                "ports": [],
                "color": "#94a3b8",
            })

        # 按 App 汇总本卡占用
        by_app: dict[str, dict[str, Any]] = {}
        for seg in segments:
            akey = seg["app"]
            if akey not in by_app:
                by_app[akey] = {
                    "app": akey,
                    "label": seg["app_label"],
                    "used_mb": 0.0,
                    "color": seg["color"],
                }
            by_app[akey]["used_mb"] = round(by_app[akey]["used_mb"] + seg["used_mb"], 1)

        gpu_cards.append({
            **gpu,
            "segments": segments,
            "by_app": sorted(by_app.values(), key=lambda x: x["used_mb"], reverse=True),
            "processes": sorted(gprocs, key=lambda x: x["used_mb"], reverse=True),
            "attributed_mb": round(attributed_sum, 1),
            "unaccounted_mb": unaccounted_mb,
        })

    # ── 3. 聚合所有 AICF App 的部署状态卡片 ──
    instances_by_app: dict[str, list[dict[str, Any]]] = {}
    for inst in active_instances:
        instances_by_app.setdefault(str(inst["app"]), []).append(inst)

    deployed_apps: list[dict[str, Any]] = []
    seen_apps: set[str] = set()
    all_app_names = list(apps_meta.keys()) + [
        a for a in instances_by_app.keys() if a not in apps_meta
    ]

    for app_name in all_app_names:
        if app_name in seen_apps:
            continue
        seen_apps.add(app_name)
        meta = apps_meta.get(app_name, {})
        inst_list = instances_by_app.get(app_name, [])
        proc_list = scanned_procs.get(app_name, [])
        installed = _is_pkg_installed(meta.get("pkg", "")) or bool(inst_list or proc_list)

        unit_states = [
            systemd_info[u]
            for u in (meta.get("systemd_units") or [])
            if u in systemd_info
        ]
        active_unit = next((u for u in unit_states if u.get("active_state") == "active"), None)
        primary_unit = active_unit or (unit_states[0] if unit_states else None)

        primary_inst = inst_list[0] if inst_list else None
        primary_proc = proc_list[0] if proc_list else None

        if primary_inst is not None:
            status = primary_inst.get("status") or "running"
            pid = primary_inst.get("pid")
            port = primary_inst.get("port")
            url = primary_inst.get("url") or (f"http://127.0.0.1:{port}" if port else "")
            uptime_s = primary_inst.get("uptime_seconds")
            mode = primary_inst.get("mode", "web")
            models = list(primary_inst.get("models") or [])
            peripherals = list(primary_inst.get("peripherals") or [])
            stats = dict(primary_inst.get("stats") or {})
        elif primary_proc is not None:
            status = "running"
            pid = primary_proc.get("pid")
            ports = primary_proc.get("ports") or []
            port = ports[0] if ports else meta.get("default_port")
            url = f"http://127.0.0.1:{port}" if port else ""
            uptime_s = (
                round(max(0.0, time.time() - float(primary_proc["started_at"])), 1)
                if primary_proc.get("started_at")
                else None
            )
            mode = "web" if port else "cli"
            models = []
            peripherals = []
            stats = {}
        else:
            status = "stopped" if installed else "not_installed"
            pid = None
            port = None
            url = ""
            uptime_s = None
            mode = "web" if port else "cli"
            models = []
            peripherals = []
            stats = {}

        # 计算该 App 当前直接占用的 GPU 显存总和
        app_vram_mb = round(
            sum(
                p["used_mb"]
                for p in gpu_proc_details
                if p["app"] == app_name
            ),
            1,
        )
        loaded_models = [m for m in models if m.get("loaded") and not m.get("is_api_model")]
        loaded_peripherals = [r for r in peripherals if r.get("loaded")]

        deployed_apps.append({
            "app": app_name,
            "display_name": meta.get("display_name") or (primary_inst or {}).get("display_name") or app_name,
            "description": meta.get("description", ""),
            "pkg": meta.get("pkg", ""),
            "repo": meta.get("repo", ""),
            "installed": installed,
            "is_default": bool(meta.get("is_default", False)),
            "status": status,
            "mode": mode,
            "pid": pid,
            "port": port,
            "url": url,
            "admin_url": (primary_inst or {}).get("admin_url") or (
                f"http://127.0.0.1:{port}{meta['admin_path']}"
                if port and meta.get("admin_path") and status == "running"
                else ""
            ),
            "uptime_seconds": uptime_s,
            "systemd": primary_unit,
            "models_total": len(models),
            "models_loaded": len(loaded_models),
            "peripherals_total": len(peripherals),
            "peripherals_loaded": len(loaded_peripherals),
            "vram_used_mb": app_vram_mb,
            "stats": stats,
            "has_logs": bool(meta.get("log_candidates")),
        })

    # ── 4. 跨 App 模型与外周服务追踪表 ──
    tracked_models: list[dict[str, Any]] = []
    for inst in active_instances:
        app_id = str(inst["app"])
        app_label = str(inst.get("display_name") or app_id)
        for m in inst.get("models") or []:
            mname = str(m.get("name") or "")
            vram_rec = model_vram_map.get((app_id, mname))
            # 如果是从外部/独立进程匹配的，尝试按模型名补充
            if vram_rec is None and m.get("loaded"):
                vram_rec = next(
                    (v for (k_app, k_name), v in model_vram_map.items() if k_name == mname),
                    None,
                )
            tracked_models.append({
                "app": app_id,
                "app_label": app_label,
                "name": mname,
                "source_type": m.get("source_type"),
                "engine": m.get("engine") or m.get("source_type"),
                "is_local": bool(m.get("is_local")),
                "is_api_model": bool(m.get("is_api_model") or m.get("source_type") == "api_openai"),
                "provider_label": m.get("provider_label"),
                "status": m.get("status") or ("loaded" if m.get("loaded") else "unloaded"),
                "loaded": bool(m.get("loaded")),
                "is_loading": bool(m.get("is_loading")),
                "resident": bool(m.get("resident")),
                "immediate": bool(m.get("immediate")),
                "priority": m.get("priority", 50),
                "refcount": m.get("refcount", 0),
                "queue": m.get("queue", 0),
                "pid": (sorted(vram_rec["pids"])[0] if vram_rec and vram_rec["pids"] else m.get("pid")),
                "port": m.get("port"),
                "base_url": m.get("base_url"),
                "ctx_size": m.get("ctx_size"),
                "n_gpu_layers": m.get("n_gpu_layers"),
                "no_kv_offload": m.get("no_kv_offload"),
                "vram_estimate_mb": m.get("vram_estimate_mb"),
                "vram_used_mb": round(vram_rec["vram_mb"], 1) if vram_rec else 0.0,
                "gpu_indices": sorted(vram_rec["gpus"]) if vram_rec else [],
                "controllable": app_id == "dsn_ui",
            })

    # 把未被任何 App 心跳登记、但显卡上真正在跑的独立模型进程（如外部 llama-server）也列入追踪表
    known_model_pids = {
        int(m["pid"]) for m in tracked_models if m.get("pid")
    }
    for p in gpu_proc_details:
        if p["category"] == "model" and p["pid"] not in known_model_pids:
            tracked_models.append({
                "app": p["app"],
                "app_label": p["app_label"],
                "name": p["name"],
                "source_type": "external",
                "engine": p.get("engine") or "llama_cpp",
                "is_local": True,
                "is_api_model": False,
                "provider_label": None,
                "status": "loaded",
                "loaded": True,
                "is_loading": False,
                "resident": False,
                "immediate": False,
                "priority": 50,
                "refcount": 0,
                "queue": 0,
                "pid": p["pid"],
                "port": p.get("port"),
                "base_url": f"http://127.0.0.1:{p['port']}" if p.get("port") else "",
                "ctx_size": None,
                "n_gpu_layers": None,
                "no_kv_offload": None,
                "vram_estimate_mb": None,
                "vram_used_mb": p["used_mb"],
                "gpu_indices": [p["gpu_index"]],
                "controllable": False,
            })

    # 汇总外周资源（合并各 App 的 ResourcePool + 显存反哺 + systemd 服务状态）
    tracked_peripherals: list[dict[str, Any]] = []
    seen_periph_keys: set[tuple[str, str]] = set()
    for inst in active_instances:
        app_id = str(inst["app"])
        app_label = str(inst.get("display_name") or app_id)
        for r in inst.get("peripherals") or []:
            rname = str(r.get("name") or "")
            if (app_id, rname) in seen_periph_keys:
                continue
            seen_periph_keys.add((app_id, rname))
            vrec = None
            if r.get("loaded"):
                vrec = (
                    peripheral_vram_map.get((app_id, rname))
                    or peripheral_vram_map.get((app_id, str(r.get("kind") or "")))
                )
            unit_name = _PERIPHERAL_SYSTEMD_UNITS.get(str(r.get("kind") or rname))
            tracked_peripherals.append({
                "app": app_id,
                "app_label": app_label,
                "name": rname,
                "display_name": r.get("display_name") or rname,
                "kind": r.get("kind"),
                "engine": r.get("engine"),
                "loaded": bool(r.get("loaded")),
                "refcount": r.get("refcount", 0),
                "queue": r.get("queue", 0),
                "resident": bool(r.get("resident")),
                "immediate": bool(r.get("immediate")),
                "port": r.get("port"),
                "base_url": r.get("base_url") or r.get("endpoint"),
                "pid": (sorted(vrec["pids"])[0] if vrec and vrec["pids"] else r.get("pid")),
                "vram_estimate_mb": r.get("vram_estimate_mb", 0),
                "vram_used_mb": round(vrec["vram_mb"], 1) if vrec else 0.0,
                "gpu_indices": sorted(vrec["gpus"]) if vrec else [],
                "systemd": systemd_info.get(unit_name) if unit_name else None,
                "adopt": bool(r.get("adopt")),
                "managed": bool(r.get("managed")),
                "in_process": bool(r.get("in_process")),
            })

    # ── 5. 采集系统 CPU/RAM + API Providers + 历史遥测 ──
    vm = psutil.virtual_memory()
    ram_info = {
        "total_gb": round(vm.total / (1024 ** 3), 2),
        "used_gb": round(vm.used / (1024 ** 3), 2),
        "free_gb": round(vm.available / (1024 ** 3), 2),
        "percent": vm.percent,
    }
    cpu_info = {
        "percent": psutil.cpu_percent(interval=None),
        "cores": psutil.cpu_count(logical=True),
    }

    providers_summary: list[dict[str, Any]] = []
    if engine is not None and getattr(engine, "provider_store", None) is not None:
        try:
            for prov in engine.provider_store.list():
                providers_summary.append({
                    "id": prov.get("id"),
                    "label": prov.get("label") or prov.get("name"),
                    "base_url": prov.get("base_url"),
                    "protocol": prov.get("protocol", "chat"),
                    "enabled": bool(prov.get("enabled", True)),
                    "models_count": len(prov.get("models") or []),
                    "models": list(prov.get("models") or []),
                })
        except Exception:
            pass

    active_streams = 0
    if stream_registry is not None and hasattr(stream_registry, "active_count"):
        try:
            active_streams = int(stream_registry.active_count())
        except Exception:
            pass

    # 采样进历史环形缓冲（至少间隔 1.5s 才记一条，避免多个页面同时轮询导致时间轴压缩）
    now_ts = time.time()
    if record_history:
        with _history_lock:
            if (now_ts - _last_history_ts) >= 1.5:
                _last_history_ts = now_ts
                _telemetry_history.append({
                    "ts": round(now_ts, 2),
                    "cpu_percent": cpu_info["percent"],
                    "ram_percent": ram_info["percent"],
                    "vram_used_mb": round(total_used_vram_mb, 1),
                    "vram_total_mb": round(total_vram_mb, 1),
                    "gpus": [
                        {
                            "index": g["index"],
                            "used_mb": g["used_mb"],
                            "total_mb": g["total_mb"],
                            "percent": g["percent"],
                            "utilization": g["utilization"],
                            "temperature": g["temperature"],
                        }
                        for g in gpu_cards
                    ],
                })
            history_copy = list(_telemetry_history)
    else:
        with _history_lock:
            history_copy = list(_telemetry_history)

    running_apps_count = sum(1 for a in deployed_apps if a["status"] == "running")
    running_models_count = sum(1 for m in tracked_models if m["loaded"] and not m["is_api_model"])
    online_api_models_count = sum(1 for m in tracked_models if m["is_api_model"])
    running_peripherals_count = sum(1 for r in tracked_peripherals if r["loaded"])

    return {
        "timestamp": now_ts,
        "summary": {
            "apps_total": len(deployed_apps),
            "apps_running": running_apps_count,
            "local_models_loaded": running_models_count,
            "api_models_online": online_api_models_count,
            "peripherals_loaded": running_peripherals_count,
            "gpus_count": len(gpu_cards),
            "vram_total_mb": round(total_vram_mb, 1),
            "vram_used_mb": round(total_used_vram_mb, 1),
            "vram_percent": round((total_used_vram_mb / total_vram_mb) * 100, 1) if total_vram_mb > 0 else 0.0,
            "active_streams": active_streams,
            "finetune_running": sum(1 for j in finetune_jobs if j.get("state") == "running"),
        },
        "ram": ram_info,
        "cpu": cpu_info,
        "gpus": gpu_cards,
        "apps": deployed_apps,
        "models": tracked_models,
        "peripherals": tracked_peripherals,
        "finetune_jobs": finetune_jobs[:8],
        "providers": providers_summary,
        "history": history_copy,
    }


def _resolve_log_path(app_name: str) -> Optional[Path]:
    from aicf.infra.observability.instances import list_active_instances

    for inst in list_active_instances(prune_dead=False):
        if inst.get("app") == app_name:
            lp = (inst.get("extra") or {}).get("log_file")
            if lp and Path(os.path.expanduser(str(lp))).is_file():
                return Path(os.path.expanduser(str(lp)))

    apps_meta = _load_apps_registry()
    meta = apps_meta.get(app_name)
    if not meta:
        return None
    base_candidates = [Path.cwd(), Path(__file__).resolve().parent]
    for rel in meta.get("log_candidates") or []:
        raw = Path(os.path.expanduser(rel))
        if raw.is_absolute():
            if raw.is_file():
                return raw
            continue
        for base in base_candidates:
            cand = base / raw
            if cand.is_file():
                return cand
    return None


def read_app_log_tail(app_name: str, lines: int = 120) -> dict[str, Any]:
    """只读返回某 AICF App 的最近日志尾部。"""
    lines = max(10, min(500, int(lines)))
    log_path = _resolve_log_path(app_name)
    if log_path is None:
        return {"app": app_name, "available": False, "path": None, "content": ""}
    try:
        raw_lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        tail = "\n".join(raw_lines[-lines:])
        return {
            "app": app_name,
            "available": True,
            "path": str(log_path),
            "total_lines": len(raw_lines),
            "content": tail,
        }
    except Exception as e:
        return {"app": app_name, "available": False, "path": str(log_path), "error": str(e), "content": ""}


def register_dashboard_routes(
    app: FastAPI,
    engine: Any = None,
    *,
    ui_port: Optional[int] = None,
    ui_host: str = "0.0.0.0",
    stream_registry: Any = None,
) -> None:
    """向 FastAPI 应用挂载仪表盘聚合接口（必须在 SPA catch-all 之前调用）。"""

    @app.get("/api/dashboard/overview")
    async def get_dashboard_overview():
        return await asyncio.to_thread(
            collect_dashboard_overview,
            engine,
            ui_port=ui_port,
            ui_host=ui_host,
            stream_registry=stream_registry,
            record_history=True,
        )

    @app.get("/api/dashboard/apps/{app_name}/logs")
    async def get_dashboard_app_logs(app_name: str, lines: int = Query(120, ge=10, le=500)):
        data = await asyncio.to_thread(read_app_log_tail, app_name, lines)
        return data
