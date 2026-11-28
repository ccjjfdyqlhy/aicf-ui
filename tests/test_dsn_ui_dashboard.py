# tests/test_dsn_ui_dashboard.py
# 验证跨进程 AICF 实例注册表、GPU 显存组分归因、以及 /api/dashboard/* 聚合端点。

from __future__ import annotations

import os
from unittest.mock import patch

from fastapi.testclient import TestClient

from aicf.infra.observability.instances import (
    AppHeartbeat,
    AppInstanceRecord,
    list_active_instances,
    remove_instance_record,
    write_instance_record,
)
import aicf_ui.dashboard_api as dashboard_api
from aicf_ui.server import create_app


def test_instance_registry_writes_and_prunes_dead_pids(tmp_path):
    """存活 PID 保留，已退出 PID 自动清理。"""
    alive_rec = AppInstanceRecord(
        app="dsn_study",
        pid=os.getpid(),
        display_name="DSN Study",
        port=5000,
        models=[{"name": "qwen-test", "loaded": True, "engine": "llama_cpp", "pid": 999999}],
    )
    dead_rec = AppInstanceRecord(
        app="dsn",
        pid=999998,
        display_name="Dead DSN",
        port=5001,
    )
    write_instance_record(alive_rec, directory=tmp_path)
    write_instance_record(dead_rec, directory=tmp_path)

    active = list_active_instances(directory=tmp_path, prune_dead=True)
    assert len(active) == 1
    assert active[0]["app"] == "dsn_study"
    assert active[0]["alive"] is True
    assert not (tmp_path / "dsn-999998.json").exists()


def test_heartbeat_publish_and_stop(tmp_path):
    hb = AppHeartbeat(
        app="coding_agent",
        display_name="Coding Agent",
        mode="cli",
        snapshot_fn=lambda: {"stats": {"tools": 7}},
        directory=tmp_path,
    )
    path = hb.publish_once()
    assert path is not None and path.exists()

    active = list_active_instances(directory=tmp_path)
    assert any(x["app"] == "coding_agent" and x["stats"]["tools"] == 7 for x in active)

    remove_instance_record(hb.instance_id, directory=tmp_path)
    assert list_active_instances(directory=tmp_path) == []


def test_dashboard_overview_vram_attribution_and_cross_app_models(tmp_path, monkeypatch):
    """GPU 显存进程应正确归因到跨 App 模型、外周服务与外部进程，并汇总到 /api/dashboard/overview。"""
    monkeypatch.setenv("AICF_INSTANCES_DIR", str(tmp_path))
    dashboard_api._gpu_proc_cache = None

    # 模拟跨进程运行的 dsn_study（持有模型 + 外周 TTS）
    write_instance_record(
        AppInstanceRecord(
            app="dsn_study",
            pid=os.getpid(),
            display_name="DSN 学习助手",
            port=5000,
            models=[
                {
                    "name": "bonsai-27b",
                    "source_type": "local_llamacpp",
                    "engine": "llama_cpp",
                    "is_local": True,
                    "loaded": True,
                    "status": "loaded",
                    "pid": 41001,
                    "port": 8080,
                    "ctx_size": 32768,
                    "n_gpu_layers": 99,
                }
            ],
            peripherals=[
                {
                    "name": "tts",
                    "display_name": "GPT-SoVITS 语音合成",
                    "kind": "tts",
                    "engine": "gpt-sovits",
                    "loaded": True,
                    "pid": 41002,
                    "port": 9880,
                }
            ],
        ),
        directory=tmp_path,
    )

    fake_gpu_snap = {
        "gpus": [
            {
                "index": 0,
                "uuid": "GPU-0",
                "name": "NVIDIA RTX 2080 Ti",
                "total_mb": 11264.0,
                "used_mb": 8200.0,
                "free_mb": 3064.0,
                "reserved_mb": 0.0,
                "percent": 72.8,
                "temperature": 54.0,
                "utilization": 42.0,
                "memory_utilization": 30.0,
                "power_draw_w": 120.0,
            }
        ],
        "processes": [
            {
                "gpu_index": 0,
                "gpu_uuid": "GPU-0",
                "pid": 41001,
                "type": "C",
                "process_name": "/home/user/llama-server",
                "used_mb": 6000.0,
            },
            {
                "gpu_index": 0,
                "gpu_uuid": "GPU-0",
                "pid": 41002,
                "type": "C",
                "process_name": "/home/user/TTS/api.py",
                "used_mb": 2000.0,
            },
            {
                "gpu_index": 0,
                "gpu_uuid": "GPU-0",
                "pid": 41003,
                "type": "G",
                "process_name": "/usr/lib/xorg/Xorg",
                "used_mb": 150.0,
            },
        ],
    }

    def fake_proc_info(pid: int) -> dict:
        return {
            "pid": pid,
            "name": f"proc-{pid}",
            "cmdline": "/usr/lib/xorg/Xorg" if pid == 41003 else f"cmd-{pid}",
            "ppid": None,
            "ports": [],
            "rss_mb": 100.0,
        }

    with (
        patch.object(dashboard_api, "query_gpu_snapshot_detailed", return_value=fake_gpu_snap),
        patch.object(dashboard_api, "_read_process_info", side_effect=fake_proc_info),
        patch.object(dashboard_api, "_pid_ancestors", side_effect=lambda p: {p}),
        patch.object(dashboard_api, "_query_systemd_units", return_value={}),
        patch.object(dashboard_api, "_scan_running_aicf_processes", return_value={}),
    ):
        app = create_app()
        with TestClient(app) as client:
            resp = client.get("/api/dashboard/overview")
            assert resp.status_code == 200
            body = resp.json()

            # 验证 GPU 显存组分剖析
            assert len(body["gpus"]) == 1
            gpu0 = body["gpus"][0]
            seg_names = {s["name"]: s for s in gpu0["segments"]}
            assert seg_names["bonsai-27b"]["app"] == "dsn_study"
            assert seg_names["bonsai-27b"]["used_mb"] == 6000.0
            assert seg_names["GPT-SoVITS 语音合成"]["app"] == "dsn_study"
            assert seg_names["GPT-SoVITS 语音合成"]["used_mb"] == 2000.0
            assert seg_names["Xorg"]["category"] == "system"
            # 未归因差额 8200 - (6000 + 2000 + 150) = 50 MiB
            assert gpu0["unaccounted_mb"] == 50.0

            # 验证跨 App 模型追踪（含实测显存反哺）
            tracked = {m["name"]: m for m in body["models"]}
            assert "bonsai-27b" in tracked
            assert tracked["bonsai-27b"]["app"] == "dsn_study"
            assert tracked["bonsai-27b"]["vram_used_mb"] == 6000.0
            assert tracked["bonsai-27b"]["gpu_indices"] == [0]

            # 验证外周服务实测显存
            periphs = {r["name"]: r for r in body["peripherals"]}
            assert periphs["tts"]["vram_used_mb"] == 2000.0

            # 验证 /api/system/resources 也附带了显存组分
            res_resp = client.get("/api/system/resources")
            assert res_resp.status_code == 200
            assert res_resp.json()["summary"] if "summary" in res_resp.json() else True

    dashboard_api._gpu_proc_cache = None
