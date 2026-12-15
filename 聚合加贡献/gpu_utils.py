#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在导入 torch 之前选择当前空闲显存最大的 NVIDIA GPU。"""

from __future__ import annotations

import os
import subprocess


def configure_cuda_visible_devices(verbose: bool = True) -> str | None:
    """设置 CUDA_VISIBLE_DEVICES。

    规则：
    1. 用户或 PyCharm 已显式设置 CUDA_VISIBLE_DEVICES 时，完全保留；
    2. 否则调用 nvidia-smi，选择 memory.free 最大的 GPU；
    3. 空闲显存相同时选择 utilization.gpu 最低的 GPU；
    4. nvidia-smi 不可用或解析失败时不强行设置，让 CUDA 使用默认设备。
    """
    preset = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if preset:
        if verbose:
            print(f"CUDA 使用手动指定设备：CUDA_VISIBLE_DEVICES={preset}", flush=True)
        return preset

    command = [
        "nvidia-smi",
        "--query-gpu=index,memory.free,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError) as error:
        if verbose:
            print(f"CUDA 自动选择跳过：无法执行 nvidia-smi（{error}）", flush=True)
        return None

    if result.returncode != 0:
        if verbose:
            message = (result.stderr or result.stdout or "unknown error").strip()
            print(f"CUDA 自动选择跳过：nvidia-smi 失败（{message}）", flush=True)
        return None

    devices = []
    for raw_line in result.stdout.splitlines():
        fields = [field.strip() for field in raw_line.split(",")]
        if len(fields) != 4:
            continue
        try:
            index = int(fields[0])
            free_mib = int(float(fields[1]))
            total_mib = int(float(fields[2]))
            utilization = float(fields[3])
        except ValueError:
            continue
        devices.append({
            "index": index,
            "free_mib": free_mib,
            "total_mib": total_mib,
            "utilization": utilization,
        })

    if not devices:
        if verbose:
            print("CUDA 自动选择跳过：nvidia-smi 没有返回可解析的 GPU", flush=True)
        return None

    selected = max(
        devices,
        key=lambda item: (item["free_mib"], -item["utilization"], -item["index"]),
    )
    selected_index = str(selected["index"])
    os.environ["CUDA_VISIBLE_DEVICES"] = selected_index

    if verbose:
        summary = "; ".join(
            f"GPU {item['index']}: free={item['free_mib']}MiB/{item['total_mib']}MiB, util={item['utilization']:.0f}%"
            for item in sorted(devices, key=lambda item: item["index"])
        )
        print(f"CUDA 可用设备：{summary}", flush=True)
        print(
            f"CUDA 自动选择：GPU {selected['index']}（空闲 {selected['free_mib']} MiB），"
            f"CUDA_VISIBLE_DEVICES={selected_index}",
            flush=True,
        )
    return selected_index
