#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Select the NVIDIA GPU with the most free memory before importing torch."""

from __future__ import annotations

import os
import subprocess


def configure_cuda_visible_devices(verbose: bool = True) -> str | None:
    """Set CUDA_VISIBLE_DEVICES.

    Rules:
    1. Preserve CUDA_VISIBLE_DEVICES when explicitly set by the user or IDE.
    2. Otherwise call nvidia-smi and choose the GPU with the most free memory.
    3. Break ties by the lowest utilization.gpu.
    4. If nvidia-smi is unavailable or cannot be parsed, keep the default CUDA device.
    """
    preset = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if preset:
        if verbose:
            print(f"CUDA device explicitly specified: CUDA_VISIBLE_DEVICES={preset}", flush=True)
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
            print(f"CUDA auto-selection skipped: cannot run nvidia-smi ({error})", flush=True)
        return None

    if result.returncode != 0:
        if verbose:
            message = (result.stderr or result.stdout or "unknown error").strip()
            print(f"CUDA auto-selection skipped: nvidia-smi failed ({message})", flush=True)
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
            print("CUDA auto-selection skipped: nvidia-smi returned no parsable GPU", flush=True)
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
        print(f"Available CUDA devices: {summary}", flush=True)
        print(
            f"CUDA auto-selected GPU {selected['index']} "
            f"({selected['free_mib']} MiB free), CUDA_VISIBLE_DEVICES={selected_index}",
            flush=True,
        )
    return selected_index
