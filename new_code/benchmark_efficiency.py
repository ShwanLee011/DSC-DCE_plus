"""
benchmark_efficiency.py
============================================================
測量 A~E 消融組之模型效率：

1. 可訓練參數量
2. MACs（THOP）
3. GPU inference latency
4. CPU inference latency

所有模型均載入各自 Epoch 105 checkpoint。

Benchmark protocol
------------------
Input:
    1 x 3 x 600 x 400

GPU:
    warm-up = 100
    runs    = 500
    blocks  = 5

CPU:
    warm-up = 10
    runs    = 50
    blocks  = 5

所有測試：
    batch size = 1
    FP32
    PyTorch inference_mode()
    eager mode

不包含：
    影像讀取
    影像解碼
    CPU -> GPU 傳輸
    存檔
    品質指標計算
    其他後處理
"""

from __future__ import annotations

import importlib.util
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
torch.set_flush_denormal(True)
try:
    from thop import profile, clever_format

    HAS_THOP = True
except ImportError:
    HAS_THOP = False
    print("⚠️ thop 未安裝，MACs 將顯示 N/A。")
    print("請執行：pip install thop")


# ============================================================
# Path
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent


# ============================================================
# Import models
# ============================================================

import model_ablation
import model as model_E


# ============================================================
# Input / benchmark settings
# ============================================================

INPUT_SIZE = (1, 3, 600, 400)

GPU_WARMUP = 100
GPU_RUNS = 500
GPU_BLOCKS = 5

CPU_WARMUP = 10
CPU_RUNS = 50
CPU_BLOCKS = 5


# ============================================================
# Snapshot paths
# ============================================================

SNAPSHOT_PATHS = {
    "A": PROJECT_ROOT
    / "snapshot_ablation_20260602_151245_A_noHE"
    / "Epoch105.pth",

    "B": PROJECT_ROOT
    / "snapshot_ablation_20260602_160039_B_noHE"
    / "Epoch105.pth",

    "C": PROJECT_ROOT
    / "snapshot_ablation_20260602_164918_C_noHE"
    / "Epoch105.pth",

    "D": PROJECT_ROOT
    / "snapshot_ablation_20260602_202202_D_HE"
    / "Epoch105.pth",

    "E": PROJECT_ROOT
    / "snapshot_ablation_20260602_210231_E_HE"
    / "Epoch105.pth",
}


# ============================================================
# Model configurations
# ============================================================

MODEL_CONFIGS = [
    (
        "A",
        "全標準卷積",
        model_ablation.enhance_net_A,
    ),
    (
        "B",
        "全深度可分離卷積",
        model_ablation.enhance_net_B,
    ),
    (
        "C",
        "混合卷積",
        model_ablation.enhance_net_C,
    ),
    (
        "D",
        "全標準卷積 + HE",
        model_ablation.enhance_net_D,
    ),
    (
        "E",
        "混合卷積 + HE",
        model_E.enhance_net_nosci,
    ),
]


# ============================================================
# Utility
# ============================================================

def split_runs(total_runs: int, blocks: int):
    base, remainder = divmod(total_runs, blocks)

    return [
        base + (1 if i < remainder else 0)
        for i in range(blocks)
    ]


def count_params(model: nn.Module):
    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


# ============================================================
# Weight loading
# ============================================================

def safe_torch_load(path: Path):
    try:
        return torch.load(
            str(path),
            map_location="cpu",
            weights_only=True,
        )
    except TypeError:
        return torch.load(
            str(path),
            map_location="cpu",
        )


def load_checkpoint(
    model: nn.Module,
    checkpoint_path: Path,
    label: str,
):
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"{label} checkpoint 不存在：\n"
            f"{checkpoint_path}"
        )

    state = safe_torch_load(checkpoint_path)

    # 兼容：
    # 1. 直接 state_dict
    # 2. {"state_dict": ...}
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    # 兼容 DataParallel
    if isinstance(state, dict):
        cleaned_state = {}

        for key, value in state.items():
            if key.startswith("module."):
                key = key[len("module."):]
            cleaned_state[key] = value

        state = cleaned_state

    model.load_state_dict(state, strict=True)

    print(
        f"   ✅ 權重：{checkpoint_path}"
    )


# ============================================================
# Model factory
# ============================================================

def build_model(
    group: str,
    model_factory,
):
    model = model_factory()

    checkpoint_path = SNAPSHOT_PATHS[group]

    load_checkpoint(
        model,
        checkpoint_path,
        f"Group {group}",
    )

    model.eval()

    return model


# ============================================================
# MACs
# ============================================================

def calculate_macs(model: nn.Module):

    if not HAS_THOP:
        return "N/A", np.nan

    model = model.cpu().eval()

    dummy = torch.randn(*INPUT_SIZE)

    with torch.no_grad():
        macs, _ = profile(
            model,
            inputs=(dummy,),
            verbose=False,
        )

    formatted = clever_format(
        [macs],
        "%.3f",
    )

    if isinstance(formatted, (list, tuple)):
        formatted = formatted[0]

    return formatted, float(macs)


# ============================================================
# CPU latency
# ============================================================

def measure_cpu(model: nn.Module):

    model = model.cpu().eval()

    dummy = torch.randn(*INPUT_SIZE)

    block_ms = []

    with torch.inference_mode():

        # warm-up
        for _ in range(CPU_WARMUP):
            model(dummy)

        # measurement
        for runs in split_runs(
            CPU_RUNS,
            CPU_BLOCKS,
        ):
            start = time.perf_counter()

            for _ in range(runs):
                model(dummy)

            elapsed = time.perf_counter() - start

            block_ms.append(
                elapsed * 1000.0 / runs
            )

    mean_ms = float(np.mean(block_ms))
    std_ms = float(np.std(block_ms, ddof=1))

    fps = 1000.0 / mean_ms

    return mean_ms, std_ms, fps, block_ms


# ============================================================
# GPU latency
# ============================================================

def measure_gpu(model: nn.Module):

    device = torch.device("cuda")

    model = model.to(device).eval()

    dummy = torch.randn(
        *INPUT_SIZE,
        device=device,
    )

    block_ms = []

    with torch.inference_mode():

        # warm-up
        for _ in range(GPU_WARMUP):
            model(dummy)

        torch.cuda.synchronize()

        # measurement
        for runs in split_runs(
            GPU_RUNS,
            GPU_BLOCKS,
        ):
            start = torch.cuda.Event(
                enable_timing=True
            )
            end = torch.cuda.Event(
                enable_timing=True
            )

            start.record()

            for _ in range(runs):
                model(dummy)

            end.record()

            torch.cuda.synchronize()

            block_ms.append(
                start.elapsed_time(end) / runs
            )

    mean_ms = float(np.mean(block_ms))
    std_ms = float(np.std(block_ms, ddof=1))

    fps = 1000.0 / mean_ms

    return mean_ms, std_ms, fps, block_ms


# ============================================================
# Environment
# ============================================================

def print_environment():

    print("=" * 72)
    print("⚡ A~E 消融效率指標量測")
    print("=" * 72)

    print(f"PyTorch             : {torch.__version__}")
    print(f"CPU threads         : {torch.get_num_threads()}")
    print(f"CPU interop threads : {torch.get_num_interop_threads()}")
    print(f"MKLDNN              : {torch.backends.mkldnn.enabled}")
    print(f"Input               : {INPUT_SIZE}")

    if torch.cuda.is_available():
        print(
            f"GPU                 : "
            f"{torch.cuda.get_device_name(0)}"
        )
    else:
        print("GPU                 : N/A")

    print(
        f"GPU warm-up / runs  : "
        f"{GPU_WARMUP} / {GPU_RUNS}"
    )

    print(
        f"CPU warm-up / runs  : "
        f"{CPU_WARMUP} / {CPU_RUNS}"
    )

    print(f"GPU blocks          : {GPU_BLOCKS}")
    print(f"CPU blocks          : {CPU_BLOCKS}")

    print(
        "Mode                : "
        "batch=1, FP32, inference_mode(), eager"
    )

    print("=" * 72)


# ============================================================
# Main benchmark
# ============================================================

def run():

    print_environment()

    results = []

    for group, label, model_factory in MODEL_CONFIGS:

        print()
        print("-" * 72)
        print(
            f"🧪 組 {group}：{label}"
        )

        # ----------------------------------------------------
        # MACs / Params
        # ----------------------------------------------------

        mac_model = build_model(
            group,
            model_factory,
        )

        params = count_params(mac_model)

        macs_text, macs_raw = calculate_macs(
            mac_model
        )

        print(
            f"   Params       : "
            f"{params:,}"
        )

        print(
            f"   MACs         : "
            f"{macs_text} "
            f"[input=600×400]"
        )

        del mac_model

        # ----------------------------------------------------
        # GPU
        # ----------------------------------------------------

        gpu_ms = np.nan
        gpu_std = np.nan
        gpu_fps = np.nan

        if torch.cuda.is_available():

            gpu_model = build_model(
                group,
                model_factory,
            )

            (
                gpu_ms,
                gpu_std,
                gpu_fps,
                gpu_blocks,
            ) = measure_gpu(
                gpu_model
            )

            print(
                f"   GPU Runtime  : "
                f"{gpu_ms:.3f} ± "
                f"{gpu_std:.3f} ms "
                f"({gpu_fps:.2f} FPS)"
            )

            print(
                "   GPU blocks   : "
                + ", ".join(
                    f"{x:.3f}"
                    for x in gpu_blocks
                )
            )

            del gpu_model
            torch.cuda.empty_cache()

        # ----------------------------------------------------
        # CPU
        # ----------------------------------------------------

        cpu_model = build_model(
            group,
            model_factory,
        )

        (
            cpu_ms,
            cpu_std,
            cpu_fps,
            cpu_blocks,
        ) = measure_cpu(
            cpu_model
        )

        print(
            f"   CPU Runtime  : "
            f"{cpu_ms:.3f} ± "
            f"{cpu_std:.3f} ms "
            f"({cpu_fps:.2f} FPS)"
        )

        print(
            "   CPU blocks   : "
            + ", ".join(
                f"{x:.3f}"
                for x in cpu_blocks
            )
        )

        del cpu_model

        results.append(
            {
                "Group": group,
                "Architecture": label,
                "Params": params,
                "MACs_raw": macs_raw,
                "MACs": macs_text,
                "GPU_ms_mean": (
                    round(gpu_ms, 4)
                    if np.isfinite(gpu_ms)
                    else np.nan
                ),
                "GPU_ms_std": (
                    round(gpu_std, 4)
                    if np.isfinite(gpu_std)
                    else np.nan
                ),
                "CPU_ms_mean": round(
                    cpu_ms,
                    4,
                ),
                "CPU_ms_std": round(
                    cpu_std,
                    4,
                ),
            }
        )

    # ========================================================
    # Final table
    # ========================================================

    print()
    print("=" * 72)
    print("📊 整合效率指標表")
    print("=" * 72)

    df = pd.DataFrame(results)

    print(
        df.to_string(
            index=False
        )
    )

    output_dir = PROJECT_ROOT / "data"
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_dir
        / "benchmark_efficiency_0910.csv"
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )

    print()
    print(
        f"💾 CSV 儲存至：{output_path}"
    )


if __name__ == "__main__":
    run()