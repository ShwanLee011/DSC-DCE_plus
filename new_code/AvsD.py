"""
debug_weight_swap.py
============================================================
診斷 Group A / Group D 的 CPU latency 差異。

A 與 D：
- 架構完全相同
- forward 完全相同
- Params 相同
- MACs 相同

本實驗只交換 Epoch105 checkpoint：

1. A architecture + A weights
2. A architecture + D weights
3. D architecture + A weights
4. D architecture + D weights

目的：
檢查 CPU latency 差異是否主要跟 checkpoint 權重內容有關。

Benchmark:
    Input        = 1 x 3 x 600 x 400
    batch size   = 1
    FP32
    inference_mode()
    eager mode

CPU:
    warm-up     = 10
    runs        = 50
    blocks      = 5
"""

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


# ============================================================
# Basic settings
# ============================================================

INPUT_SIZE = (1, 3, 600, 400)

CPU_WARMUP = 10
CPU_RUNS = 50
CPU_BLOCKS = 5


# ============================================================
# Paths
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent


# 注意：這些是你實際的資料夾名稱，底線不可拆開
A_WEIGHTS = (
    PROJECT_ROOT
    / "snapshot_ablation_20260602_151245_A_noHE"
    / "Epoch105.pth"
)

D_WEIGHTS = (
    PROJECT_ROOT
    / "snapshot_ablation_20260602_202202_D_HE"
    / "Epoch105.pth"
)


# ============================================================
# Utilities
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
    path: Path,
    label: str,
):
    if not path.exists():
        raise FileNotFoundError(
            f"{label} checkpoint 不存在：\n{path}"
        )

    state = safe_torch_load(path)

    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    if isinstance(state, dict):
        cleaned_state = {}

        for key, value in state.items():
            if key.startswith("module."):
                key = key[len("module."):]
            cleaned_state[key] = value

        state = cleaned_state

    model.load_state_dict(state, strict=True)

    print(f"   ✅ 權重：{label}")
    print(f"      {path}")


def split_runs(total_runs: int, blocks: int):
    base, remainder = divmod(
        total_runs,
        blocks,
    )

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
# Model factories
# ============================================================

def build_A(weight_path: Path, weight_label: str):

    import model_ablation

    model = model_ablation.enhance_net_A()

    load_checkpoint(
        model,
        weight_path,
        weight_label,
    )

    model.eval()

    return model


def build_D(weight_path: Path, weight_label: str):

    import model_ablation

    model = model_ablation.enhance_net_D()

    load_checkpoint(
        model,
        weight_path,
        weight_label,
    )

    model.eval()

    return model


# ============================================================
# CPU benchmark
# ============================================================

def benchmark_cpu(model: nn.Module):

    model = model.cpu().eval()

    dummy = torch.randn(
        *INPUT_SIZE
    )

    block_ms = []

    with torch.inference_mode():

        # ----------------------------------------------------
        # Warm-up
        # ----------------------------------------------------

        for _ in range(CPU_WARMUP):
            model(dummy)

        # ----------------------------------------------------
        # Measurement
        # ----------------------------------------------------

        for runs in split_runs(
            CPU_RUNS,
            CPU_BLOCKS,
        ):

            start = time.perf_counter()

            for _ in range(runs):
                model(dummy)

            elapsed = (
                time.perf_counter()
                - start
            )

            avg_ms = (
                elapsed
                * 1000.0
                / runs
            )

            block_ms.append(avg_ms)

    mean_ms = float(
        np.mean(block_ms)
    )

    std_ms = float(
        np.std(
            block_ms,
            ddof=1,
        )
    )

    fps = 1000.0 / mean_ms

    return {
        "mean_ms": mean_ms,
        "std_ms": std_ms,
        "fps": fps,
        "blocks": block_ms,
    }


# ============================================================
# One swapped configuration
# ============================================================

def run_case(
    case_name: str,
    architecture: str,
    weight_path: Path,
    weight_label: str,
):
    print()
    print("-" * 72)

    print(
        f"🧪 {case_name}"
    )

    print(
        f"   Architecture : {architecture}"
    )

    print(
        f"   Weight       : {weight_label}"
    )

    # --------------------------------------------------------
    # Build model
    # --------------------------------------------------------

    if architecture == "A":
        model = build_A(
            weight_path,
            weight_label,
        )

    elif architecture == "D":
        model = build_D(
            weight_path,
            weight_label,
        )

    else:
        raise ValueError(
            f"未知 architecture：{architecture}"
        )

    # --------------------------------------------------------
    # Basic verification
    # --------------------------------------------------------

    print(
        f"   Params       : "
        f"{count_params(model):,}"
    )

    # --------------------------------------------------------
    # CPU benchmark
    # --------------------------------------------------------

    result = benchmark_cpu(model)

    print(
        f"   CPU Runtime  : "
        f"{result['mean_ms']:.3f} ± "
        f"{result['std_ms']:.3f} ms "
        f"({result['fps']:.3f} FPS)"
    )

    print(
        "   CPU blocks   : "
        + ", ".join(
            f"{x:.3f}"
            for x in result["blocks"]
        )
    )

    del model

    return {
        "Case": case_name,
        "Architecture": architecture,
        "Weight": weight_label,
        "Mean_ms": result["mean_ms"],
        "Std_ms": result["std_ms"],
        "FPS": result["fps"],
        "Block1_ms": result["blocks"][0],
        "Block2_ms": result["blocks"][1],
        "Block3_ms": result["blocks"][2],
        "Block4_ms": result["blocks"][3],
        "Block5_ms": result["blocks"][4],
    }


# ============================================================
# Environment
# ============================================================

def print_environment():

    print("=" * 72)
    print("🔬 A / D Weight-Swap CPU Diagnostic")
    print("=" * 72)

    print(
        f"PyTorch             : "
        f"{torch.__version__}"
    )

    print(
        f"CPU threads         : "
        f"{torch.get_num_threads()}"
    )

    print(
        f"CPU interop threads : "
        f"{torch.get_num_interop_threads()}"
    )

    print(
        f"MKLDNN              : "
        f"{torch.backends.mkldnn.enabled}"
    )

    print(
        f"Input               : "
        f"{INPUT_SIZE}"
    )

    print(
        f"Warm-up             : "
        f"{CPU_WARMUP}"
    )

    print(
        f"Runs                : "
        f"{CPU_RUNS}"
    )

    print(
        f"Blocks              : "
        f"{CPU_BLOCKS}"
    )

    print(
        "Mode                : "
        "FP32 + inference_mode() + eager"
    )

    print("=" * 72)


# ============================================================
# Main
# ============================================================

def main():

    print_environment()

    # --------------------------------------------------------
    # 4 combinations
    # --------------------------------------------------------

    cases = [
        (
            "A + A weights",
            "A",
            A_WEIGHTS,
            "A Epoch105",
        ),
        (
            "A + D weights",
            "A",
            D_WEIGHTS,
            "D Epoch105",
        ),
        (
            "D + A weights",
            "D",
            A_WEIGHTS,
            "A Epoch105",
        ),
        (
            "D + D weights",
            "D",
            D_WEIGHTS,
            "D Epoch105",
        ),
    ]

    results = []

    for (
        case_name,
        architecture,
        weight_path,
        weight_label,
    ) in cases:

        results.append(
            run_case(
                case_name,
                architecture,
                weight_path,
                weight_label,
            )
        )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    df = pd.DataFrame(results)

    print()
    print("=" * 72)
    print("📊 Weight-Swap Summary")
    print("=" * 72)

    print(
        df[
            [
                "Case",
                "Architecture",
                "Weight",
                "Mean_ms",
                "Std_ms",
                "FPS",
            ]
        ].to_string(index=False)
    )

    # --------------------------------------------------------
    # Interpretation helpers
    # --------------------------------------------------------

    lookup = {
        row["Case"]: row
        for _, row in df.iterrows()
    }

    aa = lookup["A + A weights"]["Mean_ms"]
    ad = lookup["A + D weights"]["Mean_ms"]
    da = lookup["D + A weights"]["Mean_ms"]
    dd = lookup["D + D weights"]["Mean_ms"]

    print()
    print("=" * 72)
    print("🔎 Key comparisons")
    print("=" * 72)

    print(
        f"A architecture: "
        f"A weights = {aa:.3f} ms, "
        f"D weights = {ad:.3f} ms"
    )

    print(
        f"D architecture: "
        f"A weights = {da:.3f} ms, "
        f"D weights = {dd:.3f} ms"
    )

    print()

    print(
        f"Weight effect on A architecture: "
        f"A→D = {ad / aa:.3f}×"
    )

    print(
        f"Weight effect on D architecture: "
        f"A→D = {dd / da:.3f}×"
    )

    print()

    print(
        f"Architecture effect with A weights: "
        f"A→D = {da / aa:.3f}×"
    )

    print(
        f"Architecture effect with D weights: "
        f"A→D = {dd / ad:.3f}×"
    )

    # --------------------------------------------------------
    # Save CSV
    # --------------------------------------------------------

    output_path = (
        PROJECT_ROOT
        / "data"
        / "debug_weight_swap.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )

    print()
    print(
        f"💾 CSV：{output_path}"
    )

    print("=" * 72)


if __name__ == "__main__":
    main()