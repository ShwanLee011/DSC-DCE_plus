"""
debug_cpu_order.py
============================================================
診斷 Group A 與 D 組 / Zero-DCE CPU latency 異常。

目的
----
檢查 CPU inference latency 是否受到：
1. 模型執行順序
2. CPU backend / thread state
3. 第一次執行的額外 overhead

影響。

所有模型：
    batch = 1
    FP32
    torch.inference_mode()
    input = 1 x 3 x 600 x 400

CPU：
    warm-up = 10
    measurement = 50
    blocks = 5

每一次 benchmark 都重新建立模型並載入 checkpoint。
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


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent


# ============================================================
# Checkpoints
# ============================================================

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


DCE_MODEL_PATH = PROJECT_ROOT / "DCE" / "model.py"
DCE_WEIGHTS = PROJECT_ROOT / "DCE" / "Epoch99.pth"


# ============================================================
# Utilities
# ============================================================

def dynamic_import(module_name: str, file_path: Path):
    if not file_path.exists():
        raise FileNotFoundError(file_path)

    spec = importlib.util.spec_from_file_location(
        module_name,
        str(file_path),
    )

    if spec is None or spec.loader is None:
        raise ImportError(
            f"無法建立 module spec：{file_path}"
        )

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    return module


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
            f"{label} checkpoint 不存在：{path}"
        )

    state = safe_torch_load(path)

    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    cleaned = {}

    if isinstance(state, dict):
        for key, value in state.items():
            if key.startswith("module."):
                key = key[len("module."):]
            cleaned[key] = value

        state = cleaned

    model.load_state_dict(state, strict=True)

    print(f"      ✅ {label}: {path}")


def count_params(model: nn.Module):
    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


def split_runs(total_runs: int, blocks: int):
    base, remainder = divmod(
        total_runs,
        blocks,
    )

    return [
        base + (1 if i < remainder else 0)
        for i in range(blocks)
    ]


# ============================================================
# Model factories
# ============================================================

def build_A():
    import model_ablation

    model = model_ablation.enhance_net_A()

    load_checkpoint(
        model,
        A_WEIGHTS,
        "Group A",
    )

    return model


def build_D():
    import model_ablation

    model = model_ablation.enhance_net_D()

    load_checkpoint(
        model,
        D_WEIGHTS,
        "Group D",
    )

    return model


def build_DCE():
    module = dynamic_import(
        "debug_order_dce_model",
        DCE_MODEL_PATH,
    )

    if hasattr(module, "enhance_net_nopool"):
        try:
            model = module.enhance_net_nopool(
                scale_factor=1
            )
        except TypeError:
            model = module.enhance_net_nopool()

    elif hasattr(module, "enhance_net_nosci"):
        model = module.enhance_net_nosci()

    else:
        raise AttributeError(
            "Zero-DCE model.py 找不到已知網路類別"
        )

    load_checkpoint(
        model,
        DCE_WEIGHTS,
        "Zero-DCE",
    )

    return model


# ============================================================
# CPU benchmark
# ============================================================

def benchmark_cpu(
    model: nn.Module,
    label: str,
    experiment_id: str,
):

    model = model.cpu().eval()

    dummy = torch.randn(*INPUT_SIZE)

    block_ms = []

    with torch.inference_mode():

        # --------------------------------------------
        # Warm-up
        # --------------------------------------------

        for _ in range(CPU_WARMUP):
            model(dummy)

        # --------------------------------------------
        # Measurement
        # --------------------------------------------

        for block_id, runs in enumerate(
            split_runs(
                CPU_RUNS,
                CPU_BLOCKS,
            ),
            start=1,
        ):

            start = time.perf_counter()

            for _ in range(runs):
                model(dummy)

            elapsed = (
                time.perf_counter() - start
            )

            avg_ms = (
                elapsed * 1000.0 / runs
            )

            block_ms.append(avg_ms)

            print(
                f"      Block {block_id}: "
                f"{avg_ms:.3f} ms"
            )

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
        "Experiment": experiment_id,
        "Model": label,
        "Params": count_params(model),
        "Mean_ms": mean_ms,
        "Std_ms": std_ms,
        "FPS": fps,
        "Block1_ms": block_ms[0],
        "Block2_ms": block_ms[1],
        "Block3_ms": block_ms[2],
        "Block4_ms": block_ms[3],
        "Block5_ms": block_ms[4],
    }


# ============================================================
# One experiment
# ============================================================

def run_sequence(
    experiment_id: str,
    sequence,
    factories,
):

    print()
    print("=" * 72)
    print(
        f"Experiment {experiment_id}: "
        + " → ".join(sequence)
    )
    print("=" * 72)

    results = []

    for position, model_name in enumerate(
        sequence,
        start=1,
    ):

        print()
        print(
            f"[{position}/{len(sequence)}] "
            f"{model_name}"
        )

        model = factories[model_name]()

        result = benchmark_cpu(
            model,
            model_name,
            experiment_id,
        )

        result["Order"] = position

        results.append(result)

        print(
            f"      Mean : "
            f"{result['Mean_ms']:.3f} ms"
        )

        print(
            f"      Std  : "
            f"{result['Std_ms']:.3f} ms"
        )

        print(
            f"      FPS  : "
            f"{result['FPS']:.3f}"
        )

        del model

    return results


# ============================================================
# Environment
# ============================================================

def print_environment():

    print("=" * 72)
    print("🔬 CPU latency execution-order diagnostic")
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
        "FP32 + inference_mode + eager"
    )

    print("=" * 72)


# ============================================================
# Main
# ============================================================

def main():

    print_environment()

    factories = {
        "A": build_A,
        "D": build_D,
        "DCE": build_DCE,
    }

    # --------------------------------------------------------
    # 每一個 experiment 都在同一個 process 中完成。
    #
    # E1: A → D
    # E2: D → A
    #
    # E3: A → A → D
    # E4: D → D → A
    #
    # 這些設計可以檢查「第一次執行」與
    # 「模型執行順序」是否影響 CPU latency。
    # --------------------------------------------------------

    experiments = {
        "E1": ["A", "D"],
        "E2": ["D", "A"],
        "E3": ["A", "A", "D"],
        "E4": ["D", "D", "A"],
    }

    all_results = []

    for experiment_id, sequence in experiments.items():

        results = run_sequence(
            experiment_id,
            sequence,
            factories,
        )

        all_results.extend(results)

    # --------------------------------------------------------
    # Save CSV
    # --------------------------------------------------------

    df = pd.DataFrame(all_results)

    output_path = (
        PROJECT_ROOT
        / "data"
        / "debug_cpu_execution_order.csv"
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

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print()
    print("=" * 72)
    print("📊 Summary")
    print("=" * 72)

    summary_columns = [
        "Experiment",
        "Order",
        "Model",
        "Mean_ms",
        "Std_ms",
        "FPS",
    ]

    print(
        df[summary_columns].to_string(
            index=False
        )
    )

    print()
    print(
        f"💾 CSV: {output_path}"
    )

    print("=" * 72)


if __name__ == "__main__":
    main()