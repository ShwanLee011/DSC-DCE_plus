from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn


# ============================================================
# 基本設定
# ============================================================

INPUT_SIZE = (1, 3, 600, 400)

CPU_WARMUP = 10
CPU_RUNS = 50
CPU_BLOCKS = 5

GPU_WARMUP = 100
GPU_RUNS = 500
GPU_BLOCKS = 5


# ============================================================
# Project path
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent


# A 組權重：請確認這就是你正式使用的 Epoch 105
A_WEIGHTS = (
    PROJECT_ROOT
    / "snapshot_ablation_20260602_151245_A_noHE"
    / "Epoch105.pth"
)

# Zero-DCE 官方公開權重
DCE_MODEL_PATH = PROJECT_ROOT / "DCE" / "model.py"
DCE_WEIGHTS = PROJECT_ROOT / "DCE" / "Epoch99.pth"


# ============================================================
# Dynamic import
# ============================================================

def dynamic_import(module_name: str, file_path: Path):
    if not file_path.exists():
        raise FileNotFoundError(f"找不到：{file_path}")

    spec = importlib.util.spec_from_file_location(
        module_name,
        str(file_path),
    )

    if spec is None or spec.loader is None:
        raise ImportError(f"無法建立 module spec：{file_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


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


def load_state_dict(model: nn.Module, weight_path: Path, label: str):
    if not weight_path.exists():
        raise FileNotFoundError(
            f"{label} 權重不存在：{weight_path}"
        )

    state = safe_torch_load(weight_path)

    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    model.load_state_dict(state, strict=True)

    print(f"   ✅ {label} 權重：{weight_path}")


# ============================================================
# Model loading
# ============================================================

def load_group_A():
    """
    與原 benchmark_efficiency.py 相同：
    model_ablation.enhance_net_A()
    """

    import model_ablation

    net = model_ablation.enhance_net_A()
    load_state_dict(net, A_WEIGHTS, "Group A")
    return net


def load_zero_dce():
    """
    與 benchmark_methods_efficiency.py 相同：
    DCE/model.py
    enhance_net_nopool(scale_factor=1)
    """

    module = dynamic_import(
        "debug_zero_dce_model",
        DCE_MODEL_PATH,
    )

    if hasattr(module, "enhance_net_nopool"):
        try:
            net = module.enhance_net_nopool(scale_factor=1)
        except TypeError:
            net = module.enhance_net_nopool()

    elif hasattr(module, "enhance_net_nosci"):
        net = module.enhance_net_nosci()

    else:
        raise AttributeError(
            f"{DCE_MODEL_PATH} 找不到已知網路類別"
        )

    load_state_dict(net, DCE_WEIGHTS, "Zero-DCE")
    return net


# ============================================================
# Adapter
# ============================================================

class TupleOutputAdapter(nn.Module):
    """
    統一只取 enhancement image。
    注意：self.model(x) 仍會完整執行原始 forward。
    """

    def __init__(self, model: nn.Module, output_index: int):
        super().__init__()
        self.model = model
        self.output_index = output_index

    def forward(self, x):
        out = self.model(x)

        if isinstance(out, (tuple, list)):
            out = out[self.output_index]

        return torch.clamp(out, 0.0, 1.0)


# ============================================================
# Utilities
# ============================================================

def count_params(model: nn.Module):
    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


def split_runs(total_runs: int, blocks: int):
    base, remainder = divmod(total_runs, blocks)

    return [
        base + (1 if i < remainder else 0)
        for i in range(blocks)
    ]


# ============================================================
# Environment
# ============================================================

def print_environment():
    print("=" * 72)
    print("🧪 Group A vs Zero-DCE CPU/GPU 診斷 Benchmark")
    print("=" * 72)

    print(f"PyTorch            : {torch.__version__}")
    print(f"CPU threads        : {torch.get_num_threads()}")
    print(
        f"CPU interop threads: "
        f"{torch.get_num_interop_threads()}"
    )
    print(
        f"MKLDNN             : "
        f"{torch.backends.mkldnn.enabled}"
    )

    print(f"Input              : {INPUT_SIZE}")
    print(f"CPU warm-up        : {CPU_WARMUP}")
    print(f"CPU runs           : {CPU_RUNS}")
    print(f"CPU blocks         : {CPU_BLOCKS}")
    print(f"GPU warm-up        : {GPU_WARMUP}")
    print(f"GPU runs           : {GPU_RUNS}")
    print(f"GPU blocks         : {GPU_BLOCKS}")

    if torch.cuda.is_available():
        print(
            f"GPU                : "
            f"{torch.cuda.get_device_name(0)}"
        )
    else:
        print("GPU                : N/A")

    print("=" * 72)


# ============================================================
# CPU benchmark
# ============================================================

def benchmark_cpu(model: nn.Module):
    model = model.cpu().eval()

    dummy = torch.randn(*INPUT_SIZE)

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

            elapsed = time.perf_counter() - start

            block_ms.append(
                elapsed * 1000.0 / runs
            )

    mean_ms = sum(block_ms) / len(block_ms)

    variance = sum(
        (x - mean_ms) ** 2
        for x in block_ms
    ) / (len(block_ms) - 1)

    std_ms = variance ** 0.5

    fps = 1000.0 / mean_ms

    return {
        "mean_ms": mean_ms,
        "std_ms": std_ms,
        "fps": fps,
        "blocks": block_ms,
    }


# ============================================================
# GPU benchmark
# ============================================================

def benchmark_gpu(model: nn.Module):
    device = torch.device("cuda")

    model = model.to(device).eval()

    dummy = torch.randn(
        *INPUT_SIZE,
        device=device,
    )

    block_ms = []

    with torch.inference_mode():

        # ----------------------------------------------------
        # Warm-up
        # ----------------------------------------------------
        for _ in range(GPU_WARMUP):
            model(dummy)

        torch.cuda.synchronize()

        # ----------------------------------------------------
        # Measurement
        # ----------------------------------------------------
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

    mean_ms = sum(block_ms) / len(block_ms)

    variance = sum(
        (x - mean_ms) ** 2
        for x in block_ms
    ) / (len(block_ms) - 1)

    std_ms = variance ** 0.5

    fps = 1000.0 / mean_ms

    return {
        "mean_ms": mean_ms,
        "std_ms": std_ms,
        "fps": fps,
        "blocks": block_ms,
    }


# ============================================================
# One model
# ============================================================

def benchmark_model(label: str, factory):

    print()
    print("-" * 72)
    print(f"🧪 {label}")

    # --------------------------------------------------------
    # 建立模型
    # --------------------------------------------------------
    model = factory()

    model.eval()

    print(
        f"   Params : "
        f"{count_params(model):,}"
    )

    # --------------------------------------------------------
    # CPU
    # --------------------------------------------------------
    cpu_result = benchmark_cpu(model)

    print(
        f"   CPU    : "
        f"{cpu_result['mean_ms']:.3f} ± "
        f"{cpu_result['std_ms']:.3f} ms "
        f"({cpu_result['fps']:.2f} FPS)"
    )

    print(
        "   CPU blocks:",
        ", ".join(
            f"{x:.3f}"
            for x in cpu_result["blocks"]
        )
    )

    del model

    # --------------------------------------------------------
    # GPU
    # --------------------------------------------------------
    gpu_result = None

    if torch.cuda.is_available():

        model = factory()

        model.eval()

        gpu_result = benchmark_gpu(model)

        print(
            f"   GPU    : "
            f"{gpu_result['mean_ms']:.3f} ± "
            f"{gpu_result['std_ms']:.3f} ms "
            f"({gpu_result['fps']:.2f} FPS)"
        )

        print(
            "   GPU blocks:",
            ", ".join(
                f"{x:.3f}"
                for x in gpu_result["blocks"]
            )
        )

        del model
        torch.cuda.empty_cache()

    return cpu_result, gpu_result


# ============================================================
# Main
# ============================================================

def main():

    print_environment()

    A_cpu, A_gpu = benchmark_model(
        "Group A：Pure Conv (no HE)",
        load_group_A,
    )

    DCE_cpu, DCE_gpu = benchmark_model(
        "Zero-DCE",
        load_zero_dce,
    )

    print()
    print("=" * 72)
    print("📊 最終比較")
    print("=" * 72)

    print(
        f"{'Model':<20}"
        f"{'CPU ms':>15}"
        f"{'CPU FPS':>12}"
        f"{'GPU ms':>15}"
        f"{'GPU FPS':>12}"
    )

    print("-" * 72)

    def format_row(
        label,
        cpu_result,
        gpu_result,
    ):

        cpu_ms = (
            f"{cpu_result['mean_ms']:.3f} ± "
            f"{cpu_result['std_ms']:.3f}"
        )

        cpu_fps = f"{cpu_result['fps']:.2f}"

        if gpu_result is not None:
            gpu_ms = (
                f"{gpu_result['mean_ms']:.3f} ± "
                f"{gpu_result['std_ms']:.3f}"
            )
            gpu_fps = f"{gpu_result['fps']:.2f}"
        else:
            gpu_ms = "N/A"
            gpu_fps = "N/A"

        print(
            f"{label:<20}"
            f"{cpu_ms:>15}"
            f"{cpu_fps:>12}"
            f"{gpu_ms:>15}"
            f"{gpu_fps:>12}"
        )

    format_row(
        "Group A",
        A_cpu,
        A_gpu,
    )

    format_row(
        "Zero-DCE",
        DCE_cpu,
        DCE_gpu,
    )

    print()

    ratio = (
        DCE_cpu["mean_ms"]
        / A_cpu["mean_ms"]
    )

    print(
        f"Zero-DCE / Group A CPU latency ratio"
        f" = {ratio:.2f}×"
    )

    print("=" * 72)


if __name__ == "__main__":
    main()