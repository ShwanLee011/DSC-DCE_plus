"""
benchmark_methods_efficiency.py
================================
在同一台電腦、相同 PyTorch 執行模式與相同輸入尺寸下，比較：

  * Zero-DCE
  * Zero-DCE++
  * SCI（只量測官方測試階段使用的 EnhanceNetwork）
  * DSC-DCE+（本研究）

量測範圍
--------
1. 可訓練參數量
2. MACs（THOP，輸入 1x3x600x400）
3. GPU inference-only latency / FPS（輸入 1x3x600x400）
4. CPU inference-only latency / FPS（輸入 1x3x600x400）

不包含讀圖、影像解碼、CPU→GPU 傳輸、存檔與品質指標計算。
所有方法均使用 batch size 1、FP32、PyTorch inference mode。

CPU 量測啟用 torch.set_flush_denormal(True)，
以降低次正規浮點數（denormal）對延遲量測可能造成之影響。

DSC-DCE+ 權重固定設定
---------------------
本研究正式跨方法效率比較固定使用：

    snapshot_ablation_20260602_210231_E_HE/Epoch105.pth

亦即 A~E 消融實驗中的 E 組 Epoch 105。

預期資料夾
----------
My_Master_Project/
  DCE/model.py, Epoch99.pth
  DCE2plus/model.py, Epoch99.pth
  SCI/CVPR/model_sci.py（或 model.py）
  SCI/CVPR/loss_sci.py（或 loss.py）
  SCI/CVPR/weights/medium.pt
  new_code/model.py
  snapshot_ablation_20260602_210231_E_HE/Epoch105.pth
"""

from __future__ import annotations

import argparse
import importlib.util
import platform
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


# ------------------------------------------------------------
# CPU denormal setting
# ------------------------------------------------------------

# 降低 CPU 次正規浮點數（denormal）對推論延遲的影響
torch.set_flush_denormal(True)


# ------------------------------------------------------------
# THOP
# ------------------------------------------------------------

try:
    from thop import clever_format, profile

    HAS_THOP = True
except ImportError:
    HAS_THOP = False


# ------------------------------------------------------------
# Benchmark settings
# ------------------------------------------------------------

MACS_INPUT = (1, 3, 600, 400)
RUNTIME_INPUT = (1, 3, 600, 400)

GPU_WARMUP = 100
GPU_RUNS = 500
GPU_BLOCKS = 5

CPU_WARMUP = 10
CPU_RUNS = 50
CPU_BLOCKS = 5


# ------------------------------------------------------------
# DSC-DCE+ fixed checkpoint
# ------------------------------------------------------------

# 正式跨方法效率比較固定使用 E 組 Epoch 105
OURS_WEIGHTS = Path(
    "snapshot_ablation_20260602_210231_E_HE/Epoch105.pth"
)


# ------------------------------------------------------------
# Utility functions
# ------------------------------------------------------------

def dynamic_import(module_name: str, file_path: Path):
    """以獨立名稱載入外部 model.py，避免不同專案的 model 模組互相覆蓋。"""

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


def find_first(paths):
    return next(
        (p for p in paths if p.exists()),
        None,
    )


def safe_torch_load(
    path: Path,
    device: torch.device,
):
    """兼容較新與較舊 PyTorch 的權重載入方式。"""

    try:
        return torch.load(
            str(path),
            map_location=device,
            weights_only=True,
        )

    except TypeError:
        return torch.load(
            str(path),
            map_location=device,
        )


def load_state_dict_if_present(
    model: nn.Module,
    path: Optional[Path],
    label: str,
):
    if path is None:
        print(
            f"   ⚠️  {label} 未指定權重；"
            f"延遲與 MACs 仍可量測"
        )
        return False

    if not path.exists():
        print(
            f"   ❌ {label} 權重不存在：{path}"
        )
        return False

    state = safe_torch_load(
        path,
        torch.device("cpu"),
    )

    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    model.load_state_dict(
        state,
        strict=True,
    )

    print(
        f"   ✅ 權重：{path}"
    )

    return True


# ------------------------------------------------------------
# Output adapters
# ------------------------------------------------------------

class TupleOutputAdapter(nn.Module):
    """將各 DCE 模型的輸出統一成增強影像 tensor。"""

    def __init__(
        self,
        model: nn.Module,
        output_index: int,
    ):
        super().__init__()

        self.model = model
        self.output_index = output_index

    def forward(self, x):
        out = self.model(x)

        if isinstance(out, (tuple, list)):
            out = out[self.output_index]

        return torch.clamp(
            out,
            0.0,
            1.0,
        )


class SCIInferenceAdapter(nn.Module):
    """
    SCI 正式測試路徑：

    只使用 EnhanceNetwork 估計 illumination，
    再依官方 Finetunemodel.forward 計算 input / illumination。
    """

    def __init__(
        self,
        enhance: nn.Module,
    ):
        super().__init__()

        self.enhance = enhance

    def forward(self, x):
        illumination = self.enhance(x)

        enhanced = x / illumination

        return torch.clamp(
            enhanced,
            0.0,
            1.0,
        )


# ------------------------------------------------------------
# SCI import
# ------------------------------------------------------------

def import_sci_module(
    model_path: Path,
):
    """
    載入目前專案中已重新命名的 SCI model_sci.py / loss_sci.py。

    SCI 原始程式常使用：

        from loss import LossFunction

    但本研究 new_code 也可能有 loss.py，
    因此載入 SCI 時暫時將 SCI 的 loss_sci.py / loss.py
    綁定為 loss。
    """

    sci_dir = model_path.parent.resolve()

    local_loss_path = find_first(
        [
            sci_dir / "loss_sci.py",
            sci_dir / "loss.py",
        ]
    )

    saved_modules = {
        name: sys.modules.get(name)
        for name in ("loss", "loss_sci")
    }

    local_dir = str(sci_dir)

    sys.path.insert(
        0,
        local_dir,
    )

    try:
        if local_loss_path is not None:

            local_loss = dynamic_import(
                "benchmark_sci_loss",
                local_loss_path,
            )

            sys.modules["loss"] = local_loss
            sys.modules["loss_sci"] = local_loss

        return dynamic_import(
            "benchmark_sci_model",
            model_path,
        )

    finally:

        if (
            sys.path
            and sys.path[0] == local_dir
        ):
            sys.path.pop(0)

        for name, previous in saved_modules.items():

            if previous is None:
                sys.modules.pop(
                    name,
                    None,
                )

            else:
                sys.modules[name] = previous


# ------------------------------------------------------------
# Model loaders
# ------------------------------------------------------------

def load_dce(
    project_root: Path,
    folder: str,
    output_index: int,
):
    model_path = (
        project_root
        / folder
        / "model.py"
    )

    weights_path = (
        project_root
        / folder
        / "Epoch99.pth"
    )

    if not model_path.exists():
        raise FileNotFoundError(
            f"找不到 {model_path}"
        )

    module = dynamic_import(
        f"benchmark_{folder}_model",
        model_path,
    )

    if hasattr(
        module,
        "enhance_net_nopool",
    ):

        try:
            net = module.enhance_net_nopool(
                scale_factor=1
            )

        except TypeError:
            net = module.enhance_net_nopool()

    elif hasattr(
        module,
        "enhance_net_nosci",
    ):

        net = module.enhance_net_nosci()

    else:
        raise AttributeError(
            f"{model_path} 找不到已知網路類別"
        )

    load_state_dict_if_present(
        net,
        weights_path,
        folder,
    )

    return TupleOutputAdapter(
        net,
        output_index,
    )


def load_sci(
    project_root: Path,
):
    sci_dir = (
        project_root
        / "SCI"
        / "CVPR"
    )

    model_path = find_first(
        [
            sci_dir / "model_sci.py",
            sci_dir / "model.py",
        ]
    )

    if model_path is None:
        raise FileNotFoundError(
            f"找不到 {sci_dir / 'model_sci.py'} 或 "
            f"{sci_dir / 'model.py'}"
        )

    weights_path = find_first(
        [
            sci_dir / "weights" / "medium.pt",
            sci_dir / "weights" / "easy.pt",
            sci_dir / "weights" / "difficult.pt",
        ]
    )

    module = import_sci_module(
        model_path
    )

    if not hasattr(
        module,
        "EnhanceNetwork",
    ):
        raise AttributeError(
            f"{model_path} 找不到 EnhanceNetwork"
        )

    enhance = module.EnhanceNetwork(
        layers=1,
        channels=3,
    )

    if weights_path is not None:

        state = safe_torch_load(
            weights_path,
            torch.device("cpu"),
        )

        if (
            isinstance(state, dict)
            and "state_dict" in state
        ):
            state = state["state_dict"]

        enhance_state = {}

        for key, value in state.items():

            # 官方 checkpoint：
            # enhance.xxx
            if key.startswith("enhance."):

                enhance_state[
                    key[len("enhance."):]
                ] = value

            # DataParallel：
            # module.enhance.xxx
            elif key.startswith(
                "module.enhance."
            ):

                enhance_state[
                    key[len("module.enhance."):]
                ] = value

        if not enhance_state:

            # 兼容直接儲存 EnhanceNetwork.state_dict()
            enhance_state = {
                (
                    key[len("module."):]
                    if key.startswith("module.")
                    else key
                ): value
                for key, value in state.items()
            }

        enhance.load_state_dict(
            enhance_state,
            strict=True,
        )

        print(
            f"   ✅ SCI 權重：{weights_path}"
        )

    else:

        print(
            "   ⚠️  SCI 未載入公開權重；"
            "延遲與 MACs 仍可量測"
        )

    # 只保留官方測試階段使用的
    # 單一 illumination estimation module
    return SCIInferenceAdapter(
        enhance
    )


def load_ours(
    project_root: Path,
    script_dir: Path,
):
    """
    載入 DSC-DCE+ 正式跨方法比較模型。

    固定使用：
        E 組 Epoch 105
    """

    model_path = find_first(
        [
            script_dir / "model.py",
            project_root / "new_code" / "model.py",
        ]
    )

    if model_path is None:
        raise FileNotFoundError(
            "找不到 new_code/model.py"
        )

    module = dynamic_import(
        "benchmark_ours_model",
        model_path,
    )

    net = module.enhance_net_nosci()

    # --------------------------------------------------------
    # Fixed checkpoint
    # --------------------------------------------------------

    weights_path = OURS_WEIGHTS

    if not weights_path.is_absolute():
        weights_path = (
            project_root
            / weights_path
        )

    load_state_dict_if_present(
        net,
        weights_path,
        "DSC-DCE+",
    )

    return TupleOutputAdapter(
        net,
        output_index=0,
    )


# ------------------------------------------------------------
# Model statistics
# ------------------------------------------------------------

def count_params(
    model: nn.Module,
):
    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


def calculate_macs(
    model: nn.Module,
):
    if not HAS_THOP:
        return "N/A", np.nan

    model = model.cpu().eval()

    dummy = torch.randn(
        *MACS_INPUT
    )

    with torch.inference_mode():

        macs, _ = profile(
            model,
            inputs=(dummy,),
            verbose=False,
        )

    formatted_result = clever_format(
        [macs],
        "%.3f",
    )

    if isinstance(
        formatted_result,
        (list, tuple),
    ):
        formatted = formatted_result[0]

    else:
        formatted = formatted_result

    return (
        formatted,
        float(macs),
    )


# ------------------------------------------------------------
# Timing
# ------------------------------------------------------------

def _split_runs(
    total_runs: int,
    blocks: int,
):
    base, remainder = divmod(
        total_runs,
        blocks,
    )

    return [
        base
        + (
            1
            if i < remainder
            else 0
        )
        for i in range(blocks)
    ]


def measure_gpu(
    model: nn.Module,
    input_size,
):
    device = torch.device(
        "cuda"
    )

    model = model.to(
        device
    ).eval()

    dummy = torch.randn(
        *input_size,
        device=device,
    )

    block_ms = []

    with torch.inference_mode():

        # Warm-up
        for _ in range(
            GPU_WARMUP
        ):
            model(dummy)

        torch.cuda.synchronize()

        # Measurement
        for runs in _split_runs(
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
                start.elapsed_time(end)
                / runs
            )

    mean_ms = float(
        np.mean(block_ms)
    )

    std_ms = (
        float(
            np.std(
                block_ms,
                ddof=1,
            )
        )
        if len(block_ms) > 1
        else 0.0
    )

    return (
        mean_ms,
        std_ms,
        1000.0 / mean_ms,
    )


def measure_cpu(
    model: nn.Module,
    input_size,
):
    model = model.cpu().eval()

    dummy = torch.randn(
        *input_size
    )

    block_ms = []

    with torch.inference_mode():

        # Warm-up
        for _ in range(
            CPU_WARMUP
        ):
            model(dummy)

        # Measurement
        for runs in _split_runs(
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

            block_ms.append(
                elapsed
                * 1000.0
                / runs
            )

    mean_ms = float(
        np.mean(block_ms)
    )

    std_ms = (
        float(
            np.std(
                block_ms,
                ddof=1,
            )
        )
        if len(block_ms) > 1
        else 0.0
    )

    return (
        mean_ms,
        std_ms,
        1000.0 / mean_ms,
    )


# ------------------------------------------------------------
# Environment
# ------------------------------------------------------------

def environment_info():

    cuda_version = (
        torch.version.cuda
        or "N/A"
    )

    cudnn_version = (
        str(
            torch.backends.cudnn.version()
        )
        if torch.backends.cudnn.is_available()
        else "N/A"
    )

    gpu_name = (
        torch.cuda.get_device_name(0)
        if torch.cuda.is_available()
        else "N/A"
    )

    return {
        "Python": platform.python_version(),
        "PyTorch": torch.__version__,
        "CUDA": cuda_version,
        "cuDNN": cudnn_version,
        "GPU": gpu_name,
        "CPU": (
            platform.processor()
            or platform.machine()
        ),
        "Platform": platform.platform(),
    }


# ------------------------------------------------------------
# Benchmark one model
# ------------------------------------------------------------

def benchmark_one(
    label: str,
    factory,
):
    print(
        f"\n{'─' * 72}\n"
        f"🧪 {label}"
    )

    # --------------------------------------------------------
    # Params + MACs
    # --------------------------------------------------------

    macs_model = factory().eval()

    params = count_params(
        macs_model
    )

    macs_text, macs_raw = (
        calculate_macs(
            macs_model
        )
    )

    print(
        f"   Params       : "
        f"{params:,}"
    )

    print(
        f"   MACs         : "
        f"{macs_text} "
        f"[input=600 x 400]"
    )

    del macs_model

    # --------------------------------------------------------
    # GPU
    # --------------------------------------------------------

    if torch.cuda.is_available():

        gpu_model = factory().eval()

        (
            gpu_ms,
            gpu_std,
            gpu_fps,
        ) = measure_gpu(
            gpu_model,
            RUNTIME_INPUT,
        )

        print(
            f"   GPU Runtime  : "
            f"{gpu_ms:.3f} ± "
            f"{gpu_std:.3f} ms "
            f"({gpu_fps:.1f} FPS)"
        )

        del gpu_model

        torch.cuda.empty_cache()

    else:

        gpu_ms = np.nan
        gpu_std = np.nan
        gpu_fps = np.nan

        print(
            "   GPU Runtime  : N/A"
        )

    # --------------------------------------------------------
    # CPU
    # --------------------------------------------------------

    cpu_model = factory().eval()

    (
        cpu_ms,
        cpu_std,
        cpu_fps,
    ) = measure_cpu(
        cpu_model,
        RUNTIME_INPUT,
    )

    print(
        f"   CPU Runtime  : "
        f"{cpu_ms:.3f} ± "
        f"{cpu_std:.3f} ms "
        f"({cpu_fps:.1f} FPS)"
    )

    del cpu_model

    # --------------------------------------------------------
    # Result
    # --------------------------------------------------------

    return {
        "Method": label,

        "Params": params,

        "MACs_raw": macs_raw,

        "MACs": macs_text,

        "GPU_ms_mean": (
            round(
                gpu_ms,
                4,
            )
            if np.isfinite(gpu_ms)
            else np.nan
        ),

        "GPU_ms_std": (
            round(
                gpu_std,
                4,
            )
            if np.isfinite(gpu_std)
            else np.nan
        ),

        "GPU_FPS": (
            round(
                gpu_fps,
                2,
            )
            if np.isfinite(gpu_fps)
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

        "CPU_FPS": round(
            cpu_fps,
            2,
        ),
    }


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--project-root",
        default="",
        help=(
            "My_Master_Project 路徑；"
            "預設為本腳本上一層"
        ),
    )

    parser.add_argument(
        "--output",
        default="benchmark_methods_efficiency_0910.csv",
        help=(
            "輸出 CSV 檔名或路徑"
        ),
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Paths
    # --------------------------------------------------------

    script_dir = (
        Path(__file__).resolve().parent
    )

    project_root = (
        Path(
            args.project_root
        ).resolve()
        if args.project_root
        else script_dir.parent
    )

    ours_weights_path = (
        OURS_WEIGHTS
        if OURS_WEIGHTS.is_absolute()
        else project_root / OURS_WEIGHTS
    )

    # --------------------------------------------------------
    # Header
    # --------------------------------------------------------

    print(
        "=" * 72
    )

    print(
        "⚡ 跨方法同平台效率量測"
    )

    print(
        f"   Project root : "
        f"{project_root}"
    )

    print(
        f"   MACs input   : "
        f"{MACS_INPUT}"
    )

    print(
        f"   Runtime input: "
        f"{RUNTIME_INPUT}"
    )

    print(
        f"   GPU          : "
        f"warm-up {GPU_WARMUP}, "
        f"runs {GPU_RUNS}, "
        f"blocks {GPU_BLOCKS}"
    )

    print(
        f"   CPU          : "
        f"warm-up {CPU_WARMUP}, "
        f"runs {CPU_RUNS}, "
        f"blocks {CPU_BLOCKS}"
    )

    print(
        "   Mode         : "
        "batch=1, FP32, inference_mode"
    )

    print(
        "   Denormal     : "
        "flush enabled"
    )

    print(
        f"   Ours weights : "
        f"{ours_weights_path.resolve()}"
    )

    print(
        "   Ours config  : "
        "E, Epoch 105"
    )

    print(
        "=" * 72
    )

    # --------------------------------------------------------
    # Environment
    # --------------------------------------------------------

    env = environment_info()

    for key, value in env.items():

        print(
            f"   {key:<8}: "
            f"{value}"
        )

    # --------------------------------------------------------
    # Model factories
    # --------------------------------------------------------

    factories = [

        (
            "Zero-DCE",
            lambda: load_dce(
                project_root,
                "DCE",
                output_index=1,
            ),
        ),

        (
            "Zero-DCE++",
            lambda: load_dce(
                project_root,
                "DCE2plus",
                output_index=0,
            ),
        ),

        (
            "SCI",
            lambda: load_sci(
                project_root
            ),
        ),

        (
            "DSC-DCE+",
            lambda: load_ours(
                project_root,
                script_dir,
            ),
        ),
    ]

    # --------------------------------------------------------
    # Run benchmark
    # --------------------------------------------------------

    results = []

    for label, factory in factories:

        try:

            results.append(
                benchmark_one(
                    label,
                    factory,
                )
            )

        except Exception as exc:

            print(
                f"   ❌ {label} "
                f"量測失敗："
                f"{type(exc).__name__}: "
                f"{exc}"
            )

    if not results:

        raise RuntimeError(
            "沒有任何模型成功完成量測"
        )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    df = pd.DataFrame(
        results
    )

    print(
        f"\n{'=' * 72}\n"
        f"📊 跨方法效率結果\n"
        f"{'=' * 72}"
    )

    print(
        df.to_string(
            index=False
        )
    )

    output_path = Path(
        args.output
    )

    if not output_path.is_absolute():

        output_path = (
            project_root
            / output_path
        )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )

    env_path = output_path.with_name(
        output_path.stem
        + "_environment.csv"
    )

    pd.DataFrame(
        [env]
    ).to_csv(
        env_path,
        index=False,
        encoding="utf-8-sig",
    )

    print(
        f"\n💾 結果："
        f"{output_path}"
    )

    print(
        f"💾 環境："
        f"{env_path}"
    )

    print(
        "\n注意：THOP 主要統計已註冊的 "
        "module 運算，可能不完整計入 SCI 的"
        "除法／clamp 與 DCE 曲線迭代中的 "
        "functional operations；"
        "實際 latency 才是本表的主要同平台速度依據。"
    )


if __name__ == "__main__":
    main()