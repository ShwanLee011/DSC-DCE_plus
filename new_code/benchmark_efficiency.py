"""
benchmark_efficiency.py
────────────────────────────────────────────────────────────────
測量所有消融組 + 完整版模型的效率指標：
  1. Parameter Count   — 可訓練參數量
  2. FLOPs             — 浮點運算量（以標準輸入尺寸計算）
  3. Runtime / FPS     — 推論速度（GPU + CPU 各測一次）
  4. Model Size        — .pth 檔案大小（MB）

輸出：
  - 終端機印出整合表格
  - benchmark_efficiency.csv（存到 data/ 資料夾）

前置套件：
  pip install thop          ← 計算 FLOPs
  pip install torchinfo     ← 備用，更詳細的 summary

測量說明：
  - Runtime 用 GPU warm-up 100 次 + 正式測量 500 次取平均，
    排除第一次推論的 CUDA 初始化誤差。
  - FLOPs 以 (1, 3, 256, 256) 為標準輸入（訓練解析度）。
  - 另外測一次 (1, 3, 600, 400) 模擬實際推論解析度。
────────────────────────────────────────────────────────────────
"""

import torch
import time
import os
import numpy as np
import pandas as pd

try:
    from thop import profile, clever_format
    HAS_THOP = True
except ImportError:
    HAS_THOP = False
    print("⚠️  thop 未安裝，FLOPs 將顯示 N/A。請執行：pip install thop")

import model_ablation
import model as model_E


# ── 模型清單 ────────────────────────────────────────────────────
MODEL_CONFIGS = [
    ("A", "Pure Conv (no HE)",    model_ablation.enhance_net_A),
    ("B", "Full DSConv (no HE)",  model_ablation.enhance_net_B),
    ("C", "Hybrid Conv (no HE)",  model_ablation.enhance_net_C),
    ("D", "Pure Conv + HE",       model_ablation.enhance_net_D),
    ("E", "Hybrid Conv + HE",     model_E.enhance_net_nosci),
]

# ── 測試輸入尺寸 ─────────────────────────────────────────────────
INPUT_TRAIN  = (1, 3, 256, 256)    # 訓練解析度（FLOPs 基準）
INPUT_INFER  = (1, 3, 600, 400)    # 近似實際推論解析度

# ── Runtime 測量參數 ─────────────────────────────────────────────
WARMUP_RUNS  = 100   # GPU warm-up 次數
MEASURE_RUNS = 500   # 正式測量次數


def count_params(model):
    """可訓練參數量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def calc_flops(model, input_size, device):
    """用 thop 計算 FLOPs 和 Params"""
    if not HAS_THOP:
        return "N/A", "N/A"
    dummy = torch.randn(*input_size).to(device)
    try:
        flops, params = profile(model, inputs=(dummy,), verbose=False)
        flops_str, params_str = clever_format([flops, params], "%.3f")
        return flops_str, flops   # 回傳格式化字串 + 原始數字
    except Exception as e:
        return f"ERR({e})", 0


def measure_runtime(model, input_size, device, warmup=100, runs=500):
    """
    測量平均推論時間（ms）和 FPS。
    GPU 使用 CUDA event 計時，比 time.time() 更準確。
    CPU 使用 time.perf_counter()。
    """
    model.eval()
    dummy = torch.randn(*input_size).to(device)

    with torch.no_grad():
        if device.type == 'cuda':
            # ── GPU 計時（CUDA Event）──────────────────────────
            # Warm-up：讓 GPU 進入穩定狀態
            for _ in range(warmup):
                _ = model(dummy)
            torch.cuda.synchronize()

            starter = torch.cuda.Event(enable_timing=True)
            ender   = torch.cuda.Event(enable_timing=True)

            starter.record()
            for _ in range(runs):
                _ = model(dummy)
            ender.record()
            torch.cuda.synchronize()

            elapsed_ms  = starter.elapsed_time(ender)   # 單位：ms
            avg_ms      = elapsed_ms / runs
            fps         = 1000.0 / avg_ms

        else:
            # ── CPU 計時 ────────────────────────────────────────
            for _ in range(warmup):
                _ = model(dummy)

            t0 = time.perf_counter()
            for _ in range(runs):
                _ = model(dummy)
            t1 = time.perf_counter()

            avg_ms = (t1 - t0) * 1000 / runs
            fps    = 1000.0 / avg_ms

    return round(avg_ms, 3), round(fps, 1)


def get_model_file_size(snapshot_path):
    """取得 .pth 檔案大小（MB），若路徑不存在回傳 N/A"""
    if snapshot_path and os.path.exists(snapshot_path):
        size_mb = os.path.getsize(snapshot_path) / (1024 ** 2)
        return round(size_mb, 2)
    return "N/A"


def run():
    script_dir   = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    gpu_available = torch.cuda.is_available()
    device_gpu    = torch.device('cuda') if gpu_available else None
    device_cpu    = torch.device('cpu')

    print("=" * 70)
    print("⚡ 效率指標量測系統")
    print(f"   GPU 可用：{'✅ ' + torch.cuda.get_device_name(0) if gpu_available else '❌ 無 GPU'}")
    print(f"   Warm-up：{WARMUP_RUNS} 次  |  測量：{MEASURE_RUNS} 次")
    print(f"   FLOPs 基準輸入：{INPUT_TRAIN}")
    print(f"   Runtime 輸入  ：{INPUT_INFER}")
    print("=" * 70)

    # 各組 snapshot 路徑（用於量測 .pth 大小，可留空）
    # 訓練完後填入實際路徑
    snapshot_paths = {
        "A": r"D:\My_Master_Project\snapshot_ablation_XXXXXX_A_noHE\Epoch200.pth",
        "B": r"D:\My_Master_Project\snapshot_ablation_XXXXXX_B_noHE\Epoch200.pth",
        "C": r"D:\My_Master_Project\snapshot_ablation_XXXXXX_C_noHE\Epoch200.pth",
        "D": r"D:\My_Master_Project\snapshot_ablation_XXXXXX_D_HE\Epoch200.pth",
        "E": r"D:\My_Master_Project\snapshot_20260531_113624_7L_HE2.5\Epoch70.pth",
    }

    results = []

    for group, label, model_cls in MODEL_CONFIGS:
        print(f"\n{'─'*70}")
        print(f"🧪 組 {group}：{label}")

        # ── 建立模型（CPU 版，用於 FLOPs 計算）─────────────────
        net_cpu = model_cls()
        net_cpu.eval()

        # 1. 參數量
        n_params = count_params(net_cpu)
        print(f"   Params       : {n_params:,}")

        # 2. FLOPs（在 CPU 上計算，避免 CUDA context 干擾）
        flops_str, _ = calc_flops(net_cpu, INPUT_TRAIN, device_cpu)
        print(f"   FLOPs (256²) : {flops_str}")

        # 3. .pth 檔案大小
        pth_size = get_model_file_size(snapshot_paths.get(group, ""))
        print(f"   .pth 大小    : {pth_size} MB")

        # 4. GPU Runtime
        if gpu_available:
            net_gpu = model_cls().to(device_gpu)
            net_gpu.eval()
            gpu_ms, gpu_fps = measure_runtime(
                net_gpu, INPUT_INFER, device_gpu,
                warmup=WARMUP_RUNS, runs=MEASURE_RUNS)
            del net_gpu
            torch.cuda.empty_cache()
            print(f"   GPU Runtime  : {gpu_ms} ms  ({gpu_fps} FPS)  "
                  f"[input={INPUT_INFER[2]}×{INPUT_INFER[3]}]")
        else:
            gpu_ms, gpu_fps = "N/A", "N/A"

        # 5. CPU Runtime
        cpu_ms, cpu_fps = measure_runtime(
            net_cpu, INPUT_INFER, device_cpu,
            warmup=min(WARMUP_RUNS, 10),    # CPU warm-up 少一點，比較快
            runs=min(MEASURE_RUNS, 50))
        print(f"   CPU Runtime  : {cpu_ms} ms  ({cpu_fps} FPS)  "
              f"[input={INPUT_INFER[2]}×{INPUT_INFER[3]}]")

        results.append({
            "Group":         group,
            "Model":         label,
            "Params":        f"{n_params:,}",
            "FLOPs(256²)":   flops_str,
            "PTH_Size(MB)":  pth_size,
            "GPU_ms":        gpu_ms,
            "GPU_FPS":       gpu_fps,
            "CPU_ms":        cpu_ms,
            "CPU_FPS":       cpu_fps,
        })

    # ── 整合輸出 ─────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("📊 整合效率指標表")
    print(f"{'='*70}")

    df = pd.DataFrame(results)
    print(df.to_string(index=False))

    csv_path = os.path.join(project_root, "data", "benchmark_efficiency.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n💾 CSV 儲存至: {csv_path}")


if __name__ == '__main__':
    run()
