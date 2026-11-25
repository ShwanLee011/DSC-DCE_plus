"""
eval_ablation.py
────────────────────────────────────────────────────────────────
對所有消融組的推論結果計算量化指標，最終輸出一張整合比較表。

執行後用 input() 輸入各組的 result 資料夾，
自動掃描每組的最佳 Epoch（PSNR 最高），
最終產出一份整合 CSV，方便直接貼進論文表格。

輸出 CSV 格式範例：
  Group | Model       | HE  | Params | Best_Epoch | PSNR  | SSIM  | LPIPS | NIQE
  A     | Pure Conv   | No  | 79,488 | Epoch70    | 17.82 | 0.571 | 0.312 | 7.95
  B     | Full DS     | No  | 14,224 | Epoch65    | 16.54 | 0.549 | ...
  ...
────────────────────────────────────────────────────────────────
"""

import torch
import numpy as np
import glob
import os
import re
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio as psnr_fn
from skimage.metrics import structural_similarity as ssim_fn
import lpips
import pyiqa
from PIL import Image
from torchvision import transforms

import model_ablation
import model as model_E


def natural_key(s):
    return [int(c) if c.isdigit() else c for c in re.split(r'([0-9]+)', s)]


def ask(prompt, allow_empty=False):
    while True:
        val = input(prompt).strip().replace('"', '').replace("'", "")
        if val or allow_empty:
            return val
        print("  ⚠️  不能空白，請重新輸入。")


def count_params(model_type):
    m = {
        'A': model_ablation.enhance_net_A,
        'B': model_ablation.enhance_net_B,
        'C': model_ablation.enhance_net_C,
        'D': model_ablation.enhance_net_D,
        'E': model_E.enhance_net_nosci,
    }[model_type.upper()]()
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def evaluate_epoch_folder(pred_folder, gt_folder, device, lpips_model, niqe_metric):
    """計算單一 Epoch 資料夾的平均指標"""
    img_list = sorted(
        [x for x in glob.glob(os.path.join(pred_folder, "*.*"))
         if x.lower().endswith(('.png', '.jpg', '.jpeg'))],
        key=lambda x: natural_key(os.path.basename(x))
    )
    if not img_list:
        return None

    psnr_l, ssim_l, lpips_l, niqe_l, mae_l = [], [], [], [], []

    for img_path in img_list:
        name    = os.path.basename(img_path)
        gt_path = os.path.join(gt_folder, name)

        # 嘗試不同副檔名
        if not os.path.exists(gt_path):
            stem = os.path.splitext(name)[0]
            for ext in ['.png', '.jpg', '.jpeg']:
                c = os.path.join(gt_folder, stem + ext)
                if os.path.exists(c):
                    gt_path = c
                    break
            else:
                continue

        pred_pil = Image.open(img_path).convert('RGB')
        gt_pil   = Image.open(gt_path).convert('RGB')
        if gt_pil.size != pred_pil.size:
            gt_pil = gt_pil.resize(pred_pil.size, Image.LANCZOS)

        pred_np = np.array(pred_pil)
        gt_np   = np.array(gt_pil)

        psnr_l.append(psnr_fn(gt_np, pred_np, data_range=255))
        ssim_l.append(ssim_fn(gt_np, pred_np, data_range=255, channel_axis=2))
        mae_l.append(np.mean(
            np.abs(gt_np.astype(np.float32) - pred_np.astype(np.float32)) / 255.0
        ))

        pred_t = transforms.ToTensor()(pred_pil).unsqueeze(0).to(device)
        gt_t   = transforms.ToTensor()(gt_pil).unsqueeze(0).to(device)
        lpips_l.append(lpips_model(pred_t * 2 - 1, gt_t * 2 - 1).item())

        try:
            niqe_l.append(niqe_metric(pred_t).item())
        except Exception:
            niqe_l.append(np.nan)

    if not psnr_l:
        return None

    return {
        "PSNR":  float(np.mean(psnr_l)),
        "SSIM":  float(np.mean(ssim_l)),
        "MAE":   float(np.mean(mae_l)),
        "LPIPS": float(np.mean(lpips_l)),
        "NIQE":  float(np.nanmean(niqe_l)),
    }


def evaluate_group(model_type, result_dir, gt_folder,
                   device, lpips_model, niqe_metric):
    """
    對某一消融組的所有 Epoch 資料夾做評估，
    回傳最佳 Epoch（PSNR 最高）的指標。
    """
    epoch_folders = sorted(
        [f.path for f in os.scandir(result_dir)
         if f.is_dir() and "Epoch" in f.name],
        key=lambda x: natural_key(os.path.basename(x))
    )
    if not epoch_folders:
        print(f"   ⚠️  找不到任何 Epoch 子資料夾")
        return None, None

    best_epoch   = None
    best_metrics = None
    best_psnr    = -1

    for folder in epoch_folders:
        epoch_name = os.path.basename(folder)
        print(f"   評估 {epoch_name}...", end="\r")
        metrics = evaluate_epoch_folder(
            folder, gt_folder, device, lpips_model, niqe_metric)
        if metrics and metrics["PSNR"] > best_psnr:
            best_psnr    = metrics["PSNR"]
            best_epoch   = epoch_name
            best_metrics = metrics

    return best_epoch, best_metrics


if __name__ == '__main__':
    script_dir   = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    device       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("🧪 消融實驗整合評估系統")
    print("=" * 60)

    gt_folder = ask("👉 GT 資料夾路徑（LOL-V1 test_data_gt 或 LOL-V2 Normal）: ")
    if not os.path.exists(gt_folder):
        print(f"❌ 找不到 GT：{gt_folder}")
        exit(1)

    # ── 各消融組設定 ─────────────────────────────────────────
    # (group_label, model_type, he_flag, result_資料夾路徑)
    # 訓練完成後把路徑填入
    group_configs = [
        #("A", "A", "No",  r"D:\My_Master_Project\result_ablation_20260602_151245_A_noHE"),
        ("A", "A", "No",  r"D:\My_Master_Project\snapshot_ablation_20261024_231556_A_noHE"),
        #("B", "B", "No",  r"D:\My_Master_Project\result_ablation_20260602_160039_B_noHE"),
        ("B", "B", "No",  r"D:\My_Master_Project\snapshot_ablation_20261024_220538_B_noHE"),
        #("C", "C", "No",  r"D:\My_Master_Project\result_ablation_20260602_164918_C_noHE"),
        ("C", "C", "No",  r"D:\My_Master_Project\snapshot_ablation_20261024_221433_C_noHE"),
        #("D", "D", "Yes", r"D:\My_Master_Project\result_ablation_20260602_202202_D_HE"),
        ("D", "D", "Yes", r"D:\My_Master_Project\snapshot_ablation_20261024_225248_D_HE"),
        #("E", "E", "Yes", r"D:\My_Master_Project\result_ablation_20260602_210231_E_HE"),
    ]

    # 各組對應的描述標籤（方便論文表格）
    model_labels = {
        'A': 'Pure Conv',
        'B': 'Full DSConv',
        'C': 'Hybrid Conv',
        'D': 'Pure Conv',
        'E': 'Hybrid Conv',
    }

    print(f"\n⏳ 載入 LPIPS / NIQE 模型...")
    lpips_model = lpips.LPIPS(net='alex').to(device)
    niqe_metric = pyiqa.create_metric('niqe', device=device)

    results_data = []
    print(f"\n🚀 開始逐組評估...")

    for group, model_type, he_flag, result_dir in group_configs:
        if not os.path.exists(result_dir):
            print(f"\n❌ 組 {group}：找不到 result 資料夾，跳過 -> {result_dir}")
            continue

        print(f"\n{'─'*57}")
        print(f"🧪 組 {group}｜{model_labels[model_type]}｜HE={he_flag}")

        best_epoch, metrics = evaluate_group(
            model_type, result_dir, gt_folder,
            device, lpips_model, niqe_metric
        )

        if metrics:
            n_params = count_params(model_type)
            row = {
                "Group":      group,
                "Model":      model_labels[model_type],
                "L_HE":       he_flag,
                "Params":     f"{n_params:,}",
                "Best_Epoch": best_epoch,
                "PSNR":       round(metrics["PSNR"],  4),
                "SSIM":       round(metrics["SSIM"],  4),
                "MAE":        round(metrics["MAE"],   4),
                "LPIPS":      round(metrics["LPIPS"], 4),
                "NIQE":       round(metrics["NIQE"],  4),
            }
            results_data.append(row)
            print(f"   ✅ 最佳 {best_epoch} | "
                  f"PSNR={metrics['PSNR']:.4f}  "
                  f"SSIM={metrics['SSIM']:.4f}  "
                  f"LPIPS={metrics['LPIPS']:.4f}  "
                  f"NIQE={metrics['NIQE']:.4f}")

    # ── 整合輸出 ─────────────────────────────────────────────
    if not results_data:
        print("\n❌ 無任何評估數據")
        exit(1)

    cols = ['Group', 'Model', 'L_HE', 'Params',
            'Best_Epoch', 'PSNR', 'SSIM', 'MAE', 'LPIPS', 'NIQE']
    df   = pd.DataFrame(results_data)[cols]

    csv_path = os.path.join(project_root, "data", "ABLATION_STUDY_REPORT.csv")
    df.to_csv(csv_path, index=False)

    print("\n" + "=" * 60)
    print(f"🏆 消融實驗評估完成！")
    print(f"   整合報表 → {csv_path}")
    print("=" * 60)
    print(df.to_string(index=False))
