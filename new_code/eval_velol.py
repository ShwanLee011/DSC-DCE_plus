"""
eval_velol.py
────────────────────────────────────────────────────────────────
對 test_velol.py 的輸出計算量化指標：PSNR / SSIM / LPIPS / NIQE / MAE
GT 使用 VE-LOL-L/Test/gt/

全部用 input() 輸入路徑，不用 argparse。

輸出：
  result_velol_XXX/EVAL_REPORT_velol_XXX.csv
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


def natural_key(s):
    return [int(c) if c.isdigit() else c for c in re.split(r'([0-9]+)', s)]


def ask(prompt, allow_empty=False):
    while True:
        val = input(prompt).strip().replace('"', '').replace("'", "")
        if val or allow_empty:
            return val
        print("  ⚠️  不能空白，請重新輸入。")


def evaluate_epoch_folder(pred_folder, gt_folder, device, lpips_model, niqe_metric):
    img_list = sorted(
        [x for x in glob.glob(os.path.join(pred_folder, "*.*"))
         if x.lower().endswith(('.png', '.jpg', '.jpeg'))],
        key=lambda x: natural_key(os.path.basename(x))
    )

    if not img_list:
        return None

    psnr_l, ssim_l, lpips_l, niqe_l, mae_l = [], [], [], [], []
    matched = 0

    for img_path in img_list:
        name    = os.path.basename(img_path)
        stem    = os.path.splitext(name)[0]

        # VE-LOL gt 資料夾的檔名與 input 相同，副檔名可能是 png 或 jpg
        # 依序嘗試常見副檔名
        gt_path = None
        for ext in ['.png', '.jpg', '.jpeg']:
            candidate = os.path.join(gt_folder, stem + ext)
            if os.path.exists(candidate):
                gt_path = candidate
                break

        if gt_path is None:
            continue

        matched += 1

        pred_pil = Image.open(img_path).convert('RGB')
        gt_pil   = Image.open(gt_path).convert('RGB')

        if gt_pil.size != pred_pil.size:
            gt_pil = gt_pil.resize(pred_pil.size, Image.LANCZOS)

        pred_np = np.array(pred_pil)
        gt_np   = np.array(gt_pil)

        # PSNR / SSIM / MAE
        psnr_l.append(psnr_fn(gt_np, pred_np, data_range=255))
        ssim_l.append(ssim_fn(gt_np, pred_np, data_range=255, channel_axis=2))
        mae_l.append(np.mean(
            np.abs(gt_np.astype(np.float32) - pred_np.astype(np.float32)) / 255.0
        ))

        # LPIPS
        pred_t = transforms.ToTensor()(pred_pil).unsqueeze(0).to(device)
        gt_t   = transforms.ToTensor()(gt_pil).unsqueeze(0).to(device)
        lpips_l.append(lpips_model(pred_t * 2 - 1, gt_t * 2 - 1).item())

        # NIQE（無參考）
        try:
            niqe_l.append(niqe_metric(pred_t).item())
        except Exception:
            niqe_l.append(np.nan)

    if not psnr_l:
        print(f"   ⚠️  {os.path.basename(pred_folder)}: 無法與 GT 配對，請確認檔名")
        return None

    print(f"   配對 {matched}/{len(img_list)} 張")
    return {
        "PSNR":  np.mean(psnr_l),
        "SSIM":  np.mean(ssim_l),
        "MAE":   np.mean(mae_l),
        "LPIPS": np.mean(lpips_l),
        "NIQE":  np.nanmean(niqe_l),
    }


if __name__ == '__main__':
    script_dir   = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    device       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("🚀 VE-LOL 批次評估系統")
    print("=" * 60)

    # ── 全部用 input() ────────────────────────────────────────
    result_root = ask("👉 result_velol_XXX 資料夾路徑: ")
    if not os.path.exists(result_root):
        print(f"❌ 找不到路徑：{result_root}")
        exit(1)

    # GT 資料夾（直接 Enter 使用預設路徑）
    default_gt = os.path.join(project_root, "VE-LOL", "VE-LOL-L", "Test", "gt")
    raw_gt = ask(f"👉 GT 資料夾路徑（直接 Enter 使用預設 VE-LOL-L/Test/gt）: ",
                 allow_empty=True)
    gt_folder = raw_gt if raw_gt else default_gt

    if not os.path.exists(gt_folder):
        print(f"❌ 找不到 GT 資料夾：{gt_folder}")
        exit(1)

    print(f"\n📂 result 根目錄 : {result_root}")
    print(f"📂 GT 資料夾     : {gt_folder}")

    # ── 載入評估模型 ─────────────────────────────────────────
    print("\n⏳ 載入 LPIPS / NIQE 模型...")
    lpips_model = lpips.LPIPS(net='alex').to(device)
    niqe_metric = pyiqa.create_metric('niqe', device=device)

    # ── 掃描 Epoch 子資料夾 ───────────────────────────────────
    epoch_folders = sorted(
        [f.path for f in os.scandir(result_root)
         if f.is_dir() and "Epoch" in f.name],
        key=lambda x: natural_key(os.path.basename(x))
    )

    if not epoch_folders:
        print(f"⚠️  在 {result_root} 找不到任何 Epoch 子資料夾")
        exit(1)

    print(f"\n🚀 開始評估，共 {len(epoch_folders)} 個 Epoch...")
    print("-" * 60)

    results_data = []
    for folder in epoch_folders:
        epoch_name = os.path.basename(folder)
        print(f"⏳ {epoch_name}")

        metrics = evaluate_epoch_folder(
            folder, gt_folder, device, lpips_model, niqe_metric)

        if metrics:
            metrics["Epoch"] = epoch_name
            results_data.append(metrics)
            print(f"   ✅ PSNR={metrics['PSNR']:.4f}  SSIM={metrics['SSIM']:.4f}  "
                  f"LPIPS={metrics['LPIPS']:.4f}  NIQE={metrics['NIQE']:.4f}")

    if not results_data:
        print("\n❌ 無任何評估數據")
        exit(1)

    # ── 報表 ─────────────────────────────────────────────────
    df   = pd.DataFrame(results_data)
    cols = ['Epoch', 'PSNR', 'SSIM', 'MAE', 'LPIPS', 'NIQE']
    df   = df[cols]

    # 加一行平均值
    avg_row = {col: round(df[col].mean(), 4) if col != 'Epoch' else 'AVERAGE'
               for col in cols}
    df = pd.concat([df, pd.DataFrame([avg_row])], ignore_index=True)

    result_name = os.path.basename(result_root.rstrip(os.sep))
    csv_path    = os.path.join(result_root, f"EVAL_REPORT_velol_{result_name}.csv")
    df.to_csv(csv_path, index=False)

    print("\n" + "=" * 60)
    print(f"🏆 評估完成！CSV 儲存至: {csv_path}")
    print("=" * 60)
    print(df.to_string(index=False))
