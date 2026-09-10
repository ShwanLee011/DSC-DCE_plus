import torch
import numpy as np
import glob
import os
import re
from skimage.metrics import peak_signal_noise_ratio as psnr_fn
from skimage.metrics import structural_similarity as ssim_fn
import lpips
import pyiqa
from PIL import Image
from torchvision import transforms

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False


def natural_key(s):
    return [int(c) if c.isdigit() else c for c in re.split(r'([0-9]+)', s)]


def ask(prompt):
    """輸入輔助：自動去掉引號與空白"""
    while True:
        val = input(prompt).strip().replace('"', '').replace("'", "")
        if val:
            return val
        print("  ⚠️  不能空白，請重新輸入。")


def evaluate_loop():
    print("=" * 60)
    print("🚀 DCE 批次評估系統")
    print("=" * 60)

    # ── 全部用 input，不用 argparse ─────────────────────────────
    result_root = ask("👉 result 資料夾路徑（含 Epoch 子資料夾）: ")
    if not os.path.exists(result_root):
        print(f"❌ 找不到路徑：{result_root}")
        return

    gt_folder = ask("👉 GT 資料夾路徑（LOL Normal / test_data_gt）: ")
    if not os.path.exists(gt_folder):
        print(f"❌ 找不到 GT 路徑：{gt_folder}")
        return

    # ── 自動偵測 Epoch 子資料夾 ──────────────────────────────────
    subfolders = [f.path for f in os.scandir(result_root)
                  if f.is_dir() and "Epoch" in f.name]
    subfolders.sort(key=lambda x: natural_key(os.path.basename(x)))

    if not subfolders:
        print(f"⚠️  在 {result_root} 找不到任何 Epoch 子資料夾")
        return

    # ── 初始化評估模型（只載入一次）────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n⏳ 載入 LPIPS / NIQE 模型... 裝置: {device}")
    lpips_fn    = lpips.LPIPS(net='alex').to(device)
    niqe_metric = pyiqa.create_metric('niqe', device=device)

    results_summary = []
    folder_prefix   = os.path.basename(result_root.rstrip(os.sep))

    print(f"\n🚀 開始評估共 {len(subfolders)} 個 Epoch 資料夾...")
    print("-" * 60)

    for pred_folder in subfolders:
        folder_name = os.path.basename(pred_folder)

        img_list = sorted([x for x in glob.glob(os.path.join(pred_folder, "*"))
                           if x.lower().endswith(('.png', '.jpg'))])
        if not img_list:
            print(f"⚠️  {folder_name} 內無圖片，略過")
            continue

        psnr_list, ssim_list, lpips_list, niqe_list, mae_list = [], [], [], [], []

        for img_path in img_list:
            name = os.path.basename(img_path)

            pred_pil = Image.open(img_path).convert('RGB')
            pred_np  = np.array(pred_pil)
            pred_t   = transforms.ToTensor()(pred_pil).unsqueeze(0).to(device)

            # NIQE（無參考）
            niqe_list.append(niqe_metric(pred_t).item())

            # 有參考指標
            gt_path = os.path.join(gt_folder, name)
            if os.path.exists(gt_path):
                gt_pil = Image.open(gt_path).convert('RGB')
                # GT resize 到 pred 大小（保持 pred 原解析度）
                if gt_pil.size != pred_pil.size:
                    gt_pil = gt_pil.resize(pred_pil.size, Image.LANCZOS)
                gt_np = np.array(gt_pil)

                psnr_list.append(psnr_fn(gt_np, pred_np, data_range=255))
                ssim_list.append(ssim_fn(gt_np, pred_np, data_range=255, channel_axis=2))
                mae_list.append(np.mean(
                    np.abs(gt_np.astype(np.float32) - pred_np.astype(np.float32)) / 255.0
                ))

                gt_t   = transforms.ToTensor()(gt_pil).unsqueeze(0).to(device) * 2 - 1
                pred_l = transforms.ToTensor()(pred_pil).unsqueeze(0).to(device) * 2 - 1
                lpips_list.append(lpips_fn(gt_t, pred_l).item())

        row = {
            "Epoch": folder_name,
            "PSNR":  round(float(np.mean(psnr_list)),  4) if psnr_list  else 0,
            "SSIM":  round(float(np.mean(ssim_list)),  4) if ssim_list  else 0,
            "MAE":   round(float(np.mean(mae_list)),   4) if mae_list   else 0,
            "LPIPS": round(float(np.mean(lpips_list)), 4) if lpips_list else 0,
            "NIQE":  round(float(np.mean(niqe_list)),  4) if niqe_list  else 0,
        }
        results_summary.append(row)
        print(f"✅ {folder_name:15s} | PSNR={row['PSNR']:.4f}  "
              f"SSIM={row['SSIM']:.4f}  LPIPS={row['LPIPS']:.4f}  "
              f"NIQE={row['NIQE']:.4f}")

    # ── 報表輸出 ────────────────────────────────────────────────
    if not results_summary:
        print("\n❌ 無任何評估數據")
        return

    if HAS_PANDAS:
        df       = pd.DataFrame(results_summary)
        csv_path = os.path.join(result_root, f"{folder_prefix}_eval_summary.csv")
        df.to_csv(csv_path, index=False)
        print("\n" + "=" * 60)
        print(f"🏆 評估完成！CSV 儲存至: {csv_path}")
        print("=" * 60)
        print(df.to_string(index=False))
    else:
        print("\n⚠️  pandas 未安裝，結果未存成 CSV")
        for row in results_summary:
            print(row)


if __name__ == '__main__':
    evaluate_loop()
