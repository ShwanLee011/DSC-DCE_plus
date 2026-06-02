"""
eval_fivek.py
────────────────────────────────────────────────────────────────
對 test_fivek.py 的輸出計算量化指標：PSNR / SSIM / LPIPS / NIQE / MAE
GT 使用 FiveK_processed/expertC_jpg/
🚀 已加入防爆機制：自動等比例縮放至 1080p，避免 4K 解析度撐爆 RAM/VRAM！
────────────────────────────────────────────────────────────────
"""
import torch
import numpy as np
import glob
import os
import re
import pandas as pd
import warnings
from skimage.metrics import peak_signal_noise_ratio as psnr_fn
from skimage.metrics import structural_similarity as ssim_fn
import lpips
import pyiqa
from PIL import Image
from torchvision import transforms

def natural_key(s):
    """ 讓字串排序符合人類直覺 (如 Epoch2 在 Epoch10 前面) """
    return [int(c) if c.isdigit() else c for c in re.split(r'([0-9]+)', s)]

def resize_for_eval(img, max_size=1080):
    """
    🛡️ 防爆縮放器：將 4K 超大圖片等比例縮小，
    避免系統 RAM 與顯示卡 VRAM 雙重爆炸！
    """
    w, h = img.size
    if max(w, h) > max_size:
        ratio = max_size / float(max(w, h))
        return img.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)
    return img

def evaluate_epoch_folder(pred_folder, gt_folder, device, lpips_fn, niqe_metric):
    """ 計算單一 Epoch 資料夾內所有圖片的平均指標 """
    img_list = sorted(
        [x for x in glob.glob(os.path.join(pred_folder, "*.*"))
         if x.lower().endswith(('.png', '.jpg', '.jpeg'))],
        key=lambda x: natural_key(os.path.basename(x))
    )

    if not img_list:
        return None

    psnr_l, ssim_l, lpips_l, niqe_l, mae_l = [], [], [], [], []
    
    for img_path in img_list:
        name = os.path.basename(img_path)
        gt_path = os.path.join(gt_folder, name)

        if not os.path.exists(gt_path):
            continue

        img_pred_pil = Image.open(img_path).convert('RGB')
        img_gt_pil = Image.open(gt_path).convert('RGB')

        # =========================================================
        # 🚀 終極防爆核心：將圖片長邊限制在 1080p
        # =========================================================
        img_pred_pil = resize_for_eval(img_pred_pil, max_size=1080)
        # 確保 GT 完全對齊 Pred 的大小 (避免四捨五入產生 1 pixel 的誤差)
        img_gt_pil = img_gt_pil.resize(img_pred_pil.size, Image.LANCZOS) 

        img_pred = np.array(img_pred_pil)
        img_gt = np.array(img_gt_pil)
        
        # 1. 計算 NIQE (用縮放後的圖進 GPU，保證不爆 VRAM)
        img_tensor = transforms.ToTensor()(img_pred_pil).unsqueeze(0).to(device)
        try:
            niqe_l.append(niqe_metric(img_tensor).item())
        except Exception as e:
            # 防禦破圖造成的 SVD 矩陣無解
            niqe_l.append(np.nan)

        # 2. 計算 PSNR / SSIM / MAE (Numpy 不再報 ArrayMemoryError)
        psnr_l.append(psnr_fn(img_gt, img_pred, data_range=255))
        ssim_l.append(ssim_fn(img_gt, img_pred, data_range=255, channel_axis=2))
        mae_l.append(np.mean(np.abs(img_gt.astype(np.float32)/255.0 - img_pred.astype(np.float32)/255.0)))

        # 3. 計算 LPIPS
        gt_tensor = (transforms.ToTensor()(img_gt_pil).unsqueeze(0).to(device) * 2 - 1)
        pred_tensor_lpips = (img_tensor * 2 - 1)
        lpips_l.append(lpips_fn(gt_tensor, pred_tensor_lpips).item())

    if not psnr_l: 
        return None

    # 用 nanmean 防止某些異常圖片導致整個 Epoch 變成 NaN
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return {
            "PSNR": np.mean(psnr_l),
            "SSIM": np.mean(ssim_l),
            "MAE": np.mean(mae_l),
            "LPIPS": np.mean(lpips_l),
            "NIQE": np.nanmean(niqe_l) if niqe_l else np.nan
        }

if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("🧠 正在載入模型評估組件 (NIQE, LPIPS)...")
    lpips_model = lpips.LPIPS(net='alex').to(device)
    niqe_metric = pyiqa.create_metric('niqe', device=device)
    
    # GT 路徑：直接鎖定 FiveK_processed/expertC_jpg
    print(f"\n📂 預設 GT 路徑位於: FiveK_processed/expertC_jpg")
    gt_folder = os.path.join(project_root, "FiveK_processed", "expertC_jpg")
    
    if not os.path.exists(gt_folder):
        print(f"❌ 找不到 GT 資料夾: {gt_folder}")
        print("請先確認是否有跑過 preprocess_fivek.py 產生 expertC_jpg")
        exit(1)

    raw_input = input("👉 請貼上你想評估的 result_fivek_XXX 總資料夾路徑: ")
    pred_folder = raw_input.strip().replace('"', '').replace("'", "")
    
    if not os.path.exists(pred_folder):
        print(f"❌ 找不到預測資料夾: {pred_folder}")
        exit(1)

    result_root = os.path.basename(pred_folder)
    
    # 尋找裡面的 Epoch 子資料夾
    epoch_folders = sorted(
        [f.path for f in os.scandir(pred_folder) if f.is_dir() and "Epoch" in f.name],
        key=lambda x: natural_key(os.path.basename(x))
    )

    if not epoch_folders:
        print(f"⚠️ 在 {result_root} 找不到任何 Epoch 子資料夾")
        exit(1)

    print(f"\n🚀 開始評估，共 {len(epoch_folders)} 個 Epoch 資料夾...")
    print("-" * 60)

    results_data = []
    for folder in epoch_folders:
        epoch_name = os.path.basename(folder)
        print(f"⏳ 正在評估: {epoch_name}")

        metrics = evaluate_epoch_folder(folder, gt_folder, device, lpips_model, niqe_metric)

        if metrics:
            metrics["Epoch"] = epoch_name
            results_data.append(metrics)
            # 即時印出成績，讓你有參與感！
            print(f"   ✅ PSNR={metrics['PSNR']:.4f}  SSIM={metrics['SSIM']:.4f}  "
                  f"LPIPS={metrics['LPIPS']:.4f}  NIQE={metrics['NIQE']:.4f}")

    # ── 報表輸出 ────────────────────────────────────────────────
    if not results_data:
        print("\n❌ 無任何評估數據")
        exit(1)

    df = pd.DataFrame(results_data)
    cols = ['Epoch', 'PSNR', 'SSIM', 'MAE', 'LPIPS', 'NIQE']
    df = df[cols]

    # 依照 Epoch 數字排序，保證表格乾淨整齊
    df['epoch_num'] = df['Epoch'].str.extract(r'(\d+)').astype(int)
    df = df.sort_values(by='epoch_num').drop(columns=['epoch_num'])

    # 輸出 CSV 報告
    csv_filename = f"EVAL_REPORT_{result_root}.csv"
    csv_path = os.path.join(pred_folder, csv_filename)
    df.to_csv(csv_path, index=False)
    
    print("\n" + "="*70)
    print(f"🏆 評估完成！數據總表已存入: {csv_path}")
    print("="*70)
    print(df.to_string(index=False))