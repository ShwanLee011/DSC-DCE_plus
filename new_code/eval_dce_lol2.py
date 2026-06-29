"""
eval_dce_lol2.py
────────────────────────────────────────────────────────────────
Baseline 模型 (Zero-DCE / Zero-DCE++) 專屬評估腳本 - LOLv2 專用版。

🚀 [升級] 雙引擎自動巡航：一次算出 Real 與 Syn 兩份 Baseline 分數表！
🚀 [差異] 內建「智慧三模配對術」，強效對齊 low -> normal 檔名。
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

def find_gt_path_lol2(gt_folder, stem):
    """ 智慧三模配對術：破解 LOL-v2 各種刁鑽的 GT 檔名規範 """
    extensions = ['.png', '.jpg', '.jpeg']
    
    for ext in extensions:
        candidate = os.path.join(gt_folder, stem + ext)
        if os.path.exists(candidate): return candidate
            
    if stem.startswith('low'):
        pure_num_stem = stem.replace('low', '', 1)
        for ext in extensions:
            candidate = os.path.join(gt_folder, pure_num_stem + ext)
            if os.path.exists(candidate): return candidate

    if stem.startswith('low'):
        normal_stem = stem.replace('low', 'normal', 1)
        for ext in extensions:
            candidate = os.path.join(gt_folder, normal_stem + ext)
            if os.path.exists(candidate): return candidate
                
    return None

def evaluate_folder(pred_folder, gt_folder, device, lpips_model, niqe_metric):
    img_list = sorted(
        [x for x in glob.glob(os.path.join(pred_folder, "*.*")) if x.lower().endswith(('.png', '.jpg', '.jpeg'))],
        key=lambda x: natural_key(os.path.basename(x))
    )
    if not img_list: 
        return None

    psnr_l, ssim_l, lpips_l, niqe_l, mae_l = [], [], [], [], []
    matched = 0
    
    for img_path in img_list:
        name = os.path.basename(img_path)
        stem = os.path.splitext(name)[0]

        gt_path = find_gt_path_lol2(gt_folder, stem)
        if not gt_path: continue

        matched += 1
        pred_pil = Image.open(img_path).convert('RGB')
        gt_pil   = Image.open(gt_path).convert('RGB')
        
        if gt_pil.size != pred_pil.size:
            gt_pil = gt_pil.resize(pred_pil.size, Image.LANCZOS)

        pred_np = np.array(pred_pil)
        gt_np   = np.array(gt_pil)

        psnr_l.append(psnr_fn(gt_np, pred_np, data_range=255))
        ssim_l.append(ssim_fn(gt_np, pred_np, data_range=255, channel_axis=2))
        mae_l.append(np.mean(np.abs(gt_np.astype(np.float32) - pred_np.astype(np.float32)) / 255.0))

        pred_t = transforms.ToTensor()(pred_pil).unsqueeze(0).to(device)
        gt_t   = transforms.ToTensor()(gt_pil).unsqueeze(0).to(device)
        lpips_l.append(lpips_model(pred_t * 2 - 1, gt_t * 2 - 1).item())

        try:
            niqe_l.append(niqe_metric(pred_t).item())
        except Exception:
            niqe_l.append(np.nan)

    if not psnr_l: return None
        
    print(f"   📊 成功配對 {matched}/{len(img_list)} 張圖片")
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return {
            "PSNR": np.mean(psnr_l), "SSIM": np.mean(ssim_l),
            "MAE": np.mean(mae_l), "LPIPS": np.mean(lpips_l), "NIQE": np.nanmean(niqe_l)
        }

if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("🚀 Baseline 全自動評分系統 (LOLv2 雙引擎版)")
    print("=" * 60)

    # 1. 自動帶入 LOLv2 雙測試集 GT 路徑
    datasets_gt = {
        "Real": os.path.join(project_root, "LOLv2", "Real_captured", "Test", "Normal"),
        "Syn":  os.path.join(project_root, "LOLv2", "Synthetic", "Test", "Normal")
    }

    print("\n💡 系統將自動抓取預設的 Real 與 Syn GT 路徑進行評估！")
    raw_real = ask(f"👉 Real GT 路徑 (直接 Enter 使用預設): ", allow_empty=True)
    datasets_gt["Real"] = raw_real if raw_real else datasets_gt["Real"]
    
    raw_syn = ask(f"👉 Syn GT 路徑 (直接 Enter 使用預設): ", allow_empty=True)
    datasets_gt["Syn"] = raw_syn if raw_syn else datasets_gt["Syn"]

    print("\n⏳ 載入 LPIPS / NIQE 模型組件 (只載入一次，節省時間)...")
    lpips_model = lpips.LPIPS(net='alex').to(device)
    niqe_metric = pyiqa.create_metric('niqe', device=device)

    # ── 雙資料集外層迴圈 ──────────────────────────────────────
    for ds_name, gt_folder in datasets_gt.items():
        print("\n" + "=" * 60)
        print(f"🚀 開始評估 Baseline 【{ds_name}】資料集")
        print("=" * 60)

        if not os.path.exists(gt_folder):
            print(f"❌ 找不到 {ds_name} 的 GT 資料夾: {gt_folder}，已跳過。")
            continue

        # 🎯 鎖定對手對應資料集的結果資料夾
        baselines = {
            "Zero-DCE": os.path.join(project_root, f"result_baseline_DCE_LOLv2_{ds_name}", "Epoch99"),
            "Zero-DCE++": os.path.join(project_root, f"result_baseline_DCE2plus_LOLv2_{ds_name}", "Epoch99"),
            "SCI": os.path.join(project_root, f"result_SCI_LOLv2_{ds_name}", "Epoch99")
        }

        results_data = []

        for model_name, folder_path in baselines.items():
            if not os.path.exists(folder_path):
                print(f"⚠️ 找不到 {model_name} ({ds_name}) 的結果資料夾，請確認推論是否完成。")
                continue
                
            print(f"⏳ 正在評估 {model_name} ...")
            metrics = evaluate_folder(folder_path, gt_folder, device, lpips_model, niqe_metric)
            
            if metrics:
                results_data.append({
                    "Model": model_name,
                    "Epoch": "Epoch99",
                    "PSNR": round(metrics["PSNR"], 4),
                    "SSIM": round(metrics["SSIM"], 4),
                    "MAE": round(metrics["MAE"], 4),
                    "LPIPS": round(metrics["LPIPS"], 4),
                    "NIQE": round(metrics["NIQE"], 4),
                })
                print(f"   ✅ [{model_name}] 評估成功！PSNR={metrics['PSNR']:.4f}")

        if results_data:
            df = pd.DataFrame(results_data)
            csv_path = os.path.join(project_root, f"BASELINE_SUMMARY_LOLv2_{ds_name}.csv")
            df.to_csv(csv_path, index=False)
            print(f"\n🏆 【{ds_name} Baseline 評估完成】戰報已存入: {csv_path}")
            print(df.to_string(index=False))