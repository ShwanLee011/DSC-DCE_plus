"""
eval_ablation.py (指定 Epoch 擷取版 - 雙模相容 LOLv1 & LOLv2)
────────────────────────────────────────────────────────────────
針對消融實驗進行「嚴格變因控制」的評估。
統一擷取所有組別在同一個指定 Epoch（例如 Epoch 70）的表現進行對比。

🚀 [升級] 智慧相容模式：同時支援 LOLv1 (原檔名配對) 與 LOLv2 (low->normal 配對)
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
    models = {
        'A': model_ablation.enhance_net_A,
        'B': model_ablation.enhance_net_B,
        'C': model_ablation.enhance_net_C,
        'D': model_ablation.enhance_net_D,
        'E': model_E.enhance_net_nosci,
    }
    net = models[model_type]()
    return sum(p.numel() for p in net.parameters() if p.requires_grad)

def find_gt_path(gt_folder, stem):
    """ 智慧雙模配對：同時支援 LOLv1 與 LOLv2 的 GT 命名規則 """
    extensions = ['.png', '.jpg', '.jpeg']
    
    # 1. 優先嘗試直接配對 (LOLv1 模式)
    for ext in extensions:
        candidate = os.path.join(gt_folder, stem + ext)
        if os.path.exists(candidate):
            return candidate
            
    # 2. 若找不到，且檔名為 low 開頭，嘗試轉為 normal (LOLv2 模式)
    if stem.startswith('low'):
        alt_stem = stem.replace('low', 'normal', 1)
        for ext in extensions:
            candidate = os.path.join(gt_folder, alt_stem + ext)
            if os.path.exists(candidate):
                return candidate
                
    return None

def evaluate_specific_epoch(pred_folder, gt_folder, device, lpips_model, niqe_metric):
    """只評估指定的資料夾 (單一 Epoch)"""
    img_list = sorted(
        [x for x in glob.glob(os.path.join(pred_folder, "*.*"))
         if x.lower().endswith(('.png', '.jpg', '.jpeg'))],
        key=lambda x: natural_key(os.path.basename(x))
    )
    if not img_list: return None

    psnr_l, ssim_l, lpips_l, niqe_l, mae_l = [], [], [], [], []
    
    for img_path in img_list:
        name = os.path.basename(img_path)
        stem = os.path.splitext(name)[0]

        # 使用智慧雙模配對尋找 GT
        gt_path = find_gt_path(gt_folder, stem)
        if not gt_path: 
            continue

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
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return {
            "PSNR":  np.mean(psnr_l), "SSIM":  np.mean(ssim_l),
            "MAE":   np.mean(mae_l),  "LPIPS": np.mean(lpips_l),
            "NIQE":  np.nanmean(niqe_l)
        }

if __name__ == '__main__':
    script_dir   = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    device       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("🚀 Ablation Study 指定 Epoch 評估系統 (支援 LOLv1 & LOLv2)")
    print("=" * 60)

    # 1. 取得 GT 路徑
    gt_folder = ask("👉 請輸入 Ground Truth 資料夾路徑 (LOLv1 或 LOLv2 皆可): ")
    if not os.path.exists(gt_folder):
        print(f"❌ 找不到 GT 資料夾: {gt_folder}")
        exit(1)

    # 2. 取得使用者指定的 Epoch
    target_epoch = ask("👉 請問要統一評估哪一個 Epoch? (例如輸入 'Epoch70' 或 '70'): ")
    if not target_epoch.lower().startswith('epoch'):
        target_epoch = 'Epoch' + target_epoch

    # ── 🎯 硬派 Config 清單 ──────────────────────────────
    # 請根據你實際跑出來的資料夾路徑進行修改
    # (如果這次跑的是 LOLv1，就把路徑換成 LOLv1 輸出的 result 資料夾)
    ablation_configs = [
        ('A', os.path.join(project_root, "result_ablation_LOLv2_20260602_151245_A_noHE")),
        ('B', os.path.join(project_root, "result_ablation_LOLv2_20260602_160039_B_noHE")),
        ('C', os.path.join(project_root, "result_ablation_LOLv2_20260602_164918_C_noHE")),
        ('D', os.path.join(project_root, "result_ablation_LOLv2_20260602_202202_D_HE")),
        ('E', os.path.join(project_root, "result_ablation_LOLv2_20260602_210231_E_HE")),
    ]

    print("\n⏳ 載入 LPIPS / NIQE 模型組件...")
    lpips_model = lpips.LPIPS(net='alex').to(device)
    niqe_metric = pyiqa.create_metric('niqe', device=device)

    model_labels = {
        'A': 'Pure Conv', 'B': 'Full DS',
        'C': 'Hybrid',    'D': 'Pure Conv', 'E': 'Hybrid (Ours)'
    }

    results_data = []

    print("\n" + "=" * 60)
    print(f"🚀 引擎啟動，開始對準目標: {target_epoch} ...")
    print("=" * 60)

    for group, folder in ablation_configs:
        if not folder or not os.path.exists(folder):
            print(f"⚠️  組別 {group} 設定為空或路徑不存在，跳過不處理。")
            continue

        print(f"⏳ 正在尋找組別 {group} 的 {target_epoch} ...")
        
        he_flag = "Yes" if "HE" in os.path.basename(folder) and "noHE" not in os.path.basename(folder) else "No"
        
        target_folder = None
        for f in os.scandir(folder):
            if f.is_dir() and f.name.lower() == target_epoch.lower():
                target_folder = f.path
                break

        if not target_folder:
            print(f"   ❌ 找不到 {target_epoch} 於 {os.path.basename(folder)}")
            n_params = count_params(group)
            results_data.append({
                "Group":  group, "Model": model_labels[group], "L_HE": he_flag, "Params": f"{n_params:,}", "Target_Epoch": target_epoch,
                "PSNR": "N/A", "SSIM": "N/A", "MAE": "N/A", "LPIPS": "N/A", "NIQE": "N/A"
            })
            continue

        metrics = evaluate_specific_epoch(target_folder, gt_folder, device, lpips_model, niqe_metric)

        if metrics:
            n_params = count_params(group)
            results_data.append({
                "Group":        group,
                "Model":        model_labels[group],
                "L_HE":         he_flag,
                "Params":       f"{n_params:,}",
                "Target_Epoch": target_epoch,
                "PSNR":         round(metrics["PSNR"], 4),
                "SSIM":         round(metrics["SSIM"], 4),
                "MAE":          round(metrics["MAE"], 4),
                "LPIPS":        round(metrics["LPIPS"], 4),
                "NIQE":         round(metrics["NIQE"], 4),
            })
            print(f"   ✅ [組別 {group}] {target_epoch} | PSNR={metrics['PSNR']:.4f}  SSIM={metrics['SSIM']:.4f}")

    if not results_data:
        print("\n❌ 錯誤：未成功評估任何組別的數據")
        exit(1)

    df = pd.DataFrame(results_data)
    cols = ['Group', 'Model', 'L_HE', 'Params', 'Target_Epoch', 'PSNR', 'SSIM', 'MAE', 'LPIPS', 'NIQE']
    df = df[cols]

    # 取得資料集名稱標籤 (依據 GT 路徑自動判斷)
    dataset_tag = "LOLv2" if "LOL-v2" in gt_folder else "LOLv1"
    csv_path = os.path.join(project_root, f"ABLATION_SUMMARY_{dataset_tag}_{target_epoch}.csv")
    df.to_csv(csv_path, index=False)

    print("\n" + "=" * 80)
    print(f"🏆 【固定 Epoch 評估完成】數據總表已存入: {csv_path}")
    print("=" * 80)
    print(df.to_string(index=False))