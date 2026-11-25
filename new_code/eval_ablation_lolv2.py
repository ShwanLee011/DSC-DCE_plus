"""
eval_ablation_lolv2.py
────────────────────────────────────────────────────────────────
針對消融實驗進行「嚴格變因控制」的評估。
統一擷取所有組別在同一個指定 Epoch（例如 Epoch 70）的表現進行對比。

🚀 [升級] 雙引擎自動巡航：一次執行，自動完成 Real 與 Syn 雙資料集評估！
🚀 [升級] 智慧相容模式：完美對齊 LOL-v2 各種刁鑽的 GT 檔名。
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
    """ 智慧三模配對術：強效破解 LOL-v2 各種刁鑽的 GT 檔名規範 """
    extensions = ['.png', '.jpg', '.jpeg']
    for ext in extensions:
        candidate = os.path.join(gt_folder, stem + ext)
        if os.path.exists(candidate): return candidate
            
    if stem.startswith('low'):
        pure_num_stem = stem.replace('low', '', 1)
        for ext in extensions:
            candidate = os.path.join(gt_folder, pure_num_stem + ext)
            if os.path.exists(candidate): return candidate

        normal_stem = stem.replace('low', 'normal', 1)
        for ext in extensions:
            candidate = os.path.join(gt_folder, normal_stem + ext)
            if os.path.exists(candidate): return candidate
                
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
    matched = 0
    
    for img_path in img_list:
        name = os.path.basename(img_path)
        stem = os.path.splitext(name)[0]

        gt_path = find_gt_path(gt_folder, stem)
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
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return {
            "PSNR":  np.mean(psnr_l), "SSIM":  np.mean(ssim_l),
            "MAE":   np.mean(mae_l),  "LPIPS": np.mean(lpips_l),
            "NIQE":  np.nanmean(niqe_l), "Matched": matched
        }

if __name__ == '__main__':
    script_dir   = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    device       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("🚀 Ablation Study 雙引擎自動評估系統 (LOLv2 Real + Syn)")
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

    # 2. 取得使用者指定的 Epoch
    target_epoch = ask("👉 請問要統一評估哪一個 Epoch? (例如輸入 'Epoch70' 或 '70'): ")
    if not target_epoch.lower().startswith('epoch'):
        target_epoch = 'Epoch' + target_epoch

    # ── 🎯 消融組訓練時間戳記清單 ──────────────────────────────
    snapshots = [
        ('A', '20261024_231556_A_noHE'),
        ('B', '20261024_234614_B_noHE'),
        ('C', '20261025_093949_C_noHE'),
        ('D', '20261025_075512_D_HE'),
        ('E', '20261014_090700_E_HE'),
    ]

    print("\n⏳ 載入 LPIPS / NIQE 模型組件 (只載入一次，節省時間)...")

    lpips_model = lpips.LPIPS(net='alex').to(device)
    niqe_metric = pyiqa.create_metric('niqe', device=device)

    model_labels = {
        'A': 'Pure Conv', 'B': 'Full DS',
        'C': 'Hybrid',    'D': 'Pure Conv', 'E': 'Hybrid (Ours)'
    }

    # ── 雙資料集外層迴圈 ──────────────────────────────────────
    for ds_name, gt_folder in datasets_gt.items():
        print("\n" + "=" * 60)
        print(f"🚀 開始評估【{ds_name}】資料集 | 目標: {target_epoch}")
        print("=" * 60)

        if not os.path.exists(gt_folder):
            print(f"❌ 找不到 {ds_name} 的 GT 資料夾: {gt_folder}，已跳過。")
            continue

        results_data = []

        for group, snap_id in snapshots:
            folder = os.path.join(project_root, f"result_ablation_LOLv2_{ds_name}_{snap_id}")
            
            if not os.path.exists(folder):
                print(f"⚠️ 找不到組別 {group} 的結果路徑，跳過。")
                continue

            he_flag = "Yes" if "HE" in snap_id and "noHE" not in snap_id else "No"
            
            target_folder = None
            for f in os.scandir(folder):
                if f.is_dir() and f.name.lower() == target_epoch.lower():
                    target_folder = f.path
                    break

            if not target_folder:
                print(f"   ❌ 找不到 {target_epoch} 於組別 {group}")
                n_params = count_params(group)
                results_data.append({
                    "Group": group, "Model": model_labels[group], "L_HE": he_flag, "Params": f"{n_params:,}",
                    "Target_Epoch": target_epoch, "PSNR": "N/A", "SSIM": "N/A", "MAE": "N/A", "LPIPS": "N/A", "NIQE": "N/A"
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
                print(f"   ✅ [組別 {group}] PSNR={metrics['PSNR']:.4f} (已配對 {metrics['Matched']} 張)")

        if results_data:
            df = pd.DataFrame(results_data)
            cols = ['Group', 'Model', 'L_HE', 'Params', 'Target_Epoch', 'PSNR', 'SSIM', 'MAE', 'LPIPS', 'NIQE']
            df = df[cols]

            csv_dir  = os.path.join(project_root, "data", "Ablation_Eval")
            os.makedirs(csv_dir, exist_ok=True)
            csv_path = os.path.join(csv_dir, f"ABLATION_SUMMARY_LOLv2_{ds_name}_{target_epoch}.csv")
            df.to_csv(csv_path, index=False)
            print(f"\n🏆 【{ds_name} 評估完成】總表已存入: {csv_path}")
            print(df.to_string(index=False))