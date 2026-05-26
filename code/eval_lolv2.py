import torch
import numpy as np
import glob
import os
import csv
import re
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio as psnr_loss
from skimage.metrics import structural_similarity as ssim_loss
import lpips
import pyiqa
from PIL import Image
from torchvision import transforms

def natural_key(string_):
    """ 確保 Epoch2 排在 Epoch10 前面 """
    return [int(c) if c.isdigit() else c for c in re.split('([0-9]+)', string_)]

def evaluate_folder(pred_folder, gt_folder, device, loss_fn_alex, niqe_metric):
    """ 計算單一資料夾內所有圖片的平均指標 """
    img_list = sorted(glob.glob(os.path.join(pred_folder, '*.*')))
    img_list = [x for x in img_list if x.lower().endswith(('.png', '.jpg'))]

    if not img_list:
        return None

    psnr_l, ssim_l, lpips_l, niqe_l, mae_l = [], [], [], [], []
    
    for img_path in img_list:
        name = os.path.basename(img_path)
        gt_name = name.replace('low', 'normal') # 根據你的檔名規則調整
        gt_path = os.path.join(gt_folder, gt_name)

        if not os.path.exists(gt_path):
            continue

        # 讀取影像
        img_pred_pil = Image.open(img_path).convert('RGB')
        img_gt_pil = Image.open(gt_path).convert('RGB').resize(img_pred_pil.size)
        
        img_pred = np.array(img_pred_pil)
        img_gt = np.array(img_gt_pil)
        
        # NIQE
        img_tensor = transforms.ToTensor()(img_pred_pil).unsqueeze(0).to(device)
        niqe_l.append(niqe_metric(img_tensor).item())

        # PSNR / SSIM
        psnr_l.append(psnr_loss(img_gt, img_pred, data_range=255))
        ssim_l.append(ssim_loss(img_gt, img_pred, data_range=255, channel_axis=2))
        
        # MAE
        mae_l.append(np.mean(np.abs(img_gt.astype(np.float32)/255.0 - img_pred.astype(np.float32)/255.0)))

        # LPIPS
        gt_tensor = (transforms.ToTensor()(img_gt_pil).unsqueeze(0).to(device) * 2 - 1)
        pred_tensor_lpips = (img_tensor * 2 - 1)
        lpips_l.append(loss_fn_alex(gt_tensor, pred_tensor_lpips).item())

    if not psnr_l: return None

    return {
        "PSNR": np.mean(psnr_l),
        "SSIM": np.mean(ssim_l),
        "MAE": np.mean(mae_l),
        "LPIPS": np.mean(lpips_l),
        "NIQE": np.mean(niqe_l)
    }

if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("🧠 正在載入模型評估組件 (NIQE, LPIPS)...")
    loss_fn_alex = lpips.LPIPS(net='alex').to(device)
    niqe_metric = pyiqa.create_metric('niqe', device=device)
    
    # 🎯 步驟 1: 輸入要評估的結果總資料夾 (例如 data/result_lolv2_real)
    raw_input = input("👉 請輸入預測結果的總資料夾路徑: ")
    parent_pred_folder = raw_input.strip().replace('"', '').replace("'", "")
    parent_name = os.path.basename(parent_pred_folder) # 取得資料夾名稱作為 CSV 前綴

    # 🎯 步驟 2: 自動對應 GT 資料夾
    # 假設你的資料夾命名規律是 result_lolv2_real -> 對應 test_lolv2_real_gt
    dataset_type = "real" if "real" in parent_name else "syn"
    gt_folder = os.path.join(project_root, 'data', f'test_lolv2_{dataset_type}_gt')
    
    print(f"📂 預測路徑: {parent_pred_folder}")
    print(f"🎯 對應 GT: {gt_folder}")

    # 取得所有子資料夾 (Epoch151, Epoch152...)
    subfolders = [f.path for f in os.scandir(parent_pred_folder) if f.is_dir()]
    subfolders.sort(key=natural_key)

    results_data = []

    print(f"🚀 開始批次計算 {len(subfolders)} 個 Epoch 的指標...")

    for folder in subfolders:
        epoch_label = os.path.basename(folder)
        print(f"⏳ 正在評估: {epoch_label} ...", end="\r")
        
        metrics = evaluate_folder(folder, gt_folder, device, loss_fn_alex, niqe_metric)
        
        if metrics:
            metrics["Epoch"] = epoch_label
            results_data.append(metrics)

    # 🎯 步驟 3: 存成 CSV
    if results_data:
        # 整理順序，把 Epoch 放第一欄
        df = pd.DataFrame(results_data)
        cols = ['Epoch', 'PSNR', 'SSIM', 'MAE', 'LPIPS', 'NIQE']
        df = df[cols]
        
        csv_filename = f"{parent_name}_eval_results.csv"
        csv_path = os.path.join(project_root, "data", csv_filename)
        df.to_csv(csv_path, index=False)
        
        print("\n" + "="*50)
        print(f"🏆 評估完成！結果已存入: {csv_path}")
        print("="*50)
        print(df.to_string(index=False)) # 直接在終端機印出表格
    else:
        print("\n❌ 錯誤：沒有找到任何有效的評估結果。")