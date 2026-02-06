import torch
import numpy as np
import glob
import os
from skimage.metrics import peak_signal_noise_ratio as psnr_loss
from skimage.metrics import structural_similarity as ssim_loss
import lpips
import pyiqa
from PIL import Image
from torchvision import transforms
import sys

# 為了讓報表漂亮，引入 pandas (如果沒裝 pandas 可以註解掉 dataframe 那幾行)
try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

def evaluate_loop():
    # --- 路徑與參數設定 ---
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    
    # 你的結果根目錄
    result_root = os.path.join(project_root, 'data', 'result')
    # 標準答案 (Ground Truth)
    gt_folder = os.path.join(project_root, 'data', 'test_data_gt') # 請確認這路徑是對的
    
    # 要評估的範圍 (必須跟 test_loop.py 一致)
    target_epochs = range(5, 201, 5)

    # --- 初始化指標模型 (只載入一次，節省時間) ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("⏳ 正在載入評估模型 (LPIPS, NIQE)... 請稍候")
    loss_fn_alex = lpips.LPIPS(net='alex').to(device)
    niqe_metric = pyiqa.create_metric('niqe', device=device)
    
    # 儲存結果的清單
    results_summary = []

    print(f"🚀 開始批量評估: {list(target_epochs)}")
    print("-" * 60)

    for epoch in target_epochs:
        folder_name = f"Epoch{epoch}"
        pred_folder = os.path.join(result_root, folder_name)
        
        if not os.path.exists(pred_folder):
            print(f"⚠️ 跳過 {folder_name}: 資料夾不存在")
            continue
            
        # 讀取該資料夾下的圖片
        img_list = sorted(glob.glob(os.path.join(pred_folder, '*.*')))
        img_list = [x for x in img_list if x.lower().endswith(('.png', '.jpg'))]

        if len(img_list) == 0:
            print(f"⚠️ 跳過 {folder_name}: 裡面沒有圖片")
            continue

        # 初始化暫存分數
        psnr_list, ssim_list, lpips_list, niqe_list, mae_list = [], [], [], [], []

        print(f"正在評估 {folder_name}...", end="\r")

        for img_path in img_list:
            name = os.path.basename(img_path)
            
            # 讀取預測圖
            img_pred_pil = Image.open(img_path).convert('RGB')
            img_pred = np.array(img_pred_pil)
            img_tensor = transforms.ToTensor()(img_pred_pil).unsqueeze(0).to(device)

            # 1. 算 NIQE (不用 GT)
            score_niqe = niqe_metric(img_tensor).item()
            niqe_list.append(score_niqe)

            # 2. 算 PSNR/SSIM/LPIPS (需要 GT)
            gt_path = os.path.join(gt_folder, name)
            if os.path.exists(gt_path):
                img_gt_pil = Image.open(gt_path).convert('RGB').resize(img_pred_pil.size)
                img_gt = np.array(img_gt_pil)
                gt_tensor = transforms.ToTensor()(img_gt_pil).unsqueeze(0).to(device) * 2 - 1
                pred_tensor_lpips = transforms.ToTensor()(img_pred_pil).unsqueeze(0).to(device) * 2 - 1
                
                psnr_list.append(psnr_loss(img_gt, img_pred, data_range=255))
                ssim_list.append(ssim_loss(img_gt, img_pred, data_range=255, channel_axis=2))
                lpips_list.append(loss_fn_alex(gt_tensor, pred_tensor_lpips).item())
                # 🆕 新增：計算 MAE
                # 記得先轉成 float 避免溢位，然後算絕對值差異的平均
                diff = np.abs(img_gt.astype(np.float32)/255.0 - img_pred.astype(np.float32)/255.0)
                mae_list.append(np.mean(diff))
        # 計算平均
        avg_niqe = np.mean(niqe_list) if niqe_list else 0
        avg_psnr = np.mean(psnr_list) if psnr_list else 0
        avg_ssim = np.mean(ssim_list) if ssim_list else 0
        avg_lpips = np.mean(lpips_list) if lpips_list else 0
        avg_mae = np.mean(mae_list) if mae_list else 0 # 🆕
        # 存入結果
        results_summary.append({
            "Epoch": epoch,
            "PSNR": avg_psnr,
            "SSIM": avg_ssim,
            "MAE": avg_mae,
            "LPIPS": avg_lpips,
            "NIQE": avg_niqe
        })
        
        print(f"✅ {folder_name} Done | PSNR: {avg_psnr:.2f} | MAE: {avg_mae:.2f}") 

    # --- 最終報告 ---
    print("\n" + "="*60)
    print("🏆 最終排行榜 (Epoch Validation Summary)")
    print("="*60)
    print(f"{'Epoch':<10} | {'PSNR (High↑)':<12} | {'SSIM (High↑)':<12} | {'MAE (Low↓)':<12} | {'LPIPS (Low↓)':<12} | {'NIQE (Low↓)':<12}")
    print("-" * 60)
    
    best_psnr = {"val": -1, "epoch": -1}

    for res in results_summary:
        print(f"{res['Epoch']:<10} | {res['PSNR']:<12.4f} | {res['SSIM']:<12.4f} | {res['MAE']:<12.4f} | {res['LPIPS']:<12.4f} | {res['NIQE']:<12.4f}")
        
        if res['PSNR'] > best_psnr["val"]:
            best_psnr["val"] = res['PSNR']
            best_psnr["epoch"] = res['Epoch']

    print("="*60)
    print(f"💡 PSNR 最高的模型是: Epoch {best_psnr['epoch']} ({best_psnr['val']:.4f} dB)")
    
    # 額外功能：如果想存成 Excel
    if HAS_PANDAS:
        df = pd.DataFrame(results_summary)
        csv_path = os.path.join(result_root, 'validation_summary.csv')
        df.to_csv(csv_path, index=False)
        print(f"📄 詳細數據已儲存至: {csv_path}")

if __name__ == '__main__':
    evaluate_loop()