import torch
import numpy as np
import glob
import os
import re
from skimage.metrics import peak_signal_noise_ratio as psnr_loss
from skimage.metrics import structural_similarity as ssim_loss
import lpips
import pyiqa
from PIL import Image
from torchvision import transforms

# 引入 pandas 處理報表
try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

def natural_key(string_):
    """ 確保 Epoch2 排在 Epoch10 前面 """
    return [int(c) if c.isdigit() else c for c in re.split('([0-9]+)', string_)]

def evaluate_loop():
    # --- 🎯 修改點 1：手動輸入路徑 ---
    print("="*60)
    print("🚀 DSE-DCE+ 批次評估系統 (LOL Dataset 專用)")
    print("="*60)
    
    raw_input = input("👉 請貼上要評估的 result 資料夾路徑: ")
    # 防呆：去掉引號
    result_root = raw_input.strip().replace('"', '').replace("'", "")
    
    if not os.path.exists(result_root):
        print(f"❌ 錯誤：找不到路徑 '{result_root}'")
        return

    # 取得資料夾名稱作為 CSV 前綴 (例如: 0506_143000)
    folder_prefix = os.path.basename(result_root)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    
    # 標準答案 (Ground Truth) - 針對 LOL Dataset
    gt_folder = os.path.join(project_root, 'data', 'test_data_gt') 
    
    # 🎯 修改點 2：自動偵測子資料夾 (Epoch5, Epoch10...)
    subfolders = [f.path for f in os.scandir(result_root) if f.is_dir() and "Epoch" in f.name]
    subfolders.sort(key=lambda x: natural_key(os.path.basename(x)))

    if not subfolders:
        print(f"⚠️ 在 {result_root} 內找不到任何包含 'Epoch' 的資料夾。")
        return

    # --- 初始化指標模型 ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"⏳ 正在載入評估模型 (LPIPS, NIQE)... 使用裝置: {device}")
    loss_fn_alex = lpips.LPIPS(net='alex').to(device)
    niqe_metric = pyiqa.create_metric('niqe', device=device)
    
    results_summary = []

    print(f"🚀 開始評估共 {len(subfolders)} 個 Epoch 資料夾...")
    print("-" * 60)

    for pred_folder in subfolders:
        folder_name = os.path.basename(pred_folder)
        
        # 讀取該資料夾下的圖片
        img_list = sorted(glob.glob(os.path.join(pred_folder, '*.*')))
        img_list = [x for x in img_list if x.lower().endswith(('.png', '.jpg'))]

        if not img_list:
            continue

        psnr_list, ssim_list, lpips_list, niqe_list, mae_list = [], [], [], [], []
        print(f"正在評估 {folder_name}...", end="\r")

        for img_path in img_list:
            name = os.path.basename(img_path)
            
            # 讀取預測圖
            img_pred_pil = Image.open(img_path).convert('RGB')
            img_pred = np.array(img_pred_pil)
            img_tensor = transforms.ToTensor()(img_pred_pil).unsqueeze(0).to(device)

            # 1. 算 NIQE (無參考)
            niqe_list.append(niqe_metric(img_tensor).item())

            # 2. 算 PSNR/SSIM/MAE/LPIPS (有參考)
            gt_path = os.path.join(gt_folder, name)
            if os.path.exists(gt_path):
                img_gt_pil = Image.open(gt_path).convert('RGB').resize(img_pred_pil.size)
                img_gt = np.array(img_gt_pil)
                
                # 計算 PSNR / SSIM
                psnr_list.append(psnr_loss(img_gt, img_pred, data_range=255))
                ssim_list.append(ssim_loss(img_gt, img_pred, data_range=255, channel_axis=2))
                
                # 計算 MAE
                diff = np.abs(img_gt.astype(np.float32)/255.0 - img_pred.astype(np.float32)/255.0)
                mae_list.append(np.mean(diff))

                # 計算 LPIPS
                gt_tensor = transforms.ToTensor()(img_gt_pil).unsqueeze(0).to(device) * 2 - 1
                pred_tensor_lpips = transforms.ToTensor()(img_pred_pil).unsqueeze(0).to(device) * 2 - 1
                lpips_list.append(loss_fn_alex(gt_tensor, pred_tensor_lpips).item())

        # 存入結果
        results_summary.append({
            "Epoch": folder_name,
            "PSNR": np.mean(psnr_list) if psnr_list else 0,
            "SSIM": np.mean(ssim_list) if ssim_list else 0,
            "MAE": np.mean(mae_list) if mae_list else 0,
            "LPIPS": np.mean(lpips_list) if lpips_list else 0,
            "NIQE": np.mean(niqe_list) if niqe_list else 0
        })
        
        print(f"✅ {folder_name} Done | PSNR: {results_summary[-1]['PSNR']:.4f}") 

    # --- 最終報表 ---
    if HAS_PANDAS and results_summary:
        df = pd.DataFrame(results_summary)
        # 🎯 修改點 3：CSV 檔名帶有資料夾前綴
        csv_path = os.path.join(result_root, f'{folder_prefix}_eval_summary.csv')
        df.to_csv(csv_path, index=False)
        
        print("\n" + "="*60)
        print(f"🏆 評估完成！詳細數據已儲存至: {csv_path}")
        print("="*60)
        print(df.to_string(index=False))
    else:
        print("\n❌ 評估結束，但未產生任何數據。")

if __name__ == '__main__':
    evaluate_loop()