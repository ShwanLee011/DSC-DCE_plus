import torch
import numpy as np
import glob
import os
import re
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio as psnr_loss
from skimage.metrics import structural_similarity as ssim_loss
import lpips
import pyiqa
from PIL import Image
from torchvision import transforms

def natural_key(string_):
    return [int(c) if c.isdigit() else c for c in re.split('([0-9]+)', string_)]

def evaluate_folder(pred_folder, gt_folder, device, loss_fn_alex, niqe_metric):
    """ 計算單一資料夾內所有圖片的平均指標 """
    img_list = sorted(glob.glob(os.path.join(pred_folder, '*.*')))
    img_list = [x for x in img_list if x.lower().endswith(('.png', '.jpg', '.jpeg'))]

    if not img_list:
        return None

    psnr_l, ssim_l, lpips_l, niqe_l, mae_l = [], [], [], [], []
    
    for img_path in img_list:
        name = os.path.basename(img_path)
        
        # 🎯 LOL-v2 Real 關鍵檔名對齊術：
        # 如果你測試生成的圖叫 low00001.png，但 GT 叫 normal00001.png，這行會完美自動變身！
        if name.startswith('low'):
            gt_name = name.replace('low', 'normal')
        elif name.startswith('normal'):
            gt_name = name
        else:
            gt_name = name
            
        gt_path = os.path.join(gt_folder, gt_name)

        # 🚨 如果對齊後還是找不到，就跳過（可取消下面註解來檢查是哪個檔名不對）
        if not os.path.exists(gt_path):
            # print(f"❌ 找不到 GT 對應檔! 預期路徑: {gt_path}")
            continue

        img_pred_pil = Image.open(img_path).convert('RGB')
        img_gt_pil = Image.open(gt_path).convert('RGB').resize(img_pred_pil.size)
        
        img_pred = np.array(img_pred_pil)
        img_gt = np.array(img_gt_pil)
        
        # 計算 NIQE
        img_tensor = transforms.ToTensor()(img_pred_pil).unsqueeze(0).to(device)
        try:
            niqe_l.append(niqe_metric(img_tensor).item())
        except Exception as e:
            # 如果模型在 Epoch 105 後吐出死白或無紋理的破圖，SVD 矩陣會崩潰
            # 我們給予 NaN (無效值) 並放行，不讓整支腳本當機
            niqe_l.append(np.nan)

        # 計算 PSNR / SSIM / MAE
        psnr_l.append(psnr_loss(img_gt, img_pred, data_range=255))
        ssim_l.append(ssim_loss(img_gt, img_pred, data_range=255, channel_axis=2))
        mae_l.append(np.mean(np.abs(img_gt.astype(np.float32)/255.0 - img_pred.astype(np.float32)/255.0)))

        # 計算 LPIPS
        gt_tensor = (transforms.ToTensor()(img_gt_pil).unsqueeze(0).to(device) * 2 - 1)
        pred_tensor_lpips = (img_tensor * 2 - 1)
        lpips_l.append(loss_fn_alex(gt_tensor, pred_tensor_lpips).item())

    # 💡 防呆機制：如果整個資料夾跑完卻沒對齊到任何一張圖的分數，給予終端機警告
    if not psnr_l: 
        print(f"⚠️  警告：資料夾 {os.path.basename(pred_folder)} 內所有圖片皆無法與 GT 對齊！請檢查 GT 檔名。")
        return None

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
    
    # =========================================================
    # 🎯 讀入指定的個別分裝盒路徑
    # =========================================================
    print(f"\n📂 目前可用的結果目錄位於: {os.path.join(project_root, 'data')}")
    raw_input = input("👉 請貼上你想評估的總資料夾路徑 (例如 data/result_lol2_snapshot_20260521_190107(2.5)): ")
    parent_pred_folder = raw_input.strip().replace('"', '').replace("'", "")
    parent_name = os.path.basename(parent_pred_folder)

    subfolders = [f.path for f in os.scandir(parent_pred_folder) if f.is_dir()]
    subfolders.sort(key=natural_key)

    results_data = []
    print(f"\n🚀 流水線發動！正在精密自動對齊 /Test/Normal 標準答案...")

    for folder in subfolders:
        folder_name = os.path.basename(folder)
        
        # 🎯 精密自動對齊：根據資料夾名稱，自動鎖定真實的 Ground Truth 資料夾路徑！
        if "Real_captured" in folder_name:
            gt_folder = os.path.join(project_root, "LOLv2", "Real_captured", "Test", "Normal")
            mode_label = "Real"
        else:
            gt_folder = os.path.join(project_root, "LOLv2", "Synthetic", "Test", "Normal")
            mode_label = "Synthetic"
            
        print(f"⏳ 正在評估: {folder_name}")
        print(f"   🎯 自動對齊 GT 路徑 -> {gt_folder}")
        
        metrics = evaluate_folder(folder, gt_folder, device, loss_fn_alex, niqe_metric)
        
        if metrics:
            metrics["Model_Tag"] = folder_name.replace("result_lolv2_Real_captured_", "").replace("result_lolv2_Synthetic_", "")
            metrics["Type"] = mode_label
            results_data.append(metrics)

    if results_data:
        df = pd.DataFrame(results_data)
        cols = ['Model_Tag', 'Type', 'PSNR', 'SSIM', 'MAE', 'LPIPS', 'NIQE']
        df = df[cols]
        
        # 排序邏輯：先按 Type(Real/Synthetic) 分類，再按 Model_Tag (Epoch) 自然排序排序
        df['epoch_num'] = df['Model_Tag'].str.extract(r'(\d+)').astype(int)
        df = df.sort_values(by=['Type', 'epoch_num']).drop(columns=['epoch_num'])
        
        csv_filename = f"EVAL_REPORT_{parent_name}.csv"
        csv_path = os.path.join(project_root, "data", csv_filename)
        df.to_csv(csv_path, index=False)
        
        print("\n" + "="*70)
        print(f"🏆 評估完成！數據總表已存入: {csv_path}")
        print("="*70)
        print(df.to_string(index=False))