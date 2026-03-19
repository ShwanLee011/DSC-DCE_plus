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

def evaluate_lolv2(dataset_type, device, loss_fn_alex, niqe_metric, project_root):
    # --- 路徑設定 ---
    pred_folder = os.path.join(project_root, 'data', f'result_lolv2_{dataset_type}')
    gt_folder = os.path.join(project_root, 'data', f'test_lolv2_{dataset_type}_gt')
    
    img_list = sorted(glob.glob(os.path.join(pred_folder, '*.*')))
    img_list = [x for x in img_list if x.lower().endswith(('.png', '.jpg'))]

    if not img_list:
        print(f"⚠️ 找不到 {dataset_type} 的預測圖片，請確認路徑: {pred_folder}")
        return

    psnr_list, ssim_list, lpips_list, niqe_list, mae_list = [], [], [], [], []

    print(f"⏳ 正在計算 [{dataset_type.upper()}] 指標 (處理前綴: low -> normal)...")
    
    for img_path in img_list:
        name = os.path.basename(img_path)
        # 💡 核心修改：將預測圖的 'low' 換成 'normal' 去找對應的 GT
        gt_name = name.replace('low', 'normal')
        gt_path = os.path.join(gt_folder, gt_name)

        if not os.path.exists(gt_path):
            # 備案：如果檔名沒加底線或是其他變體，嘗試搜尋包含數字的檔案
            print(f"❌ 找不到對應 GT: {gt_name} (路徑: {gt_path})，跳過此張。")
            continue

        # --- 開始計算 ---
        img_pred_pil = Image.open(img_path).convert('RGB')
        img_gt_pil = Image.open(gt_path).convert('RGB').resize(img_pred_pil.size)
        
        img_pred = np.array(img_pred_pil)
        img_gt = np.array(img_gt_pil)
        
        # 指標 1: NIQE (無參考)
        img_tensor = transforms.ToTensor()(img_pred_pil).unsqueeze(0).to(device)
        niqe_list.append(niqe_metric(img_tensor).item())

        # 指標 2: PSNR / SSIM
        psnr_list.append(psnr_loss(img_gt, img_pred, data_range=255))
        ssim_list.append(ssim_loss(img_gt, img_pred, data_range=255, channel_axis=2))
        
        # 指標 3: MAE
        mae_list.append(np.mean(np.abs(img_gt.astype(np.float32)/255.0 - img_pred.astype(np.float32)/255.0)))

        # 指標 4: LPIPS (感知相似度)
        gt_tensor = (transforms.ToTensor()(img_gt_pil).unsqueeze(0).to(device) * 2 - 1)
        pred_tensor_lpips = (img_tensor * 2 - 1)
        lpips_list.append(loss_fn_alex(gt_tensor, pred_tensor_lpips).item())

    # --- 輸出結果 ---
    if psnr_list:
        print("\n" + "="*50)
        print(f"🏆 LOL-v2 [{dataset_type.upper()}] 最終成績單")
        print("="*50)
        print(f"PSNR (↑):  {np.mean(psnr_list):.4f} dB")
        print(f"SSIM (↑):  {np.mean(ssim_list):.4f}")
        print(f"MAE  (↓):  {np.mean(mae_list):.4f}")
        print(f"LPIPS(↓):  {np.mean(lpips_list):.4f}")
        print(f"NIQE (↓):  {np.mean(niqe_list):.4f}")
        print("="*50 + "\n")
    else:
        print(f"❌ 錯誤：雖然有預測圖，但與 GT 資料夾中的圖片完全對不起來。")

if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("🧠 正在載入模型評估組件...")
    loss_fn_alex = lpips.LPIPS(net='alex').to(device)
    niqe_metric = pyiqa.create_metric('niqe', device=device)
    
    # 測試兩組
    evaluate_lolv2("real", device, loss_fn_alex, niqe_metric, project_root)
    evaluate_lolv2("syn", device, loss_fn_alex, niqe_metric, project_root)