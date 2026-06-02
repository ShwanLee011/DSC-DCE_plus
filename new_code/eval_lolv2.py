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


def natural_key(s):
    return [int(c) if c.isdigit() else c for c in re.split(r'([0-9]+)', s)]


def evaluate_folder(pred_folder, gt_folder, device, loss_fn_alex, niqe_metric):
    """計算單一資料夾內所有圖片的平均指標"""
    img_list = sorted(
        [x for x in glob.glob(os.path.join(pred_folder, '*.*'))
         if x.lower().endswith(('.png', '.jpg', '.jpeg'))],
        key=lambda x: natural_key(os.path.basename(x))   # ← basename 排序
    )

    if not img_list:
        return None

    psnr_l, ssim_l, lpips_l, niqe_l, mae_l = [], [], [], [], []

    for img_path in img_list:
        name = os.path.basename(img_path)

        # LOL-v2 Real 檔名對齊：low00001.png → normal00001.png
        if name.startswith('low'):
            gt_name = name.replace('low', 'normal', 1)
        else:
            gt_name = name

        gt_path = os.path.join(gt_folder, gt_name)

        if not os.path.exists(gt_path):
            # 取消下行注解可以排查哪張圖對不上
            # print(f"❌ 找不到 GT: {gt_path}")
            continue

        img_pred_pil = Image.open(img_path).convert('RGB')
        img_gt_pil   = Image.open(gt_path).convert('RGB')

        # GT 若尺寸不同，resize 到 pred 大小
        if img_gt_pil.size != img_pred_pil.size:
            img_gt_pil = img_gt_pil.resize(img_pred_pil.size, Image.LANCZOS)

        img_pred = np.array(img_pred_pil)
        img_gt   = np.array(img_gt_pil)

        # NIQE（無參考）
        img_tensor = transforms.ToTensor()(img_pred_pil).unsqueeze(0).to(device)
        try:
            niqe_l.append(niqe_metric(img_tensor).item())
        except Exception:
            # 破圖（全白/無紋理）SVD 可能崩潰，給 NaN 放行
            niqe_l.append(np.nan)

        # PSNR / SSIM / MAE
        psnr_l.append(psnr_loss(img_gt, img_pred, data_range=255))
        ssim_l.append(ssim_loss(img_gt, img_pred, data_range=255, channel_axis=2))
        mae_l.append(np.mean(
            np.abs(img_gt.astype(np.float32) - img_pred.astype(np.float32)) / 255.0
        ))

        # LPIPS（需要 [-1,1] 範圍）
        gt_t   = transforms.ToTensor()(img_gt_pil).unsqueeze(0).to(device) * 2 - 1
        pred_t = img_tensor * 2 - 1
        lpips_l.append(loss_fn_alex(gt_t, pred_t).item())

    if not psnr_l:
        print(f"⚠️  {os.path.basename(pred_folder)}: 所有圖片皆無法與 GT 對齊，請確認 GT 檔名")
        return None

    return {
        "PSNR":  np.mean(psnr_l),
        "SSIM":  np.mean(ssim_l),
        "MAE":   np.mean(mae_l),
        "LPIPS": np.mean(lpips_l),
        "NIQE":  np.nanmean(niqe_l),   # nanmean 跳過 NaN
    }


if __name__ == '__main__':
    script_dir   = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)   # D:\My_Master_Project\
    device       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("🧠 載入評估組件 (NIQE, LPIPS)...")
    loss_fn_alex = lpips.LPIPS(net='alex').to(device)
    niqe_metric  = pyiqa.create_metric('niqe', device=device)

    print(f"\n📂 data 目錄: {os.path.join(project_root, 'data')}")
    raw = input("👉 請貼上要評估的總資料夾路徑: ")
    parent_pred_folder = raw.strip().replace('"', '').replace("'", "")
    parent_name        = os.path.basename(parent_pred_folder.rstrip(os.sep))

    if not os.path.exists(parent_pred_folder):
        print(f"❌ 找不到路徑：{parent_pred_folder}")
        exit(1)

    # 只掃一層子資料夾，按 basename 自然排序
    subfolders = sorted(
        [f.path for f in os.scandir(parent_pred_folder) if f.is_dir()],
        key=lambda x: natural_key(os.path.basename(x))   # ← 修正：只對 basename 排序
    )

    results_data = []
    print(f"\n🚀 開始評估，共 {len(subfolders)} 個子資料夾...")

    for folder in subfolders:
        folder_name = os.path.basename(folder)

        # 根據資料夾名稱自動對齊 GT 路徑
        if "Real_captured" in folder_name:
            gt_folder  = os.path.join(project_root, "LOLv2", "Real_captured", "Test", "Normal")
            mode_label = "Real"
        else:
            gt_folder  = os.path.join(project_root, "LOLv2", "Synthetic", "Test", "Normal")
            mode_label = "Synthetic"

        print(f"⏳ {folder_name}")
        print(f"   GT → {gt_folder}")

        metrics = evaluate_folder(folder, gt_folder, device, loss_fn_alex, niqe_metric)

        if metrics:
            metrics["Model_Tag"] = (folder_name
                                    .replace("result_lolv2_Real_captured_", "")
                                    .replace("result_lolv2_Synthetic_", ""))
            metrics["Type"] = mode_label
            results_data.append(metrics)
            print(f"   ✅ PSNR={metrics['PSNR']:.4f}  SSIM={metrics['SSIM']:.4f}  "
                  f"LPIPS={metrics['LPIPS']:.4f}  NIQE={metrics['NIQE']:.4f}")

    if not results_data:
        print("\n❌ 無任何評估數據，請確認路徑與 GT 設定")
        exit(1)

    df   = pd.DataFrame(results_data)
    cols = ['Model_Tag', 'Type', 'PSNR', 'SSIM', 'MAE', 'LPIPS', 'NIQE']
    df   = df[cols]

    # 排序：先 Type，再 Epoch 號碼（自然排序）
    df['_epoch'] = df['Model_Tag'].str.extract(r'(\d+)').astype(int)
    df = df.sort_values(by=['Type', '_epoch']).drop(columns=['_epoch'])

    csv_path = os.path.join(project_root, "data", f"EVAL_REPORT_{parent_name}.csv")
    df.to_csv(csv_path, index=False)

    print("\n" + "=" * 70)
    print(f"🏆 評估完成！CSV 儲存至: {csv_path}")
    print("=" * 70)
    print(df.to_string(index=False))