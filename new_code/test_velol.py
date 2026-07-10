"""
eval_velol.py
────────────────────────────────────────────────────────────────
對 test_velol.py 的輸出計算量化指標。
自動分開處理 Cap（真實）和 Syn（合成）兩個子集，
各自對應正確的 GT 資料夾，輸出兩份 CSV。

VE-LOL-L 資料夾結構（對齊截圖）：
  VE-LOL-L/
    VE-LOL-L-Cap-Full/
      VE-LOL-L-Cap-Low_test/   ← input
      VE-LOL-L-Cap-Normal_test/ ← GT（Cap）
    VE-LOL-L-Syn/
      VE-LOL-L-Syn-Low_test/   ← input
      VE-LOL-L-Syn-Normal_test/ ← GT（Syn）
    result_velol_XXX/
      Epoch5_Cap/
      Epoch5_Syn/
      Epoch10_Cap/
      ...

用法：
  python eval_velol.py
  → 輸入 result_velol_XXX 資料夾路徑
  → 自動分離 Cap / Syn，各自對齊 GT 評估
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


def evaluate_folder(pred_folder, gt_folder, device, lpips_model, niqe_metric):
    """計算單一資料夾（一個 epoch 的一個 subset）的平均指標"""
    img_list = sorted(
        [x for x in glob.glob(os.path.join(pred_folder, "*.*"))
         if x.lower().endswith(('.png', '.jpg', '.jpeg'))],
        key=lambda x: natural_key(os.path.basename(x))
    )
    if not img_list:
        return None

    psnr_l, ssim_l, lpips_l, niqe_l, mae_l = [], [], [], [], []
    matched = 0

    for img_path in img_list:
        stem    = os.path.splitext(os.path.basename(img_path))[0]
        gt_path = None
        for ext in ['.png', '.jpg', '.jpeg']:
            c = os.path.join(gt_folder, stem + ext)
            if os.path.exists(c):
                gt_path = c
                break
        if gt_path is None:
            continue

        matched += 1
        pred_pil = Image.open(img_path).convert('RGB')
        gt_pil   = Image.open(gt_path).convert('RGB')
        if gt_pil.size != pred_pil.size:
            gt_pil = gt_pil.resize(pred_pil.size, Image.LANCZOS)

        pred_np = np.array(pred_pil)
        gt_np   = np.array(gt_pil)

        psnr_l.append(psnr_fn(gt_np, pred_np, data_range=255))
        ssim_l.append(ssim_fn(gt_np, pred_np, data_range=255, channel_axis=2))
        mae_l.append(np.mean(
            np.abs(gt_np.astype(np.float32) - pred_np.astype(np.float32)) / 255.0
        ))

        pred_t = transforms.ToTensor()(pred_pil).unsqueeze(0).to(device)
        gt_t   = transforms.ToTensor()(gt_pil).unsqueeze(0).to(device)
        lpips_l.append(lpips_model(pred_t * 2 - 1, gt_t * 2 - 1).item())

        try:
            niqe_l.append(niqe_metric(pred_t).item())
        except Exception:
            niqe_l.append(np.nan)

    if not psnr_l:
        print(f"   ⚠️  無法與 GT 配對：{os.path.basename(pred_folder)}")
        return None

    print(f"   配對 {matched}/{len(img_list)} 張")
    return {
        "PSNR":  float(np.mean(psnr_l)),
        "SSIM":  float(np.mean(ssim_l)),
        "MAE":   float(np.mean(mae_l)),
        "LPIPS": float(np.mean(lpips_l)),
        "NIQE":  float(np.nanmean(niqe_l)),
    }


def run_subset(result_root, gt_folder, suffix, device,
               lpips_model, niqe_metric):
    """
    掃描 result_root 下所有名稱含 suffix（_Cap 或 _Syn）的子資料夾，
    對 gt_folder 做評估，回傳 DataFrame。
    """
    folders = sorted(
        [f.path for f in os.scandir(result_root)
         if f.is_dir() and suffix in f.name and "Epoch" in f.name],
        key=lambda x: natural_key(os.path.basename(x))
    )
    if not folders:
        print(f"   ⚠️  找不到任何 {suffix} 子資料夾")
        return pd.DataFrame()

    results = []
    for folder in folders:
        folder_name = os.path.basename(folder)
        # 從 "Epoch70_Cap" 取出 "Epoch70"
        epoch_name  = folder_name.replace(suffix, "")
        print(f"   ⏳ {folder_name}")

        metrics = evaluate_folder(folder, gt_folder, device,
                                  lpips_model, niqe_metric)
        if metrics:
            metrics["Epoch"] = epoch_name
            results.append(metrics)
            print(f"      PSNR={metrics['PSNR']:.4f}  "
                  f"SSIM={metrics['SSIM']:.4f}  "
                  f"LPIPS={metrics['LPIPS']:.4f}  "
                  f"NIQE={metrics['NIQE']:.4f}")

    if not results:
        return pd.DataFrame()

    cols = ['Epoch', 'PSNR', 'SSIM', 'MAE', 'LPIPS', 'NIQE']
    df   = pd.DataFrame(results)[cols]

    # 加平均行
    avg = {c: round(df[c].mean(), 4) if c != 'Epoch' else 'AVERAGE'
           for c in cols}
    df  = pd.concat([df, pd.DataFrame([avg])], ignore_index=True)
    return df


if __name__ == '__main__':
    script_dir   = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    device       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("🚀 VE-LOL 批次評估系統（Cap / Syn 分離）")
    print("=" * 60)

    # ── 輸入 result 資料夾 ──────────────────────────────────────
    result_root = ask("👉 result_velol_XXX 資料夾路徑: ")
    if not os.path.exists(result_root):
        print(f"❌ 找不到路徑：{result_root}")
        exit(1)

    # ── GT 路徑：預設自動對齊截圖結構 ──────────────────────────
    velol_base   = os.path.join(project_root, "VE-LOL-L")
    default_cap_gt = os.path.join(velol_base, "VE-LOL-L-Cap-Full",
                                  "VE-LOL-L-Cap-Normal_test")
    default_syn_gt = os.path.join(velol_base, "VE-LOL-L-Syn",
                                  "VE-LOL-L-Syn-Normal_test")

    print(f"\n💡 預設 Cap GT: {default_cap_gt}")
    print(f"💡 預設 Syn GT: {default_syn_gt}")

    raw_cap = ask("👉 Cap GT 路徑（直接 Enter 使用預設）: ", allow_empty=True)
    raw_syn = ask("👉 Syn GT 路徑（直接 Enter 使用預設）: ", allow_empty=True)
    cap_gt  = raw_cap if raw_cap else default_cap_gt
    syn_gt  = raw_syn if raw_syn else default_syn_gt

    for label, path in [("Cap GT", cap_gt), ("Syn GT", syn_gt)]:
        if not os.path.exists(path):
            print(f"❌ 找不到 {label}：{path}")
            exit(1)

    print(f"\n📂 result 根目錄 : {result_root}")
    print(f"📂 Cap GT        : {cap_gt}")
    print(f"📂 Syn GT        : {syn_gt}")

    # ── 載入評估模型（只載入一次）──────────────────────────────
    print("\n⏳ 載入 LPIPS / NIQE 模型...")
    lpips_model = lpips.LPIPS(net='alex').to(device)
    niqe_metric = pyiqa.create_metric('niqe', device=device)

    result_name = os.path.basename(result_root.rstrip(os.sep))

    # ── 評估 Cap ────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print(f"📊 Cap（真實場景）評估")
    print(f"{'─'*60}")
    df_cap = run_subset(result_root, cap_gt, "_Cap",
                        device, lpips_model, niqe_metric)
    if not df_cap.empty:
        csv_cap = os.path.join(result_root,
                               f"EVAL_velol_Cap_{result_name}.csv")
        df_cap.to_csv(csv_cap, index=False)
        print(f"\n💾 Cap CSV → {csv_cap}")
        print(df_cap.to_string(index=False))

    # ── 評估 Syn ────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print(f"📊 Syn（合成場景）評估")
    print(f"{'─'*60}")
    df_syn = run_subset(result_root, syn_gt, "_Syn",
                        device, lpips_model, niqe_metric)
    if not df_syn.empty:
        csv_syn = os.path.join(result_root,
                               f"EVAL_velol_Syn_{result_name}.csv")
        df_syn.to_csv(csv_syn, index=False)
        print(f"\n💾 Syn CSV → {csv_syn}")
        print(df_syn.to_string(index=False))

    print(f"\n{'='*60}")
    print(f"🏆 VE-LOL 評估完成！")
    print(f"{'='*60}")