"""
test_darkface.py
────────────────────────────────────────────────────────────────
對 DarkFace 資料集做推論並計算 NIQE 定量指標。

DarkFace 資料集結構：
  DarkFace/
    images/    ← 6000 張低光人臉圖（.jpg）
    labels/    ← bounding box 標注（本腳本不使用）

由於 DarkFace 無 GT 配對圖，只能計算 No-Reference 指標：
  - NIQE（越低越好）：評估增強後圖像的自然度

輸出結構：
  DarkFace/
    result_darkface_<snapshot_name>/
      Epoch70/
        <增強圖>.jpg
      NIQE_REPORT_<snapshot_name>.csv   ← 每個 Epoch 的平均 NIQE

前置套件：
  pip install pyiqa

用法：
  直接執行，在腳本底部的 snapshot_dirs 填入要跑的 snapshot 路徑
  python test_darkface.py
────────────────────────────────────────────────────────────────
"""

import torch
import torchvision
import os
import numpy as np
from PIL import Image
import glob
import re
import pandas as pd
import pyiqa
import model

def natural_key(s):
    return [int(c) if c.isdigit() else c for c in re.split(r'([0-9]+)', s)]


@torch.no_grad()
def process_and_evaluate(device, snapshot_path, input_dir,
                          output_epoch_dir, niqe_metric):
    """
    對單一 Epoch 做推論並計算每張圖的 NIQE，回傳平均值。
    DarkFace 圖片解析度不一，直接以原始解析度推論（不 resize）。
    若遇到大圖 OOM，自動切 patch。
    """
    img_list = sorted(
        [f for f in glob.glob(os.path.join(input_dir, "*.*"))
         if f.lower().endswith(('.jpg', '.jpeg', '.png'))],
        key=lambda x: natural_key(os.path.basename(x))
    )
    if not img_list:
        print(f"   ⚠️  找不到任何圖片 -> {input_dir}")
        return None

    os.makedirs(output_epoch_dir, exist_ok=True)

    # 載入模型
    net = model.enhance_net_nosci().to(device)
    net.load_state_dict(
        torch.load(snapshot_path, map_location=device, weights_only=True))
    net.eval()

    niqe_list  = []
    PATCH_SIZE = 512   # 超過此解析度自動切 patch，避免 OOM

    for idx, image_path in enumerate(img_list):
        img_name = os.path.basename(image_path)
        pil_img  = Image.open(image_path).convert('RGB')
        H, W     = pil_img.height, pil_img.width

        t = torch.from_numpy(
            np.asarray(pil_img) / 255.0
        ).float().permute(2, 0, 1).unsqueeze(0)   # CPU

        # ── 大圖切 patch 推論 ──────────────────────────────
        if H * W > PATCH_SIZE * PATCH_SIZE:
            import math
            output = torch.zeros_like(t)
            n_h = math.ceil(H / PATCH_SIZE)
            n_w = math.ceil(W / PATCH_SIZE)
            for i in range(n_h):
                for j in range(n_w):
                    h0 = i * PATCH_SIZE
                    h1 = min(h0 + PATCH_SIZE, H)
                    w0 = j * PATCH_SIZE
                    w1 = min(w0 + PATCH_SIZE, W)
                    patch = t[:, :, h0:h1, w0:w1].to(device)
                    out   = net(patch)
                    enhanced_patch = out[0] if isinstance(out, (list, tuple)) else out
                    output[:, :, h0:h1, w0:w1] = torch.clamp(
                        enhanced_patch, 0, 1).cpu()
            enhanced = output
        else:
            t_gpu = t.to(device)
            out   = net(t_gpu)
            enhanced = out[0] if isinstance(out, (list, tuple)) else out
            enhanced = torch.clamp(enhanced, 0, 1).cpu()

        # 存增強圖
        out_name = os.path.splitext(img_name)[0] + '.jpg'
        torchvision.utils.save_image(
            enhanced, os.path.join(output_epoch_dir, out_name))

        # 計算 NIQE（在 GPU 上計算更快）
        try:
            niqe_val = niqe_metric(enhanced.to(device)).item()
            niqe_list.append(niqe_val)
        except Exception:
            niqe_list.append(np.nan)

        if (idx + 1) % 200 == 0 or (idx + 1) == len(img_list):
            print(f"   {idx+1}/{len(img_list)} 張完成  "
                  f"(目前平均 NIQE={np.nanmean(niqe_list):.4f})")

    torch.cuda.empty_cache()
    avg_niqe = float(np.nanmean(niqe_list))
    print(f"   ✅ NIQE 平均 = {avg_niqe:.4f}  ({len(niqe_list)} 張)")
    return avg_niqe


if __name__ == '__main__':
    script_dir   = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    device       = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔥 使用裝置: {device}")

    # DarkFace image 資料夾路徑（注意：資料夾名稱是 image，無 s）
    #darkface_input = os.path.join(project_root, "DarkFace", "image")
    darkface_input = os.path.join(project_root, "Myphoto")
    if not os.path.exists(darkface_input):
        print(f"❌ 找不到 DarkFace images 資料夾: {darkface_input}")
        print("   請確認路徑，或修改腳本中的 darkface_input")
        exit(1)

    # 載入 NIQE 模型（只載入一次）
    print("⏳ 載入 NIQE 模型...")
    niqe_metric = pyiqa.create_metric('niqe', device=device)

    # ════════════════════════════════════════════════════════
    # 🎯 填入要跑的 snapshot 資料夾（絕對路徑）
    # ════════════════════════════════════════════════════════
    snapshot_dirs = [
        r"D:\My_Master_Project\snapshot_ablation_20260602_210231_E_HE",
        # 繼續加...
    ]
    # ════════════════════════════════════════════════════════

    for s_dir in snapshot_dirs:
        if not os.path.exists(s_dir):
            print(f"⚠️  找不到 snapshot，跳過: {s_dir}")
            continue

        pth_files = sorted(
            glob.glob(os.path.join(s_dir, "Epoch*.pth")),
            key=lambda x: natural_key(os.path.basename(x))
        )
        if not pth_files:
            print(f"⚠️  找不到任何 .pth: {os.path.basename(s_dir)}")
            continue

        snapshot_name = os.path.basename(s_dir).replace("snapshot_", "")
        #result_root   = os.path.join(project_root, "DarkFace",f"result_darkface_{snapshot_name}", f"CONF_{model.CONF_THRESHOLD}_full")
        result_root   = os.path.join(project_root, "Myphoto",f"result_myphotocl_{snapshot_name}"  )
        os.makedirs(result_root, exist_ok=True)

        print(f"\n{'='*57}")
        print(f"📂 snapshot : {snapshot_name}")
        print(f"📂 output   : {result_root}")
        print(f"{'='*57}")

        summary_rows = []

        for pth_path in pth_files:
            epoch_name       = os.path.basename(pth_path).replace('.pth', '')
            output_epoch_dir = os.path.join(result_root, epoch_name)
            print(f"\n📦 {epoch_name}")

            avg_niqe = process_and_evaluate(
                device, pth_path, darkface_input,
                output_epoch_dir, niqe_metric
            )
            if avg_niqe is not None:
                summary_rows.append({
                    "Epoch": epoch_name,
                    "NIQE":  round(avg_niqe, 4),
                })

        # 每個 snapshot 輸出一份 CSV
        if summary_rows:
            df = pd.DataFrame(summary_rows)

            # 加一行：原始輸入圖的 NIQE（基準線）
            # 只在第一次跑時計算，之後可以直接看 CSV
            print("\n⏳ 計算原始輸入圖的基準 NIQE...")
            input_niqe_list = []
            img_list_base = sorted(
                [f for f in glob.glob(os.path.join(darkface_input, "*.*"))
                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))],
                key=lambda x: natural_key(os.path.basename(x))
            )[:200]   # 只抽 200 張算基準，節省時間
            for ip in img_list_base:
                try:
                    t_base = torch.from_numpy(
                        np.asarray(Image.open(ip).convert('RGB')) / 255.0
                    ).float().permute(2, 0, 1).unsqueeze(0).to(device)
                    input_niqe_list.append(niqe_metric(t_base).item())
                except Exception:
                    pass
            base_niqe = round(float(np.nanmean(input_niqe_list)), 4) \
                        if input_niqe_list else None

            if base_niqe:
                baseline_row = pd.DataFrame([{
                    "Epoch": "Input (baseline)",
                    "NIQE":  base_niqe
                }])
                df = pd.concat([baseline_row, df], ignore_index=True)

            csv_path = os.path.join(
                result_root, f"NIQE_REPORT_{snapshot_name}.csv")
            df.to_csv(csv_path, index=False)

            print(f"\n{'─'*57}")
            print(f"📊 NIQE 報表（{snapshot_name}）")
            print(f"{'─'*57}")
            print(df.to_string(index=False))
            print(f"\n💾 CSV 儲存至: {csv_path}")

    print(f"\n🎉 DarkFace 推論與 NIQE 評估完成！")
