"""
test_fivek.py
────────────────────────────────────────────────────────────────
對 FiveK_processed/input_jpg/ 做推論，多個 snapshot 資料夾批次執行。
針對 RTX3050Ti 4GB 做 OOM 處理：大圖自動切 patch 分塊推論後拼回。

Patch 推論原理：
  FiveK 圖片通常 4000×3000，整張丟 GPU 會 OOM。
  切成 PATCH_SIZE×PATCH_SIZE 的小塊（預設 512），
  每塊推論後拼回原始解析度，無縫拼接不會有邊界問題，
  因為 Zero-DCE 的 curve 是 pixel-wise 操作，不依賴全局感知野。
────────────────────────────────────────────────────────────────
"""

import torch
import torchvision
import os
import numpy as np
from PIL import Image
import glob
import re
import math
import model


def natural_key(s):
    return [int(c) if c.isdigit() else c for c in re.split(r'([0-9]+)', s)]


def infer_patch(DCE_net, img_tensor, device, patch_size=512):
    """
    對大圖做分塊推論（patch inference），避免 OOM。

    img_tensor: (1, C, H, W)，值域 [0,1]
    回傳: (1, C, H, W) enhanced，值域 [0,1]

    步驟：
      1. 把圖切成 patch_size × patch_size 的小塊
      2. 每塊單獨推論
      3. 把所有結果拼回原始大小
    """
    _, C, H, W = img_tensor.shape
    output = torch.zeros_like(img_tensor)

    # 計算需要幾塊（無 overlap，Zero-DCE curve 是 pixel-wise 不需要 overlap）
    n_h = math.ceil(H / patch_size)
    n_w = math.ceil(W / patch_size)

    for i in range(n_h):
        for j in range(n_w):
            # 計算 patch 邊界（最後一塊可能不足 patch_size）
            h_start = i * patch_size
            h_end   = min(h_start + patch_size, H)
            w_start = j * patch_size
            w_end   = min(w_start + patch_size, W)

            patch = img_tensor[:, :, h_start:h_end, w_start:w_end].to(device)
            enhanced_patch = DCE_net(patch)
            enhanced_patch = enhanced_patch[0] if isinstance(enhanced_patch, (list, tuple)) else enhanced_patch
            enhanced_patch = torch.clamp(enhanced_patch, 0, 1)

            output[:, :, h_start:h_end, w_start:w_end] = enhanced_patch.cpu()

    return output


def process_fivek_snapshot(device, snapshot_path, input_dir,
                            output_snapshot_dir, patch_size=512):
    img_list = sorted(
        [f for f in glob.glob(os.path.join(input_dir, "*.*"))
         if f.lower().endswith(('.jpg', '.jpeg', '.png'))],
        key=lambda x: natural_key(os.path.basename(x))
    )

    if not img_list:
        print(f"⚠️  input_dir 內沒有找到任何圖片 -> {input_dir}")
        return

    epoch_name = os.path.basename(snapshot_path).replace('.pth', '')
    output_dir = os.path.join(output_snapshot_dir, epoch_name)
    os.makedirs(output_dir, exist_ok=True)

    # 載入模型（每個 epoch 載入一次）
    DCE_net = model.enhance_net_nosci().to(device)
    DCE_net.load_state_dict(
        torch.load(snapshot_path, map_location=device, weights_only=True))
    DCE_net.eval()

    with torch.no_grad():
        for idx, image_path in enumerate(img_list):
            img_name = os.path.basename(image_path)

            # 讀圖，不 resize，保持原始解析度
            img_pil = Image.open(image_path).convert('RGB')
            t = torch.from_numpy(
                np.asarray(img_pil) / 255.0
            ).float().permute(2, 0, 1).unsqueeze(0)  # 先放 CPU

            _, _, H, W = t.shape

            # 判斷要不要切 patch
            # 單一 patch_size×patch_size 的 tensor 大約佔
            # 4 × 3 × 512 × 512 × 4 bytes ≈ 12MB，安全
            # 整張 4000×3000 ≈ 720MB，加上中間層直接 OOM
            if H * W > patch_size * patch_size:
                enhanced = infer_patch(DCE_net, t, device, patch_size)
            else:
                # 小圖直接丟 GPU
                enhanced = DCE_net(t.to(device))
                enhanced = enhanced[0] if isinstance(enhanced, (list, tuple)) else enhanced
                enhanced = torch.clamp(enhanced, 0, 1).cpu()

            # 儲存（保留原始副檔名）
            save_path = os.path.join(output_dir, img_name)
            torchvision.utils.save_image(enhanced, save_path)

            # 進度顯示
            if (idx + 1) % 50 == 0 or (idx + 1) == len(img_list):
                print(f"   {epoch_name}: {idx+1}/{len(img_list)} 張完成")

    # 每個 epoch 推論完後清一次 GPU 快取，避免跑多個 epoch 時記憶體累積
    torch.cuda.empty_cache()
    print(f"   ✅ {epoch_name} 完成 → {output_dir}")


if __name__ == '__main__':
    script_dir   = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    device       = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔥 使用裝置: {device}")

    # patch 大小：512 對 4GB GPU 安全，若還是 OOM 可改成 384 或 256
    PATCH_SIZE = 512

    # FiveK 預處理後的 input 資料夾
    fivek_input_dir = os.path.join(project_root, "FiveK_processed", "input_jpg")
    if not os.path.exists(fivek_input_dir):
        print(f"❌ 找不到 FiveK input 資料夾: {fivek_input_dir}")
        print("   請先執行 preprocess_fivek.py")
        exit(1)

    # ── 要批次跑的 snapshot 資料夾清單 ──────────────────────
    snapshot_dirs = [
        r"D:\My_Master_Project\snapshot_20260531_133129_7L_HE5.0",
        r"D:\My_Master_Project\snapshot_20260531_113624_7L_HE2.5",
        # 繼續加...
    ]

    for s_dir in snapshot_dirs:
        if not os.path.exists(s_dir):
            print(f"❌ 找不到 snapshot 資料夾，跳過 -> {s_dir}")
            continue

        pth_files = sorted(
            glob.glob(os.path.join(s_dir, "Epoch*.pth")),
            key=lambda x: natural_key(os.path.basename(x))
        )

        if not pth_files:
            print(f"⚠️  資料夾內沒有任何 .pth -> {os.path.basename(s_dir)}")
            continue

        snapshot_name       = os.path.basename(s_dir).replace("snapshot_", "")
        output_snapshot_dir = os.path.join(
            project_root, "FiveK_processed",
            f"result_fivek_{snapshot_name}"
        )
        os.makedirs(output_snapshot_dir, exist_ok=True)

        print(f"\n{'='*57}")
        print(f"📂 snapshot : {os.path.basename(s_dir)}")
        print(f"📂 output   : {output_snapshot_dir}")
        print(f"   patch_size = {PATCH_SIZE}  (若 OOM 請調小至 384 或 256)")
        print(f"{'='*57}")

        for pth_path in pth_files:
            print(f"📦 處理 {os.path.basename(pth_path)}")
            process_fivek_snapshot(
                device, pth_path, fivek_input_dir,
                output_snapshot_dir, patch_size=PATCH_SIZE
            )

    print(f"\n🎉 所有 snapshot 推論完成！")