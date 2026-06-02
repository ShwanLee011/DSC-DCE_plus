"""
test_velol.py
────────────────────────────────────────────────────────────────
對 VE-LOL 測試集做推論，多個 snapshot 資料夾批次執行。

VE-LOL 資料集結構：
  VE-LOL/
    VE-LOL-L/           ← 低光版本（Large，真實場景）
      Train/
        input/          ← 訓練集低光圖
        gt/
      Test/
        input/          ← 測試集低光圖  ← 我們用這個
        gt/             ← 對應 GT
    VE-LOL-H/           ← 高解析度版本（結構相同）

注意：VE-LOL 有 L（Large）和 H（High-res）兩個子集，
      本腳本預設跑 VE-LOL-L/Test，可用 --subset 切換。

輸出結構：
  VE-LOL/
    result_velol_<snapshot_name>/
      Epoch5/
      Epoch10/
      ...

用法：
  直接執行，snapshot_dirs 在腳本底部填寫：
  python test_velol.py
────────────────────────────────────────────────────────────────
"""

import torch
import torchvision
import os
import numpy as np
from PIL import Image
import glob
import re
import model


def natural_key(s):
    return [int(c) if c.isdigit() else c for c in re.split(r'([0-9]+)', s)]


@torch.no_grad()
def process_velol_snapshot(device, snapshot_path, input_dir, output_epoch_dir):
    img_list = sorted(
        [f for f in glob.glob(os.path.join(input_dir, "*.*"))
         if f.lower().endswith(('.png', '.jpg', '.jpeg'))],
        key=lambda x: natural_key(os.path.basename(x))
    )

    if not img_list:
        print(f"⚠️  找不到任何圖片 -> {input_dir}")
        return

    os.makedirs(output_epoch_dir, exist_ok=True)

    DCE_net = model.enhance_net_nosci().to(device)
    DCE_net.load_state_dict(
        torch.load(snapshot_path, map_location=device, weights_only=True))
    DCE_net.eval()

    for idx, image_path in enumerate(img_list):
        img_name = os.path.basename(image_path)

        t = torch.from_numpy(
            np.asarray(Image.open(image_path).convert('RGB')) / 255.0
        ).float().permute(2, 0, 1).unsqueeze(0).to(device)

        output   = DCE_net(t)
        enhanced = output[0] if isinstance(output, (list, tuple)) else output
        enhanced = torch.clamp(enhanced, 0, 1)

        # 輸出保留 .png 格式，方便 eval 計算（無損）
        out_name = os.path.splitext(img_name)[0] + '.png'
        torchvision.utils.save_image(enhanced, os.path.join(output_epoch_dir, out_name))

        if (idx + 1) % 50 == 0 or (idx + 1) == len(img_list):
            print(f"   {os.path.basename(output_epoch_dir)}: "
                  f"{idx+1}/{len(img_list)} 張完成")

    torch.cuda.empty_cache()
    print(f"   ✅ {os.path.basename(output_epoch_dir)} 完成 → {output_epoch_dir}")


if __name__ == '__main__':
    script_dir   = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    device       = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔥 使用裝置: {device}")

    # VE-LOL 測試集 input 資料夾
    # 預設用 VE-LOL-L，如需 H 版改成 VE-LOL-H
    velol_input_dir = os.path.join(project_root, "VE-LOL", "VE-LOL-L", "Test", "input")
    if not os.path.exists(velol_input_dir):
        print(f"❌ 找不到 VE-LOL input 資料夾: {velol_input_dir}")
        print("   請確認資料集路徑，或修改腳本中的 velol_input_dir")
        exit(1)

    # ── 要批次跑的 snapshot 資料夾清單 ──────────────────────────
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
            print(f"⚠️  沒有任何 .pth -> {os.path.basename(s_dir)}")
            continue

        snapshot_name  = os.path.basename(s_dir).replace("snapshot_", "")
        result_root    = os.path.join(
            project_root, "VE-LOL",
            f"result_velol_{snapshot_name}"
        )
        os.makedirs(result_root, exist_ok=True)

        print(f"\n{'='*57}")
        print(f"📂 snapshot : {os.path.basename(s_dir)}")
        print(f"📂 output   : {result_root}")
        print(f"{'='*57}")

        for pth_path in pth_files:
            epoch_name       = os.path.basename(pth_path).replace('.pth', '')
            output_epoch_dir = os.path.join(result_root, epoch_name)
            print(f"📦 {epoch_name}")
            process_velol_snapshot(device, pth_path, velol_input_dir, output_epoch_dir)

    print(f"\n🎉 所有 VE-LOL 推論完成！")
