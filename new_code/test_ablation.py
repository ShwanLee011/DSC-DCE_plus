"""
test_ablation.py
────────────────────────────────────────────────────────────────
對所有消融組的 snapshot 批次推論，結果存到對應 result 資料夾。

snapshot 資料夾命名格式：snapshot_ablation_XXXXXX_A_noHE/
結果資料夾命名格式：      result_ablation_XXXXXX_A_noHE/Epoch5/

用法：
  直接執行，在腳本底部的 ablation_configs 填入各組設定。
  python test_ablation.py
────────────────────────────────────────────────────────────────
"""

import torch
import torchvision
import os
import sys
import numpy as np
from PIL import Image
import glob
import re

script_dir   = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
sys.path.append(script_dir)

import model_ablation
import model as model_E


def natural_key(s):
    return [int(c) if c.isdigit() else c for c in re.split(r'([0-9]+)', s)]


def build_model(model_type):
    return {
        'A': model_ablation.enhance_net_A,
        'B': model_ablation.enhance_net_B,
        'C': model_ablation.enhance_net_C,
        'D': model_ablation.enhance_net_D,
        'E': model_E.enhance_net_nosci,
    }[model_type.upper()]()


@torch.no_grad()
def inference_snapshot_dir(model_type, snapshot_dir, test_dir,
                            result_dir, device):
    """對一個 snapshot 資料夾內所有 Epoch 做推論"""
    pth_files = sorted(
        glob.glob(os.path.join(snapshot_dir, "Epoch*.pth")),
        key=lambda x: natural_key(os.path.basename(x))
    )
    if not pth_files:
        print(f"⚠️  {os.path.basename(snapshot_dir)}: 找不到任何 Epoch*.pth")
        return

    img_list = sorted(
        [f for f in glob.glob(os.path.join(test_dir, "*.*"))
         if f.lower().endswith(('.png', '.jpg', '.jpeg'))],
        key=lambda x: natural_key(os.path.basename(x))
    )
    if not img_list:
        print(f"⚠️  test_dir 內無圖片 -> {test_dir}")
        return

    for pth_path in pth_files:
        epoch_name  = os.path.basename(pth_path).replace('.pth', '')
        output_dir  = os.path.join(result_dir, epoch_name)
        os.makedirs(output_dir, exist_ok=True)

        net = build_model(model_type).to(device)
        try:
            net.load_state_dict(
                torch.load(pth_path, map_location=device, weights_only=True))
        except Exception as e:
            print(f"   ❌ {epoch_name} 載入失敗: {e}")
            continue
        net.eval()

        for image_path in img_list:
            img_name = os.path.basename(image_path)
            t = torch.from_numpy(
                np.asarray(Image.open(image_path).convert('RGB')) / 255.0
            ).float().permute(2, 0, 1).unsqueeze(0).to(device)

            output   = net(t)
            enhanced = output[0] if isinstance(output, (list, tuple)) else output
            enhanced = torch.clamp(enhanced, 0, 1)

            out_name = os.path.splitext(img_name)[0] + '.png'
            torchvision.utils.save_image(enhanced,
                                         os.path.join(output_dir, out_name))

        torch.cuda.empty_cache()
        print(f"   ✅ {epoch_name} 完成 → {output_dir}")


if __name__ == '__main__':
    device   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    test_dir = os.path.join(project_root, "data", "test_data")
    print(f"🔥 Device: {device}")
    print(f"📂 測試圖片: {test_dir}")

    # ── 各消融組設定：(model_type, snapshot_資料夾絕對路徑) ──────
    # 請將下方路徑替換成你實際訓練產生的資料夾名稱
    ablation_configs = [
        ('A', r"D:\My_Master_Project\snapshot_ablation_20260602_151245_A_noHE"),
        ('B', r"D:\My_Master_Project\snapshot_ablation_20260602_160039_B_noHE"),
        ('C', r"D:\My_Master_Project\snapshot_ablation_20260602_164918_C_noHE"),
        ('D', r"D:\My_Master_Project\snapshot_ablation_20260602_202202_D_HE"),
        ('E', r"D:\My_Master_Project\snapshot_ablation_20260602_210231_E_HE"),
    ]

    for model_type, snapshot_dir in ablation_configs:
        if not os.path.exists(snapshot_dir):
            print(f"❌ 找不到 snapshot 資料夾，跳過 -> {snapshot_dir}")
            continue

        # result 資料夾：把 snapshot 換成 result
        result_dir = os.path.join(
            project_root,
            os.path.basename(snapshot_dir).replace("snapshot_", "result_")
        )
        os.makedirs(result_dir, exist_ok=True)

        print(f"\n{'='*57}")
        print(f"🧪 消融組 {model_type}：{os.path.basename(snapshot_dir)}")
        print(f"📁 結果輸出：{result_dir}")
        print(f"{'='*57}")

        inference_snapshot_dir(model_type, snapshot_dir,
                               test_dir, result_dir, device)

    print(f"\n🎉 所有消融組推論完成！")
