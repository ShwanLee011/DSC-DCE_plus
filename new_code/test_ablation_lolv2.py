"""
test_ablation.py
────────────────────────────────────────────────────────────────
對所有消融組的 snapshot 批次推論。
🚀 [升級] 目標測試集已切換至 LOL-v2 (Real_captured) 跨域泛化測試！

用法：直接執行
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
def inference_snapshot_dir(model_type, snapshot_dir, test_dir, result_root):
    pth_files = sorted(
        glob.glob(os.path.join(snapshot_dir, "Epoch*.pth")),
        key=lambda x: natural_key(os.path.basename(x))
    )

    if not pth_files:
        print(f"  ⚠️ 找不到任何 .pth 檔")
        return

    img_list = sorted(
        glob.glob(os.path.join(test_dir, "*.*")),
        key=lambda x: natural_key(os.path.basename(x))
    )
    img_list = [f for f in img_list if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    if not img_list:
        print(f"  ❌ 找不到測試圖片，請確認 test_dir: {test_dir}")
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = build_model(model_type).to(device)

    for pth in pth_files:
        epoch_name = os.path.basename(pth).replace('.pth', '')
        
        # 🎯 自動幫資料夾加上 LOLv2 標籤，方便管理
        output_dir = os.path.join(result_root, f"Epoch{epoch_name.replace('Epoch', '')}")
        os.makedirs(output_dir, exist_ok=True)

        print(f"  ⏳ 推論中: {epoch_name} ...", end="\r")
        net.load_state_dict(torch.load(pth, map_location=device))
        net.eval()

        for img_path in img_list:
            img_name = os.path.basename(img_path)
            t = torch.from_numpy(
                np.asarray(Image.open(img_path).convert('RGB')) / 255.0
            ).float().permute(2, 0, 1).unsqueeze(0).to(device)

            outputs = net(t)
            enhanced = outputs[0]
            enhanced = torch.clamp(enhanced, 0, 1)

            out_name = os.path.splitext(img_name)[0] + '.png'
            torchvision.utils.save_image(enhanced, os.path.join(output_dir, out_name))
            
        print(f"  ✅ 完成: {epoch_name} -> {output_dir}")

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 🎯 測試集路徑切換為 LOL-v2 Real
    test_dir = os.path.join(project_root, "LOLv2", "Real_captured", "Test", "Low")
    
    print(f"🔥 Device: {device}")
    print(f"📂 測試圖片: {test_dir}")
    if not os.path.exists(test_dir):
        print(f"❌ 嚴重錯誤：找不到 LOL-v2 路徑，請確認資料夾結構！")
        exit(1)

    # ── 各消融組設定 ──────────────────────────────────────
    ablation_configs = [
        ('A', os.path.join(project_root, "snapshot_ablation_20260602_151245_A_noHE")),
        ('B', os.path.join(project_root, "snapshot_ablation_20260602_160039_B_noHE")),
        ('C', os.path.join(project_root, "snapshot_ablation_20260602_164918_C_noHE")),
        ('D', os.path.join(project_root, "snapshot_ablation_20260602_202202_D_HE")),
        ('E', os.path.join(project_root, "snapshot_ablation_20260602_210231_E_HE")),
    ]

    for model_type, snapshot_dir in ablation_configs:
        if not os.path.exists(snapshot_dir):
            print(f"\n⚠️ 找不到組別 {model_type} 的資料夾: {os.path.basename(snapshot_dir)}")
            continue

        snapshot_name = os.path.basename(snapshot_dir).replace("snapshot_ablation_", "")
        # 🎯 輸出資料夾加上 LOLv2 標籤
        result_root = os.path.join(project_root, f"result_ablation_LOLv2_{snapshot_name}")
        
        print(f"\n{'='*60}")
        print(f"🚀 開始處理組別 {model_type}: {os.path.basename(snapshot_dir)}")
        print(f"{'='*60}")
        
        inference_snapshot_dir(model_type, snapshot_dir, test_dir, result_root)