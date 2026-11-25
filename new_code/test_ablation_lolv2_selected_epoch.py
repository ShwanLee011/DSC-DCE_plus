"""
test_ablation_lolv2.py
────────────────────────────────────────────────────────────────
對所有消融組的 snapshot 批次推論。
支援 LOL-v2 (Real_captured) 與 (Synthetic) 雙資料集推論，
並可指定只推論特定 Epoch。

用法：直接執行
  python new_code/test_ablation_lolv2.py

設定方式：
  SELECTED_EPOCHS = {105}          # 只推論 Epoch 105
  SELECTED_EPOCHS = {100, 105}     # 推論指定的多個 Epoch
  SELECTED_EPOCHS = None           # 推論所有 Epoch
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

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
sys.path.append(script_dir)

import model_ablation
import model as model_E


# ============================================================
# 設定要推論的 Epoch
# 單一 Epoch 用 {105}；多個 Epoch 用 {100, 105, 120}；全部用 None
# 此設定會套用到 A–E 每個模型，以及 LOL-v2 Real / Synthetic。
# ============================================================
SELECTED_EPOCHS = {48}


def natural_key(s):
    return [int(c) if c.isdigit() else c for c in re.split(r'([0-9]+)', s)]


def get_epoch_number(checkpoint_path):
    """從 checkpoint 檔名解析 Epoch 編號，支援 Epoch105 / Epoch_105 / Epoch-105。"""
    basename = os.path.basename(checkpoint_path)
    match = re.search(r"Epoch[_-]?(\d+)", basename, re.IGNORECASE)
    return int(match.group(1)) if match else None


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
        print(f"  ⚠️ 找不到任何 .pth 檔：{snapshot_dir}")
        return

    # 只保留使用者指定的 Epoch；None 代表保留全部 checkpoint。
    if SELECTED_EPOCHS is not None:
        available_epochs = {
            epoch for epoch in (get_epoch_number(p) for p in pth_files)
            if epoch is not None
        }
        pth_files = [
            p for p in pth_files
            if get_epoch_number(p) in SELECTED_EPOCHS
        ]

        if not pth_files:
            missing = sorted(set(SELECTED_EPOCHS) - available_epochs)
            print(
                f"  ⚠️ 組別 {model_type} 找不到指定 Epoch "
                f"{sorted(SELECTED_EPOCHS)}；"
                f"此資料夾可用 Epoch：{sorted(available_epochs)}"
            )
            return

        # 若只缺少部分指定 Epoch，提醒使用者，但仍推論有找到的 checkpoint。
        missing = sorted(set(SELECTED_EPOCHS) - available_epochs)
        if missing:
            print(f"  ⚠️ 組別 {model_type} 缺少 Epoch：{missing}，將推論已存在的 checkpoint。")

    img_list = sorted(
        glob.glob(os.path.join(test_dir, "*.*")),
        key=lambda x: natural_key(os.path.basename(x))
    )
    img_list = [
        f for f in img_list
        if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ]

    if not img_list:
        print(f"  ❌ 找不到測試圖片，請確認 test_dir: {test_dir}")
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = build_model(model_type).to(device)

    for pth in pth_files:
        epoch_num = get_epoch_number(pth)
        epoch_name = f"Epoch{epoch_num}" if epoch_num is not None else os.path.splitext(os.path.basename(pth))[0]

        # 每個 Epoch 使用獨立資料夾，避免不同 checkpoint 的結果互相覆蓋。
        output_dir = os.path.join(result_root, epoch_name)
        os.makedirs(output_dir, exist_ok=True)

        print(f"  ⏳ 推論中: {epoch_name} ...")
        # weights_only=True 可避免載入完整 pickle 物件。
        state_dict = torch.load(pth, map_location=device, weights_only=True)
        net.load_state_dict(state_dict)
        net.eval()

        for img_path in img_list:
            img_name = os.path.basename(img_path)
            with Image.open(img_path) as image:
                image_array = np.asarray(image.convert('RGB'), dtype=np.float32) / 255.0

            t = torch.from_numpy(image_array).permute(2, 0, 1).unsqueeze(0).to(device)

            outputs = net(t)
            enhanced = torch.clamp(outputs[0], 0, 1)

            out_name = os.path.splitext(img_name)[0] + '.png'
            torchvision.utils.save_image(enhanced, os.path.join(output_dir, out_name))

        print(f"  ✅ 完成: {epoch_name} -> {output_dir}")


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔥 Device: {device}")
    print(f"🎯 Epoch selection: {sorted(SELECTED_EPOCHS) if SELECTED_EPOCHS is not None else 'ALL'}")

    # LOL-v2 雙測試集路徑
    test_datasets = {
        "Real": os.path.join(project_root, "LOLv2", "Real_captured", "Test", "Low"),
        "Syn": os.path.join(project_root, "LOLv2", "Synthetic", "Test", "Low")
    }

    # 各消融組設定
    ablation_configs = [
        ('A', os.path.join(project_root, "snapshot_ablation_20261024_231556_A_noHE")),
        ('B', os.path.join(project_root, "snapshot_ablation_20261024_234614_B_noHE")),
        ('C', os.path.join(project_root, "snapshot_ablation_20261025_093949_C_noHE")),
        ('D', os.path.join(project_root, "snapshot_ablation_20261025_075512_D_HE")),
        ('E', os.path.join(project_root, "snapshot_20261014_090700_HE2.5_lol2")),
    ]

    # 外層迴圈：切換資料集 (Real -> Syn)
    for dataset_name, test_dir in test_datasets.items():
        print("\n" + "=" * 80)
        print(f"🚀 開始進行【{dataset_name}】測試集推論")
        print(f"📂 路徑: {test_dir}")
        print("=" * 80)

        if not os.path.exists(test_dir):
            print(f"❌ 找不到 {dataset_name} 路徑，請確認資料夾結構！跳過此資料集。")
            continue

        # 內層迴圈：跑 A 到 E 組
        for model_type, snapshot_dir in ablation_configs:
            if not os.path.exists(snapshot_dir):
                print(f"\n⚠️ 找不到組別 {model_type} 的資料夾: {os.path.basename(snapshot_dir)}")
                continue

            snapshot_name = os.path.basename(snapshot_dir).replace("snapshot_ablation_", "")
            result_root = os.path.join(
                project_root,
                f"result_ablation_LOLv2_{dataset_name}_{snapshot_name}"
            )

            print(f"\n{'─' * 60}")
            print(f"⚡ 處理組別 {model_type} ({dataset_name} 資料集)")
            print(f"{'─' * 60}")

            inference_snapshot_dir(model_type, snapshot_dir, test_dir, result_root)
