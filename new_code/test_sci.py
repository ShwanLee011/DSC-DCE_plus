"""
test_sci.py  ── v2，使用 SCI 官方 model.py
────────────────────────────────────────────────────────────────
SCI (CVPR 2022) baseline 推論腳本
「Toward Fast, Flexible, and Robust Low-Light Image Enhancement」
https://github.com/vis-opt-group/SCI

預訓練權重：
  從 SCI GitHub 下載 CVPR/weights/ 下的 .pt 檔案
  建議用 medium.pt 作為通用版本。

使用前請確認 SCI 的 model.py 和 loss.py 放在同一資料夾。
  My_Master_Project/new_code/sci_model.py  ← 官方 model.py 改名
  My_Master_Project/new_code/sci_loss.py   ← 官方 loss.py 改名（若有）

使用方式：
  python new_code/test_sci.py --dataset lol1
  python new_code/test_sci.py --dataset lol2_real
  python new_code/test_sci.py --dataset lol2_syn
  python new_code/test_sci.py --dataset all
  python new_code/test_sci.py --dataset all --weights /path/to/medium.pt

輸出結構：
  result_SCI_LOL1/Epoch99/
  result_SCI_LOLv2_Real/Epoch99/
  result_SCI_LOLv2_Syn/Epoch99/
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
import argparse
import importlib.util


def natural_key(s):
    return [int(c) if c.isdigit() else c for c in re.split(r'([0-9]+)', s)]


def load_sci_finetunemodel(model_py_path, weights_path, device):
    """
    動態載入 SCI 官方 model.py，實例化 Finetunemodel。
    Finetunemodel 的 __init__ 直接接受 weights 路徑並載入。
    """
    if not os.path.exists(model_py_path):
        print(f"❌ 找不到 SCI model.py：{model_py_path}")
        print("   請把 SCI 官方的 model.py 改名成 sci_model.py 放在 new_code/ 底下")
        sys.exit(1)

    if not os.path.exists(weights_path):
        print(f"❌ 找不到 SCI 預訓練權重：{weights_path}")
        print("   請從以下位置下載：")
        print("   https://github.com/vis-opt-group/SCI/tree/main/CVPR/weights")
        print("   建議下載 medium.pt")
        sys.exit(1)

    # 動態載入 sci_model.py（避免和你自己的 model.py 衝突）
    spec = importlib.util.spec_from_file_location("sci_model", model_py_path)
    sci_module = importlib.util.module_from_spec(spec)
    sys.modules["sci_model"] = sci_module
    spec.loader.exec_module(sci_module)

    # 使用 Finetunemodel（推論專用），直接傳入 weights 路徑
    net = sci_module.Finetunemodel(weights_path).to(device)
    net.eval()
    print(f"   ✅ SCI Finetunemodel 載入完成")
    return net


@torch.no_grad()
def run_inference(net, test_dir, output_dir, device):
    """
    對一個資料夾的所有圖片做 SCI 推論。
    SCI 的 Finetunemodel.forward() 回傳 (i, r)：
      i = illumination map
      r = input / i  → 增強後的圖（取這個）
    """
    img_list = sorted(
        [f for f in glob.glob(os.path.join(test_dir, "*.*"))
         if f.lower().endswith(('.png', '.jpg', '.jpeg'))],
        key=lambda x: natural_key(os.path.basename(x))
    )

    if not img_list:
        print(f"   ❌ 找不到圖片：{test_dir}")
        return 0

    os.makedirs(output_dir, exist_ok=True)
    print(f"   📂 輸入：{test_dir}")
    print(f"   📁 輸出：{output_dir}")
    print(f"   🖼️  共 {len(img_list)} 張圖片")

    for idx, img_path in enumerate(img_list):
        img_name = os.path.basename(img_path)
        out_name = os.path.splitext(img_name)[0] + '.png'

        pil = Image.open(img_path).convert('RGB')
        t = torch.from_numpy(
            np.asarray(pil) / 255.0
        ).float().permute(2, 0, 1).unsqueeze(0).to(device)

        # SCI Finetunemodel 回傳 (illumination, enhanced)
        i_map, r_enhanced = net(t)

        # r = input / illumination，已在 model 裡 clamp 到 [0,1]
        enhanced = torch.clamp(r_enhanced, 0, 1)

        out_name_final = os.path.splitext(img_name)[0] + '.png'
        torchvision.utils.save_image(
            enhanced, os.path.join(output_dir, out_name_final))

        if (idx + 1) % 20 == 0 or (idx + 1) == len(img_list):
            print(f"   {idx+1}/{len(img_list)} 完成", end='\r')

    print(f"\n   ✅ 推論完成 → {output_dir}")
    return len(img_list)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='SCI CVPR2022 Inference Script')
    parser.add_argument('--dataset', type=str, default='lol1',
                        choices=['lol1', 'lol2_real', 'lol2_syn', 'all'],
                        help='選擇測試集 (lol1 / lol2_real / lol2_syn / all)')
    parser.add_argument('--weights', type=str, default='',
                        help='SCI 預訓練權重路徑（.pt）')
    parser.add_argument('--model_py', type=str, default='',
                        help='SCI 官方 model.py 路徑（預設自動尋找 sci_model.py）')
    args = parser.parse_args()

    # ── 路徑設定 ───────────────────────────────────────────
    script_dir   = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    device       = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔥 Device: {device}")

    # ── sci_model.py 路徑 ──────────────────────────────────
    if args.model_py:
        model_py_path = args.model_py
    else:
        candidates_model = [
            os.path.join(script_dir, "sci_model.py"),
            os.path.join(project_root, "SCI", "CVPR", "model.py"),
            os.path.join(project_root, "SCI", "model.py"),
        ]
        model_py_path = next((c for c in candidates_model if os.path.exists(c)), None)
        if model_py_path is None:
            print("❌ 找不到 sci_model.py！")
            print("   請把 SCI 官方 model.py 改名成 sci_model.py，")
            print(f"  放在：{script_dir}/sci_model.py")
            print("   或使用 --model_py 指定路徑")
            sys.exit(1)
    print(f"📄 SCI model.py：{model_py_path}")

    # ── 權重路徑 ───────────────────────────────────────────
    if args.weights:
        weights_path = args.weights
    else:
        candidates_w = [
            os.path.join(project_root, "SCI", "CVPR", "weights", "medium.pt"),
            os.path.join(project_root, "SCI", "CVPR", "weights", "easy.pt"),
            os.path.join(project_root, "SCI", "weights", "medium.pt"),
            os.path.join(script_dir, "sci_medium.pt"),
            os.path.join(script_dir, "sci_weights.pt"),
        ]
        weights_path = next((c for c in candidates_w if os.path.exists(c)), None)
        if weights_path is None:
            print("❌ 找不到 SCI 預訓練權重！")
            print("   請從 GitHub 下載 medium.pt：")
            print("   https://github.com/vis-opt-group/SCI/tree/main/CVPR/weights")
            print("   或使用 --weights 指定路徑")
            sys.exit(1)
    print(f"📦 權重路徑：{weights_path}")

    # ── 載入模型 ───────────────────────────────────────────
    net = load_sci_finetunemodel(model_py_path, weights_path, device)

    # ── 測試集路徑 ─────────────────────────────────────────
    test_configs = {
        'lol1': {
            'test_dir': os.path.join(project_root, "data", "test_data"),
            'out_dir':  os.path.join(project_root, "result_SCI_LOL1", "Epoch99"),
            'label':    'LOL-V1',
        },
        'lol2_real': {
            'test_dir': os.path.join(project_root, "LOLv2", "Real_captured", "Test", "Low"),
            'out_dir':  os.path.join(project_root, "result_SCI_LOLv2_Real", "Epoch99"),
            'label':    'LOL-V2 Real',
        },
        'lol2_syn': {
            'test_dir': os.path.join(project_root, "LOLv2", "Synthetic", "Test", "Low"),
            'out_dir':  os.path.join(project_root, "result_SCI_LOLv2_Syn", "Epoch99"),
            'label':    'LOL-V2 Synthetic',
        },
    }

    # ── 執行推論 ───────────────────────────────────────────
    targets = list(test_configs.keys()) if args.dataset == 'all' else [args.dataset]

    for key in targets:
        cfg = test_configs[key]
        print(f"\n{'='*57}")
        print(f"🚀 推論：{cfg['label']}")
        print(f"{'='*57}")

        if not os.path.exists(cfg['test_dir']):
            print(f"   ⚠️  找不到測試資料夾，跳過：{cfg['test_dir']}")
            continue

        n = run_inference(net, cfg['test_dir'], cfg['out_dir'], device)
        if n > 0:
            print(f"   🎉 {cfg['label']} 完成，共 {n} 張")

    print(f"\n🎉 全部推論任務完成！")
    print(f"\n📊 接下來用 eval.py 計算指標：")
    print(f"   GT 路徑參考：")
    print(f"     LOL-V1      : data/test_data_gt/")
    print(f"     LOL-V2 Real : LOLv2/Real_captured/Test/Normal/")
    print(f"     LOL-V2 Syn  : LOLv2/Synthetic/Test/Normal/")