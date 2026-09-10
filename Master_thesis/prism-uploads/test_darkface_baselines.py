"""
test_darkface_baselines.py
────────────────────────────────────────────────────────────────
對 DarkFace 資料集跑 Zero-DCE / Zero-DCE++ / SCI 三個競品推論，
並計算 NIQE 與你的 DSC-DCE+ 做直接比較。

資料夾結構假設：
  My_Master_Project/
    DarkFace/image/          ← 6000 張原始低光圖
    DCE/                     ← Zero-DCE  (含 model.py + Epoch99.pth)
    DCE2plus/                ← Zero-DCE++ (含 model.py + Epoch99.pth)
    SCI/CVPR/                ← SCI (含 model.py + weights/medium.pt)
    new_code/
      sci_model.py           ← SCI 官方 model.py 改名
      test_darkface_baselines.py ← 本腳本

輸出：
  DarkFace/
    result_darkface_DCE/          ← DCE 增強圖
    result_darkface_DCE2plus/     ← DCE++ 增強圖
    result_darkface_SCI/          ← SCI 增強圖
    NIQE_COMPARISON_DarkFace.csv  ← 四個方法的 NIQE 比較表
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
import importlib.util
import pandas as pd
import pyiqa

script_dir   = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)


def natural_key(s):
    return [int(c) if c.isdigit() else c for c in re.split(r'([0-9]+)', s)]


# ══════════════════════════════════════════════════════════════
# 模型載入工具
# ══════════════════════════════════════════════════════════════

def load_dce_model(baseline_name, device):
    """動態載入 DCE / DCE++ 的 model.py 和 Epoch99.pth"""
    baseline_dir  = os.path.join(project_root, baseline_name)
    model_py_path = os.path.join(baseline_dir, "model.py")
    weights_path  = os.path.join(baseline_dir, "Epoch99.pth")

    if not os.path.exists(model_py_path):
        print(f"   ❌ 找不到 {baseline_name}/model.py")
        return None
    if not os.path.exists(weights_path):
        print(f"   ❌ 找不到 {baseline_name}/Epoch99.pth")
        return None

    spec = importlib.util.spec_from_file_location(
        f"model_{baseline_name}", model_py_path)
    ext  = importlib.util.module_from_spec(spec)
    sys.modules[f"model_{baseline_name}"] = ext
    spec.loader.exec_module(ext)

    # 偵測網路類別（DCE vs DCE++）
    if hasattr(ext, 'enhance_net_nopool'):
        try:
            net = ext.enhance_net_nopool(scale_factor=1).to(device)
            print(f"   🔍 {baseline_name}: enhance_net_nopool (DCE++ 格式)")
        except TypeError:
            net = ext.enhance_net_nopool().to(device)
            print(f"   🔍 {baseline_name}: enhance_net_nopool (DCE 格式)")
    elif hasattr(ext, 'enhance_net_nosci'):
        net = ext.enhance_net_nosci().to(device)
        print(f"   🔍 {baseline_name}: enhance_net_nosci")
    else:
        print(f"   ❌ {baseline_name}: 找不到已知網路類別")
        return None

    net.load_state_dict(
        torch.load(weights_path, map_location=device, weights_only=True))
    net.eval()
    return net


def load_sci_model(device):
    """載入 SCI 的 Finetunemodel"""
    # 尋找 sci_model.py
    candidates_model = [
        os.path.join(script_dir, "sci_model.py"),
        os.path.join(project_root, "SCI", "CVPR", "model.py"),
        os.path.join(project_root, "SCI", "model.py"),
    ]
    model_py = next((c for c in candidates_model if os.path.exists(c)), None)
    if model_py is None:
        print("   ❌ 找不到 sci_model.py，請確認路徑")
        return None

    # 尋找 SCI 權重
    candidates_w = [
        os.path.join(project_root, "SCI", "CVPR", "weights", "medium.pt"),
        os.path.join(project_root, "SCI", "CVPR", "weights", "easy.pt"),
        os.path.join(project_root, "SCI", "weights", "medium.pt"),
        os.path.join(script_dir, "sci_medium.pt"),
    ]
    weights = next((c for c in candidates_w if os.path.exists(c)), None)
    if weights is None:
        print("   ❌ 找不到 SCI 預訓練權重")
        return None

    spec = importlib.util.spec_from_file_location("sci_model", model_py)
    sci  = importlib.util.module_from_spec(spec)
    sys.modules["sci_model"] = sci
    spec.loader.exec_module(sci)

    net = sci.Finetunemodel(weights).to(device)
    net.eval()
    print(f"   🔍 SCI: Finetunemodel ({os.path.basename(weights)})")
    return net


# ══════════════════════════════════════════════════════════════
# 推論函式（支援大圖自動切 patch）
# ══════════════════════════════════════════════════════════════

@torch.no_grad()
def infer_single(net, t, model_type='dce'):
    """
    對單張圖做推論，回傳增強後的 tensor（[1,3,H,W]，值域 [0,1]）。
    model_type: 'dce' | 'sci'
    """
    out = net(t)
    if model_type == 'sci':
        # Finetunemodel 回傳 (illumination, enhanced)
        _, enhanced = out
    else:
        # DCE 系列回傳 (enhanced, ...) 或直接是 tensor
        enhanced = out[0] if isinstance(out, (list, tuple)) else out
    return torch.clamp(enhanced, 0, 1)


@torch.no_grad()
def run_inference_darkface(net, input_dir, output_dir,
                            device, model_type='dce',
                            patch_size=512):
    """
    對 DarkFace 所有圖做推論，存增強圖到 output_dir。
    超過 patch_size×patch_size 的大圖自動切 patch 避免 OOM。
    回傳增強圖的路徑列表（供 NIQE 計算用）。
    """
    img_list = sorted(
        [f for f in glob.glob(os.path.join(input_dir, "*.*"))
         if f.lower().endswith(('.jpg', '.jpeg', '.png'))],
        key=lambda x: natural_key(os.path.basename(x))
    )
    if not img_list:
        print(f"   ❌ 找不到圖片：{input_dir}")
        return []

    os.makedirs(output_dir, exist_ok=True)
    out_paths = []

    for idx, img_path in enumerate(img_list):
        img_name = os.path.basename(img_path)
        out_name = os.path.splitext(img_name)[0] + '.jpg'
        out_path = os.path.join(output_dir, out_name)
        out_paths.append(out_path)

        # 如果已經推論過就跳過（斷點續跑）
        if os.path.exists(out_path):
            if (idx + 1) % 500 == 0:
                print(f"   {idx+1}/{len(img_list)} (skip existing)", end='\r')
            continue

        pil = Image.open(img_path).convert('RGB')
        H, W = pil.height, pil.width
        t = torch.from_numpy(
            np.asarray(pil) / 255.0
        ).float().permute(2, 0, 1).unsqueeze(0)

        # 大圖切 patch
        if H * W > patch_size * patch_size:
            import math
            output = torch.zeros_like(t)
            n_h = math.ceil(H / patch_size)
            n_w = math.ceil(W / patch_size)
            for pi in range(n_h):
                for pj in range(n_w):
                    h0 = pi * patch_size; h1 = min(h0 + patch_size, H)
                    w0 = pj * patch_size; w1 = min(w0 + patch_size, W)
                    patch = t[:, :, h0:h1, w0:w1].to(device)
                    enh_patch = infer_single(net, patch, model_type)
                    output[:, :, h0:h1, w0:w1] = enh_patch.cpu()
            enhanced = output
        else:
            enhanced = infer_single(net, t.to(device), model_type).cpu()

        torchvision.utils.save_image(enhanced, out_path)

        if (idx + 1) % 200 == 0 or (idx + 1) == len(img_list):
            print(f"   {idx+1}/{len(img_list)} 完成", end='\r')

    print(f"\n   ✅ 推論完成 → {output_dir}")
    return out_paths


# ══════════════════════════════════════════════════════════════
# NIQE 計算
# ══════════════════════════════════════════════════════════════

def calc_niqe(img_paths, niqe_metric, device, label):
    """計算一批圖片的平均 NIQE"""
    niqe_list = []
    total = len(img_paths)

    for idx, path in enumerate(img_paths):
        if not os.path.exists(path):
            continue
        try:
            pil = Image.open(path).convert('RGB')
            t   = torch.from_numpy(
                np.asarray(pil) / 255.0
            ).float().permute(2, 0, 1).unsqueeze(0).to(device)
            niqe_list.append(niqe_metric(t).item())
        except Exception:
            niqe_list.append(np.nan)

        if (idx + 1) % 500 == 0 or (idx + 1) == total:
            print(f"   [{label}] NIQE {idx+1}/{total}  "
                  f"avg={np.nanmean(niqe_list):.4f}", end='\r')

    avg = float(np.nanmean(niqe_list))
    print(f"\n   [{label}] 平均 NIQE = {avg:.4f}  ({len(niqe_list)} 張)")
    return avg


# ══════════════════════════════════════════════════════════════
# 計算原始輸入的 baseline NIQE（全部 6000 張）
# ══════════════════════════════════════════════════════════════

def calc_input_niqe(input_dir, niqe_metric, device):
    img_list = sorted(
        [f for f in glob.glob(os.path.join(input_dir, "*.*"))
         if f.lower().endswith(('.jpg', '.jpeg', '.png'))],
        key=lambda x: natural_key(os.path.basename(x))
    )
    print(f"\n⏳ 計算原始輸入 NIQE（{len(img_list)} 張）...")
    return calc_niqe(img_list, niqe_metric, device, "Input")


# ══════════════════════════════════════════════════════════════
# 主程式
# ══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔥 Device: {device}")

    darkface_input = os.path.join(project_root, "DarkFace", "image")
    darkface_root  = os.path.join(project_root, "DarkFace")

    if not os.path.exists(darkface_input):
        print(f"❌ 找不到 DarkFace/image/：{darkface_input}")
        sys.exit(1)

    # 載入 NIQE（只載入一次）
    print("\n⏳ 載入 NIQE 模型...")
    niqe_metric = pyiqa.create_metric('niqe', device=device)

    # ── 各競品設定 ─────────────────────────────────────────────
    baselines = [
        {
            'name':       'Zero-DCE',
            'key':        'DCE',
            'output_dir': os.path.join(darkface_root, 'result_darkface_DCE'),
            'type':       'dce',
        },
        {
            'name':       'Zero-DCE++',
            'key':        'DCE2plus',
            'output_dir': os.path.join(darkface_root, 'result_darkface_DCE2plus'),
            'type':       'dce',
        },
        {
            'name':       'SCI',
            'key':        'SCI',
            'output_dir': os.path.join(darkface_root, 'result_darkface_SCI'),
            'type':       'sci',
        },
    ]

    results = []

    # ── 原始輸入 NIQE ──────────────────────────────────────────
    input_niqe = calc_input_niqe(darkface_input, niqe_metric, device)
    results.append({
        'Method':     'Input (baseline)',
        'NIQE':       round(input_niqe, 4),
        'Params':     '—',
        'Train':      '—',
    })

    # ── 你的 DSC-DCE+ 結果（直接填入已有數字）─────────────────
    # 這個已經跑過了，不需要重新推論
    # Epoch 105 的 NIQE = 3.3518（from NIQE_REPORT_ablation...csv）
    results.append({
        'Method':  'DSC-DCE+ (Ours, Ep105)',
        'NIQE':    3.3518,
        'Params':  '24,312',
        'Train':   'LOL-V1',
    })

    # ── 競品推論 + NIQE ────────────────────────────────────────
    for cfg in baselines:
        print(f"\n{'='*57}")
        print(f"🚀 {cfg['name']}")
        print(f"{'='*57}")

        # 載入模型
        if cfg['type'] == 'sci':
            net = load_sci_model(device)
        else:
            net = load_dce_model(cfg['key'], device)

        if net is None:
            print(f"   ⚠️  跳過 {cfg['name']}")
            results.append({
                'Method': cfg['name'],
                'NIQE':   'N/A',
                'Params': '—',
                'Train':  '—',
            })
            continue

        # 推論（支援斷點續跑）
        print(f"   📂 推論中...")
        out_paths = run_inference_darkface(
            net, darkface_input, cfg['output_dir'],
            device, model_type=cfg['type']
        )

        # 清理 GPU 記憶體
        del net
        torch.cuda.empty_cache()

        # 計算 NIQE
        print(f"   📊 計算 NIQE...")
        avg_niqe = calc_niqe(out_paths, niqe_metric, device, cfg['name'])

        # 參數量
        params_map = {
            'DCE':     '79,416',
            'DCE2plus':'10,561',
            'SCI':     '258 †',
        }
        train_map = {
            'DCE':     'SICE P1',
            'DCE2plus':'SICE P1',
            'SCI':     'unsupervised',
        }

        results.append({
            'Method': cfg['name'],
            'NIQE':   round(avg_niqe, 4),
            'Params': params_map.get(cfg['key'], '—'),
            'Train':  train_map.get(cfg['key'], '—'),
        })

    # ── 輸出比較表 ─────────────────────────────────────────────
    df = pd.DataFrame(results)
    cols = ['Method', 'Train', 'Params', 'NIQE']
    df = df[cols]

    csv_path = os.path.join(darkface_root, "NIQE_COMPARISON_DarkFace.csv")
    df.to_csv(csv_path, index=False)

    print(f"\n{'='*57}")
    print(f"📊 DarkFace NIQE 比較結果（越低越好）")
    print(f"{'='*57}")
    print(df.to_string(index=False))
    print(f"\n💾 CSV 儲存至：{csv_path}")
    print(f"\n† SCI inference uses only 258 params; training network is 15,285 params.")
