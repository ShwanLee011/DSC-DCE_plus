"""
detect_darkface_compare.py
────────────────────────────────────────────────────────────────
比較 DSC-DCE+ 和三個競品（Zero-DCE / Zero-DCE++ / SCI）在
DarkFace 資料集上的人臉偵測率。

前置條件：
  已執行 test_darkface.py         → result_darkface_XXX_E_HE/
  已執行 test_darkface_baselines.py → result_darkface_DCE/
                                      result_darkface_DCE2plus/
                                      result_darkface_SCI/

使用方式：
  python new_code/detect_darkface_compare.py

輸出：
  DarkFace/detection_compare/
    DETECTION_COMPARE.csv        ← 四個方法的偵測率比較
    DETECTION_COMPARE_FULL.csv   ← 每張圖的詳細數據
────────────────────────────────────────────────────────────────
"""

import os
import cv2
import sys
import numpy as np
import glob
import re
import pandas as pd
import urllib.request

script_dir   = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)

# ── 偵測器設定 ─────────────────────────────────────────────────
CONF_THRESHOLD = 0.5
MODEL_DIR     = os.path.join(script_dir, "face_detector")
PROTOTXT_PATH = os.path.join(MODEL_DIR, "deploy.prototxt")
WEIGHTS_PATH  = os.path.join(MODEL_DIR, "res10_300x300_ssd_iter_140000.caffemodel")
PROTOTXT_URL  = ("https://raw.githubusercontent.com/opencv/opencv/master/"
                 "samples/dnn/face_detector/deploy.prototxt")
WEIGHTS_URL   = ("https://github.com/opencv/opencv_3rdparty/raw/"
                 "dnn_samples_face_detector_20170830/"
                 "res10_300x300_ssd_iter_140000.caffemodel")


def natural_key(s):
    return [int(c) if c.isdigit() else c for c in re.split(r'([0-9]+)', s)]


def download_model_if_needed():
    os.makedirs(MODEL_DIR, exist_ok=True)
    if not os.path.exists(PROTOTXT_PATH):
        print("⏳ 下載 deploy.prototxt ...")
        urllib.request.urlretrieve(PROTOTXT_URL, PROTOTXT_PATH)
        print("   ✅ done")
    if not os.path.exists(WEIGHTS_PATH):
        print("⏳ 下載 caffemodel（約 10MB）...")
        urllib.request.urlretrieve(WEIGHTS_URL, WEIGHTS_PATH)
        print("   ✅ done")


def detect_faces(net, img_bgr, conf_thresh=CONF_THRESHOLD):
    h, w = img_bgr.shape[:2]
    blob = cv2.dnn.blobFromImage(
        cv2.resize(img_bgr, (300, 300)),
        1.0, (300, 300), (104.0, 177.0, 123.0)
    )
    net.setInput(blob)
    dets = net.forward()
    faces = []
    for i in range(dets.shape[2]):
        conf = float(dets[0, 0, i, 2])
        if conf < conf_thresh:
            continue
        x1 = max(0, int(dets[0, 0, i, 3] * w))
        y1 = max(0, int(dets[0, 0, i, 4] * h))
        x2 = min(w, int(dets[0, 0, i, 5] * w))
        y2 = min(h, int(dets[0, 0, i, 6] * h))
        faces.append((x1, y1, x2, y2, conf))
    return faces


def count_faces_in_folder(detector, folder_path, label):
    """計算資料夾內所有圖片偵測到的人臉總數"""
    exts = ('.jpg', '.jpeg', '.png')
    files = sorted(
        [f for f in glob.glob(os.path.join(folder_path, "*.*"))
         if f.lower().endswith(exts)],
        key=lambda x: natural_key(os.path.basename(x))
    )

    if not files:
        print(f"   ❌ 找不到圖片：{folder_path}")
        return None, {}

    total_faces = 0
    per_image   = {}

    for idx, fpath in enumerate(files):
        fname = os.path.basename(fpath)
        img   = cv2.imread(fpath)
        if img is None:
            continue
        faces = detect_faces(detector, img)
        n = len(faces)
        total_faces += n
        per_image[fname] = n

        if (idx + 1) % 500 == 0 or (idx + 1) == len(files):
            print(f"   [{label}] {idx+1}/{len(files)}  "
                  f"累計偵測={total_faces}", end='\r')

    print(f"\n   [{label}] 總偵測數={total_faces}  "
          f"平均={total_faces/len(files):.4f}/張")
    return total_faces, per_image


def find_enhanced_dir(darkface_root, key):
    """自動尋找各方法的增強結果資料夾"""
    candidates = [
        # 你的 DSC-DCE+ (epoch 105)
        os.path.join(darkface_root,
                     "result_darkface_ablation_20260602_210231_E_HE", "Epoch105"),
        # DCE / DCE++ / SCI
        os.path.join(darkface_root, f"result_darkface_{key}"),
        os.path.join(darkface_root, f"result_darkface_{key}", "Epoch99"),
    ]
    for c in candidates:
        if key in c and os.path.exists(c):
            return c
    # fallback: search
    pattern = os.path.join(darkface_root, f"*{key}*")
    matches = glob.glob(pattern)
    if matches:
        d = matches[0]
        # if has Epoch subfolders, pick the one matching key
        epoch_dirs = glob.glob(os.path.join(d, "Epoch*"))
        if epoch_dirs:
            return epoch_dirs[0]
        return d
    return None


if __name__ == '__main__':
    darkface_root  = os.path.join(project_root, "DarkFace")
    original_dir   = os.path.join(darkface_root, "image")
    output_root    = os.path.join(darkface_root, "detection_compare")
    os.makedirs(output_root, exist_ok=True)

    if not os.path.exists(original_dir):
        print(f"❌ 找不到 DarkFace/image/：{original_dir}")
        sys.exit(1)

    # 載入偵測器
    download_model_if_needed()
    detector = cv2.dnn.readNet(PROTOTXT_PATH, WEIGHTS_PATH)
    print(f"✅ 偵測器載入完成（信心度門檻：{CONF_THRESHOLD}）")

    # ── 各方法的增強圖資料夾 ───────────────────────────────────
    methods = [
        {
            'name':    'Zero-DCE',
            'key':     'DCE',
            'params':  '79,416',
            'train':   'SICE P1',
        },
        {
            'name':    'Zero-DCE++',
            'key':     'DCE2plus',
            'params':  '10,561',
            'train':   'SICE P1',
        },
        {
            'name':    'SCI',
            'key':     'SCI',
            'params':  '258 †',
            'train':   'unsupervised',
        },
        {
            'name':    'DSC-DCE+ (Ours)',
            'key':     'ablation_20260602_210231_E_HE',
            'params':  '24,312',
            'train':   'LOL-V1',
        },
    ]

    # ── 先算原始低光圖的 baseline ─────────────────────────────
    print(f"\n{'='*57}")
    print(f"📂 原始低光圖（baseline）")
    print(f"{'='*57}")
    orig_total, orig_per = count_faces_in_folder(
        detector, original_dir, "Original")

    n_imgs = len(orig_per) if orig_per else 6000

    summary_rows = [{
        'Method':      'Input (original)',
        'Train':       '—',
        'Params':      '—',
        'Total_Faces': orig_total,
        'Avg_Faces':   round(orig_total / n_imgs, 4) if orig_total else 0,
        'Gain_vs_Orig': '—',
    }]

    all_per_image = {'filename': list(orig_per.keys()),
                     'original': list(orig_per.values())}

    # ── 各方法偵測 ─────────────────────────────────────────────
    for m in methods:
        print(f"\n{'='*57}")
        print(f"🚀 {m['name']}")

        # 自動尋找結果資料夾
        enh_dir = find_enhanced_dir(darkface_root, m['key'])

        if enh_dir is None or not os.path.exists(enh_dir):
            print(f"   ⚠️  找不到增強圖資料夾，跳過")
            print(f"   請先執行 test_darkface_baselines.py")
            summary_rows.append({
                'Method': m['name'], 'Train': m['train'],
                'Params': m['params'], 'Total_Faces': 'N/A',
                'Avg_Faces': 'N/A', 'Gain_vs_Orig': 'N/A',
            })
            continue

        print(f"   📂 增強圖路徑：{enh_dir}")
        total, per = count_faces_in_folder(detector, enh_dir, m['name'])

        if total is None:
            continue

        gain = (total / orig_total) if orig_total > 0 else float('inf')
        summary_rows.append({
            'Method':       m['name'],
            'Train':        m['train'],
            'Params':       m['params'],
            'Total_Faces':  total,
            'Avg_Faces':    round(total / n_imgs, 4),
            'Gain_vs_Orig': f"{gain:.1f}×",
        })

        all_per_image[m['name']] = [
            per.get(f, 0) for f in all_per_image['filename']
        ]

    # ── 輸出報表 ───────────────────────────────────────────────
    df_summary = pd.DataFrame(summary_rows)
    cols = ['Method', 'Train', 'Params', 'Total_Faces', 'Avg_Faces', 'Gain_vs_Orig']
    df_summary = df_summary[cols]

    csv_summary = os.path.join(output_root, "DETECTION_COMPARE_Opencv.csv")
    df_summary.to_csv(csv_summary, index=False)

    df_full = pd.DataFrame(all_per_image)
    csv_full = os.path.join(output_root, "DETECTION_COMPARE_FULL_Opencv.csv")
    df_full.to_csv(csv_full, index=False)

    print(f"\n{'='*57}")
    print(f"📊 DarkFace 人臉偵測比較（信心度 {CONF_THRESHOLD}）")
    print(f"{'='*57}")
    print(df_summary.to_string(index=False))
    print(f"\n† SCI inference uses only 258 params; "
          f"training network is 15,285 params.")
    print(f"\n💾 摘要報表 → {csv_summary}")
    print(f"💾 詳細報表 → {csv_full}")
