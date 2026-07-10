"""
detect_darkface.py
────────────────────────────────────────────────────────────────
比較 DSU-DCE+ 增強前後，OpenCV DNN 人臉偵測器的偵測結果。

使用的偵測器：OpenCV ResNet-SSD 人臉偵測器
  - 架構：SSD + ResNet-10 backbone
  - 模型檔案需要自行下載（腳本啟動時會自動下載，或手動下載）：
    deploy.prototxt：
      https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt
    res10_300x300_ssd_iter_140000.caffemodel：
      https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel

前置套件：
  pip install opencv-python

DarkFace 資料集結構：
  DarkFace/
    images/                  ← 原始低光圖（輸入）
    result_darkface_XXX/
      Epoch70/               ← 增強後的圖（test_darkface.py 的輸出）

輸出：
  DarkFace/
    detection_result_XXX/
      original/              ← 原始圖 + bounding box 視覺化
      enhanced/              ← 增強圖 + bounding box 視覺化
    DETECTION_REPORT_XXX.csv ← 每張圖的偵測人臉數比較
────────────────────────────────────────────────────────────────
"""

import os
import cv2
import numpy as np
import glob
import re
import pandas as pd
import urllib.request


# ── 偵測器設定 ─────────────────────────────────────────────────
CONF_THRESHOLD = 0.7    # 信心度門檻，低於此值的偵測結果捨棄
MODEL_DIR      = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "face_detector")
PROTOTXT_PATH  = os.path.join(MODEL_DIR, "deploy.prototxt")
WEIGHTS_PATH   = os.path.join(MODEL_DIR,
                               "res10_300x300_ssd_iter_140000.caffemodel")

# 官方下載連結
PROTOTXT_URL = (
    "https://raw.githubusercontent.com/opencv/opencv/master/"
    "samples/dnn/face_detector/deploy.prototxt"
)
WEIGHTS_URL = (
    "https://github.com/opencv/opencv_3rdparty/raw/"
    "dnn_samples_face_detector_20170830/"
    "res10_300x300_ssd_iter_140000.caffemodel"
)


def natural_key(s):
    return [int(c) if c.isdigit() else c for c in re.split(r'([0-9]+)', s)]


def download_model_if_needed():
    """自動下載偵測器模型檔案（若尚未存在）"""
    os.makedirs(MODEL_DIR, exist_ok=True)

    if not os.path.exists(PROTOTXT_PATH):
        print("⏳ 下載 deploy.prototxt ...")
        urllib.request.urlretrieve(PROTOTXT_URL, PROTOTXT_PATH)
        print("   ✅ deploy.prototxt 下載完成")

    if not os.path.exists(WEIGHTS_PATH):
        print("⏳ 下載 caffemodel（約 10MB）...")
        urllib.request.urlretrieve(WEIGHTS_URL, WEIGHTS_PATH)
        print("   ✅ caffemodel 下載完成")


def load_detector():
    """載入 OpenCV DNN 人臉偵測器"""
    download_model_if_needed()
    net = cv2.dnn.readNet(PROTOTXT_PATH, WEIGHTS_PATH)
    return net


def detect_faces(net, img_bgr, conf_thresh=CONF_THRESHOLD):
    """
    對單張圖做人臉偵測，回傳 bounding box 列表。
    img_bgr：OpenCV 讀進來的 BGR 圖，任意解析度。
    回傳：[(x1,y1,x2,y2, conf), ...]
    """
    h, w = img_bgr.shape[:2]

    # SSD 輸入固定 300×300，均值 (104, 177, 123)
    blob = cv2.dnn.blobFromImage(
        cv2.resize(img_bgr, (300, 300)),
        1.0, (300, 300), (104.0, 177.0, 123.0)
    )
    net.setInput(blob)
    detections = net.forward()   # shape: (1, 1, N, 7)

    faces = []
    for i in range(detections.shape[2]):
        conf = float(detections[0, 0, i, 2])
        if conf < conf_thresh:
            continue
        x1 = int(detections[0, 0, i, 3] * w)
        y1 = int(detections[0, 0, i, 4] * h)
        x2 = int(detections[0, 0, i, 5] * w)
        y2 = int(detections[0, 0, i, 6] * h)
        # 確保在圖像範圍內
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        faces.append((x1, y1, x2, y2, conf))

    return faces


def draw_boxes(img_bgr, faces, color=(0, 255, 0)):
    """在圖上畫 bounding box 並標信心度"""
    vis = img_bgr.copy()
    for (x1, y1, x2, y2, conf) in faces:
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label = f"{conf:.2f}"
        cv2.putText(vis, label, (x1, max(y1 - 5, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    # 左上角顯示偵測數量
    cv2.putText(vis, f"Faces: {len(faces)}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return vis


def run(original_dir, enhanced_dir, output_root,
        max_images=None, save_vis=True):
    """
    比較 original_dir（原始低光圖）與 enhanced_dir（增強後圖）的偵測結果。

    max_images：只跑前 N 張，None 代表全跑（6000 張約需 30 分鐘）。
    save_vis：是否存視覺化圖（含 bounding box），論文截圖用。
    """
    net = load_detector()
    print(f"✅ 偵測器載入完成（信心度門檻: {CONF_THRESHOLD}）")

    # 收集圖片列表（以 original 為主，enhanced 同名對應）
    exts = ('.jpg', '.jpeg', '.png')
    orig_files = sorted(
        [f for f in glob.glob(os.path.join(original_dir, "*.*"))
         if f.lower().endswith(exts)],
        key=lambda x: natural_key(os.path.basename(x))
    )
    if max_images:
        orig_files = orig_files[:max_images]

    print(f"📂 共 {len(orig_files)} 張圖片")

    if save_vis:
        vis_orig_dir = os.path.join(output_root, "vis_original", f"CONF_{CONF_THRESHOLD}_full")
        vis_enh_dir  = os.path.join(output_root, "vis_enhanced", f"CONF_{CONF_THRESHOLD}_full")
        os.makedirs(vis_orig_dir, exist_ok=True)
        os.makedirs(vis_enh_dir,  exist_ok=True)

    rows = []
    total_orig = 0
    total_enh  = 0

    for idx, orig_path in enumerate(orig_files):
        fname    = os.path.basename(orig_path)
        stem     = os.path.splitext(fname)[0]

        # 找對應的增強圖（副檔名可能不同，依序嘗試）
        enh_path = None
        for ext in exts:
            candidate = os.path.join(enhanced_dir, stem + ext)
            if os.path.exists(candidate):
                enh_path = candidate
                break

        if enh_path is None:
            continue   # 找不到對應增強圖，跳過

        # 讀圖
        orig_bgr = cv2.imread(orig_path)
        enh_bgr  = cv2.imread(enh_path)
        if orig_bgr is None or enh_bgr is None:
            continue

        # 偵測
        orig_faces = detect_faces(net, orig_bgr)
        enh_faces  = detect_faces(net, enh_bgr)

        n_orig = len(orig_faces)
        n_enh  = len(enh_faces)
        total_orig += n_orig
        total_enh  += n_enh

        rows.append({
            "filename":       fname,
            "faces_original": n_orig,
            "faces_enhanced": n_enh,
            "delta":          n_enh - n_orig,
        })

        # 存視覺化圖
        if save_vis:
            vis_o = draw_boxes(orig_bgr, orig_faces, color=(0, 165, 255))
            vis_e = draw_boxes(enh_bgr,  enh_faces,  color=(0, 255, 0))
            cv2.imwrite(os.path.join(vis_orig_dir, fname), vis_o)
            cv2.imwrite(os.path.join(vis_enh_dir,  fname), vis_e)

        if (idx + 1) % 100 == 0 or (idx + 1) == len(orig_files):
            print(f"   {idx+1}/{len(orig_files)}  "
                  f"累計原始={total_orig}  增強後={total_enh}")

    if not rows:
        print("❌ 無任何有效配對圖片")
        return

    # ── 統計報表 ────────────────────────────────────────────────
    df = pd.DataFrame(rows)

    n_imgs      = len(df)
    avg_orig    = df["faces_original"].mean()
    avg_enh     = df["faces_enhanced"].mean()
    improved    = (df["delta"] > 0).sum()   # 增強後偵測數增加的圖片數
    same        = (df["delta"] == 0).sum()
    decreased   = (df["delta"] < 0).sum()

    print(f"\n{'='*57}")
    print(f"📊 偵測結果統計")
    print(f"{'='*57}")
    print(f"  評估圖片數      : {n_imgs}")
    print(f"  原始 平均人臉數 : {avg_orig:.3f}")
    print(f"  增強 平均人臉數 : {avg_enh:.3f}")
    print(f"  增強後提升圖片  : {improved} 張 ({improved/n_imgs*100:.1f}%)")
    print(f"  增強後持平圖片  : {same} 張 ({same/n_imgs*100:.1f}%)")
    print(f"  增強後下降圖片  : {decreased} 張 ({decreased/n_imgs*100:.1f}%)")
    print(f"  總偵測數 原始   : {total_orig}")
    print(f"  總偵測數 增強後 : {total_enh}")
    print(f"  偵測數增加率    : {(total_enh-total_orig)/max(total_orig,1)*100:+.2f}%")
    print(f"{'='*57}")

    # 存 CSV
    os.makedirs(output_root, exist_ok=True)
    csv_path = os.path.join(output_root, f"CONF_Full__{CONF_THRESHOLD}.csv")
    df.to_csv(csv_path, index=False)

    # 存摘要
    summary = {
        "n_images":        n_imgs,
        "avg_faces_orig":  round(avg_orig, 4),
        "avg_faces_enh":   round(avg_enh,  4),
        "total_orig":      total_orig,
        "total_enhanced":  total_enh,
        "delta_pct":       round((total_enh-total_orig)/max(total_orig,1)*100, 2),
        "improved_imgs":   improved,
        "same_imgs":       same,
        "decreased_imgs":  decreased,
    }
    summary_path = os.path.join(output_root, f"DETECTION_Full_{CONF_THRESHOLD}.csv")
    pd.DataFrame([summary]).to_csv(summary_path, index=False)

    print(f"💾 詳細報表 → {csv_path}")
    print(f"💾 摘要報表 → {summary_path}")
    if save_vis:
        print(f"🖼️  視覺化圖 → {vis_orig_dir}")
        print(f"🖼️  視覺化圖 → {vis_enh_dir}")


if __name__ == '__main__':
    script_dir   = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    # ════════════════════════════════════════════════════════
    # 🎯 設定路徑
    # ════════════════════════════════════════════════════════
    # 原始低光圖（DarkFace/image/，注意無 s）
    #original_dir = os.path.join(project_root, "DarkFace", "image")
    original_dir = os.path.join(project_root, "Myphoto")


    # 增強後的圖（test_darkface.py 的輸出，選最佳 Epoch）
    # 修改成你實際的路徑
    enhanced_dir = os.path.join(project_root, "DarkFace","result_darkface_ablation_20260602_210231_E_HE","Epoch105")   # ← 填你的最佳 Epoch
    #enhanced_dir = os.path.join(project_root, "result_myphoto_20260602_210231_E_HE")
    # 視覺化和報表的輸出資料夾
    output_root = os.path.join(project_root, "Myphoto","detection_result_Epoch105", f"CONF_{CONF_THRESHOLD}_full")
    #output_root = os.path.join(project_root, "result_myphoto_20260602_210231_E_HE")
    # ════════════════════════════════════════════════════════

    # max_images=200 先跑 200 張確認結果，全跑改成 None
    MAX_IMAGES = None
    SAVE_VIS   = True   # True = 存 bounding box 視覺化圖，論文截圖用

    print(f"🔥 DarkFace 人臉偵測比較")
    print(f"📂 原始低光圖 : {original_dir}")
    print(f"📂 增強後的圖 : {enhanced_dir}")
    print(f"📂 輸出目錄   : {output_root}")
    print(f"🔬 評估張數   : {'全部' if MAX_IMAGES is None else MAX_IMAGES}")

    if not os.path.exists(original_dir):
        print(f"❌ 找不到 original_dir: {original_dir}")
        exit(1)
    if not os.path.exists(enhanced_dir):
        print(f"❌ 找不到 enhanced_dir: {enhanced_dir}")
        print("   請先執行 test_darkface.py 產生增強圖")
        exit(1)

    run(original_dir, enhanced_dir, output_root,
        max_images=MAX_IMAGES, save_vis=SAVE_VIS)

    print(f"\n🎉 完成！")
