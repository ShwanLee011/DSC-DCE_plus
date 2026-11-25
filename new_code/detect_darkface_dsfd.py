"""
detect_darkface_dsfd.py
────────────────────────────────────────────────────────────────
用 DSFD (Dual Shot Face Detector, Li et al., CVPR 2019) 取代
detect_darkface_compare.py 裡的 OpenCV SSD，對 DarkFace 資料集
比較各增強方法（Zero-DCE / Zero-DCE++ / SCI / 你的模型）的人臉
偵測表現。

為什麼用 DSFD（而非 S3FD）？
  FoCo (CVPR 2025) Table 2 用 S3FD 與 DSFD 兩個在 WiderFace 上
  預訓練好的偵測器，直接套用在增強後的低光圖上比較 AP。
  S3FD 的 PyTorch 復現版本零散、權重取得管道不穩定（常在百度網盤）；
  DSFD 則有 hukkelas/DSFD-Pytorch-Inference 這個套件，pip 直接裝、
  權重自動從 GitHub 下載、API 乾淨統一，實作成本低很多。
  它就是 FoCo 論文實際使用的偵測器之一，方法一致、可以直接對應。

跟你原本 OpenCV 版本（detect_darkface_compare.py）的差異：
  - 偵測器從「OpenCV ResNet-10 SSD（300×300 輸入，通用物件偵測改的
    人臉偵測器）」換成「DSFD（VGG16 backbone + FPN，WiderFace
    預訓練，專門的人臉偵測 SOTA 模型）」
  - 輸入不再強制 resize 到 300×300，改用原圖或依 MAX_RESOLUTION
    等比例縮放，對小臉/暗臉的偵測力更好
  - 除了「偵測到幾張臉」，額外輸出「平均信心度」作為輔助指標

⚠️ 提醒：這裡沒有 Ground Truth，因此輸出的仍是「偵測數量 / 信心度」
   的相對比較（跟你現在的做法一致，只是換成更強的偵測器），不是
   AP/Precision/Recall。如果你之後真的拿到 DarkFace 官方的 bounding
   box 標註，用同一支 detector 換算 AP 會更有說服力，需要的話我可以
   再另外幫你寫。

安裝（在你的訓練機上執行一次即可）：
  pip install torch torchvision --break-system-packages   # 已有就跳過
  pip install git+https://github.com/hukkelas/DSFD-Pytorch-Inference.git --break-system-packages

前置條件：
  已執行 test_darkface.py（或 ablation 版本）        → result_darkface_XXX_E_HE/
  已執行 test_darkface_baselines.py                  → result_darkface_DCE/
                                                         result_darkface_DCE2plus/
                                                         result_darkface_SCI/

用法：
  python new_code/detect_darkface_dsfd.py

輸出：
  DarkFace/detection_compare/
    DETECTION_COMPARE_DSFD.csv        ← 各方法的偵測率 + 平均信心度比較
    DETECTION_COMPARE_DSFD_FULL.csv   ← 每張圖的詳細偵測數
────────────────────────────────────────────────────────────────
"""

import os
import sys
import glob
import re
import time
import argparse
import numpy as np
import pandas as pd
import cv2
import torch
import torch.hub

script_dir   = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)

# ── 偵測器設定 ─────────────────────────────────────────────────
DETECTOR_NAME       = "DSFDDetector"
#DETECTOR_NAME       = "RetinaNetResNet50"
                                        # 主選：DSFD（跟 FoCo 論文一致）
                                        # 若權重伺服器持續連不上，可暫時改成
                                        # "RetinaNetResNet50"（同套件內建，
                                        # 權重直接放在 GitHub repo 內，較穩）
                                        # 兩者都是同套件、同 API，換這一行即可
CONF_THRESHOLD      = 0.5   # 信心度門檻（跟你原本 OpenCV 版一致，方便橫向比較）
NMS_IOU_THRESHOLD   = 0.3   # NMS IoU 門檻（套件建議預設值）
MAX_RESOLUTION      = 900   # 長邊超過此值會自動等比例縮放再推論，
                             # 避免小顯卡（如 4GB VRAM）OOM。
                             # 原本設 1080 疑似導致長時間運行後 VRAM 累積爆掉，
                             # 先調保守一點；穩定後可再往上調回 1080 測試。
                             # 設成 None 則以原始解析度推論（更準但更吃資源）

# ── 權重下載重試設定（NTNU 伺服器偶爾會 502/連線逾時）───────────
MAX_DOWNLOAD_RETRIES = 5    # 最多重試次數
RETRY_DELAY_SEC       = 15  # 每次重試間隔秒數

# hukkelas/DSFD-Pytorch-Inference 內建的 NTNU API 權重連結目前常回 502。
# 先改用 Hugging Face 上的同名 DSFD 權重鏡像；若你已手動下載，也可以設定：
#   set DSFD_WEIGHTS_PATH=D:\path\to\WIDERFace_DSFD_RES152.pth
#
# ⚠️ 可重現性提醒：這是第三方（非 hukkelas / 非原作者 Tencent）重新上傳的鏡像，
#    檔名與大小應與官方一致，但論文寫作時建議：
#    (1) 先用下面這條路徑跑通流程、驗證數字合理
#    (2) 有空時改用官方 Google Drive 連結下載一次「官方版本」，
#        改用 DSFD_WEIGHTS_PATH 指向它，重新產生正式要放進論文的數字，
#        並在方法章節註明原始 NTNU 主機不穩定、改用官方原始權重檔重新驗證
#    這樣審查時如果被問「這權重是不是你自己改過的」，你有明確交代。
DSFD_WEIGHTS_URL = (
    "https://huggingface.co/wzkang/FaceDetection-DSFD/resolve/main/"
    "WIDERFace_DSFD_RES152.pth"
)
DSFD_WEIGHTS_PATH = os.environ.get("DSFD_WEIGHTS_PATH")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run DSFD face detection on DarkFace originals and enhanced outputs."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only evaluate the first N images in each folder for a quick smoke test.",
    )
    return parser.parse_args()


def natural_key(s):
    return [int(c) if c.isdigit() else c for c in re.split(r'([0-9]+)', s)]


def build_dsfd_detector(device):
    """
    建立人臉偵測器（預設 DSFD，可透過 DETECTOR_NAME 切換）。
    含自動重試機制：NTNU 權重伺服器偶爾會出現 502/連線逾時，
    屬於暫時性問題，重試幾次通常就能成功下載。
    """
    try:
        import face_detection
        import face_detection.dsfd.detect as dsfd_detect
    except ImportError:
        print("❌ 找不到 face_detection 套件，請先安裝：")
        print("   pip install torch torchvision --break-system-packages")
        print("   pip install --no-build-isolation git+https://github.com/hukkelas/DSFD-Pytorch-Inference.git --break-system-packages")
        sys.exit(1)

    if DETECTOR_NAME == "DSFDDetector":
        if DSFD_WEIGHTS_PATH:
            if not os.path.exists(DSFD_WEIGHTS_PATH):
                print(f"❌ DSFD_WEIGHTS_PATH 指定的檔案不存在：{DSFD_WEIGHTS_PATH}")
                sys.exit(1)

            def load_local_dsfd_weights(url, map_location=None, progress=True):
                print(f"📦 使用本機 DSFD 權重：{DSFD_WEIGHTS_PATH}")
                return torch.load(
                    DSFD_WEIGHTS_PATH,
                    map_location=map_location,
                    weights_only=False,
                )

            dsfd_detect.load_state_dict_from_url = load_local_dsfd_weights
            # 保險：無論 dsfd/detect.py 內部是用
            # `torch.hub.load_state_dict_from_url(...)` 直接呼叫，
            # 還是用 `from torch.hub import load_state_dict_from_url`
            # 匯入後直接呼叫，這裡兩種攔截方式都覆蓋到。
            # ⚠️ 只在 DETECTOR_NAME == "DSFDDetector" 時才生效，
            #    不會影響之後若切到 RetinaNetResNet50 的權重下載。
            torch.hub.load_state_dict_from_url = (
                lambda url, **kw: load_local_dsfd_weights(url, **kw)
            )
        else:
            dsfd_detect.model_url = DSFD_WEIGHTS_URL
            print(f"📦 DSFD 權重來源：{DSFD_WEIGHTS_URL}")
            _original_load_url = torch.hub.load_state_dict_from_url
            torch.hub.load_state_dict_from_url = (
                lambda url, **kw: _original_load_url(DSFD_WEIGHTS_URL, **kw)
            )

    print(f"⏳ 建立 {DETECTOR_NAME} 偵測器（信心度門檻={CONF_THRESHOLD}, "
          f"NMS IoU={NMS_IOU_THRESHOLD}, 裝置={device}）...")

    last_err = None
    for attempt in range(1, MAX_DOWNLOAD_RETRIES + 1):
        try:
            detector = face_detection.build_detector(
                DETECTOR_NAME,
                confidence_threshold=CONF_THRESHOLD,
                nms_iou_threshold=NMS_IOU_THRESHOLD,
                device=device,
                max_resolution=MAX_RESOLUTION,
            )
            print(f"✅ {DETECTOR_NAME} 偵測器載入完成")
            return detector
        except Exception as e:
            last_err = e
            print(f"   ⚠️  第 {attempt}/{MAX_DOWNLOAD_RETRIES} 次嘗試失敗："
                  f"{type(e).__name__}: {e}")
            if attempt < MAX_DOWNLOAD_RETRIES:
                print(f"   ⏳ {RETRY_DELAY_SEC} 秒後重試（權重伺服器常見暫時性問題）...")
                time.sleep(RETRY_DELAY_SEC)

    print(f"❌ 重試 {MAX_DOWNLOAD_RETRIES} 次後仍無法建立 {DETECTOR_NAME} 偵測器："
          f"{last_err}")
    print("   建議：")
    print("   1. 過幾分鐘後再整支重跑一次（伺服器可能只是暫時過載）")
    print("   2. 手動下載：把錯誤訊息中 'Downloading: ... to <path>' 的網址")
    print("      貼到瀏覽器下載，成功後把檔案放到訊息裡指定的 <path>，")
    print("      之後 torch.hub 會直接讀取快取，不會再重新下載")
    print("      （用瀏覽器下載通常比 Python 的 urllib 更能撐過暫時性 502）")
    print("   3. 也可以到 PowerShell 用 curl 帶重試參數手動抓：")
    print('      curl.exe -L --retry 5 --retry-delay 10 -o "<path>" "<下載網址>"')
    print("   4. 若伺服器長期掛掉，可把本檔開頭的 DETECTOR_NAME 改成")
    print('      "RetinaNetResNet50"（同套件內建，權重直接放在 GitHub repo，')
    print("      比較不會受 NTNU 伺服器影響），先用這個頂上去")
    sys.exit(1)


def detect_faces_dsfd(detector, img_bgr):
    """
    對單張圖做 DSFD 偵測。
    回傳 [(x1, y1, x2, y2, confidence), ...]
    """
    img_rgb = img_bgr[:, :, ::-1].copy()  # OpenCV BGR -> DSFD 需要的 RGB
    dets = detector.detect(img_rgb)
    if hasattr(dets, "cpu"):        # 有些版本回傳 torch tensor
        dets = dets.cpu().numpy()
    dets = np.asarray(dets)
    return [tuple(d) for d in dets]


def get_checkpoint_path(output_root, label):
    """每個方法一份獨立的 checkpoint 檔，記錄已處理過的圖片"""
    safe_label = re.sub(r'[^A-Za-z0-9_.+-]', '_', label)
    return os.path.join(output_root, f"_checkpoint_{safe_label}.csv")


def load_checkpoint(ckpt_path):
    """讀取既有 checkpoint，回傳 {filename: n_faces}、{filename: conf_sum}"""
    if not os.path.exists(ckpt_path):
        return {}, {}
    df = pd.read_csv(ckpt_path)
    n_faces_map = dict(zip(df['filename'], df['n_faces']))
    conf_sum_map = dict(zip(df['filename'], df['conf_sum']))
    return n_faces_map, conf_sum_map


def append_checkpoint(ckpt_path, rows):
    """把新完成的幾張圖片結果附加寫入 checkpoint（不覆蓋舊資料）"""
    if not rows:
        return
    df_new = pd.DataFrame(rows, columns=['filename', 'n_faces', 'conf_sum'])
    write_header = not os.path.exists(ckpt_path)
    df_new.to_csv(ckpt_path, mode='a', header=write_header, index=False)


def count_faces_in_folder(detector, folder_path, label, output_root, limit=None):
    """
    計算資料夾內所有圖片偵測到的人臉總數與平均信心度。

    - 支援斷點續跑：中途崩潰後重新執行，會自動跳過已處理過的圖片
      （checkpoint 存在 output_root/_checkpoint_<label>.csv）。
    - 單張圖片推論失敗（例如偶發 CUDA OOM）不會讓整批中斷，
      會記錄警告、清一次 VRAM 快取後繼續下一張。
    - 每處理 50 張會主動呼叫 torch.cuda.empty_cache()，
      緩解 DSFD 套件已知的重複單張推論記憶體緩慢累積問題。
    """
    exts = ('.jpg', '.jpeg', '.png')
    files = sorted(
        [f for f in glob.glob(os.path.join(folder_path, "*.*"))
         if f.lower().endswith(exts)],
        key=lambda x: natural_key(os.path.basename(x))
    )

    if not files:
        print(f"   ❌ 找不到圖片：{folder_path}")
        return None, {}, None

    if limit is not None:
        files = files[:limit]
        print(f"   🔎 快速測試模式：只評估前 {len(files)} 張")

    ckpt_path = get_checkpoint_path(output_root, label)
    n_faces_map, conf_sum_map = load_checkpoint(ckpt_path)
    if n_faces_map:
        print(f"   ♻️  偵測到既有 checkpoint，已完成 {len(n_faces_map)} 張，將跳過")

    per_image        = dict(n_faces_map)
    total_faces       = int(sum(n_faces_map.values())) if n_faces_map else 0
    total_conf_sum    = float(sum(conf_sum_map.values())) if conf_sum_map else 0.0
    total_conf_count  = int(sum(n_faces_map.values())) if n_faces_map else 0
    failed_files      = []
    pending_ckpt_rows = []

    for idx, fpath in enumerate(files):
        fname = os.path.basename(fpath)

        if fname in per_image:
            continue   # 已經在 checkpoint 裡處理過，跳過

        img = cv2.imread(fpath)
        if img is None:
            print(f"\n   ⚠️  圖片讀取失敗，略過：{fname}")
            continue

        try:
            faces = detect_faces_dsfd(detector, img)
        except Exception as e:
            print(f"\n   ⚠️  [{label}] {fname} 推論失敗（{type(e).__name__}: {e}），"
                  f"清一次 VRAM 快取後略過此張")
            failed_files.append(fname)
            torch.cuda.empty_cache()
            continue

        n = len(faces)
        conf_sum = float(sum(f[4] for f in faces))

        total_faces += n
        total_conf_sum += conf_sum
        total_conf_count += n
        per_image[fname] = n
        pending_ckpt_rows.append((fname, n, conf_sum))

        if (idx + 1) % 50 == 0:
            torch.cuda.empty_cache()
            append_checkpoint(ckpt_path, pending_ckpt_rows)
            pending_ckpt_rows = []

        if (idx + 1) % 200 == 0 or (idx + 1) == len(files):
            avg_conf_sofar = (total_conf_sum / total_conf_count) if total_conf_count else 0.0
            print(f"   [{label}] {idx+1}/{len(files)}  "
                  f"累計偵測={total_faces}  平均信心度={avg_conf_sofar:.3f}", end='\r')

    append_checkpoint(ckpt_path, pending_ckpt_rows)   # 收尾，寫入剩餘還沒存的

    if failed_files:
        print(f"\n   ⚠️  [{label}] 共有 {len(failed_files)} 張圖片推論失敗，"
              f"已略過（不計入統計）：{failed_files[:10]}"
              f"{' ...' if len(failed_files) > 10 else ''}")

    avg_conf = (total_conf_sum / total_conf_count) if total_conf_count else 0.0
    n_done = len(per_image)
    print(f"\n   [{label}] 總偵測數={total_faces}  "
          f"平均={total_faces/n_done:.4f}/張  平均信心度={avg_conf:.4f}"
          f"（共處理 {n_done}/{len(files)} 張）")
    return total_faces, per_image, avg_conf


def find_enhanced_dir(darkface_root, key):
    """自動尋找各方法的增強結果資料夾（沿用 detect_darkface_compare.py 的邏輯）"""
    candidates = [
        os.path.join(darkface_root,
                     "result_darkface_ablation_20261024_HE", "Epoch48"),
        os.path.join(darkface_root, f"result_darkface_{key}"),
        os.path.join(darkface_root, f"result_darkface_{key}", "Epoch99"),
    ]
    for c in candidates:
        if key in c and os.path.exists(c):
            return c
    pattern = os.path.join(darkface_root, f"*{key}*")
    matches = glob.glob(pattern)
    if matches:
        d = matches[0]
        epoch_dirs = glob.glob(os.path.join(d, "Epoch*"))
        if epoch_dirs:
            return epoch_dirs[0]
        return d
    return None


# ── 各方法的增強圖資料夾設定 ─────────────────────────────────
# 放在 module 層級（而非 __main__ 區塊內），讓 detect_darkface_dsfd_demo.py
# 可以直接 import 這份清單，不用另外複製一份、日後改一邊忘了改另一邊。
# ⚠️ 這是這次 patch 唯一的功能性修改，其餘邏輯與你原本跑出正式數字的
#    版本完全一致，不影響已經產生的 DETECTION_COMPARE_DSFD*.csv。
METHODS = [
            {'name':   'DSC-DCE+ (Ours)',
             'key':    'new_1025',
             'params': '24,312',
             'train':  'LOL-V2',
            },


{
        'name':   'Zero-DCE',
        'key':    'DCE',
        'params': '79,416',
        'train':  'SICE P1',
    },
    {
        'name':   'Zero-DCE++',
        'key':    'DCE2plus',
        'params': '10,561',
        'train':  'SICE P1',
    },
    {
        'name':   'SCI',
        'key':    'SCI',
        'params': '258 †',
        'train':  'unsupervised',
    },
          ]
METHODS_TO_RUN = None  # None = 全部跑；若只想跑特定幾個方法，改成 set(['DCE', 'SCI']) 這樣



if __name__ == '__main__':
    args = parse_args()

    darkface_root = os.path.join(project_root, "Darkface")
    original_dir  = os.path.join(darkface_root, "image")          # 大寫 F
    output_root   = os.path.join(darkface_root, "detection_compare") # 獨立出來，不跟增強圖混在一起
    os.makedirs(output_root, exist_ok=True)

    if not os.path.exists(original_dir):
        print(f"❌ 找不到 DarkFace/image/：{original_dir}")
        sys.exit(1)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔥 使用裝置: {device}")

    detector = build_dsfd_detector(device)

    # ── 各方法的增強圖資料夾（沿用 module 層級的 METHODS 設定）───
    if METHODS_TO_RUN is None:
        methods = METHODS
    else:
        methods = [
            m for m in METHODS
            if m['name'] in METHODS_TO_RUN
        ]

        found_names = {m['name'] for m in methods}
        missing_names = METHODS_TO_RUN - found_names

        if missing_names:
            raise ValueError(
                f"找不到指定的模型設定：{sorted(missing_names)}"
            )

    print("本次測試模型：")
    for m in methods:
        print(f"  - {m['name']}")

    # ── 原始低光圖的 baseline ────────────────────────────────
    print(f"\n{'='*57}")
    print(f"📂 原始低光圖（baseline）")
    print(f"{'='*57}")
    orig_total, orig_per, orig_conf = count_faces_in_folder(
        detector, original_dir, "Original", output_root, limit=args.limit)

    n_imgs = len(orig_per) if orig_per else 6000

    summary_rows = [{
        'Method':         'Input (original)',
        'Train':          '—',
        'Params':         '—',
        'Total_Faces':    orig_total,
        'Avg_Faces':      round(orig_total / n_imgs, 4) if orig_total else 0,
        'Avg_Confidence': round(orig_conf, 4) if orig_conf else 0,
        'Gain_vs_Orig':   '—',
    }]

    all_per_image = {'filename': list(orig_per.keys()),
                      'Original': list(orig_per.values())}
        
    # ── 各方法偵測 ─────────────────────────────────────────────
    for m in methods:
        print(f"\n{'='*57}")
        print(f"{m['name']}")

        if m['name'] == 'DSC-DCE+ (Ours)':
            enh_dir = os.path.join(darkface_root, "new_1025", "Epoch48")
        else:
            enh_dir = find_enhanced_dir(darkface_root, m['key'])
            

        if enh_dir is None or not os.path.exists(enh_dir):
            print(f"   ⚠️  找不到增強圖資料夾，跳過")
            print(f"   請先執行 test_darkface_baselines.py / test_darkface.py")
            summary_rows.append({
                'Method': m['name'], 'Train': m['train'],
                'Params': m['params'], 'Total_Faces': 'N/A',
                'Avg_Faces': 'N/A', 'Avg_Confidence': 'N/A',
                'Gain_vs_Orig': 'N/A',
            })
            continue

        print(f"   📂 增強圖路徑：{enh_dir}")
        total, per, avg_conf = count_faces_in_folder(
            detector, enh_dir, m['name'], output_root, limit=args.limit)

        if total is None:
            continue

        gain = (total / orig_total) if orig_total > 0 else float('inf')
        summary_rows.append({
            'Method':         m['name'],
            'Train':          m['train'],
            'Params':         m['params'],
            'Total_Faces':    total,
            'Avg_Faces':      round(total / n_imgs, 4),
            'Avg_Confidence': round(avg_conf, 4),
            'Gain_vs_Orig':   f"{gain:.1f}×",
        })

        all_per_image[m['name']] = [
            per.get(f, 0) for f in all_per_image['filename']
        ]

    # ── 輸出報表 ───────────────────────────────────────────────
    df_summary = pd.DataFrame(summary_rows)
    cols = ['Method', 'Train', 'Params', 'Total_Faces',
            'Avg_Faces', 'Avg_Confidence', 'Gain_vs_Orig']
    df_summary = df_summary[cols]

    csv_summary = os.path.join(output_root, "DETECTION_COMPARE_DSFD_new.csv")
    df_summary.to_csv(csv_summary, index=False)

    df_full = pd.DataFrame(all_per_image)
    csv_full = os.path.join(output_root, "DETECTION_COMPARE_DSFD_FULL.csv")
    df_full.to_csv(csv_full, index=False)

    print(f"\n{'='*57}")
    print(f"📊 DarkFace 人臉偵測比較 — DSFD（信心度門檻 {CONF_THRESHOLD}）")
    print(f"{'='*57}")
    print(df_summary.to_string(index=False))
    print(f"\n† SCI inference uses only 258 params; "
          f"training network is 15,285 params.")
    print(f"\n💾 摘要報表 → {csv_summary}")
    print(f"💾 詳細報表 → {csv_full}")