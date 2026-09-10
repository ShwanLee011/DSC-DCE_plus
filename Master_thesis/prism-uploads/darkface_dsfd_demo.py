"""
detect_darkface_dsfd_demo.py
────────────────────────────────────────────────────────────────
從 DarkFace 全量 6000 張裡挑出少數具代表性的圖片，畫出 DSFD 的
偵測框（含信心度），並排列成「原圖 vs. 各增強方法」的橫向比較圖，
方便放進論文/簡報當質化(qualitative)佐證，呼應
detect_darkface_dsfd.py 產出的定量(quantitative)統計表。

跟 detect_darkface_dsfd.py 的關係：
  這支不是用來產生正式統計數字的獨立流程，而是直接動態載入
  detect_darkface_dsfd.py 裡的權重載入 / 偵測 / 資料夾尋找邏輯
  （build_dsfd_detector、detect_faces_dsfd、find_enhanced_dir、
  natural_key、METHODS），避免兩份程式碼各自維護一份、
  日後改一邊忘了改另一邊。
  ⚠️ 用 importlib 動態載入時，detect_darkface_dsfd.py 裡
  `if __name__ == '__main__':` 底下的 6000 張批次流程不會被執行，
  只有模組層級定義的函式/常數會被載入，所以 import 這支不會
  意外觸發一次完整的全量推論。

三種挑圖模式（--mode）：
  top_gain  （預設，最適合當論文佐證）
            讀取 detect_darkface_dsfd.py 已產生的
            DETECTION_COMPARE_DSFD_FULL.csv，挑出「Ours 比原圖
            多偵測到最多臉」的 N 張圖 —— 這些通常最能展示
            「增強前偵測不到、增強後偵測得到」的視覺效果。
            需要先跑過一次完整的 detect_darkface_dsfd.py。
  random    從 DarkFace/image/ 隨機挑 N 張（--seed 固定可重現）。
            不需要先跑過完整流程，適合早期先看個大概。
  custom    自己指定檔名（逗號分隔），你已經肉眼挑好想秀哪幾張時用。

輸出：
  DarkFace/detection_compare/demo/
    <filename>_compare.jpg
      每張圖一份「原圖｜Zero-DCE｜Zero-DCE++｜SCI｜Ours」橫向比較圖，
      每格都畫出 DSFD 偵測框、信心度，以及該格的人臉總數
      （標題列顏色：綠色代表比原圖多偵測到臉、紅色代表比原圖少、
      灰色為原圖本身，一眼就能看出人臉數量的變化方向）
  DarkFace/detection_compare/demo/individual/
    <filename>__<method>.jpg
      每個模型各自獨立的一張標註圖（原始解析度，非montage縮放後的版本），
      方便單獨放進論文/簡報排版，不受montage的統一高度限制

輸出模式（--output_mode，預設 montage，向下相容舊版行為）：
  montage     只輸出橫向比較圖（跟舊版行為一致）
  individual  只輸出每個模型各自獨立的標註圖，不產生橫向比較圖
  both        兩者都輸出（一鍵生成全部）

用法：
  python new_code/detect_darkface_dsfd_demo.py
  python new_code/detect_darkface_dsfd_demo.py --mode top_gain --num_samples 6
  python new_code/detect_darkface_dsfd_demo.py --mode random --num_samples 8 --seed 42
  python new_code/detect_darkface_dsfd_demo.py --mode custom --filenames img001.jpg,img002.jpg
  python new_code/detect_darkface_dsfd_demo.py --output_mode individual
  python new_code/detect_darkface_dsfd_demo.py --output_mode both
────────────────────────────────────────────────────────────────
"""

import os
import sys
import glob
import random
import argparse
import importlib.util
import numpy as np
import pandas as pd
import cv2

script_dir   = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)


# ── 動態載入 detect_darkface_dsfd.py，重用其中的函式與設定 ──────
def load_base_module():
    base_path = os.path.join(script_dir, "detect_darkface_dsfd.py")
    if not os.path.exists(base_path):
        print(f"❌ 找不到 detect_darkface_dsfd.py，預期路徑：{base_path}")
        print("   請確認這支 demo 腳本跟 detect_darkface_dsfd.py 放在同一個資料夾")
        sys.exit(1)
    spec = importlib.util.spec_from_file_location(
        "detect_darkface_dsfd_base", base_path)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)   # 只會執行模組層級的程式碼，
                                     # __main__ 區塊不會被觸發
    return base


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate side-by-side DSFD detection demo images for DarkFace."
    )
    parser.add_argument(
        "--mode", type=str, default="top_gain",
        choices=["top_gain", "random", "custom"],
        help="挑圖方式：top_gain（預設，需先跑過完整統計）/ random / custom"
    )
    parser.add_argument(
        "--num_samples", type=int, default=6,
        help="要產生幾張比較圖（custom 模式下會被 --filenames 的數量覆蓋）"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="random 模式下的隨機種子，固定後每次挑到的圖片一致"
    )
    parser.add_argument(
        "--filenames", type=str, default=None,
        help="custom 模式：逗號分隔的檔名清單，例如 img001.jpg,img002.jpg"
    )
    parser.add_argument(
        "--full_csv", type=str, default=None,
        help="top_gain 模式要讀取的 FULL.csv 路徑。預設為 "
             "DarkFace/detection_compare/DETECTION_COMPARE_DSFD_FULL.csv。"
             "若你是用 rebuild_dsfd_full_csv.py（未加 --overwrite）產生了 "
             "DETECTION_COMPARE_DSFD_FULL_repaired.csv，請務必用這個參數指向它，"
             "否則 top_gain 會誤用舊的（png/jpg 對不上、方法欄位全是 0 的）檔案，"
             "選出來的圖片跟『哪個模型增強效果最好』無關。"
    )
    parser.add_argument(
        "--panel_height", type=int, default=360,
        help="比較圖中每一格縮放後的高度（像素），預設 360（只影響 montage 輸出）"
    )
    parser.add_argument(
        "--output_mode", type=str, default="montage",
        choices=["montage", "individual", "both"],
        help="montage（預設，跟舊版行為一致）：只輸出橫向比較圖；"
             "individual：只輸出每個模型各自獨立的標註圖（原始解析度）；"
             "both：兩者都輸出（一鍵生成全部）"
    )
    return parser.parse_args()


def safe_filename_component(label):
    """
    把方法名稱轉成適合當檔名一部分的字串。
    Windows 檔名禁用字元是 < > : " / \\ | ? *，
    我們的方法名稱（Input (original)、Zero-DCE、Zero-DCE++、SCI、
    DSC-DCE+ (Ours)）本身都不含這些字元，所以只需要把空白換成底線，
    避免路徑裡出現空白造成某些工具處理上的困擾，不需要更激進的清洗。
    """
    return label.replace(' ', '_')


def find_image_variant(folder, stem):
    """
    同一個檔名在不同資料夾可能副檔名不同（.jpg/.jpeg/.png），
    依序嘗試找出實際存在的檔案路徑，找不到回傳 None。
    """
    for ext in ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'):
        candidate = os.path.join(folder, stem + ext)
        if os.path.exists(candidate):
            return candidate
    return None


def select_filenames_top_gain(darkface_root, ours_name, num_samples, csv_path=None):
    """
    從 FULL.csv 裡，挑出「Ours 比原圖(original)多偵測到最多臉」的 N 張圖檔名。

    csv_path 預設讀 DETECTION_COMPARE_DSFD_FULL.csv；
    若你用 rebuild_dsfd_full_csv.py（未加 --overwrite）產生了
    DETECTION_COMPARE_DSFD_FULL_repaired.csv，記得用 --full_csv 指過去，
    否則會讀到 png/jpg 對不上、方法欄位全是 0 的舊檔案。
    """
    if csv_path is None:
        csv_path = os.path.join(darkface_root, "detection_compare",
                                 "DETECTION_COMPARE_DSFD_FULL.csv")
    if not os.path.exists(csv_path):
        print(f"❌ 找不到 {csv_path}")
        print("   top_gain 模式需要先執行過一次完整的 detect_darkface_dsfd.py"
              "（跑全部 6000 張，產生這份 CSV 後才能挑圖）")
        print("   若想先看個demo，可改用：--mode random")
        sys.exit(1)

    df = pd.read_csv(csv_path)
    if ours_name not in df.columns or 'original' not in df.columns:
        print(f"❌ CSV 欄位不齊全，實際欄位：{list(df.columns)}")
        sys.exit(1)

    # 保護機制：如果所有方法欄位加總都是 0，代表這份 CSV 很可能就是
    # 還沒修復、png/jpg 對不上的舊版本 —— 直接停下來提醒，而不是默默選出
    # 一堆跟「增強效果最好」完全無關的圖片。
    if df[ours_name].sum() == 0:
        print(f"❌ 這份 CSV 裡 '{ours_name}' 欄位全部是 0：{csv_path}")
        print("   這通常代表讀到的是尚未修復（png/jpg 對不上）的舊版 FULL.csv。")
        print("   請先用 rebuild_dsfd_full_csv.py 修復，"
              "再用 --full_csv 指向修復後的檔案（或用 --overwrite 直接蓋掉原檔）。")
        sys.exit(1)

    df = df.copy()
    df['gain'] = df[ours_name] - df['original']
    df_sorted = df.sort_values('gain', ascending=False)
    picked = df_sorted.head(num_samples)['filename'].tolist()

    print(f"   📋 top_gain 模式挑選結果（Ours 比原圖多偵測到的臉數，由高到低）：")
    for _, row in df_sorted.head(num_samples).iterrows():
        print(f"      {row['filename']:20s}  original={int(row['original'])}  "
              f"{ours_name}={int(row[ours_name])}  gain={int(row['gain'])}")

    return picked


def select_filenames_random(original_dir, num_samples, seed):
    exts = ('.jpg', '.jpeg', '.png')
    files = sorted(
        [os.path.basename(f) for f in glob.glob(os.path.join(original_dir, "*.*"))
         if f.lower().endswith(exts)]
    )
    if not files:
        print(f"❌ 找不到任何圖片：{original_dir}")
        sys.exit(1)

    rng = random.Random(seed)
    n = min(num_samples, len(files))
    picked = rng.sample(files, n)
    print(f"   🎲 random 模式（seed={seed}）挑選到 {n} 張：{picked}")
    return picked


def select_filenames_custom(filenames_arg):
    if not filenames_arg:
        print("❌ custom 模式需要提供 --filenames，例如："
              "--filenames img001.jpg,img002.jpg")
        sys.exit(1)
    picked = [f.strip() for f in filenames_arg.split(',') if f.strip()]
    print(f"   ✍️  custom 模式指定了 {len(picked)} 張：{picked}")
    return picked


def draw_detections(img_bgr, faces, box_color=(0, 255, 0)):
    """在圖上畫 DSFD 偵測框與信心度標籤"""
    vis = img_bgr.copy()
    for (x1, y1, x2, y2, conf) in faces:
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, 2)
        label = f"{conf:.2f}"
        label_y = max(y1 - 6, 12)
        cv2.putText(vis, label, (x1, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 1, cv2.LINE_AA)
    return vis


def add_title_bar(img_bgr, title_text, bar_color, text_color=(255, 255, 255),
                   bar_height=44):
    """
    在圖片上方加一條標題列（顯示方法名稱 + 偵測到的人臉數）。
    bar_color 依「跟原圖比起來人臉數是變多/變少/持平」決定：
      綠 = 比原圖多偵測到臉、紅 = 比原圖少、灰 = 原圖本身
    """
    h, w = img_bgr.shape[:2]
    bar = np.full((bar_height, w, 3), bar_color, dtype=np.uint8)
    cv2.putText(bar, title_text, (10, bar_height - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2, cv2.LINE_AA)
    return np.vstack([bar, img_bgr])


def resize_to_height(img_bgr, target_height):
    h, w = img_bgr.shape[:2]
    if h == 0:
        return img_bgr
    scale = target_height / h
    new_w = max(1, int(round(w * scale)))
    return cv2.resize(img_bgr, (new_w, target_height), interpolation=cv2.INTER_AREA)


def determine_bar_color(n_faces, ref_count, is_reference):
    """
    依「跟原圖比起來人臉數是變多/變少/持平」決定標題列顏色：
      灰 = 原圖本身、綠 = 比原圖多偵測到臉、紅 = 比原圖少、灰 = 持平
    """
    if is_reference:
        return (90, 90, 90)
    elif n_faces > ref_count:
        return (60, 170, 60)
    elif n_faces < ref_count:
        return (50, 50, 200)
    else:
        return (120, 120, 120)


def build_panels(label, img_bgr, faces, ref_count, panel_height, is_reference=False):
    """
    對同一次偵測結果，同時產生兩種輸出：
      1. individual_panel：原始解析度 + 畫框 + 標題列，給「個別模型圖」用
      2. montage_panel：縮放到統一高度 + 畫框 + 標題列，給橫向比較圖用
    偵測（faces）只做一次、畫框邏輯共用，避免同一張圖被處理兩次。

    回傳 (individual_panel, montage_panel, n_faces)。
    """
    n_faces = len(faces)
    box_color = (0, 200, 255)   # 統一用橘黃色畫框，跟標題列顏色分開，避免混淆
    annotated = draw_detections(img_bgr, faces, box_color=box_color)

    bar_color = determine_bar_color(n_faces, ref_count, is_reference)
    title = f"{label}  faces={n_faces}"

    individual_panel = add_title_bar(annotated, title, bar_color)
    resized = resize_to_height(annotated, panel_height)
    montage_panel = add_title_bar(resized, title, bar_color)

    return individual_panel, montage_panel, n_faces


def build_comparison_panel(label, img_bgr, faces, ref_count, panel_height,
                            is_reference=False):
    """
    向下相容用：只回傳 montage 用的面板（跟舊版行為一致）。
    新程式碼建議直接用 build_panels()，這裡保留是避免其他地方還在呼叫舊介面。
    """
    _, montage_panel, n_faces = build_panels(
        label, img_bgr, faces, ref_count, panel_height, is_reference)
    return montage_panel, n_faces


if __name__ == '__main__':
    args = parse_args()
    base = load_base_module()

    darkface_root = os.path.join(project_root, "DarkFace")
    original_dir  = os.path.join(darkface_root, "image")
    output_dir    = os.path.join(darkface_root, "detection_compare", "demo")
    individual_dir = os.path.join(output_dir, "individual")
    os.makedirs(output_dir, exist_ok=True)
    if args.output_mode in ("individual", "both"):
        os.makedirs(individual_dir, exist_ok=True)

    if not os.path.exists(original_dir):
        print(f"❌ 找不到 DarkFace/image/：{original_dir}")
        sys.exit(1)

    ours_name = next(m['name'] for m in base.METHODS if 'Ours' in m['name'])

    # ── 挑圖 ────────────────────────────────────────────────
    if args.mode == "top_gain":
        filenames = select_filenames_top_gain(darkface_root, ours_name, args.num_samples,
                                              csv_path=args.full_csv)
    elif args.mode == "random":
        filenames = select_filenames_random(original_dir, args.num_samples, args.seed)
    else:
        filenames = select_filenames_custom(args.filenames)

    if not filenames:
        print("❌ 沒有挑到任何圖片")
        sys.exit(1)

    # ── 找各方法的增強圖資料夾（只需要找一次）────────────────
    method_dirs = {'Input (original)': original_dir}
    for m in base.METHODS:
        enh_dir = base.find_enhanced_dir(darkface_root, m['key'])
        if enh_dir is None or not os.path.exists(enh_dir):
            print(f"⚠️  找不到 {m['name']} 的增強圖資料夾，這張比較圖將略過此欄")
        method_dirs[m['name']] = enh_dir

    # ── 建立偵測器（demo 只跑少數幾張，用完整精度即可）────────
    import torch
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔥 使用裝置: {device}")
    detector = base.build_dsfd_detector(device)

    print(f"\n{'='*57}")
    print(f"🎬 開始產生 {len(filenames)} 張 demo 比較圖")
    print(f"{'='*57}")

    for fname in filenames:
        stem = os.path.splitext(fname)[0]
        print(f"\n📷 {fname}")

        panels = []
        ref_count = None   # 原圖的偵測數，作為判斷「多/少」的基準

        # 先處理原圖，取得 ref_count
        orig_path = find_image_variant(original_dir, stem)
        if orig_path is None:
            print(f"   ❌ 在原圖資料夾找不到 {stem}.*，略過這張")
            continue

        orig_img = cv2.imread(orig_path)
        if orig_img is None:
            print(f"   ❌ 原圖讀取失敗：{orig_path}")
            continue

        orig_faces = base.detect_faces_dsfd(detector, orig_img)
        individual_panel, montage_panel, ref_count = build_panels(
            "Input (original)", orig_img, orig_faces,
            ref_count=0, panel_height=args.panel_height, is_reference=True)

        if args.output_mode in ("montage", "both"):
            panels.append(montage_panel)

        if args.output_mode in ("individual", "both"):
            ind_name = f"{stem}__{safe_filename_component('Input (original)')}.jpg"
            cv2.imwrite(os.path.join(individual_dir, ind_name), individual_panel)

        print(f"   Input (original): faces={ref_count}")

        # 各增強方法
        for m in base.METHODS:
            label = m['name']
            enh_dir = method_dirs.get(label)
            if enh_dir is None:
                continue

            img_path = find_image_variant(enh_dir, stem)
            if img_path is None:
                print(f"   ⚠️  {label}：找不到對應圖片（{stem}.*），略過此欄")
                continue

            img = cv2.imread(img_path)
            if img is None:
                print(f"   ⚠️  {label}：圖片讀取失敗（{img_path}），略過此欄")
                continue

            faces = base.detect_faces_dsfd(detector, img)
            individual_panel, montage_panel, n_faces = build_panels(
                label, img, faces, ref_count=ref_count,
                panel_height=args.panel_height, is_reference=False)

            if args.output_mode in ("montage", "both"):
                panels.append(montage_panel)

            if args.output_mode in ("individual", "both"):
                ind_name = f"{stem}__{safe_filename_component(label)}.jpg"
                cv2.imwrite(os.path.join(individual_dir, ind_name), individual_panel)

            print(f"   {label}: faces={n_faces}")

        if args.output_mode in ("montage", "both"):
            if len(panels) <= 1:
                print(f"   ⚠️  只找到原圖、沒有任何增強方法的對應圖片，略過輸出這張比較圖")
            else:
                montage = cv2.hconcat(panels)
                out_path = os.path.join(output_dir, f"{stem}_compare.jpg")
                cv2.imwrite(out_path, montage)
                print(f"   💾 比較圖已存 → {out_path}")

        if args.output_mode in ("individual", "both"):
            print(f"   💾 個別模型圖已存 → {individual_dir} (檔名前綴 {stem}__*)")

    print(f"\n{'='*57}")
    print(f"🎉 完成！")
    if args.output_mode in ("montage", "both"):
        print(f"   橫向比較圖 → {output_dir}")
    if args.output_mode in ("individual", "both"):
        print(f"   個別模型圖 → {individual_dir}")
    print(f"{'='*57}")