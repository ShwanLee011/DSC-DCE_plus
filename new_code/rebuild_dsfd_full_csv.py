"""
rebuild_dsfd_full_csv.py
────────────────────────────────────────────────────────────────
修復 detect_darkface_dsfd.py 產生的 DETECTION_COMPARE_DSFD_FULL.csv。

發現的問題：
  DarkFace 原圖副檔名是 .png（例如 1.png），但各增強方法輸出時
  一律強制存成 .jpg（test_darkface.py / test_darkface_baselines.py
  裡都是 `out_name = os.path.splitext(img_name)[0] + '.jpg'`）。
  detect_darkface_dsfd.py 組合 FULL.csv 時，是拿原圖的完整檔名
  （含副檔名，如 '1.png'）去查每個方法的偵測數字典，但字典的 key
  其實是 '1.jpg'——完全對不上，導致查詢一律回傳預設值 0。
  結果：FULL.csv 裡四個增強方法的欄位全部是 0（6000 列，0 個非零），
  但 DETECTION_COMPARE_DSFD.csv 的總表數字是對的（因為總數是在掃
  資料夾時直接累加，不靠檔名比對，不受這個 bug 影響）。

這支腳本怎麼修：
  不需要重新跑 6000 張的 DSFD 推論。每個方法在跑批次偵測時，
  detect_darkface_dsfd.py 都已經把「該方法自己認的檔名」對應的
  偵測數存進 checkpoint 檔（output_root/_checkpoint_<method>.csv），
  這份 checkpoint 本身是正確的，只是最後拼接 FULL.csv 那步比對邏輯
  有誤。這支腳本直接讀取所有 checkpoint 檔，改用「去掉副檔名的
  檔名主體（stem，例如 '1'）」做比對，重新產生一份正確的 FULL.csv。

用法：
  python new_code/rebuild_dsfd_full_csv.py
    → 預設輸出到 DETECTION_COMPARE_DSFD_FULL_repaired.csv，
      不會動到原本的檔案，方便你先核對修復結果正不正確。

  python new_code/rebuild_dsfd_full_csv.py --overwrite
    → 確認修復結果沒問題後，加這個參數直接覆蓋原本的
      DETECTION_COMPARE_DSFD_FULL.csv（會先備份成 .bak）。
────────────────────────────────────────────────────────────────
"""

import os
import sys
import shutil
import argparse
import importlib.util
import pandas as pd

script_dir   = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)


def load_base_module():
    """動態載入 detect_darkface_dsfd.py，重用 get_checkpoint_path / METHODS"""
    base_path = os.path.join(script_dir, "detect_darkface_dsfd.py")
    if not os.path.exists(base_path):
        print(f"❌ 找不到 detect_darkface_dsfd.py，預期路徑：{base_path}")
        sys.exit(1)
    spec = importlib.util.spec_from_file_location(
        "detect_darkface_dsfd_base", base_path)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    return base


def parse_args():
    parser = argparse.ArgumentParser(
        description="Rebuild DETECTION_COMPARE_DSFD_FULL.csv using stem-based filename matching."
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="確認修復結果無誤後，直接覆蓋原本的 FULL.csv（會先備份成 .bak）"
    )
    return parser.parse_args()


def stem(filename):
    """去掉副檔名的檔名主體，例如 '1.png' -> '1'，'1.jpg' -> '1'"""
    return os.path.splitext(filename)[0]


def load_checkpoint_as_stem_dict(ckpt_path, label):
    """讀取 checkpoint，回傳 {stem: n_faces} 字典"""
    if not os.path.exists(ckpt_path):
        print(f"   ⚠️  找不到 {label} 的 checkpoint：{ckpt_path}")
        print(f"      這個方法可能還沒跑完整批次，該欄會全部留空")
        return {}
    df = pd.read_csv(ckpt_path)
    return {stem(fname): int(n) for fname, n in zip(df['filename'], df['n_faces'])}


if __name__ == '__main__':
    args = parse_args()
    base = load_base_module()

    darkface_root = os.path.join(project_root, "DarkFace")
    output_root   = os.path.join(darkface_root, "detection_compare")

    old_csv_path = os.path.join(output_root, "DETECTION_COMPARE_DSFD_FULL.csv")
    if not os.path.exists(old_csv_path):
        print(f"❌ 找不到原本的 FULL.csv：{old_csv_path}")
        sys.exit(1)

    old_df = pd.read_csv(old_csv_path)
    print(f"📂 讀到原本的 FULL.csv，共 {len(old_df)} 列")

    # ── 讀取 Original 的 checkpoint，作為 stem 對照的基準 ─────────
    orig_ckpt_path = base.get_checkpoint_path(output_root, "Original")
    orig_stem_map = load_checkpoint_as_stem_dict(orig_ckpt_path, "Original")
    print(f"   Original checkpoint：{len(orig_stem_map)} 筆")

    if not orig_stem_map:
        print("❌ 讀不到 Original 的 checkpoint，無法重建，請確認路徑")
        sys.exit(1)

    # 用 stem 排序，確保輸出順序穩定、跟原本檔名風格一致
    sorted_stems = sorted(orig_stem_map.keys(), key=lambda s: base.natural_key(s))

    # 保留原本 FULL.csv 的 filename 欄位風格（例如帶 .png），
    # 從舊表格建立 stem -> 原始檔名 的對照
    stem_to_orig_filename = {stem(f): f for f in old_df['filename']}

    new_data = {
        'filename': [stem_to_orig_filename.get(s, f"{s}.png") for s in sorted_stems],
        'original': [orig_stem_map[s] for s in sorted_stems],
    }

    # ── 各方法：讀 checkpoint，用 stem 對照 ────────────────────
    repair_summary = []
    for m in base.METHODS:
        label = m['name']
        ckpt_path = base.get_checkpoint_path(output_root, label)
        method_stem_map = load_checkpoint_as_stem_dict(ckpt_path, label)

        old_nonzero = (old_df[label] != 0).sum() if label in old_df.columns else 'N/A'

        values = [method_stem_map.get(s, 0) for s in sorted_stems]
        new_data[label] = values
        new_nonzero = sum(1 for v in values if v != 0)
        new_total = sum(values)

        repair_summary.append({
            'Method': label,
            'checkpoint_筆數': len(method_stem_map),
            '舊_FULL.csv_非零列數': old_nonzero,
            '修復後_非零列數': new_nonzero,
            '修復後_總數': new_total,
        })

    new_df = pd.DataFrame(new_data)

    # ── 印出修復前後對照，方便你確認修復有沒有真的生效 ─────────
    print(f"\n{'='*70}")
    print("📊 修復前後對照")
    print(f"{'='*70}")
    print(pd.DataFrame(repair_summary).to_string(index=False))

    print(f"\n💡 檢查重點：")
    print(f"   1. 「修復後_非零列數」應該要遠大於「舊_FULL.csv_非零列數」（後者原本應該是 0）")
    print(f"   2. 「修復後_總數」應該要跟 DETECTION_COMPARE_DSFD.csv 裡的 Total_Faces 一致")
    print(f"      （如果不一致，可能是某些方法還沒跑完整批次，或 checkpoint 有缺漏）")

    # ── 輸出 ──────────────────────────────────────────────────
    if args.overwrite:
        backup_path = old_csv_path + ".bak"
        shutil.copy2(old_csv_path, backup_path)
        print(f"\n💾 已備份原檔 → {backup_path}")
        new_df.to_csv(old_csv_path, index=False)
        print(f"✅ 已覆蓋修復 → {old_csv_path}")
    else:
        repaired_path = os.path.join(output_root, "DETECTION_COMPARE_DSFD_FULL_repaired.csv")
        new_df.to_csv(repaired_path, index=False)
        print(f"\n✅ 已輸出修復後的檔案（未覆蓋原檔）→ {repaired_path}")
        print(f"   確認數字合理後，可以重跑本腳本並加上 --overwrite 覆蓋原檔，")
        print(f"   或手動把這份改名蓋掉 DETECTION_COMPARE_DSFD_FULL.csv")
