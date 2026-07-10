"""
preprocess_fivek.py
────────────────────────────────────────────────────────────────
MIT-Adobe FiveK 預處理腳本（JPG 版本，無需 rawpy）

原始解壓縮結構：
  FiveK/
    raw/        ← 5000 張 .jpg（原始低品質圖，雖名為 raw）
    a/          ← Expert A 修圖結果 .jpg
    b/          ← Expert B
    c/          ← Expert C  ← 學術界標準 GT
    d/          ← Expert D
    e/          ← Expert E

輸出結構：
  FiveK_processed/
    input_jpg/      ← 從 raw/ 複製過來的測試集
    expertC_jpg/    ← 從 c/   複製過來的測試集 GT

測試集慣例：
  學術界通常用後 500 張（a4501.jpg ~ a5000.jpg）做測試。
  預設 --test_only 只複製這 500 張。
  加 --all 才複製全部 5000 張。

用法：
  # 只複製後 500 張測試集（推薦）
  python preprocess_fivek.py \
      --fivek_dir D:/My_Master_Project/FiveK \
      --output_dir D:/My_Master_Project/FiveK_processed

  # 全部 5000 張
  python preprocess_fivek.py \
      --fivek_dir D:/My_Master_Project/FiveK \
      --output_dir D:/My_Master_Project/FiveK_processed \
      --all

  # 指定其他 Expert（預設 C）
  python preprocess_fivek.py \
      --fivek_dir D:/My_Master_Project/FiveK \
      --output_dir D:/My_Master_Project/FiveK_processed \
      --expert C
────────────────────────────────────────────────────────────────
"""

import os
import argparse
import glob
import shutil
import re
from tqdm import tqdm


def natural_key(s):
    return [int(c) if c.isdigit() else c for c in re.split(r'([0-9]+)', s)]


def run(args):
    raw_dir    = os.path.join(args.fivek_dir, "raw")
    expert_dir = os.path.join(args.fivek_dir, args.expert.lower())

    if not os.path.exists(raw_dir):
        print(f"❌ 找不到 raw 資料夾: {raw_dir}")
        return
    if not os.path.exists(expert_dir):
        print(f"❌ 找不到 expert{args.expert.upper()} 資料夾: {expert_dir}")
        return

    out_input  = os.path.join(args.output_dir, "input_jpg")
    out_expert = os.path.join(args.output_dir, f"expert{args.expert.upper()}_jpg")
    os.makedirs(out_input,  exist_ok=True)
    os.makedirs(out_expert, exist_ok=True)

    # 收集並排序所有檔案
    exts = ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')
    raw_files = sorted(
        [f for f in glob.glob(os.path.join(raw_dir, "*"))
         if f.endswith(exts)],
        key=lambda x: natural_key(os.path.basename(x))
    )
    expert_files = sorted(
        [f for f in glob.glob(os.path.join(expert_dir, "*"))
         if f.endswith(exts)],
        key=lambda x: natural_key(os.path.basename(x))
    )

    if not raw_files:
        print(f"❌ raw/ 內找不到任何 JPG 檔案")
        return
    if not expert_files:
        print(f"❌ {args.expert.lower()}/ 內找不到任何 JPG 檔案")
        return

    print(f"📂 raw/    : {len(raw_files)} 張")
    print(f"📂 expert{args.expert.upper()}/ : {len(expert_files)} 張")

    # 測試集：後 500 張 或 全部
    if args.all:
        selected_raw    = raw_files
        selected_expert = expert_files
        print(f"🔬 全量模式：複製全部 {len(selected_raw)} 張")
    else:
        selected_raw    = raw_files[-500:]
        selected_expert = expert_files[-500:]
        print(f"🔬 測試集模式：複製後 500 張（a4501 ~ a5000）")

    # 確認兩邊數量一致
    if len(selected_raw) != len(selected_expert):
        print(f"⚠️  raw({len(selected_raw)}) 與 expert({len(selected_expert)}) 數量不一致，請確認資料集完整性")

    # 複製 raw → input_jpg
    print(f"\n[1/2] 複製 raw → input_jpg ...")
    for src in tqdm(selected_raw, unit="img"):
        dst = os.path.join(out_input, os.path.basename(src))
        if not os.path.exists(dst) or args.overwrite:
            shutil.copy2(src, dst)

    # 複製 expert → expertX_jpg
    print(f"\n[2/2] 複製 expert{args.expert.upper()} → expert{args.expert.upper()}_jpg ...")
    for src in tqdm(selected_expert, unit="img"):
        dst = os.path.join(out_expert, os.path.basename(src))
        if not os.path.exists(dst) or args.overwrite:
            shutil.copy2(src, dst)

    print(f"\n✅ 預處理完成！")
    print(f"   input_jpg      → {out_input}  ({len(selected_raw)} 張)")
    print(f"   expert{args.expert.upper()}_jpg → {out_expert}  ({len(selected_expert)} 張)")
    print(f"\n接下來執行：")
    print(f"   python test_fivek.py   （推論）")
    print(f"   python eval_fivek.py   （評估）")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--fivek_dir',  type=str, required=True,
                        help="FiveK 原始資料夾（含 raw/ a/ b/ c/ d/ e/ 子目錄）")
    parser.add_argument('--output_dir', type=str, required=True,
                        help="預處理輸出資料夾")
    parser.add_argument('--expert',     type=str, default='C',
                        choices=['A','B','C','D','E'],
                        help="使用哪位 Expert 作為 GT（預設 C）")
    parser.add_argument('--all',        action='store_true',
                        help="複製全部 5000 張（預設只複製後 500 張測試集）")
    parser.add_argument('--overwrite',  action='store_true',
                        help="重新複製已存在的檔案")
    args = parser.parse_args()
    run(args)