"""
test_myphoto_folder.py
────────────────────────────────────────────────────────────────
自動掃描指定資料夾內的所有自拍照片，計算像素相對亮度與 EXIF 環境照度 (Lux)。
最終自動匯出成一份完整的亮度總表。
────────────────────────────────────────────────────────────────
"""

import os
import math
import glob
import numpy as np
from PIL import Image, ExifTags
import pandas as pd

def ask(prompt, allow_empty=False):
    while True:
        val = input(prompt).strip().replace('"', '').replace("'", "")
        if val or allow_empty:
            return val
        print("  ⚠️  不能空白，請重新輸入。")

def get_exif_data(img):
    """ 安全抓取 EXIF 資訊 """
    try:
        exif_data = img._getexif()
        if not exif_data:
            return None
        return {ExifTags.TAGS[k]: v for k, v in exif_data.items() if k in ExifTags.TAGS}
    except Exception:
        return None

if __name__ == "__main__":
    print("=" * 60)
    print("📸 自拍照片亮度與真實環境照度 (Lux) 批次分析系統")
    print("=" * 60)

    # 1. 輸入路徑確認
    folder_path = ask("👉 請輸入你的自拍照片資料夾路徑 (例如 Myphoto): ")
    
    if not os.path.exists(folder_path):
        print(f"❌ 找不到該路徑: {folder_path}")
        exit(1)

    # 支援 JPG, JPEG, PNG
    extensions = ('*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG')
    img_list = []
    for ext in extensions:
        img_list.extend(glob.glob(os.path.join(folder_path, ext)))
    
    img_list = sorted(list(set(img_list)))

    if not img_list:
        print(f"❌ 在 {folder_path} 內找不到任何支援的圖片檔案。")
        exit(1)

    print(f"🚀 找到 {len(img_list)} 張照片，開始分析...\n")

    report_list = []

    # 2. 巡航掃描
    for i, img_path in enumerate(img_list):
        filename = os.path.basename(img_path)
        print(f" ⏳ [{i+1}/{len(img_list)}] 正在處理: {filename} ...")

        try:
            img = Image.open(img_path)
            
            # A. 計算相對像素亮度
            grayscale_img = img.convert('L')
            pixel_brightness = float(np.mean(np.array(grayscale_img)))

            # B. 讀取 EXIF 計算 Lux
            exif = get_exif_data(img)
            
            f_number = "N/A"
            shutter = "N/A"
            iso = "N/A"
            ev100 = "N/A"
            lux_estimate = "N/A"

            if exif:
                try:
                    f_number = float(exif.get('FNumber'))
                    shutter = float(exif.get('ExposureTime'))
                    iso = float(exif.get('ISOSpeedRatings'))

                    # 計算 EV100 與 Lux
                    ev = math.log2((f_number ** 2) / shutter)
                    ev100_val = ev - math.log2(iso / 100.0)
                    lux_val = 2.5 * (2 ** ev100_val)

                    ev100 = round(ev100_val, 2)
                    lux_estimate = round(lux_val, 2)
                except (TypeError, ZeroDivisionError, ValueError):
                    # EXIF 欄位不完整或格式異常
                    pass

            report_list.append({
                "照片名稱": filename,
                "平均相對亮度 (0-255)": round(pixel_brightness, 2),
                "光圈 (f/*)": f_number,
                "快門 (秒)": shutter,
                "ISO": iso,
                "曝光值 (EV100)": ev100,
                "預估環境照度 (Lux)": lux_estimate
            })

        except Exception as e:
            print(f"  ⚠️  該圖片毀損或無法讀取: {filename} | 錯誤: {e}")

    # 3. 匯出報表
    if report_list:
        df = pd.DataFrame(report_list)
        output_csv = os.path.join(folder_path, "PHOTO_BRIGHTNESS_REPORT.csv")
        df.to_csv(output_csv, index=False, encoding='utf-8-sig') # utf-8-sig 防止 Excel 開啟中文亂碼
        
        print("\n" + "=" * 60)
        print("🏆 批次分析完成！")
        print(f"💾 總戰報已存入: {output_csv}")
        print("=" * 60)
        print(df[['照片名稱', '平均相對亮度 (0-255)', '預估環境照度 (Lux)']].to_string(index=False))