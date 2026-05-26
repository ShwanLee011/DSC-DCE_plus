from math import log10, sqrt
import cv2
import numpy as np
import matplotlib.pyplot as plt

def PSNR(original, compressed):
    # 轉成 float32 防止 uint8 相減溢位
    orig_float = original.astype(np.float32)
    comp_float = compressed.astype(np.float32)
    
    mse = np.mean((orig_float - comp_float) ** 2)
    if(mse == 0):  
        return 100
    
    max_pixel = 255.0
    psnr = 20 * log10(max_pixel / sqrt(mse))
    return psnr

def main():
    # 🎯 重新定義四個路徑
    input_path = r"D:\My_Master_Project\data\test_data\146.png"       # 低光原圖 (對照組)
    gt_path = r"D:\My_Master_Project\data\test_data_gt\146.png"       # Ground Truth (標準答案)
    compare1_path = r"D:\My_Master_Project\data\result_wo_HE\Epoch200\146.png" # w/o HE 結果
    compare2_path = r"D:\My_Master_Project\data\result_wo_Fidelity\Epoch165\146.png" # w/o Fidelity 結果

    # 讀取影像 (BGR)
    img_input = cv2.imread(input_path)
    img_gt = cv2.imread(gt_path)
    img_compare1 = cv2.imread(compare1_path)
    img_compare2 = cv2.imread(compare2_path)

    # 防呆機制
    if any(img is None for img in [img_input, img_gt, img_compare1, img_compare2]):
        print("❌ 圖片讀取失敗，請檢查四個路徑是否都正確！")
        return

    # 🎯 統一將 PSNR 比較的基準點設為 GT
    val_input = PSNR(img_gt, img_input)       # 看看原本多慘
    val_comp1 = PSNR(img_gt, img_compare1)    # 拿掉 HE 的成效
    val_comp2 = PSNR(img_gt, img_compare2)    # 拿掉 Fidelity 的成效

    print(f"✅ PSNR (Input vs GT)  : {val_input:.4f} dB")
    print(f"✅ PSNR (w/o HE)       : {val_comp1:.4f} dB")
    print(f"✅ PSNR (w/o Fidelity) : {val_comp2:.4f} dB")

    # ---------------------------------------------------------
    # 📊 視覺化 4 宮格圖表
    # ---------------------------------------------------------
    
    # 轉成 RGB 讓 matplotlib 顯示正常顏色
    img_input_rgb = cv2.cvtColor(img_input, cv2.COLOR_BGR2RGB)
    img_gt_rgb = cv2.cvtColor(img_gt, cv2.COLOR_BGR2RGB)
    img_comp1_rgb = cv2.cvtColor(img_compare1, cv2.COLOR_BGR2RGB)
    img_comp2_rgb = cv2.cvtColor(img_compare2, cv2.COLOR_BGR2RGB)

    # 開啟一個寬 20, 高 5 的畫布
    plt.figure(figsize=(20, 5))

    # 1. 低光輸入圖 (Input)
    plt.subplot(1, 4, 1)
    plt.imshow(img_input_rgb)
    plt.title(f"Input (Low Light)\nPSNR: {val_input:.2f} dB", fontsize=14)
    plt.axis('off')

    # 2. Ground Truth
    plt.subplot(1, 4, 2)
    plt.imshow(img_gt_rgb)
    plt.title("Ground Truth\n(Reference Target)", fontsize=14)
    plt.axis('off')

    # 3. w/o HE
    plt.subplot(1, 4, 3)
    plt.imshow(img_comp1_rgb)
    plt.title(f"w/o HE (Epoch 200)\nPSNR: {val_comp1:.2f} dB", fontsize=14)
    plt.axis('off')

    # 4. w/o Fidelity
    plt.subplot(1, 4, 4)
    plt.imshow(img_comp2_rgb)
    plt.title(f"w/o Fidelity (Epoch 165)\nPSNR: {val_comp2:.2f} dB", fontsize=14)
    plt.axis('off')

    # 調整排版並顯示
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()