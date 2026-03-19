import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

def save_comparison_curve(image_paths, labels, output_path):
    """繪製多模型對比曲線圖"""
    plt.figure(figsize=(10, 6))
    colors = ['black', 'red', 'blue', 'green', 'orange', 'purple', 'cyan']
    
    for i, path in enumerate(image_paths):
        if not os.path.exists(path): continue
        img = cv2.imread(path)
        if img is None: continue
        
        y_channel = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)[:, :, 0]
        hist = cv2.calcHist([y_channel], [0], None, [256], [0, 256])
        hist = hist / hist.sum() # 歸一化

        plt.plot(hist, color=colors[i % len(colors)], label=labels[i], lw=1.5)
        plt.fill_between(range(256), hist.flatten(), color=colors[i % len(colors)], alpha=0.05)

    plt.title(f"Comparison Curve - {os.path.basename(output_path)}", fontsize=12)
    plt.xlabel("Intensity"), plt.ylabel("Percentage")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.2)
    plt.savefig(output_path, dpi=200)
    plt.close()

def save_individual_bar(image_path, label, output_path):
    """繪製單一模型的長條圖"""
    if not os.path.exists(image_path): return
    img = cv2.imread(image_path)
    if img is None: return
    
    y_channel = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)[:, :, 0].flatten()
    
    plt.figure(figsize=(8, 4))
    # 使用 hist 函數繪製長條圖，bins=256 代表每個色階一格
    plt.hist(y_channel, bins=256, range=[0, 256], color='royalblue', alpha=0.7, rwidth=0.8)

    plt.title(f"Distribution: {label}", fontsize=11)
    plt.xlabel("Pixel Intensity")
    plt.ylabel("Pixel Count")
    plt.xlim([0, 256])
    plt.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()

if __name__ == "__main__":
    # 🎯 配置與你 PPT 表格對齊的路徑
    config = [
        {"path": "data/test_data", "label": "Original"},
        {"path": "data/result_fine_tune/Epoch121", "label": "Ours"},
        {"path": "data/result_wo_HE/Epoch200", "label": "w/o HE"},
        {"path": "data/result_wo_Fidelity/Epoch165", "label": "w/o Fidelity"},
        {"path": "data/result_Unet_DSC/Epoch200", "label": "Unet_DSC"},
        {"path": "data/result_Unet_Vanilla/Epoch200", "label": "Unet_Vanilla_DCE"},
        {"path": "data/result_Vanilla_full/Epoch165", "label": "Vanilla_full"}
    ]

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    test_data_dir = os.path.join(project_root, "data", "test_data")
    output_root = os.path.join(project_root, "data", "histogram_analysis_report")
    
    # 掃描檔案
    valid_exts = ('.png', '.jpg', '.jpeg')
    all_files = [f for f in os.listdir(test_data_dir) if f.lower().endswith(valid_exts)]
    
    print(f"🚀 開始分析 {len(all_files)} 張圖片...")

    for filename in all_files:
        # 為每張圖片建立子資料夾，讓結果不混亂
        img_id = os.path.splitext(filename)[0]
        img_report_dir = os.path.join(output_root, f"Analysis_{img_id}")
        os.makedirs(img_report_dir, exist_ok=True)
        
        # 1. 產生曲線對比圖 (所有模型一起看)
        all_paths = [os.path.join(project_root, c["path"], filename) for c in config]
        curve_labels = [c["label"] for c in config]
        save_comparison_curve(all_paths, curve_labels, os.path.join(img_report_dir, "00_Comparison_Curve.png"))
        
        # 2. 產生各模型的獨立長條圖 (跳過 Original)
        for i in range(1, len(config)):
            model_path = os.path.join(project_root, config[i]["path"], filename)
            
            # 💡 關鍵修正：將 label 中的 "/" 替換成 "_" 避免變成資料夾路徑
            safe_label = config[i]['label'].replace('/', '_') 
            
            save_bar_path = os.path.join(img_report_dir, f"Bar_{safe_label}.png")
            
            save_individual_bar(model_path, config[i]["label"], save_bar_path)
        
        print(f"✅ 完成圖片分析: {filename}")

    print(f"🎉 報告已產出至: {output_root}")