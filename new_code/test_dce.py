"""
test_dce.py
────────────────────────────────────────────────────────────────
Baseline 模型 (Zero-DCE & Zero-DCE++) 專屬推論腳本。

🚀 [升級] 智慧參數辨識：自動偵測對手是否需要 scale_factor (DCE++ 專屬)。
🚀 [升級] 安全載入：加入 weights_only=True 消除 PyTorch 安全性警告。
────────────────────────────────────────────────────────────────
"""

import torch
import torchvision
import os
import sys
import numpy as np
from PIL import Image
import glob
import importlib.util

def load_model_dynamically(model_py_path):
    """ 🛡️ 動態載入法：安全讀取外部資料夾的 model.py，不污染當前環境 """
    spec = importlib.util.spec_from_file_location("external_model", model_py_path)
    ext_model = importlib.util.module_from_spec(spec)
    sys.modules["external_model"] = ext_model
    spec.loader.exec_module(ext_model)
    return ext_model

@torch.no_grad()
def run_baseline_inference(baseline_name, project_root, test_dir, device):
    baseline_dir = os.path.join(project_root, baseline_name)
    model_py_path = os.path.join(baseline_dir, "model.py")
    weights_path = os.path.join(baseline_dir, "Epoch99.pth")

    if not os.path.exists(model_py_path) or not os.path.exists(weights_path):
        print(f"⚠️ 跳過 {baseline_name}：找不到 model.py 或 Epoch99.pth")
        return

    print(f"\n{'='*50}")
    print(f"🚀 啟動 Baseline 推論: {baseline_name}")
    print(f"{'='*50}")

    # 1. 動態載入對手的 model.py
    ext_model = load_model_dynamically(model_py_path)
    
    # 🎯 智慧類別與參數辨識
    if hasattr(ext_model, 'enhance_net_nopool'):
        try:
            # 先嘗試 DCE++ 的寫法 (需要 scale_factor，推論時設為 1 保持原解析度)
            net = ext_model.enhance_net_nopool(scale_factor=1).to(device)
            print("   🔍 偵測到網路：enhance_net_nopool (DCE++ 格式，已自動帶入 scale_factor=1)")
        except TypeError:
            # 如果報錯，代表是原版 DCE，退回無參數寫法
            net = ext_model.enhance_net_nopool().to(device)
            print("   🔍 偵測到網路：enhance_net_nopool (原版 DCE 格式)")
    elif hasattr(ext_model, 'enhance_net_nosci'):
        net = ext_model.enhance_net_nosci().to(device)
        print("   🔍 偵測到網路：enhance_net_nosci")
    else:
        print(f"❌ 錯誤：在 {baseline_name} 中找不到已知的模型類別！")
        return
    
    # 2. 載入權重 (加入 weights_only=True 消除 PyTorch 紅字警告)
    net.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    net.eval()
    print(f"✅ 成功載入 {baseline_name} 權重 (Epoch99)")

    # 3. 準備輸出資料夾
    output_dir = os.path.join(project_root, f"result_baseline_{baseline_name}", "Epoch99")
    os.makedirs(output_dir, exist_ok=True)

    # 4. 讀取測試圖片
    img_list = sorted(glob.glob(os.path.join(test_dir, "*.*")))
    img_list = [f for f in img_list if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    if not img_list:
        print(f"❌ 找不到測試圖片，請確認路徑: {test_dir}")
        return

    print(f"   開始處理 {len(img_list)} 張圖片...")
    
    # 5. 推論迴圈
    for img_path in img_list:
        img_name = os.path.basename(img_path)
        t = torch.from_numpy(
            np.asarray(Image.open(img_path).convert('RGB')) / 255.0
        ).float().permute(2, 0, 1).unsqueeze(0).to(device)

        outputs = net(t)
        
        # 🎯 智慧輸出攔截：自動適應 DCE (回傳3個) 與 DCE++ (回傳2個)
        if isinstance(outputs, (list, tuple)):
            if len(outputs) == 3:
                enhanced = outputs[1]  # 原版 DCE 取中間的最終成品
            else:
                enhanced = outputs[0]  # DCE++ 取第一個成品
        else:
            enhanced = outputs
            
        enhanced = torch.clamp(enhanced, 0, 1)

        out_name = os.path.splitext(img_name)[0] + '.png'
        torchvision.utils.save_image(enhanced, os.path.join(output_dir, out_name))
        
    print(f"🎉 {baseline_name} 推論完成！結果已存入: {output_dir}")

if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 🎯 目標鎖定：LOL-v2 (Real_captured)
    test_dir = os.path.join(project_root, "LOLv2", "Real_captured", "Test", "Low")
    
    print(f"🔥 Device: {device}")
    print(f"📂 測試集路徑: {test_dir}")

    # 執行對手推論
    run_baseline_inference("DCE", project_root, test_dir, device)
    run_baseline_inference("DCE2plus", project_root, test_dir, device)