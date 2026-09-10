"""
test_dce_lol1.py
────────────────────────────────────────────────────────────────
Baseline 模型 (Zero-DCE & Zero-DCE++) 專屬推論腳本 - LOLv1 專用版。

🚀 [差異] 測試集指向 LOLv1 (通常為 eval15/low)。
🚀 [差異] 輸出資料夾加上 _LOLv1 標籤，避免覆蓋 LOL-v2 數據。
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
    spec = importlib.util.spec_from_file_location("external_model", model_py_path)
    ext_model = importlib.util.module_from_spec(spec)
    sys.modules["external_model"] = ext_model
    spec.loader.exec_module(ext_model)
    return ext_model

@torch.no_grad()
def run_baseline_inference_lol1(baseline_name, project_root, test_dir, device):
    baseline_dir = os.path.join(project_root, baseline_name)
    model_py_path = os.path.join(baseline_dir, "model.py")
    weights_path = os.path.join(baseline_dir, "Epoch99.pth")

    if not os.path.exists(model_py_path) or not os.path.exists(weights_path):
        print(f"⚠️ 跳過 {baseline_name}：找不到 model.py 或 Epoch99.pth")
        return

    print(f"\n{'='*50}")
    print(f"🚀 啟動 Baseline 推論 (LOLv1): {baseline_name}")
    print(f"{'='*50}")

    ext_model = load_model_dynamically(model_py_path)
    
    if hasattr(ext_model, 'enhance_net_nopool'):
        try:
            net = ext_model.enhance_net_nopool(scale_factor=1).to(device)
            print("   🔍 偵測到網路：enhance_net_nopool (DCE++ 格式)")
        except TypeError:
            net = ext_model.enhance_net_nopool().to(device)
            print("   🔍 偵測到網路：enhance_net_nopool (原版 DCE 格式)")
    elif hasattr(ext_model, 'enhance_net_nosci'):
        net = ext_model.enhance_net_nosci().to(device)
        print("   🔍 偵測到網路：enhance_net_nosci")
    else:
        print(f"❌ 錯誤：在 {baseline_name} 中找不到已知的模型類別！")
        return
    
    net.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    net.eval()
    print(f"✅ 成功載入 {baseline_name} 權重 (Epoch99)")

    # 🎯 輸出資料夾加上 _LOLv1 標籤
    output_dir = os.path.join(project_root, f"result_baseline_{baseline_name}_LOLv1", "Epoch99")
    os.makedirs(output_dir, exist_ok=True)

    img_list = sorted(glob.glob(os.path.join(test_dir, "*.*")))
    img_list = [f for f in img_list if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    if not img_list:
        print(f"❌ 找不到測試圖片，請確認 LOLv1 路徑: {test_dir}")
        return

    print(f"   開始處理 {len(img_list)} 張圖片...")
    
    for img_path in img_list:
        img_name = os.path.basename(img_path)
        t = torch.from_numpy(
            np.asarray(Image.open(img_path).convert('RGB')) / 255.0
        ).float().permute(2, 0, 1).unsqueeze(0).to(device)

        outputs = net(t)
        
        if isinstance(outputs, (list, tuple)):
            if baseline_name == "DCE":
                enhanced = outputs[1]
            elif baseline_name == "DCE2plus":
                enhanced = outputs[0]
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
    
    # 💡 請根據你的實際資料夾結構修改 LOLv1 的 low 圖片路徑
    test_dir = os.path.join(project_root, "data", "test_data")
    
    print(f"🔥 Device: {device}")
    print(f"📂 LOLv1 測試集路徑: {test_dir}")

    run_baseline_inference_lol1("DCE", project_root, test_dir, device)
    run_baseline_inference_lol1("DCE2plus", project_root, test_dir, device)