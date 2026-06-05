"""
test_dce_lol2.py
────────────────────────────────────────────────────────────────
Baseline 模型 (Zero-DCE & Zero-DCE++) 專屬推論腳本 - LOLv2 專用版。

🚀 [升級] 雙引擎自動巡航：自動依序跑完 Real_captured 與 Synthetic 兩個子集！
🚀 [差異] 輸出資料夾加上 _LOLv2_Real 與 _LOLv2_Syn 標籤，完美隔離。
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
def run_baseline_inference_lol2(baseline_name, project_root, test_dir, dataset_name, device):
    baseline_dir = os.path.join(project_root, baseline_name)
    model_py_path = os.path.join(baseline_dir, "model.py")
    weights_path = os.path.join(baseline_dir, "Epoch99.pth")

    if not os.path.exists(model_py_path) or not os.path.exists(weights_path):
        print(f"⚠️ 跳過 {baseline_name}：找不到 model.py 或 Epoch99.pth")
        return

    print(f"\n{'─'*50}")
    print(f"⚡ 啟動 Baseline 推論: {baseline_name} ({dataset_name})")
    print(f"{'─'*50}")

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

    # 🎯 輸出資料夾加上 _LOLv2_Real 或 _LOLv2_Syn 標籤
    output_dir = os.path.join(project_root, f"result_baseline_{baseline_name}_LOLv2_{dataset_name}", "Epoch99")
    os.makedirs(output_dir, exist_ok=True)

    img_list = sorted(glob.glob(os.path.join(test_dir, "*.*")))
    img_list = [f for f in img_list if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    if not img_list:
        print(f"❌ 找不到測試圖片，請確認路徑: {test_dir}")
        return

    print(f"   開始處理 {len(img_list)} 張圖片...")
    
    for img_path in img_list:
        img_name = os.path.basename(img_path)
        t = torch.from_numpy(
            np.asarray(Image.open(img_path).convert('RGB')) / 255.0
        ).float().permute(2, 0, 1).unsqueeze(0).to(device)

        outputs = net(t)
        
        if isinstance(outputs, (list, tuple)):
            if len(outputs) == 3:
                enhanced = outputs[1]
            else:
                enhanced = outputs[0]
        else:
            enhanced = outputs
            
        enhanced = torch.clamp(enhanced, 0, 1)
        out_name = os.path.splitext(img_name)[0] + '.png'
        torchvision.utils.save_image(enhanced, os.path.join(output_dir, out_name))
        
    print(f"🎉 {baseline_name} ({dataset_name}) 推論完成！結果已存入: {output_dir}")

if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔥 Device: {device}")
    
    # 💡 LOLv2 雙測試集路徑 (Real & Syn)
    test_datasets = {
        "Real": os.path.join(project_root, "LOLv2", "Real_captured", "Test", "Low"),
        "Syn":  os.path.join(project_root, "LOLv2", "Synthetic", "Test", "Low")
    }

    for ds_name, test_dir in test_datasets.items():
        print(f"\n" + "="*60)
        print(f"🚀 開始進行【{ds_name}】測試集推論")
        print(f"📂 路徑: {test_dir}")
        print("="*60)
        
        if not os.path.exists(test_dir):
            print(f"❌ 找不到 {ds_name} 路徑，跳過。")
            continue

        run_baseline_inference_lol2("DCE", project_root, test_dir, ds_name, device)
        run_baseline_inference_lol2("DCE2plus", project_root, test_dir, ds_name, device)