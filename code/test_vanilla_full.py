import torch
import torchvision
import os
import sys
import numpy as np
from PIL import Image
import glob
import time

# 確保抓到 model_vanilla
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(script_dir)
import model_vanilla as model 

def inference_for_epoch(epoch, device, project_root):
    # --- 路徑設定 ---
    snapshot_name = f"Epoch{epoch}.pth"
    # 指向你剛才在 train.py 設定的資料夾
    snapshot_path = os.path.join(project_root, "snapshots_Vanilla_full", snapshot_name)
    save_folder = os.path.join(project_root, "data", "result_Vanilla_full", f"Epoch{epoch}")
    
    if not os.path.exists(snapshot_path):
        # 因為 step 5 的關係，找不到是正常的，直接跳過
        return False

    os.makedirs(save_folder, exist_ok=True)
    
    # --- 載入模型 ---
    scale_factor = 1.0
    DCE_net = model.enhance_net_nosci(scale_factor).to(device)
    
    # 載入權重 (使用 weights_only=True 是新版 PyTorch 的推薦做法)
    try:
        DCE_net.load_state_dict(torch.load(snapshot_path, map_location=device))
    except Exception as e:
        print(f"❌ Epoch {epoch} 權重載入失敗: {e}")
        return False

    DCE_net.eval()
    
    # --- 讀取測試圖 ---
    test_dir = os.path.join(project_root, 'data', 'test_data')
    img_list = glob.glob(os.path.join(test_dir, '*.*'))
    img_list = [f for f in img_list if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    print(f"🔄 Processing Vanilla Epoch {epoch}...")

    with torch.no_grad():
        for image_path in img_list:
            # 前處理
            data_lowlight = Image.open(image_path).convert('RGB')
            data_lowlight = (np.asarray(data_lowlight)/255.0)
            data_lowlight = torch.from_numpy(data_lowlight).float()
            data_lowlight = data_lowlight.permute(2,0,1).to(device).unsqueeze(0)

            # 推論 (Vanilla 回傳 3 個值，我們只拿第 1 個影像)
            output = DCE_net(data_lowlight)
            if isinstance(output, (list, tuple)):
                enhanced_image = output[0]
            else:
                enhanced_image = output
            
            # 存檔
            filename = os.path.basename(image_path)
            result_path = os.path.join(save_folder, filename)
            torchvision.utils.save_image(enhanced_image, result_path)
            
    return True

if __name__ == '__main__':
    # --- 設定區 ---
    start_epoch = 5
    end_epoch = 200 # 配合你剛才 train 的設定
    step = 5
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    project_root = os.path.dirname(script_dir)
    
    print(f"🚀 Start Testing Vanilla Model: Epoch {start_epoch} ~ {end_epoch}")

    for epoch in range(start_epoch, end_epoch + 1, step):
        success = inference_for_epoch(epoch, device, project_root)
        if success:
            print(f"✅ Epoch {epoch} Done.")