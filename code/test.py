import torch
import torchvision
import os
import sys
import numpy as np
from PIL import Image
import glob
import time

# 路徑設定
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(script_dir)
import model 

def inference_for_epoch(epoch, device, project_root):
    # 路徑準備
    snapshot_name = f"Epoch{epoch}.pth"
    snapshot_path = os.path.join(project_root, "snapshots", snapshot_name)
    save_folder = os.path.join(project_root, "data", "result", f"Epoch{epoch}")
    
    if not os.path.exists(snapshot_path):
        print(f"⚠️ 跳過 Epoch {epoch}: 找不到 {snapshot_name}")
        return False

    os.makedirs(save_folder, exist_ok=True)
    
    # 載入模型 (O-Net)
    scale_factor = 1.0
    DCE_net = model.enhance_net_nosci(scale_factor).to(device)
    
    # 載入權重
    try:
        DCE_net.load_state_dict(torch.load(snapshot_path, map_location=device))
    except RuntimeError as e:
        print(f"❌ 權重載入失敗 (架構不匹配?): {e}")
        return False

    DCE_net.eval()
    
    # 讀取測試圖
    test_dir = os.path.join(project_root, 'data', 'test_data')
    img_list = glob.glob(os.path.join(test_dir, '*.*'))
    img_list = [f for f in img_list if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
    
    print(f"🔄 Processing Epoch {epoch} ({len(img_list)} images)...")

    with torch.no_grad():
        for image_path in img_list:
            # 讀取與前處理
            data_lowlight = Image.open(image_path).convert('RGB')
            data_lowlight = (np.asarray(data_lowlight)/255.0)
            data_lowlight = torch.from_numpy(data_lowlight).float()
            data_lowlight = data_lowlight.permute(2,0,1)
            data_lowlight = data_lowlight.to(device).unsqueeze(0)

            # ✅ 修正處：通用寫法，不管回傳幾個值，只拿第 1 個 (圖片)
            output = DCE_net(data_lowlight)
            if isinstance(output, (list, tuple)):
                enhanced_image = output[0]
            else:
                enhanced_image = output
            
            # 存檔
            filename = os.path.basename(image_path)
            result_path = os.path.join(save_folder, filename)
            torchvision.utils.save_image(enhanced_image, result_path)
            
    print(f"✅ Epoch {epoch} Done.")
    return True

if __name__ == '__main__':
    # --- 設定區 ---
    start_epoch = 5
    end_epoch = 200
    step = 5
    
    os.environ['CUDA_VISIBLE_DEVICES']='0'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    project_root = os.path.dirname(script_dir)
    print(f"🚀 Start Testing: Epoch {start_epoch} ~ {end_epoch}")

    for epoch in range(start_epoch, end_epoch + 1, step):
        inference_for_epoch(epoch, device, project_root)