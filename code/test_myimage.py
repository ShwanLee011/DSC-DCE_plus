import torch
import torchvision
import os
import numpy as np
from PIL import Image
import glob
import model  # 確保是載入你的 DSE-DCE+ (model.py)

def test_indoor_images():
    # --- 1. 路徑設定 ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 指向你指定的權重檔案
    # 假設這個檔案放在 snapshots_Unet_DSC 資料夾內，請根據實際位置修改
    snapshot_path = "data/Best_Model_121.pth" 
    
    # 輸入與輸出路徑
    input_dir = "data/test_indoor"
    output_dir = "data/result_test_indoor"
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # --- 2. 載入模型 ---
    # 依照你的 model.py 初始化 DCE_net
    DCE_net = model.enhance_net_nosci().to(device)
    
    if os.path.exists(snapshot_path):
        DCE_net.load_state_dict(torch.load(snapshot_path, map_location=device))
        print(f"✅ 成功載入王牌模型: {snapshot_path}")
    else:
        print(f"❌ 找不到權重檔，請確認路徑: {snapshot_path}")
        return

    DCE_net.eval()

    # --- 3. 執行推論 ---
    img_formats = ['*.jpg', '*.png', '*.jpeg', '*.JPG', '*.PNG']
    img_list = []
    for fmt in img_formats:
        img_list.extend(glob.glob(os.path.join(input_dir, fmt)))

    if not img_list:
        print(f"⚠️ 在 {input_dir} 找不到任何圖片，請檢查路徑或副檔名。")
        return

    print(f"🚀 開始增強 {len(img_list)} 張室內實拍圖...")

    with torch.no_grad():
        for image_path in img_list:
            # 讀取圖片
            img_name = os.path.basename(image_path)
            data_lowlight = Image.open(image_path).convert('RGB')
            
            # 前處理 (Normalize)
            data_lowlight = (np.asarray(data_lowlight) / 255.0)
            data_lowlight = torch.from_numpy(data_lowlight).float()
            data_lowlight = data_lowlight.permute(2, 0, 1).to(device).unsqueeze(0)

            # 推論 (DSE-DCE+ 會回傳 enhanced_image, A, A_inv)
            enhanced_image, _, _ = DCE_net(data_lowlight)

            # 儲存結果
            save_path = os.path.join(output_dir, img_name)
            torchvision.utils.save_image(enhanced_image, save_path)
            print(f"  ↪ 已完成: {img_name}")

    print(f"\n✨ 任務完成！請到 {output_dir} 查看效果。")

if __name__ == "__main__":
    test_indoor_images()