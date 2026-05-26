import torch
import torchvision
import os
import numpy as np
from PIL import Image
import glob
import model  # 確保載入的是你的 DSE-DCE+ 架構

def process_lolv2(dataset_type, device, DCE_net, project_root):
    # 🎯 偵察點：印出完整路徑
    input_dir = os.path.join(project_root, "data", f"test_lolv2_{dataset_type}")
    print(f"🔍 偵錯模式：我正在這個路徑找圖 -> {os.path.abspath(input_dir)}")
    
    if not os.path.exists(input_dir):
        print(f"❌ 警告：資料夾不存在！")
    
    output_dir = os.path.join(project_root, "data", f"result_lolv2_{dataset_type}")
    
    os.makedirs(output_dir, exist_ok=True)
    img_list = glob.glob(os.path.join(input_dir, "*.*"))
    img_list = [f for f in img_list if f.lower().endswith(('.png', '.jpg'))]
    
    print(f"🔄 正在處理 LOLv2 [{dataset_type.upper()}] 資料集 (共 {len(img_list)} 張)...")

    with torch.no_grad():
        for image_path in img_list:
            img_name = os.path.basename(image_path)
            data_lowlight = Image.open(image_path).convert('RGB')
            data_lowlight = (np.asarray(data_lowlight) / 255.0)
            data_lowlight = torch.from_numpy(data_lowlight).float().permute(2, 0, 1).to(device).unsqueeze(0)

            # 推論
            enhanced_image, _, _ = DCE_net(data_lowlight)

            # 存檔
            save_path = os.path.join(output_dir, img_name)
            torchvision.utils.save_image(enhanced_image, save_path)
            
    print(f"✅ [{dataset_type.upper()}] 處理完成！已存入: {output_dir}")

if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 🎯 你的王牌權重路徑 (請確認檔名是否完全一致)
    snapshot_path = os.path.join(project_root, "data", "D:\My_Master_Project\Wo_L2_0429")
    
    # 載入模型
    DCE_net = model.enhance_net_nosci().to(device)
    try:
        DCE_net.load_state_dict(torch.load(snapshot_path, map_location=device))
        print(f"🚀 成功載入王牌模型: {snapshot_path}")
    except Exception as e:
        print(f"❌ 載入失敗，請確認檔名是否為 Best_Model_121.pth: {e}")
        exit()

    DCE_net.eval()

    # 一口氣跑完兩個資料集
    process_lolv2("real", device, DCE_net, project_root)
    process_lolv2("syn", device, DCE_net, project_root)
    
    print("🎉 LOL-v2 全系列推論結束！可以準備算分數了！")