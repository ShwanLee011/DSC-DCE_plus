import torch
import torchvision
import os
import numpy as np
from PIL import Image
import glob
import model  # 確保載入的是你的 DSE-DCE+ 架構

def process_lolv2_batch(dataset_type, device, snapshot_path, output_base_dir, project_root):
    """
    dataset_type: 'Real_captured' 或 'Synthetic'
    """
    # 🎯 絕對精準對齊：黑圖躺在 LOLv2/Real_captured/Test/Low 或 LOLv2/Synthetic/Test/Low
    input_dir = os.path.join(project_root, "LOLv2", dataset_type, "Test", "Low")
    
    if not os.path.exists(input_dir):
        print(f"❌ 警告：找不到輸入資料夾 -> {os.path.abspath(input_dir)}")
        return
    
    img_list = glob.glob(os.path.join(input_dir, "*.*"))
    img_list = [f for f in img_list if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    if len(img_list) == 0:
        print(f"⚠️ {dataset_type}/Test/Low 內沒有找到任何有效影像")
        return

    # 🎯 依照權重檔名個別建立子資料夾
    model_name = os.path.basename(snapshot_path).replace('.pth', '')
    output_dir = os.path.join(output_base_dir, f"result_lolv2_{dataset_type}_{model_name}")
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"   🔄 正在提亮 [{dataset_type}/Test/Low] -> {os.path.basename(output_dir)}")

    DCE_net = model.enhance_net_nosci().to(device)
    DCE_net.load_state_dict(torch.load(snapshot_path, map_location=device))
    DCE_net.eval()

    with torch.no_grad():
        for image_path in img_list:
            img_name = os.path.basename(image_path)
            data_lowlight = Image.open(image_path).convert('RGB')
            data_lowlight = (np.asarray(data_lowlight) / 255.0)
            data_lowlight = torch.from_numpy(data_lowlight).float().permute(2, 0, 1).to(device).unsqueeze(0)

            # 模型推論 (純 Forward)
            enhanced_image, _, _ = DCE_net(data_lowlight)

            save_path = os.path.join(output_dir, img_name)
            torchvision.utils.save_image(enhanced_image, save_path)


if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔥 使用裝置: {device}")
    
    # =========================================================
    # 🎯 翔太的 5 個黃金寶庫權重資料夾
    # =========================================================
    snapshot_dirs = [
        r"D:\My_Master_Project\snapshot_20260531_133129_7L_HE5.0",
        r"D:\My_Master_Project\snapshot_20260531_113624_7L_HE2.5",
        
    ]
    
    # =========================================================
    # 🚀 依序將 snapshot 資料夾個別分裝轉換
    # =========================================================
    for s_dir in snapshot_dirs:
        if not os.path.exists(s_dir):
            print(f"❌ 找不到權重資料夾，已跳過 -> {s_dir}")
            continue
            
        pth_files = glob.glob(os.path.join(s_dir, "*.pth"))
        if len(pth_files) == 0:
            print(f"⚠️ 資料夾內沒有任何 .pth 檔案 -> {os.path.basename(s_dir)}")
            continue
            
        # 🎯 轉換資料夾名稱前綴：snapshot_ -> result_lol2_snapshot_
        folder_name = os.path.basename(s_dir).replace("snapshot_", "result_lol2_snapshot_")
        output_base_dir = os.path.join(project_root, "data", folder_name)
        os.makedirs(output_base_dir, exist_ok=True)
        
        print(f"\n=========================================================")
        print(f"📂 發現權重庫: {os.path.basename(s_dir)}")
        print(f"📂 個別分裝盒已對齊: {os.path.abspath(output_base_dir)}")
        print(f"=========================================================")

        # 批次執行該資料夾內的所有權重
        for pth_path in pth_files:
            print(f"📦 執行權重: {os.path.basename(pth_path)}")
            process_lolv2_batch("Real_captured", device, pth_path, output_base_dir, project_root)
            process_lolv2_batch("Synthetic", device, pth_path, output_base_dir, project_root)
            
    print(f"\n🎉 所有快照資料夾的轉圖分裝已全部圓滿結束！")