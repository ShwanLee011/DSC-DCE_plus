import torch
import torchvision
import os
import numpy as np
from PIL import Image
import glob
import model 
import re

def process_lolv2(dataset_type, device, DCE_net, project_root, cleaned_folder_name, epoch_name):
    # 設定輸入路徑
    input_dir = os.path.join(project_root, "data", f"test_lolv2_{dataset_type}")
    
    # 🎯 核心修改：路徑改為 data/result/[資料夾日期名稱]/lolv2_[real/syn]/[Epoch]
    output_root = os.path.join(project_root, "data", "result", cleaned_folder_name, f"lolv2_{dataset_type}")
    output_dir = os.path.join(output_root, epoch_name)
    
    os.makedirs(output_dir, exist_ok=True)
    img_list = glob.glob(os.path.join(input_dir, "*.*"))
    img_list = [f for f in img_list if f.lower().endswith(('.png', '.jpg'))]
    
    if not img_list:
        return

    with torch.no_grad():
        for image_path in img_list:
            img_name = os.path.basename(image_path)
            data_lowlight = Image.open(image_path).convert('RGB')
            data_lowlight = (np.asarray(data_lowlight) / 255.0)
            data_lowlight = torch.from_numpy(data_lowlight).float().permute(2, 0, 1).to(device).unsqueeze(0)

            # 推論 (針對 38.16K 參數的 DSE-DCE+ 模型)
            enhanced_image, _, _ = DCE_net(data_lowlight)

            # 存檔
            save_path = os.path.join(output_dir, img_name)
            torchvision.utils.save_image(enhanced_image, save_path)

def natural_key(string_):
    """ 確保 Epoch2 排在 Epoch10 前面 """
    return [int(c) if c.isdigit() else c for c in re.split('([0-9]+)', string_)]

if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("="*50)
    print("🚀 DSE-DCE+ 批次測試系統 (路徑自動對齊版)")
    print("="*50)

    # 🎯 手動輸入 .pth 資料夾路徑 (例如: snapshot_20260505)
    raw_path = input("👉 請貼上包含 .pth 檔案的資料夾路徑: ")
    snapshots_dir = raw_path.strip().replace('"', '').replace("'", "")

    if not os.path.exists(snapshots_dir):
        print(f"❌ 錯誤：找不到路徑 '{snapshots_dir}'")
        exit()
    
    # 🎯 取得資料夾名稱並去掉 snapshot 與多餘底線
    original_folder_name = os.path.basename(snapshots_dir)
    cleaned_folder_name = original_folder_name.replace("snapshot", "").strip("_")
    print(f"📁 識別到日期/名稱: {cleaned_folder_name}")

    # 取得檔案並排序
    pth_files = glob.glob(os.path.join(snapshots_dir, "*.pth"))
    pth_files.sort(key=natural_key)

    if not pth_files:
        print(f"❌ 在該資料夾內找不到任何 .pth 檔案！")
        exit()

    print(f"📂 找到 {len(pth_files)} 個權重檔案，準備開始測試...")

    # 初始化 DSE-DCE+ 輕量化模型[cite: 2]
    DCE_net = model.enhance_net_nosci().to(device)
    DCE_net.eval()

    for pth_path in pth_files:
        epoch_name = os.path.splitext(os.path.basename(pth_path))[0]
        print(f"🔄 正在處理: {epoch_name} ...", end="\r")
        
        try:
            DCE_net.load_state_dict(torch.load(pth_path, map_location=device))
            # 傳入 cleaned_folder_name
            process_lolv2("real", device, DCE_net, project_root, cleaned_folder_name, epoch_name)
            process_lolv2("syn", device, DCE_net, project_root, cleaned_folder_name, epoch_name)
        except Exception as e:
            print(f"\n⚠️ {epoch_name} 載入出錯: {e}")
            continue
    
    print(f"\n✅ 推論完成！結果已存至: data/result/{cleaned_folder_name}/")