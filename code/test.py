import torch
import torchvision
import os
import sys
import numpy as np
from PIL import Image
import glob
import re
import argparse

# 讓腳本能找到同目錄下的 model.py
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(script_dir)

def get_epoch_range(snapshot_dir):
    """自動偵測資料夾中 Epoch 的最小值與最大值"""
    pth_files = glob.glob(os.path.join(snapshot_dir, "Epoch*.pth"))
    if not pth_files:
        return None, None
    
    # 提取所有數字
    epochs = [int(re.findall(r'\d+', os.path.basename(f))[0]) for f in pth_files]
    return min(epochs), max(epochs)

def inference_for_epoch(epoch, device, project_root, args):
    # 路徑準備
    snapshot_name = f"Epoch{epoch}.pth"
    snapshot_path = os.path.join(project_root, args.snapshot_folder, snapshot_name)
    
    # 自動命名結果資料夾 (把 snapshot 換成 result)
    res_folder_name = args.snapshot_folder.replace("snapshot", "result").replace("snapshots", "result")
    save_folder = os.path.join(project_root, "data", res_folder_name, f"Epoch{epoch}")
    
    if not os.path.exists(snapshot_path):
        # 這裡不報錯，因為 step 5 的關係可能中間本來就沒檔案
        return False

    os.makedirs(save_folder, exist_ok=True)
    
    # 動態載入架構 (依照你之前的邏輯)
    if args.model_type == 'vanilla':
        import model_vanilla as model_lib
    elif args.model_type == 'pure':
        import model_pure_zerodce as model_lib
    else:
        import model as model_lib

    DCE_net = model_lib.enhance_net_nosci(1.0).to(device)
    
    try:
        DCE_net.load_state_dict(torch.load(snapshot_path, map_location=device, weights_only=True))
    except Exception as e:
        print(f"❌ Epoch {epoch} 載入失敗: {e}")
        return False

    DCE_net.eval()
    
    test_dir = os.path.join(project_root, 'data', 'test_data')
    img_list = glob.glob(os.path.join(test_dir, '*.*'))
    img_list = [f for f in img_list if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    with torch.no_grad():
        for image_path in img_list:
            data_lowlight = Image.open(image_path).convert('RGB')
            data_lowlight = (np.asarray(data_lowlight)/255.0)
            data_lowlight = torch.from_numpy(data_lowlight).float().permute(2,0,1).to(device).unsqueeze(0)

            output = DCE_net(data_lowlight)
            enhanced_image = output[0] if isinstance(output, (list, tuple)) else output
            
            filename = os.path.basename(image_path)
            torchvision.utils.save_image(enhanced_image, os.path.join(save_folder, filename))
            
    print(f"✅ [{args.snapshot_folder}] Epoch {epoch} 處理完成")
    return True

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--snapshot_folder', type=str, required=True, help="權重資料夾名稱")
    parser.add_argument('--step', type=int, default=5, help="間隔多少 Epoch 測一次")
    parser.add_argument('--model_type', type=str, default='default', choices=['default', 'vanilla', 'pure'])
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    project_root = os.path.dirname(script_dir)

    # 🚀 自動偵測起點與終點
    snapshot_full_path = os.path.join(project_root, args.snapshot_folder)
    start_epoch, end_epoch = get_epoch_range(snapshot_full_path)

    if start_epoch is None:
        print(f"❌ 在 {args.snapshot_folder} 找不到任何 Epoch*.pth 檔案！")
    else:
        print(f"🎬 偵測到範圍: Epoch {start_epoch} ~ {end_epoch} (Step: {args.step})")
        for epoch in range(start_epoch, end_epoch + 1, args.step):
            inference_for_epoch(epoch, device, project_root, args)
        print("🎉 全部測試任務已完成！")