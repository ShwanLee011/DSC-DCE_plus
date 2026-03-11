import torch
import torchvision
import os
import argparse
import glob
import re  # 用來從檔名抓取數字
from PIL import Image
import numpy as np

import model
import model_vanilla
import model_original_dce # 這是你剛剛要的墊底版

def test(args):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    
    snapshot_dir = os.path.join(project_root, args.snapshot_folder)
    
    # 自動命名結果資料夾
    result_folder_name = args.snapshot_folder.replace("snapshot", "result").replace("snapshots", "result")
    result_root = os.path.join(project_root, 'data', result_folder_name)
    test_dir = os.path.join(project_root, 'data', 'test_data')
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 選擇架構
    if args.model_type == 'vanilla':
        net_class = model_vanilla.enhance_net_nosci
    elif args.model_type == 'pure':
        net_class = model_original_dce.enhance_net_nosci
    else:
        net_class = model.enhance_net_nosci

    # --- 核心修改：自動抓取 Epoch 列表 ---
    if args.epochs:
        # 如果使用者有手動輸入，就用手動的
        epochs_to_test = args.epochs
    else:
        # 如果沒輸入，自動掃描資料夾內所有的 .pth 檔案
        print(f"🔍 偵測到未輸入 Epoch，正在自動掃描 {args.snapshot_folder} ...")
        pth_files = glob.glob(os.path.join(snapshot_dir, "Epoch*.pth"))
        # 使用正規表達式抓出數字並排序
        epochs_to_test = sorted([int(re.findall(r'\d+', os.path.basename(f))[0]) for f in pth_files])
        
    if not epochs_to_test:
        print("❌ 錯誤：找不到任何可測試的權重檔案！")
        return

    print(f"總共將測試 {len(epochs_to_test)} 個 Epoch: {epochs_to_test}")

    # 開始測試迴圈
    for epoch in epochs_to_test:
        ckpt_path = os.path.join(snapshot_dir, f"Epoch{epoch}.pth")
        
        save_dir = os.path.join(result_root, f"Epoch{epoch}")
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        DCE_net = net_class().to(device)
        DCE_net.load_state_dict(torch.load(ckpt_path, map_location=device))
        DCE_net.eval()

        test_list = glob.glob(os.path.join(test_dir, "*.*")) 
        
        with torch.no_grad():
            for image_file in test_list:
                img = Image.open(image_file).convert('RGB')
                img = (np.asarray(img) / 255.0)
                img = torch.from_numpy(img).float().permute(2, 0, 1).cuda().unsqueeze(0)

                enhanced_image, _, _ = DCE_net(img)
                image_name = os.path.basename(image_file)
                torchvision.utils.save_image(enhanced_image, os.path.join(save_dir, image_name))
                
        print(f"✅ {args.snapshot_folder} Epoch {epoch} 完成")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--snapshot_folder', type=str, required=True)
    # 將 nargs='*' 代表可有可無
    parser.add_argument('--epochs', type=int, nargs='*', help="選填，不填則測試全部")
    parser.add_argument('--model_type', type=str, default='default', choices=['default', 'vanilla', 'pure'])
    args = parser.parse_args()
    test(args)