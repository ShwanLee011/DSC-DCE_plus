import torch
import torchvision
import torch.optim
import os
import argparse
import glob
from PIL import Image
import numpy as np
import model

def lowlight(args):
    # --- 路徑設定 ---
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    
    # 1. 讀取權重的地方 (改成新的 fine_tune 資料夾)
    snapshot_dir = os.path.join(project_root, "snapshots_fine_tune")
    
    # 2. 存圖片的地方 (也改成新的，跟原本的區隔開)
    result_root = os.path.join(project_root, 'data', 'result_fine_tune')
    
    test_dir = os.path.join(project_root, 'data', 'test_data') # 這裡不用變，還是測原本的測試集
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- 迴圈設定：跑 Epoch 95 到 105 ---
    # 因為 train0206 是跑 95-105
    for epoch in range(120, 130):
        
        # 組合權重檔路徑
        ckpt_path = os.path.join(snapshot_dir, f"Epoch{epoch}.pth")
        
        # 防呆：如果那個 epoch 還沒練好，就跳過
        if not os.path.exists(ckpt_path):
            print(f"⚠️ 找不到 {ckpt_path}，跳過...")
            continue

        print(f"🚀 正在生成 Epoch {epoch} 的圖片...")

        # 建立這個 Epoch 專屬的存圖資料夾
        save_dir = os.path.join(result_root, f"Epoch{epoch}")
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        # 載入模型
        DCE_net = model.enhance_net_nosci(args.scale_factor).to(device)
        DCE_net.load_state_dict(torch.load(ckpt_path, map_location=device))
        DCE_net.eval()

        # 讀取測試圖片
        test_list = glob.glob(os.path.join(test_dir, "*.*")) 
        
        with torch.no_grad():
            for image_file in test_list:
                # 圖片前處理
                img = Image.open(image_file).convert('RGB')
                img = (np.asarray(img) / 255.0)
                img = torch.from_numpy(img).float()
                img = img.permute(2, 0, 1)
                img = img.cuda().unsqueeze(0)

                # 推論
                enhanced_image, _, _ = DCE_net(img)

                # 存檔
                image_name = os.path.basename(image_file)
                torchvision.utils.save_image(enhanced_image, os.path.join(save_dir, image_name))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu_id', type=str, default="0")
    parser.add_argument('--scale_factor', type=float, default=1.0)
    args = parser.parse_args()
    
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_id
    lowlight(args)