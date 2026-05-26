import torch
import torch.nn as nn
import os
import cv2
import numpy as np
import math
from glob import glob

# =====================================================================
# 1. 內建官方原始網路架構 (Standard Conv2d)，專門用來吃 Epoch99.pth
# =====================================================================
class Official_ZeroDCE_Net(nn.Module):
    def __init__(self):
        super(Official_ZeroDCE_Net, self).__init__()
        self.relu = nn.ReLU(inplace=True)
        number_f = 32
        self.e_conv1 = nn.Conv2d(3, number_f, 3, 1, 1, bias=True)
        self.e_conv2 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv3 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv4 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv5 = nn.Conv2d(number_f*2, number_f, 3, 1, 1, bias=True)
        self.e_conv6 = nn.Conv2d(number_f*2, number_f, 3, 1, 1, bias=True)
        self.e_conv7 = nn.Conv2d(number_f*2, 24, 3, 1, 1, bias=True)

    def forward(self, x):
        x1 = self.relu(self.e_conv1(x))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], 1)))
        
        x_r = torch.tanh(self.e_conv7(torch.cat([x1, x6], 1)))
        r1, r2, r3, r4, r5, r6, r7, r8 = torch.split(x_r, 3, dim=1)

        x = x + r1 * (torch.pow(x, 2) - x)
        x = x + r2 * (torch.pow(x, 2) - x)
        x = x + r3 * (torch.pow(x, 2) - x)
        enhanced_image_1 = x + r4 * (torch.pow(x, 2) - x)
        x = enhanced_image_1 + r5 * (torch.pow(enhanced_image_1, 2) - enhanced_image_1)
        x = x + r6 * (torch.pow(x, 2) - x)
        x = x + r7 * (torch.pow(x, 2) - x)
        enhance_image = x + r8 * (torch.pow(x, 2) - x)
        
        return enhance_image

# =====================================================================
# 2. PSNR 計算函數
# =====================================================================
def calculate_psnr(img1, img2):
    mse = np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2)
    if mse == 0:
        return 100.0
    return 20 * math.log10(255.0 / math.sqrt(mse))

# =====================================================================
# 3. 測試主程式 (LOL Dataset)
# =====================================================================
def test_official_on_LOL():
    weight_path = "Epoch99.pth" 
    
    # 🎯 這裡換回你最熟悉的 LOL 測試集路徑
    lol_test_input = r"D:\My_Master_Project\data\test_data"
    lol_test_gt = r"D:\My_Master_Project\data\test_data_gt"
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 使用裝置: {device}")
    
    model = Official_ZeroDCE_Net().to(device)
    
    try:
        # ✅ 加入 weights_only=True 解除 PyTorch 安全警告
        model.load_state_dict(torch.load(weight_path, map_location=device, weights_only=True))
        print("✅ 官方 Epoch99.pth 載入成功！")
    except Exception as e:
        print(f"❌ 權重載入失敗，請確認檔案是否存在。錯誤：{e}")
        return
        
    model.eval()
    
    # LOL 是完美的 1:1 配對，直接用檔名去 GT 資料夾抓一樣名字的圖即可
    input_list = sorted(glob(os.path.join(lol_test_input, "*.*")))
    
    if len(input_list) == 0:
        print("❌ 找不到 LOL 測試資料，請檢查路徑！")
        return

    print(f"🔍 開始測試 {len(input_list)} 張 LOL 影像...")
    
    total_psnr = 0.0
    valid_count = 0
    
    with torch.no_grad():
        for img_path in input_list:
            filename = os.path.basename(img_path)
            gt_path = os.path.join(lol_test_gt, filename)
            
            # 防呆：確保 GT 真的存在
            if not os.path.exists(gt_path):
                print(f"⚠️ 找不到 {filename} 的 GT，已跳過。")
                continue
                
            # 讀取輸入圖
            img_in = cv2.imread(img_path)
            img_in_rgb = cv2.cvtColor(img_in, cv2.COLOR_BGR2RGB)
            img_tensor = (torch.from_numpy(img_in_rgb).float() / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            
            # 推論
            enhanced_tensor = model(img_tensor)
            
            # 轉回 numpy 影像
            enhanced_img = enhanced_tensor.squeeze().permute(1, 2, 0).cpu().numpy()
            enhanced_img = np.clip(enhanced_img * 255.0, 0, 255).astype(np.uint8)
            
            # 讀取 GT
            img_gt = cv2.imread(gt_path)
            img_gt_rgb = cv2.cvtColor(img_gt, cv2.COLOR_BGR2RGB)
            
            # 計算並累加 PSNR
            psnr_val = calculate_psnr(enhanced_img, img_gt_rgb)
            total_psnr += psnr_val
            valid_count += 1
            
            if valid_count % 10 == 0:
                print(f"進度 [{valid_count}/{len(input_list)}] | 當前平均 PSNR: {total_psnr/valid_count:.4f} dB")
                
    if valid_count > 0:
        final_psnr = total_psnr / valid_count
        print("========================================")
        print(f"🏆 官方模型在 LOL 主場的最終平均 PSNR: {final_psnr:.4f} dB")
        print("========================================")

if __name__ == "__main__":
    test_official_on_LOL()