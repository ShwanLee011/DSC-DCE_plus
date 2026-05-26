import os
import torch
import torch.utils.data as data
import numpy as np
from PIL import Image
import glob
import random

random.seed(1143)

class SICE_Part1_Train_Loader(data.Dataset):
    def __init__(self, data_root, size=256):
        """
        data_root: 請指向包含 '1~360' 與 'Label' 的父資料夾 (例如 Dataset_Part1)
        size: 隨機裁切尺寸
        """
        self.size = size
        self.image_list = []
        
        # 1. 取得 data_root 底下所有的子資料夾 (1, 2, ..., 360, Label)
        subfolders = os.listdir(data_root)
        
        for folder_name in subfolders:
            folder_path = os.path.join(data_root, folder_name)
            
            # 🚀 總教練的防爆濾網：只准進入「非 Label」的實體資料夾！
            if os.path.isdir(folder_path) and folder_name.lower() != 'label':
                # 抓取該場景 (例如 '1') 底下的所有圖檔
                images_in_folder = glob.glob(os.path.join(folder_path, "*.*"))
                valid_images = [img for img in images_in_folder if img.lower().endswith(('.png', '.jpg', '.jpeg'))]
                self.image_list.extend(valid_images)
                
        print(f"✅ SICE Part 1 專屬 DataLoader 初始化完畢！")
        print(f"🛡️ 已成功排除 Label 資料夾。共找到 {len(self.image_list)} 張訓練影像")

    def __getitem__(self, index):
        img_path = self.image_list[index]
        img = Image.open(img_path).convert('RGB')
        
        # 戰術：SICE 原圖過大，先將短邊等比例縮放至 512，再進行 256x256 的隨機裁切
        w, h = img.size
        if min(w, h) > 512:
            new_w = int(w * 512 / min(w, h))
            new_h = int(h * 512 / min(w, h))
            img = img.resize((new_w, new_h), Image.LANCZOS)
        
        # 隨機裁切 (Random Crop)
        left = random.randint(0, max(0, img.size[0] - self.size))
        top = random.randint(0, max(0, img.size[1] - self.size))
        img = img.crop((left, top, left + self.size, top + self.size))
        
        img = (np.asarray(img) / 255.0)
        img = torch.from_numpy(img).float()
        
        return img.permute(2, 0, 1)

    def __len__(self):
        return len(self.image_list)