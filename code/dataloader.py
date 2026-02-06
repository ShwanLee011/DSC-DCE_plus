import os
import sys
import torch
import torch.utils.data as data
import numpy as np
from PIL import Image
import glob
import random

random.seed(1143)

def populate_train_list(images_path):
    # 支援 jpg 和 png
    image_list_jpg = glob.glob(os.path.join(images_path, "*.jpg"))
    image_list_png = glob.glob(os.path.join(images_path, "*.png"))
    image_list = image_list_jpg + image_list_png
    
    # 這裡可以簡單印一下就好，不用像 train.py 那麼多 log
    # print(f"Found {len(image_list)} images in {images_path}")
    return image_list

class lowlight_loader(data.Dataset):
    def __init__(self, images_path):
        self.train_list = populate_train_list(images_path)
        self.size = 256 # Zero-DCE 訓練通常裁切成 256x256
        self.data_list = self.train_list
        print("Total training examples:", len(self.train_list))

    def __getitem__(self, index):
        data_lowlight_path = self.data_list[index]
        
        # 讀取圖片
        data_lowlight = Image.open(data_lowlight_path).convert('RGB')
        
        # Resize
        data_lowlight = data_lowlight.resize((self.size, self.size), Image.LANCZOS)
        
        # 轉成 Tensor 並正規化到 [0, 1]
        data_lowlight = (np.asarray(data_lowlight) / 255.0)
        data_lowlight = torch.from_numpy(data_lowlight).float()
        
        # [H, W, C] -> [C, H, W]
        return data_lowlight.permute(2, 0, 1)

    def __len__(self):
        return len(self.data_list)