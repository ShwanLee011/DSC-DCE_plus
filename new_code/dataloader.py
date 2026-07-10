import os
import torch
import torch.utils.data as data
import numpy as np
from PIL import Image
import glob
import random

random.seed(1143)


def populate_train_list(images_path):
    return (glob.glob(os.path.join(images_path, "*.jpg")) +
            glob.glob(os.path.join(images_path, "*.png")))


class lowlight_loader(data.Dataset):
    def __init__(self, images_path, size=256):
        self.data_list = populate_train_list(images_path)
        self.size      = size
        print(f"Total training examples: {len(self.data_list)}")

    def __getitem__(self, index):
        img = Image.open(self.data_list[index]).convert('RGB')
        img = img.resize((self.size, self.size), Image.LANCZOS)
        t   = torch.from_numpy(np.asarray(img) / 255.0).float()
        return t.permute(2, 0, 1)   # [C, H, W]

    def __len__(self):
        return len(self.data_list)
