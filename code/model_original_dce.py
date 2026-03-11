import torch
import torch.nn as nn
import torch.nn.functional as F

class enhance_net_nosci(nn.Module):
    def __init__(self, scale_factor=1.0):
        super(enhance_net_nosci, self).__init__()
        self.relu = nn.ReLU(inplace=True)
        number_f = 32

        # 👇 原版 Zero-DCE 結構：純粹的 7 層序列卷積，沒有 U-Net 的 Skip Connection
        self.e_conv1 = nn.Conv2d(3, number_f, 3, 1, 1, bias=True)
        self.e_conv2 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv3 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv4 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv5 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv6 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv7 = nn.Conv2d(number_f, 24, 3, 1, 1, bias=True) # 原版只有 24 通道 (正向增強)

    def forward(self, x):
        x = x + 1e-6 
        
        # 👇 像火車車廂一樣一節連一節，沒有 torch.cat
        x1 = self.relu(self.e_conv1(x))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        x5 = self.relu(self.e_conv5(x4))
        x6 = self.relu(self.e_conv6(x5))
        
        # 產出 A maps (x_r)
        x_r = torch.tanh(self.e_conv7(x6))
        
        # 這裡為了對齊你原本的 train 程式碼，我們給一個空的 x_r_inv
        x_r_inv = x_r.clone() * 0 
        
        # 迭代增強過程 (維持 8 次)
        r1, r2, r3, r4, r5, r6, r7, r8 = torch.split(x_r, 3, dim=1)
        
        y = x + r1 * (torch.pow(x, 2) - x)
        y = y + r2 * (torch.pow(y, 2) - y)
        y = y + r3 * (torch.pow(y, 2) - y)
        y = y + r4 * (torch.pow(y, 2) - y)
        y = y + r5 * (torch.pow(y, 2) - y)
        y = y + r6 * (torch.pow(y, 2) - y)
        y = y + r7 * (torch.pow(y, 2) - y)
        enhance_image = y + r8 * (torch.pow(y, 2) - y)
        
        return enhance_image, x_r, x_r_inv