import torch
import torch.nn as nn
import torch.nn.functional as F

# 定義深度可分離卷積 (輕量化核心)
class DSConv(nn.Module):
    def __init__(self, nin, nout, kernel_size=3, padding=1, bias=True):
        super(DSConv, self).__init__()
        self.depthwise = nn.Conv2d(nin, nin, kernel_size=kernel_size, padding=padding, groups=nin, bias=bias)
        self.pointwise = nn.Conv2d(nin, nout, kernel_size=1, bias=bias)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))

class enhance_net_nosci(nn.Module):
    def __init__(self, scale_factor=1.0):
        super(enhance_net_nosci, self).__init__()
        self.relu = nn.ReLU(inplace=True)
        number_f = 32

        # 第一層通常保留標準卷積以提取初始特徵
        self.e_conv1 = nn.Conv2d(3, number_f, 3, 1, 1, bias=True)
        # 中間層全部換成 DSConv (輕量化)
        self.e_conv2 = DSConv(number_f, number_f)
        self.e_conv3 = DSConv(number_f, number_f)
        self.e_conv4 = DSConv(number_f, number_f)
        self.e_conv5 = DSConv(number_f * 2, number_f) # Skip
        self.e_conv6 = DSConv(number_f * 2, number_f) # Skip
        # 輸出層：輸出 48 通道 (24正向 + 24逆向)
        self.e_conv7 = nn.Conv2d(number_f * 2, 48, 3, 1, 1, bias=True) 

    def forward(self, x):
        x = x + 1e-6 
        x1 = self.relu(self.e_conv1(x))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))

        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], 1)))
        
        # 產出雙流 A maps
        x_r_all = torch.tanh(self.e_conv7(torch.cat([x1, x6], 1)))
        x_r, x_r_inv = torch.split(x_r_all, 24, dim=1) # 拆分成兩個 24 通道
        
        # 使用正向 x_r 進行 8 次迭代增強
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