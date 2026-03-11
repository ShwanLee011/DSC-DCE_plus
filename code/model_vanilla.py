import torch
import torch.nn as nn
import torch.nn.functional as F

# 👇 注意：這裡把 DSConv 的類別整塊刪掉了，因為我們用不到它了

class enhance_net_nosci(nn.Module):
    def __init__(self, scale_factor=1.0):
        super(enhance_net_nosci, self).__init__()
        self.relu = nn.ReLU(inplace=True)
        number_f = 32

        # 👇 全部改回一般卷積 (nn.Conv2d)，設定 kernel_size=3, stride=1, padding=1
        self.e_conv1 = nn.Conv2d(3, number_f, 3, 1, 1, bias=True)
        self.e_conv2 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv3 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv4 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        
        # Skip connections 的層，輸入通道是 number_f * 2
        self.e_conv5 = nn.Conv2d(number_f * 2, number_f, 3, 1, 1, bias=True) 
        self.e_conv6 = nn.Conv2d(number_f * 2, number_f, 3, 1, 1, bias=True) 
        
        # 輸出層不變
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