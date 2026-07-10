import torch
import torch.nn as nn
import torch.nn.functional as F


class DSConv(nn.Module):
    """Depthwise-Separable Convolution（輕量化核心）"""
    def __init__(self, nin, nout, kernel_size=3, padding=1, bias=True):
        super().__init__()
        self.depthwise = nn.Conv2d(nin, nin,  kernel_size, 1, padding,
                                   groups=nin, bias=bias)
        self.pointwise = nn.Conv2d(nin, nout, 1, bias=bias)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class enhance_net_nosci(nn.Module):
    """
    DSConv U-Net，7 層特徵提取 + 1 層輸出。
    ─────────────────────────────────────────
    Encoder：e_conv1(標準) → e_conv2 ~ e_conv4(DSConv)
    Decoder：e_conv5 ~ e_conv6(DSConv, skip) → e_conv7(標準, 輸出)
    輸出：24ch = 8次迭代 × 3ch RGB，不再有 x_r_inv
    ─────────────────────────────────────────
    """
    def __init__(self, scale_factor=1.0):
        super().__init__()
        self.relu    = nn.ReLU(inplace=True)
        nf           = 32

        # Encoder
        self.e_conv1 = nn.Conv2d(3,      nf, 3, 1, 1, bias=True)   # 標準 Conv（保留初始跨通道感知）
        self.e_conv2 = DSConv(nf,        nf)
        self.e_conv3 = DSConv(nf,        nf)
        self.e_conv4 = DSConv(nf,        nf)

        # Decoder（Skip Connection）
        self.e_conv5 = DSConv(nf * 2,   nf)   # cat(x3, x4)
        self.e_conv6 = DSConv(nf * 2,   nf)   # cat(x2, x5)

        # 輸出層：24ch（8 iter × 3ch RGB），標準 Conv 保留輸出品質
        self.e_conv7 = nn.Conv2d(nf * 2, 24, 3, 1, 1, bias=True)   # cat(x1, x6)

    def forward(self, x):
        x = x + 1e-6   # 防止全黑輸入 log(0)

        # Encoder
        x1 = self.relu(self.e_conv1(x))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))

        # Decoder
        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], 1)))

        # 輸出曲線參數（只有 24ch，無 x_r_inv）
        x_r = torch.tanh(self.e_conv7(torch.cat([x1, x6], 1)))

        # 8 次曲線迭代提亮
        y = x
        for i in range(8):
            r = x_r[:, i*3:(i+1)*3, :, :]
            y = y + r * (y ** 2 - y)

        return y, x_r   # 只回傳兩個值
