"""
model_ablation.py
────────────────────────────────────────────────────────────────
消融實驗用的四個模型變體，對應實驗組 A / B / C / D。
實驗組 E（完整版）直接使用原本的 model.py。

  A: Pure Baseline    — 7層全標準 Conv，無 L_HE
  B: Full DSConv      — 7層全 DSConv（含首尾），無 L_HE
  C: Hybrid 無 HE     — DSConv U-Net（首尾標準Conv），無 L_HE
  D: Baseline + HE    — 7層全標準 Conv，有 L_HE
  E: 完整版（model.py）— DSConv U-Net，有 L_HE  ← 你現有的 model.py

架構對照表：
  層         A(全Conv)  B(全DS)   C/E(混合)
  e_conv1    Conv       DSConv    Conv      ← 首層：C/E 保留標準 Conv
  e_conv2    Conv       DSConv    DSConv
  e_conv3    Conv       DSConv    DSConv
  e_conv4    Conv       DSConv    DSConv
  e_conv5    Conv       DSConv    DSConv
  e_conv6    Conv       DSConv    DSConv
  e_conv7    Conv       DSConv    Conv      ← 末層：C/E 保留標準 Conv
────────────────────────────────────────────────────────────────
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── 共用的 DSConv 模組 ───────────────────────────────────────
class DSConv(nn.Module):
    """Depthwise-Separable Convolution"""
    def __init__(self, nin, nout, kernel_size=3, padding=1, bias=True):
        super().__init__()
        self.depthwise = nn.Conv2d(nin, nin, kernel_size, 1, padding,
                                   groups=nin, bias=bias)
        self.pointwise = nn.Conv2d(nin, nout, 1, bias=bias)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


# ── 實驗組 A：7 層全標準 Conv（最接近原版 Zero-DCE）────────────
class enhance_net_A(nn.Module):
    """
    Pure Baseline：7層全標準 Conv2d，無 L_HE。
    與原版 Zero-DCE 架構相同，作為消融基準線。
    """
    def __init__(self):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        nf = 32
        self.e_conv1 = nn.Conv2d(3,      nf, 3, 1, 1, bias=True)
        self.e_conv2 = nn.Conv2d(nf,     nf, 3, 1, 1, bias=True)
        self.e_conv3 = nn.Conv2d(nf,     nf, 3, 1, 1, bias=True)
        self.e_conv4 = nn.Conv2d(nf,     nf, 3, 1, 1, bias=True)
        self.e_conv5 = nn.Conv2d(nf * 2, nf, 3, 1, 1, bias=True)
        self.e_conv6 = nn.Conv2d(nf * 2, nf, 3, 1, 1, bias=True)
        self.e_conv7 = nn.Conv2d(nf * 2, 24, 3, 1, 1, bias=True)

    def forward(self, x):
        x = x + 1e-6
        x1 = self.relu(self.e_conv1(x))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], 1)))
        x_r = torch.tanh(self.e_conv7(torch.cat([x1, x6], 1)))
        y = x
        for i in range(8):
            r = x_r[:, i*3:(i+1)*3, :, :]
            y = y + r * (y ** 2 - y)
        return y, x_r


# ── 實驗組 B：7 層全 DSConv（含首尾）────────────────────────────
class enhance_net_B(nn.Module):
    """
    Full DSConv：7層全部換成 DSConv（含第一層和輸出層），無 L_HE。
    用於驗證首尾保留標準 Conv 的必要性。
    """
    def __init__(self):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        nf = 32
        # 全部換成 DSConv，包含首層（3→nf）和末層（nf*2→24）
        self.e_conv1 = DSConv(3,      nf)
        self.e_conv2 = DSConv(nf,     nf)
        self.e_conv3 = DSConv(nf,     nf)
        self.e_conv4 = DSConv(nf,     nf)
        self.e_conv5 = DSConv(nf * 2, nf)
        self.e_conv6 = DSConv(nf * 2, nf)
        self.e_conv7 = DSConv(nf * 2, 24)

    def forward(self, x):
        x = x + 1e-6
        x1 = self.relu(self.e_conv1(x))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], 1)))
        # 末層不加 ReLU，保留 tanh
        x_r = torch.tanh(self.e_conv7(torch.cat([x1, x6], 1)))
        y = x
        for i in range(8):
            r = x_r[:, i*3:(i+1)*3, :, :]
            y = y + r * (y ** 2 - y)
        return y, x_r


# ── 實驗組 C：DSConv U-Net（首尾標準Conv），無 L_HE ─────────────
class enhance_net_C(nn.Module):
    """
    Hybrid 無 HE：DSConv U-Net（首尾保留標準 Conv），無 L_HE。
    與完整版 E 架構相同，僅差在訓練時不加 L_HE loss。
    （架構本身和 model.py 的 enhance_net_nosci 完全一致）
    """
    def __init__(self):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        nf = 32
        self.e_conv1 = nn.Conv2d(3,      nf, 3, 1, 1, bias=True)  # 首層標準 Conv
        self.e_conv2 = DSConv(nf,        nf)
        self.e_conv3 = DSConv(nf,        nf)
        self.e_conv4 = DSConv(nf,        nf)
        self.e_conv5 = DSConv(nf * 2,    nf)
        self.e_conv6 = DSConv(nf * 2,    nf)
        self.e_conv7 = nn.Conv2d(nf * 2, 24, 3, 1, 1, bias=True)  # 末層標準 Conv

    def forward(self, x):
        x = x + 1e-6
        x1 = self.relu(self.e_conv1(x))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], 1)))
        x_r = torch.tanh(self.e_conv7(torch.cat([x1, x6], 1)))
        y = x
        for i in range(8):
            r = x_r[:, i*3:(i+1)*3, :, :]
            y = y + r * (y ** 2 - y)
        return y, x_r


# ── 實驗組 D：7 層全標準 Conv + L_HE ────────────────────────────
class enhance_net_D(nn.Module):
    """
    Baseline + HE：7層全標準 Conv，有 L_HE。
    與 A 架構相同，僅差在訓練時加入 L_HE loss，
    用於單獨驗證 L_HE 的貢獻。
    """
    def __init__(self):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        nf = 32
        self.e_conv1 = nn.Conv2d(3,      nf, 3, 1, 1, bias=True)
        self.e_conv2 = nn.Conv2d(nf,     nf, 3, 1, 1, bias=True)
        self.e_conv3 = nn.Conv2d(nf,     nf, 3, 1, 1, bias=True)
        self.e_conv4 = nn.Conv2d(nf,     nf, 3, 1, 1, bias=True)
        self.e_conv5 = nn.Conv2d(nf * 2, nf, 3, 1, 1, bias=True)
        self.e_conv6 = nn.Conv2d(nf * 2, nf, 3, 1, 1, bias=True)
        self.e_conv7 = nn.Conv2d(nf * 2, 24, 3, 1, 1, bias=True)

    def forward(self, x):
        x = x + 1e-6
        x1 = self.relu(self.e_conv1(x))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], 1)))
        x_r = torch.tanh(self.e_conv7(torch.cat([x1, x6], 1)))
        y = x
        for i in range(8):
            r = x_r[:, i*3:(i+1)*3, :, :]
            y = y + r * (y ** 2 - y)
        return y, x_r


# ── 參數量統計工具 ───────────────────────────────────────────────
def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    # 執行此檔案時印出各組參數量，方便論文填表
    import model as model_E
    models = {
        'A (Pure Baseline / Conv)':     enhance_net_A(),
        'B (Full DSConv)':              enhance_net_B(),
        'C (Hybrid, no HE)':            enhance_net_C(),
        'D (Pure Baseline + HE)':       enhance_net_D(),
        'E (Hybrid + HE, 完整版)':      model_E.enhance_net_nosci(),
    }
    print("=" * 50)
    print("消融實驗各組參數量統計")
    print("=" * 50)
    for name, m in models.items():
        print(f"  {name:35s}: {count_params(m):>8,} params")
    print("=" * 50)
