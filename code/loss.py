import torch
import torch.nn as nn
import torch.nn.functional as F

class L_Color(nn.Module):
    def __init__(self): super(L_Color, self).__init__()
    def forward(self, x):
        mean_rgb = torch.mean(x, [2, 3], keepdim=True)
        mr, mg, mb = mean_rgb[:, 0, ...], mean_rgb[:, 1, ...], mean_rgb[:, 2, ...]
        d_rg, d_rb, d_gb = torch.pow(mr-mg, 2), torch.pow(mr-mb, 2), torch.pow(mg-mb, 2)
        return torch.pow(torch.pow(d_rg, 0.5) + torch.pow(d_rb, 0.5) + torch.pow(d_gb, 0.5), 0.5).mean()

class L_Spatial(nn.Module):
    def __init__(self):
        super(L_Spatial, self).__init__()
        self.kernel_left = torch.FloatTensor([[0,0,0],[-1,1,0],[0,0,0]]).unsqueeze(0).unsqueeze(0)
        self.kernel_right = torch.FloatTensor([[0,0,0],[0,1,-1],[0,0,0]]).unsqueeze(0).unsqueeze(0)
        self.kernel_up = torch.FloatTensor([[0,-1,0],[0,1,0],[0,0,0]]).unsqueeze(0).unsqueeze(0)
        self.kernel_down = torch.FloatTensor([[0,0,0],[0,1,0],[0,-1,0]]).unsqueeze(0).unsqueeze(0)
        self.pool = nn.AvgPool2d(4)

    def forward(self, org, enhance):
        # 確保 Kernel 在正確的裝置上 (GPU/CPU)
        device = enhance.device
        weight_left = self.kernel_left.to(device)
        weight_right = self.kernel_right.to(device)
        weight_up = self.kernel_up.to(device)
        weight_down = self.kernel_down.to(device)
        
        org_mean = torch.mean(org, 1, keepdim=True)
        enh_mean = torch.mean(enhance, 1, keepdim=True)
        
        p_org, p_enh = self.pool(org_mean), self.pool(enh_mean)
        
        # 上下左右四個方向都要算
        d_o_l = F.conv2d(p_org, weight_left, padding=1)
        d_e_l = F.conv2d(p_enh, weight_left, padding=1)
        
        d_o_r = F.conv2d(p_org, weight_right, padding=1)
        d_e_r = F.conv2d(p_enh, weight_right, padding=1)
        
        d_o_u = F.conv2d(p_org, weight_up, padding=1)
        d_e_u = F.conv2d(p_enh, weight_up, padding=1)
        
        d_o_d = F.conv2d(p_org, weight_down, padding=1)
        d_e_d = F.conv2d(p_enh, weight_down, padding=1)

        d_left = torch.pow(d_o_l - d_e_l, 2).mean()
        d_right = torch.pow(d_o_r - d_e_r, 2).mean()
        d_up = torch.pow(d_o_u - d_e_u, 2).mean()
        d_down = torch.pow(d_o_d - d_e_d, 2).mean()

        # 加總回傳
        return d_left + d_right + d_up + d_down

class L_Exp(nn.Module):
    def __init__(self, patch_size=16, mean_val=0.6):
        super(L_Exp, self).__init__()
        self.pool = nn.AvgPool2d(patch_size)
        self.mean_val = mean_val
    def forward(self, x):
        x = torch.mean(x, 1, keepdim=True)
        mean = self.pool(x)
        return torch.mean(torch.pow(mean - self.mean_val, 2))

class L_TV(nn.Module):
    def __init__(self): super(L_TV, self).__init__()
    def forward(self, x):
        h_tv = torch.pow((x[:,:,1:,:]-x[:,:,:x.size()[2]-1,:]),2).sum()
        w_tv = torch.pow((x[:,:,:,1:]-x[:,:,:,:x.size()[3]-1]),2).sum()
        return 2 * (h_tv + w_tv) / x.size()[0]

class L_HE(nn.Module):
    def __init__(self, bins=256, sigma=0.01):
        super(L_HE, self).__init__()
        self.bins, self.sigma = bins, sigma
    def forward(self, x):
        b, c, h, w = x.shape
        x_flat = torch.mean(x, 1, keepdim=True).view(b, -1).unsqueeze(2)
        bin_centers = torch.linspace(0, 1, self.bins).to(x.device).view(1, 1, self.bins)
        hist = torch.exp(-0.5 * ((x_flat - bin_centers) ** 2) / (self.sigma ** 2)).sum(dim=1)
        hist_prob = hist / (torch.sum(hist, dim=1, keepdim=True) + 1e-6)
        target = (torch.ones_like(hist_prob) / self.bins).to(x.device)
        return F.kl_div(torch.log(hist_prob + 1e-6), target, reduction='batchmean')

# ✅ 這邊是你改好的，非常完美！
class L_Fidelity(nn.Module):
    def __init__(self): super(L_Fidelity, self).__init__()
    def forward(self, img1, img2):
        # 計算兩張圖的 MSE，強迫 img1 (輸出) 接近 img2 (輸入)
        return torch.mean(torch.pow(img1 - img2, 2))