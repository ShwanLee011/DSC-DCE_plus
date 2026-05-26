import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import argparse
import os
from torch.utils.tensorboard import SummaryWriter
import model
import loss
import dataloader
import datetime

def train(args):
    # --- 1. 路徑與時間戳記設定 ---
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    
    # 🎯 指向 SICE Dataset 的 train 資料夾
    # 🎯 把訓練資料路徑改成你剛下載的官方 2002 張圖的資料夾
    train_images_path = r"D:\My_Master_Project\Dataset_Part1"
    
    current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    snapshots_folder = os.path.join(project_root, f"SICE_snapshot_{current_time}")
    log_dir = os.path.join(project_root, "runs", f"SICE_DSE_DCE_plus_{current_time}")
    
    os.makedirs(snapshots_folder, exist_ok=True)
    os.makedirs(os.path.join(project_root, "runs"), exist_ok=True)

    print(f"🚀 專案路徑: {project_root}")
    print(f"📂 訓練資料: {train_images_path}")
    print(f"📸 模型存檔點: {snapshots_folder}")

    # --- 2. 裝置與模型初始化 ---
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu_id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 Device: {device}")

    scale_factor = args.scale_factor
    DCE_net = model.enhance_net_nosci(scale_factor).to(device)
    start_epoch = 0

    # --- 3. DataLoader (SICE 版) ---
    train_dataset = dataloader.SICE_Part1_Train_Loader(train_images_path, size=256)
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.train_batch_size, 
        shuffle=True, 
        num_workers=args.num_workers, 
        pin_memory=True
    )

    # --- 4. Loss 與 Optimizer 初始化 ---
    L_color = loss.L_Color().to(device)
    L_spatial = loss.L_Spatial().to(device)
    L_exp = loss.L_Exp(16, 0.6).to(device)
    L_TV = loss.L_TV().to(device)
    L_he = loss.L_HE().to(device)

    optimizer = optim.Adam(DCE_net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    # 🎯 SICE 專用學習率排程器
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_epochs, eta_min=1e-6)
    
    DCE_net.train()
    writer = SummaryWriter(log_dir)
    print(f"✅ 開始 SICE 客場訓練！目標 Epoch: {args.num_epochs}")

    # --- Training Loop(Main) ---
    for epoch in range(start_epoch, args.num_epochs):
        for iteration, img_lowlight in enumerate(train_loader):
            img_lowlight = img_lowlight.to(device)

            optimizer.zero_grad()
            
            # 模型推論
            enhanced_image, A, _ = DCE_net(img_lowlight)

            # --- Loss 計算 (無 L2) ---
            Loss_TV_val = 200 * L_TV(A)
            Loss_Spa_val =  torch.mean(L_spatial(enhanced_image, img_lowlight))
            Loss_Col_val = 5 * torch.mean(L_color(enhanced_image))
            Loss_Exp_val = 10 * torch.mean(L_exp(enhanced_image))
            # 🎯 戰術 1：依翔太的策略，將 HE loss 的基礎權重調小至 1.0
            Loss_HE_val =  L_he(enhanced_image)
            
            # 🚀 戰術 2：主動式防爆安全閥
            # 如果這一批次的影像太極端，導致 L_HE 算出非正常數字 (nan 或 inf)
            # 我們直接強制把這一動的 HE 歸零，不讓它污染其他健康的物理 Loss！
            if torch.isnan(Loss_HE_val) or torch.isinf(Loss_HE_val):
                Loss_HE_val = torch.tensor(0.0).to(device)
            
            # 總 Loss 加總
            loss_total = Loss_Spa_val + Loss_Col_val + Loss_Exp_val + Loss_TV_val + Loss_HE_val

            # 🚀 戰術 3：最終總 Loss 被動防線
            # 如果總 Loss 依然不幸包含 nan，直接跳過這個 Batch，不執行 backward
            if torch.isnan(loss_total) or torch.isinf(loss_total):
                print(f"⚠️ 偵測到異常影像，已戰術性跳過第 {iteration+1} 次迭代的梯度更新")
                optimizer.zero_grad()
                continue

            # 正常反向傳播
            loss_total.backward()
            
            # 🚀 裝上這根保險絲！強制把最大梯度限制在 0.1 內，絕對不會再炸開
            torch.nn.utils.clip_grad_norm_(DCE_net.parameters(), max_norm=0.1)
            
            optimizer.step()

            # TensorBoard record
            current_step = epoch * len(train_loader) + iteration
            writer.add_scalar('Loss/Total', loss_total.item(), current_step)
            writer.add_scalar('Loss/TV_Smoothness', Loss_TV_val.item(), current_step)
            writer.add_scalar('Loss/Spatial_Consistency', Loss_Spa_val.item(), current_step)
            writer.add_scalar('Loss/Color_Constancy', Loss_Col_val.item(), current_step)
            writer.add_scalar('Loss/Exposure_Control', Loss_Exp_val.item(), current_step)
            writer.add_scalar('Loss/Histogram_HE', Loss_HE_val.item(), current_step)
            writer.add_scalar('LR', scheduler.get_last_lr()[0], current_step)

            if ((iteration+1) % args.display_iter) == 0:
                print(f"Ep {epoch+1}/{args.num_epochs} | Iter {iteration+1} | Total Loss: {loss_total.item():.4f}")

        # 更新 LR
        scheduler.step()

        if ((epoch+1) % args.snapshot_iter) == 0:
            save_path = os.path.join(snapshots_folder, "Epoch" + str(epoch+1) + '.pth')
            torch.save(DCE_net.state_dict(), save_path)
            print(f"💾 Snapshot saved: {save_path}")

    writer.close()
    print(f"🎉 訓練完成！模型儲存在: {snapshots_folder}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu_id', type=str, default="0")
    parser.add_argument('--lr', type=float, default=0.0003)
    parser.add_argument('--weight_decay', type=float, default=0.0001)
    parser.add_argument('--num_epochs', type=int, default=100)
    parser.add_argument('--train_batch_size', type=int, default=16)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--display_iter', type=int, default=1)
    parser.add_argument('--snapshot_iter', type=int, default=1)
    parser.add_argument('--scale_factor', type=float, default=1.0)
    args = parser.parse_args()

    train(args)