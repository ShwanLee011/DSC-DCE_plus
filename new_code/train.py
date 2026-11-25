import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import argparse
import os
import re
import datetime
from torch.utils.tensorboard import SummaryWriter

import model
import loss
import dataloader


def train(args):
    # ── 1. 路徑設定 ──────────────────────────────────────────────
    # script 與 data/ 在同一層，project_root = script 所在目錄
    script_dir   = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)                               # ← 修正（原本多了一層 dirname）

    train_images_path = os.path.join(project_root, "data", "train")

    current_time     = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    # ⚠️ 資料夾名稱不用括號，避免 Linux shell 特殊字元問題
    snapshots_folder = os.path.join(project_root, f"snapshot_{current_time}_7L_HE2.5")
    log_dir          = os.path.join(project_root, "runs", f"DCE_7L_{current_time}")

    os.makedirs(snapshots_folder, exist_ok=True)
    os.makedirs(os.path.join(project_root, "runs"), exist_ok=True)

    print(f"🚀 專案路徑  : {project_root}")
    print(f"📂 訓練資料  : {train_images_path}")
    print(f"📸 Snapshot : {snapshots_folder}")

    # ── 2. 裝置與模型 ──────────────────────────────────────────────
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu_id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 Device: {device}")

    DCE_net = model.enhance_net_nosci().to(device)

    # 接關功能（需要時把 resume_weights 填入 .pth 路徑）
    start_epoch    = 50
    resume_weights = "D:\My_Master_Project\snapshot_20261014_090700_HE2.5_lol2\Epoch50.pth"   # ← 例："snapshot_20260521_211408_7L_HE2.5/Epoch100.pth"
    if resume_weights and os.path.exists(resume_weights):
        DCE_net.load_state_dict(torch.load(resume_weights, map_location=device))
        m = re.search(r'Epoch(\d+)', os.path.basename(resume_weights))
        start_epoch = int(m.group(1)) if m else 0
        print(f"🔄 續練：{resume_weights}，從 Epoch {start_epoch} 開始")
    else:
        print("💡 從頭開始訓練 (Epoch 0)")

    # ── 3. DataLoader ──────────────────────────────────────────────
    train_dataset = dataloader.lowlight_loader(train_images_path)
    train_loader  = DataLoader(
        train_dataset,
        batch_size  = args.train_batch_size,
        shuffle     = True,
        num_workers = args.num_workers,
        pin_memory  = True,
    )

    # ── 4. Loss & Optimizer ────────────────────────────────────────
    L_color   = loss.L_Color()
    L_spatial = loss.L_Spatial()
    L_exp     = loss.L_Exp(16, 0.6)
    L_TV      = loss.L_TV()
    L_he      = loss.L_HE()

    optimizer = optim.Adam(DCE_net.parameters(),
                           lr=args.lr, weight_decay=args.weight_decay)
    DCE_net.train()
    writer = SummaryWriter(log_dir)
    print(f"✅ 開始訓練！目標 Epoch: {args.num_epochs}")

    # ── 5. Training Loop ───────────────────────────────────────────
    for epoch in range(start_epoch, args.num_epochs):
        for iteration, img_lowlight in enumerate(train_loader):
            img_lowlight = img_lowlight.to(device)
            optimizer.zero_grad()

            # model 現在只回傳兩個值
            enhanced_image, A = DCE_net(img_lowlight)

            Loss_TV  = 200 * L_TV(A)
            Loss_Spa = 1   * torch.mean(L_spatial(enhanced_image, img_lowlight))
            Loss_Col = 5   * torch.mean(L_color(enhanced_image))
            Loss_Exp = 10  * torch.mean(L_exp(enhanced_image))
            Loss_HE  = 2.5 * L_he(enhanced_image)

            loss_total = Loss_Spa + Loss_Col + Loss_Exp + Loss_TV + Loss_HE
            loss_total.backward()
            optimizer.step()

            step = epoch * len(train_loader) + iteration
            writer.add_scalar('Loss/Total',               loss_total.item(), step)
            writer.add_scalar('Loss/TV_Smoothness',       Loss_TV.item(),    step)
            writer.add_scalar('Loss/Spatial_Consistency', Loss_Spa.item(),   step)
            writer.add_scalar('Loss/Color_Constancy',     Loss_Col.item(),   step)
            writer.add_scalar('Loss/Exposure_Control',    Loss_Exp.item(),   step)
            writer.add_scalar('Loss/Histogram_HE',        Loss_HE.item(),    step)

            if (iteration + 1) % args.display_iter == 0:
                print(f"Ep {epoch+1}/{args.num_epochs} | "
                      f"Iter {iteration+1} | Loss: {loss_total.item():.4f}")

        if (epoch + 1) % args.snapshot_iter == 0:
            save_path = os.path.join(snapshots_folder, f"Epoch{epoch+1}.pth")
            torch.save(DCE_net.state_dict(), save_path)
            print(f"💾 Saved: {save_path}")

    writer.close()
    print(f"🎉 訓練完成！模型儲存在: {snapshots_folder}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu_id',           type=str,   default="0")
    parser.add_argument('--lr',               type=float, default=0.0001)
    parser.add_argument('--weight_decay',     type=float, default=0.0001)
    parser.add_argument('--num_epochs',       type=int,   default=200)
    parser.add_argument('--train_batch_size', type=int,   default=8)
    parser.add_argument('--num_workers',      type=int,   default=2)
    parser.add_argument('--display_iter',     type=int,   default=10)
    parser.add_argument('--snapshot_iter',    type=int,   default=5)
    args = parser.parse_args()
    train(args)
