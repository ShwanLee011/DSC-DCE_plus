import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import argparse
import torch.nn as nn
import os
import shutil
from torch.utils.tensorboard import SummaryWriter
import model
import loss
import dataloader
import datetime

def train(args):
    # --- 1. 路徑與時間戳記設定 ---
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    
    train_images_path = os.path.join(project_root, "data", "train")
    
    # 取得當下時間，格式例如：20260506_143000
    current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 🎯 修改點 1：Snapshot 資料夾現在會帶時間戳記，區分不同批次的訓練
    snapshots_folder = os.path.join(project_root, f"snapshot_{current_time}")
    log_dir = os.path.join(project_root, "runs", f"DSE_DCE_plus_{current_time}")
    
    # 自動建立帶有時間戳記的 Snapshot 資料夾
    if not os.path.exists(snapshots_folder):
        os.makedirs(snapshots_folder)
    if not os.path.exists(os.path.join(project_root, "runs")):
        os.makedirs(os.path.join(project_root, "runs"))

    print(f"🚀 專案路徑: {project_root}")
    print(f"📂 訓練資料: {train_images_path}")
    print(f"📸 模型存檔點: {snapshots_folder}")

    # --- 2. 裝置與模型初始化 ---
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu_id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 Device: {device}")

    scale_factor = args.scale_factor
    DCE_net = model.enhance_net_nosci(scale_factor).to(device)
    
    # 接關功能：如果要從舊的資料夾續練，請手動修改下面的路徑
    start_epoch = 0
    resume_weights = os.path.join(project_root, "snapshots", "Epoch100.pth") # 範例路徑
    
    if os.path.exists(resume_weights):
        print("="*50)
        print(f"🔄 發現存檔：{resume_weights}")
        print("🚀 正在載入權重續練...")
        DCE_net.load_state_dict(torch.load(resume_weights))
        start_epoch = 100
        print("="*50)
    else:
        print("💡 將從頭開始訓練 (Epoch 0)")

    # --- 3. DataLoader ---
    train_dataset = dataloader.lowlight_loader(train_images_path)
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.train_batch_size, 
        shuffle=True, 
        num_workers=args.num_workers, 
        pin_memory=True
    )

    # --- 4. Loss 與 Optimizer 初始化 ---
    L_color = loss.L_Color()
    L_spatial = loss.L_Spatial()
    L_exp = loss.L_Exp(16, 0.6)
    L_TV = loss.L_TV()
    L_he = loss.L_HE()
    #L_fidelity = loss.L_Fidelity()

    optimizer = optim.Adam(DCE_net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    DCE_net.train()
    writer = SummaryWriter(log_dir)
    print(f"✅ 開始訓練！目標 Epoch: {args.num_epochs}")

    # --- Training Loop(Main) ---
    for epoch in range(start_epoch, args.num_epochs):
        for iteration, img_lowlight in enumerate(train_loader):
            img_lowlight = img_lowlight.to(device)

            optimizer.zero_grad()
            
            # 模型推論
            enhanced_image, A, _ = DCE_net(img_lowlight)

            # --- Loss 計算 ---
            # Changing the weights of each loss to balance the numerical range
            Loss_TV = 200 * L_TV(A)
            Loss_Spa = 1 * torch.mean(L_spatial(enhanced_image, img_lowlight))
            Loss_Col = 5 * torch.mean(L_color(enhanced_image))
            Loss_Exp = 10 * torch.mean(L_exp(enhanced_image))
            Loss_HE = 5 * L_he(enhanced_image)
            #Loss_Fidelity = 10* L_fidelity(enhanced_image, img_lowlight)
            #Remove L2 loss(0522)
            # Total Loss
            loss_total =  Loss_Spa + Loss_Col + Loss_Exp + Loss_TV + Loss_HE #+ Loss_Fidelity

            loss_total.backward()
            optimizer.step()

            # TensorBoard record (Value range of each Loss)
            current_step = epoch * len(train_loader) + iteration
            
            # 將所有 Loss 分門別類記錄下來
            writer.add_scalar('Loss/Total', loss_total.item(), current_step)
            writer.add_scalar('Loss/TV_Smoothness', Loss_TV.item(), current_step)
            writer.add_scalar('Loss/Spatial_Consistency', Loss_Spa.item(), current_step)
            writer.add_scalar('Loss/Color_Constancy', Loss_Col.item(), current_step)
            writer.add_scalar('Loss/Exposure_Control', Loss_Exp.item(), current_step)
            writer.add_scalar('Loss/Histogram_HE', Loss_HE.item(), current_step)
            #writer.add_scalar('Loss/Fidelity_L2', Loss_Fidelity.item(), current_step)

            # 終端機顯示
            if ((iteration+1) % args.display_iter) == 0:
                print(f"Ep {epoch+1}/{args.num_epochs} | Iter {iteration+1} | Total Loss: {loss_total.item():.4f}")

        # 存檔至帶有時間戳記的資料夾[cite: 4]
        if ((epoch+1) % args.snapshot_iter) == 0:
            save_path = os.path.join(snapshots_folder, "Epoch" + str(epoch+1) + '.pth')
            torch.save(DCE_net.state_dict(), save_path)
            print(f"💾 Snapshot saved: {save_path}")

    writer.close()
    print(f"🎉 訓練完成！模型儲存在: {snapshots_folder}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu_id', type=str, default="0")
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--weight_decay', type=float, default=0.0001)
    parser.add_argument('--grad_clip_norm', type=float, default=0.1)
    parser.add_argument('--num_epochs', type=int, default=200) 
    parser.add_argument('--train_batch_size', type=int, default=8)
    parser.add_argument('--val_batch_size', type=int, default=4)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--display_iter', type=int, default=10)
    parser.add_argument('--snapshot_iter', type=int, default=5)
    parser.add_argument('--scale_factor', type=float, default=1.0)
    args = parser.parse_args()

    train(args)