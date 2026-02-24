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
    # --- 路徑設定 ---
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    
    train_images_path = os.path.join(project_root, "data", "train")
    
    # 【來源】原本的存檔位置 (唯讀)
    src_snapshots = os.path.join(project_root, "snapshots")
    
    # 【目的】新的存檔位置 (寫入) -> 這樣就不會混在一起
    dst_snapshots = os.path.join(project_root, "snapshots_0207")
    # 取得當下時間，格式例如：20260223_103000
    current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    # 把時間加到資料夾名稱後面
    log_dir = os.path.join(project_root, "runs", f"O_Net_Final_{current_time}")

    # 自動建立新資料夾
    if not os.path.exists(dst_snapshots):
        os.makedirs(dst_snapshots)
        print(f"📂 建立新存檔資料夾: {dst_snapshots}")
    
    print(f"🚀 專案路徑: {project_root}")
    
    # --- 裝置與模型 ---
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu_id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 Device: {device}")

    scale_factor = args.scale_factor
    DCE_net = model.enhance_net_nosci(scale_factor).to(device)
    
    # --- 載入權重邏輯 (優先找 95，沒有就找 100) ---
    start_epoch = 115 # 預設起始點
    
    resume_path_115 = os.path.join(src_snapshots, "Epoch115.pth")
    resume_path_125 = os.path.join(src_snapshots, "Epoch125.pth")

    if os.path.exists(resume_path_115):
        print(f"✅ 讀取 Epoch 115: {resume_path_115}")
        DCE_net.load_state_dict(torch.load(resume_path_115))
        start_epoch = 115

    elif os.path.exists(resume_path_125):
        print(f"⚠️ 沒看到 115，改讀取 Epoch 125: {resume_path_125}")
        DCE_net.load_state_dict(torch.load(resume_path_125))
        start_epoch = 125
    else:
        print("❌ 錯誤：找不到 Epoch 115 也找不到 Epoch 125，請確認原始 snapshots 資料夾！")
        return # 直接結束

    # --- 強制設定微調參數 ---
    target_epoch =125 # 跑到 105 為止
    save_iter = 1      # 每 1 個 Epoch 都存！
    
    print(f"🎯 微調任務啟動：從 Epoch {start_epoch} 跑到 Epoch {target_epoch-1}")
    print(f"💾 存檔頻率：每 {save_iter} Epoch 存一次")

    # --- DataLoader ---
    train_dataset = dataloader.lowlight_loader(train_images_path)
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.train_batch_size, 
        shuffle=True, 
        num_workers=args.num_workers, 
        pin_memory=True
    )

    # --- Loss 初始化 ---
    L_color = loss.L_Color()
    L_spatial = loss.L_Spatial()
    L_exp = loss.L_Exp(16, 0.6)
    L_TV = loss.L_TV()
    L_he = loss.L_HE()
    L_fidelity = loss.L_Fidelity()

    optimizer = optim.Adam(DCE_net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    DCE_net.train()
    writer = SummaryWriter(log_dir)

    # --- 訓練迴圈 ---
    for epoch in range(start_epoch, target_epoch):
        for iteration, img_lowlight in enumerate(train_loader):
            img_lowlight = img_lowlight.to(device)

            optimizer.zero_grad()
            
            enhanced_image, A, A_inv = DCE_net(img_lowlight)

            Loss_TV = 200 * L_TV(A)
            Loss_Spa = 1 * torch.mean(L_spatial(enhanced_image, img_lowlight))
            Loss_Col = 5 * torch.mean(L_color(enhanced_image))
            Loss_Exp = 10 * torch.mean(L_exp(enhanced_image))
            Loss_HE = 1.0 * L_he(enhanced_image)
            Loss_Fidelity = 0.5 * L_fidelity(enhanced_image, img_lowlight)

            loss_total = Loss_TV + Loss_Spa + Loss_Col + Loss_Exp + Loss_HE + Loss_Fidelity

            loss_total.backward()
            optimizer.step()

            if ((iteration+1) % args.display_iter) == 0:
                print(f"Ep {epoch+1}/{target_epoch-1} | Iter {iteration+1} | Loss: {loss_total.item():.4f}")
                
            current_step = epoch * len(train_loader) + iteration
            writer.add_scalar('Loss/Total', loss_total.item(), current_step)

        # 【關鍵存檔邏輯】存到新資料夾，且每代都存
        if ((epoch+1) % save_iter) == 0:
            save_path = os.path.join(dst_snapshots, "Epoch" + str(epoch+1) + '.pth')
            torch.save(DCE_net.state_dict(), save_path)
            print(f"💾 Snapshot saved: {save_path}")

    writer.close()
    print("🎉 微調結束！請去 snapshots_fine_tune 資料夾挑選最佳模型。")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu_id', type=str, default="0")
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--weight_decay', type=float, default=0.0001)
    parser.add_argument('--train_batch_size', type=int, default=8)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--display_iter', type=int, default=10)
    parser.add_argument('--scale_factor', type=float, default=1.0)
    args = parser.parse_args()

    train(args)