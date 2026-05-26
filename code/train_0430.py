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
    # 自動抓取當前腳本位置，往上一層找到 project root
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    
    train_images_path = os.path.join(project_root, "data", "train")
    snapshots_folder = os.path.join(project_root, "snapshots_0430")
    # 取得當下時間，格式例如：20260223_103000
    current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    # 把時間加到資料夾名稱後面
    log_dir = os.path.join(project_root, "runs", f"DSC_DCE+_{current_time}")
    # 防呆機制
    if not os.path.exists(snapshots_folder):
        os.makedirs(snapshots_folder)
    
    # 清除舊 log (可選)
    # 注意：如果是接關訓練，建議不要清除 Log，不然 TensorBoard 前面的曲線會不見
    # 這裡我先註解掉清除功能，保留歷史紀錄
    # if os.path.exists(log_dir):
    #     try:
    #         shutil.rmtree(log_dir)
    #     except:
    #         pass

    print(f"🚀 專案路徑: {project_root}")
    print(f"📂 訓練資料: {train_images_path}")

    # --- 裝置與模型 ---
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu_id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 Device: {device}")

    scale_factor = args.scale_factor
    # 呼叫 model.py 裡的 O-Net
    DCE_net = model.enhance_net_nosci(scale_factor).to(device)
    
    # 👇👇👇【新增：接關功能】👇👇👇
    start_epoch = 0
    ''''
    # 指定要讀取的存檔 (這裡設為 Epoch130.pth)
    resume_weights = os.path.join(snapshots_folder, "Epoch130.pth")
    
    if os.path.exists(resume_weights):
        print("="*50)
        print(f"🔄 發現存檔：{resume_weights}")
        print(f"🚀 正在載入權重，準備從 Epoch {resume_weights} 繼續訓練！")
        print("="*50)
        # 載入權重
        DCE_net.load_state_dict(torch.load(resume_weights))
        # 設定新的起點
        start_epoch = 130
    else:
        print("⚠️ 沒找到 Epoch130.pth，將從頭開始訓練 (Epoch 0)！")
    # 👆👆👆【新增結束】👆👆👆
    '''
    # --- DataLoader ---
    # 增加 num_workers=0 避免 Windows 下的多執行緒錯誤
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
    #L_fidelity = loss.L_Fidelity()

    optimizer = optim.Adam(DCE_net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    DCE_net.train()
    writer = SummaryWriter(log_dir)
    print(f"✅ 開始訓練！目標 Epoch: {args.num_epochs}")

    # 👇👇👇【修改：迴圈範圍】從 start_epoch 開始 👇👇👇
    for epoch in range(start_epoch, args.num_epochs):
        for iteration, img_lowlight in enumerate(train_loader):
            img_lowlight = img_lowlight.to(device)

            optimizer.zero_grad()
            
            # 接 3 個回傳值
            enhanced_image, A, _ = DCE_net(img_lowlight)

            # --- Loss 計算 ---
            Loss_TV = 200 * L_TV(A)
            Loss_Spa = 1 * torch.mean(L_spatial(enhanced_image, img_lowlight))
            Loss_Col = 5 * torch.mean(L_color(enhanced_image))
            Loss_Exp = 10 * torch.mean(L_exp(enhanced_image))
            
            # 新 Loss 的權重計算
            Loss_HE = 1.0 * L_he(enhanced_image)
            #Loss_Fidelity = 0.5 * L_fidelity(enhanced_image, img_lowlight)
            #Without using fidelity loss
            # 總 Loss
            loss_total =  Loss_Spa + Loss_Col + Loss_Exp +Loss_TV + Loss_HE #+ Loss_Fidelity

            loss_total.backward()
            optimizer.step()

            # --- TensorBoard 紀錄 ---
            if ((iteration+1) % args.display_iter) == 0:
                print(f"Ep {epoch+1}/{args.num_epochs} | Iter {iteration+1} | Loss: {loss_total.item():.4f}")
                
            current_step = epoch * len(train_loader) + iteration
            writer.add_scalar('Loss/Total', loss_total.item(), current_step)
            #writer.add_scalar('Loss/Fidelity', Loss_Fidelity.item(), current_step)
            writer.add_scalar('Loss/HE', Loss_HE.item(), current_step)

        # 存檔
        if ((epoch+1) % args.snapshot_iter) == 0:
            save_path = os.path.join(snapshots_folder, "Epoch" + str(epoch+1) + '.pth')
            torch.save(DCE_net.state_dict(), save_path)
            print(f"💾 Snapshot saved: {save_path}")

    writer.close()
    print("🎉 訓練結束！")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu_id', type=str, default="0")
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--weight_decay', type=float, default=0.0002) #changed to 0.0002
    parser.add_argument('--grad_clip_norm', type=float, default=0.1)
    
    # 👇👇👇【修改：預設 Epoch 改為 200】👇👇👇
    parser.add_argument('--num_epochs', type=int, default=300) 
    
    parser.add_argument('--train_batch_size', type=int, default=16) #changed to 16
    parser.add_argument('--val_batch_size', type=int, default=4)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--display_iter', type=int, default=10)
    parser.add_argument('--snapshot_iter', type=int, default=5)
    parser.add_argument('--scale_factor', type=float, default=1.0)
    args = parser.parse_args()

    train(args)