"""
train_ablation.py
────────────────────────────────────────────────────────────────
消融實驗訓練腳本。透過 --model_type 和 --use_he 兩個參數，
用一份腳本跑所有五個消融組，snapshot 資料夾自動命名。

執行範例（五個實驗組各跑一次）：
  python new_code/train_ablation.py --model_type A              # 組A：全Conv，無HE
  python new_code/train_ablation.py --model_type B              # 組B：全DSConv，無HE
  python new_code/train_ablation.py --model_type C              # 組C：Hybrid，無HE
  python new_code/train_ablation.py --model_type D --use_he     # 組D：全Conv，有HE
  python new_code/train_ablation.py --model_type E --use_he     # 組E：Hybrid，有HE（完整版）

自動產生的 snapshot 資料夾命名範例：
  snapshot_ablation_20260601_120000_A_noHE
  snapshot_ablation_20260601_120000_B_noHE
  snapshot_ablation_20260601_120000_C_noHE
  snapshot_ablation_20260601_120000_D_HE
  snapshot_ablation_20260601_120000_E_HE
【接關訓練範例】(假設中斷在 Epoch 180)
  python new_code/train_ablation.py --model_type C --resume_dir snapshot_ablation_20260602_164918_C_noHE --resume_epoch 180
────────────────────────────────────────────────────────────────
"""

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import argparse
import os
import re
import datetime
from torch.utils.tensorboard import SummaryWriter

import model_ablation
import model as model_E   # 完整版（E 組）
import loss
import dataloader


def build_model(model_type):
    """根據 model_type 回傳對應的模型實例"""
    m = {
        'A': model_ablation.enhance_net_A,
        'B': model_ablation.enhance_net_B,
        'C': model_ablation.enhance_net_C,
        'D': model_ablation.enhance_net_D,
        'E': model_E.enhance_net_nosci,
    }.get(model_type.upper())
    if m is None:
        raise ValueError(f"未知的 model_type: {model_type}，請選 A/B/C/D/E")
    return m()


def train(args):
    # ── 1. 路徑與接關狀態設定 ─────────────────────────────────
    script_dir   = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    train_images_path = os.path.join(project_root, "LOLv2", "Train")
    
    current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    he_tag       = "HE" if args.use_he else "noHE"
    exp_tag      = f"{args.model_type.upper()}_{he_tag}"

    start_epoch = 47
    if args.resume_dir and args.resume_epoch > 0:
        # 啟動接關模式
        snapshots_folder = os.path.join(project_root, args.resume_dir)
        resume_weights   = os.path.join(snapshots_folder, f"Epoch{args.resume_epoch}.pth")
        
        if not os.path.exists(resume_weights):
            print(f"❌ 錯誤：找不到指定的接關權重檔 -> {resume_weights}")
            return
            
        print(f"🔄 【接關模式啟動】將從 {args.resume_dir} 的 Epoch {args.resume_epoch} 繼續訓練...")
        log_dir = os.path.join(project_root, "runs", f"ablation_{args.resume_dir}_resumed_{current_time}")
        start_epoch = args.resume_epoch
    else:
        # 全新訓練模式
        snapshots_folder = os.path.join(project_root, f"snapshot_ablation_{current_time}_{exp_tag}")
        os.makedirs(snapshots_folder, exist_ok=True)
        log_dir = os.path.join(project_root, "runs", f"ablation_{exp_tag}_{current_time}")
        print("💡 從頭開始全新訓練 (Epoch 0)")

    os.makedirs(os.path.join(project_root, "runs"), exist_ok=True)

    print(f"{'='*57}")
    print(f"🧪 消融實驗組：{exp_tag}")
    print(f"   架構類型 : {args.model_type.upper()}")
    print(f"   L_HE     : {'✅ 啟用' if args.use_he else '❌ 停用'}")
    print(f"   Snapshot : {snapshots_folder}")
    print(f"{'='*57}")

    # ── 2. 裝置與模型 ────────────────────────────────────────
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu_id)
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net     = build_model(args.model_type).to(device)

    # 印出參數量（方便論文填表）
    n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"🔥 Device: {device}  |  參數量: {n_params:,}")

    # 載入接關權重
    if start_epoch > 0:
        net.load_state_dict(torch.load(resume_weights, map_location=device))
        print(f"✅ 成功載入權重：Epoch {start_epoch}")

    # ── 3. DataLoader ────────────────────────────────────────
    train_dataset = dataloader.lowlight_loader(train_images_path)
    train_loader  = DataLoader(
        train_dataset,
        batch_size  = args.train_batch_size,
        shuffle     = True,
        num_workers = args.num_workers,
        pin_memory  = True,
    )

    # ── 4. Loss & Optimizer ──────────────────────────────────
    L_color   = loss.L_Color()
    L_spatial = loss.L_Spatial()
    L_exp     = loss.L_Exp(16, 0.6)
    L_TV      = loss.L_TV()
    L_he      = loss.L_HE() if args.use_he else None

    optimizer = optim.Adam(net.parameters(),
                           lr=args.lr, weight_decay=args.weight_decay)
    net.train()
    writer = SummaryWriter(log_dir)
    print(f"✅ 開始訓練！目標 Epoch: {args.num_epochs}")

    # ── 5. Training Loop ─────────────────────────────────────
    for epoch in range(start_epoch, args.num_epochs):
        for iteration, img_lowlight in enumerate(train_loader):
            img_lowlight = img_lowlight.to(device)
            optimizer.zero_grad()

            enhanced_image, A = net(img_lowlight)

            Loss_TV  = 200 * L_TV(A)
            Loss_Spa = 1   * torch.mean(L_spatial(enhanced_image, img_lowlight))
            Loss_Col = 5   * torch.mean(L_color(enhanced_image))
            Loss_Exp = 10  * torch.mean(L_exp(enhanced_image))

            loss_total = Loss_Spa + Loss_Col + Loss_Exp + Loss_TV

            # L_HE：只有 --use_he 時才加入
            if L_he is not None:
                Loss_HE     = 2.5 * L_he(enhanced_image)
                loss_total  = loss_total + Loss_HE
            else:
                Loss_HE = torch.tensor(0.0)

            loss_total.backward()
            optimizer.step()

            step = epoch * len(train_loader) + iteration
            writer.add_scalar('Loss/Total',               loss_total.item(), step)
            writer.add_scalar('Loss/TV_Smoothness',       Loss_TV.item(),    step)
            writer.add_scalar('Loss/Spatial_Consistency', Loss_Spa.item(),   step)
            writer.add_scalar('Loss/Color_Constancy',     Loss_Col.item(),   step)
            writer.add_scalar('Loss/Exposure_Control',    Loss_Exp.item(),   step)
            
            if args.use_he:
                writer.add_scalar('Loss/Histogram_HE',    Loss_HE.item(),    step)

            if (iteration + 1) % args.display_iter == 0:
                he_str = f"  HE={Loss_HE.item():.4f}" if args.use_he else ""
                print(f"[{exp_tag}] Ep {epoch+1}/{args.num_epochs} | "
                      f"Iter {iteration+1} | Loss={loss_total.item():.4f}{he_str}")

        if (epoch + 1) % args.snapshot_iter == 0:
            save_path = os.path.join(snapshots_folder, f"Epoch{epoch+1}.pth")
            torch.save(net.state_dict(), save_path)
            print(f"💾 Saved: {save_path}")

    writer.close()
    print(f"🎉 [{exp_tag}] 訓練完成！→ {snapshots_folder}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_type',       type=str,   required=True,
                        choices=['A','B','C','D','E'],
                        help="消融組別：A=全Conv無HE, B=全DS無HE, "
                             "C=Hybrid無HE, D=全Conv有HE, E=完整版")
    parser.add_argument('--use_he',           action='store_true',
                        help="加入 L_HE loss（D、E 組需加此旗標）")
    
    # 🎯 新增的接關參數
    parser.add_argument('--resume_dir',       type=str,   default=None,
                        help="要接關的資料夾名稱 (例如: snapshot_ablation_20260602_164918_C_noHE)")
    parser.add_argument('--resume_epoch',     type=int,   default=0,
                        help="從哪個 Epoch 開始接續訓練 (例如: 180)")

    parser.add_argument('--gpu_id',           type=str,   default="0")
    parser.add_argument('--lr',               type=float, default=0.0001)
    parser.add_argument('--weight_decay',     type=float, default=0.0001)
    parser.add_argument('--num_epochs',       type=int,   default=48)
    parser.add_argument('--train_batch_size', type=int,   default=8)
    parser.add_argument('--num_workers',      type=int,   default=2)
    parser.add_argument('--display_iter',     type=int,   default=10)
    parser.add_argument('--snapshot_iter',    type=int,   default=1)
    args = parser.parse_args()
    
    train(args)