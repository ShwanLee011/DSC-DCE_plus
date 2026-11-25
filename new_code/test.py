import torch
import torchvision
import os
import sys
import numpy as np
from PIL import Image
import glob
import re
import argparse

script_dir   = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)   # new_code 的上一層才是 My_Master_Project       # ← script 與 data/ 同層
sys.path.append(script_dir)


def get_epoch_range(snapshot_dir):
    pth_files = glob.glob(os.path.join(snapshot_dir, "Epoch*.pth"))
    if not pth_files:
        return None, None
    epochs = [int(re.findall(r'\d+', os.path.basename(f))[0]) for f in pth_files]
    return min(epochs), max(epochs)


@torch.no_grad()
def inference_for_epoch(epoch, device, snapshot_dir, test_dir, result_dir):
    snapshot_path = os.path.join(snapshot_dir, f"Epoch{epoch}.pth")
    if not os.path.exists(snapshot_path):
        return False

    save_folder = os.path.join(result_dir, f"Epoch{epoch}")
    os.makedirs(save_folder, exist_ok=True)

    import model as model_lib
    DCE_net = model_lib.enhance_net_nosci().to(device)   # ← 對應修正後的類別名

    try:
        DCE_net.load_state_dict(
            torch.load(snapshot_path, map_location=device, weights_only=True))
    except Exception as e:
        print(f"❌ Epoch {epoch} 載入失敗: {e}")
        return False

    DCE_net.eval()

    img_list = sorted([f for f in glob.glob(os.path.join(test_dir, "*"))
                       if f.lower().endswith(('.png', '.jpg', '.jpeg'))])

    for image_path in img_list:
        img = Image.open(image_path).convert('RGB')
        t   = torch.from_numpy(np.asarray(img) / 255.0).float()
        t   = t.permute(2, 0, 1).unsqueeze(0).to(device)

        output   = DCE_net(t)
        enhanced = output[0] if isinstance(output, (list, tuple)) else output
        enhanced = torch.clamp(enhanced, 0, 1)

        out_name = os.path.splitext(os.path.basename(image_path))[0] + '.png'
        torchvision.utils.save_image(enhanced, os.path.join(save_folder, out_name))

    print(f"✅ Epoch {epoch} 完成 → {save_folder}")
    return True


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--snapshot_folder', type=str, required=True,
                        help="snapshot 資料夾名稱（相對於專案根目錄）")
    parser.add_argument('--test_dir', type=str, default="",
                    help="測試圖片路徑，留空則使用預設 data/test_data")
    parser.add_argument('--step', type=int, default=1,
                        help="每隔幾個 Epoch 測一次")
    args = parser.parse_args()

    device       = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    snapshot_dir = os.path.join(project_root, args.snapshot_folder)
    test_dir = args.test_dir if args.test_dir else os.path.join(project_root, "data", "test_data")

    # result 資料夾：把 snapshot 換成 result
    result_dir = os.path.join(project_root,
                              args.snapshot_folder.replace("snapshot", "result_lolv1"))

    start_epoch, end_epoch = get_epoch_range(snapshot_dir)
    if start_epoch is None:
        print(f"❌ 在 {snapshot_dir} 找不到任何 Epoch*.pth")
        sys.exit(1)

    print(f"🎬 範圍: Epoch {start_epoch} ~ {end_epoch}，step={args.step}")
    print(f"📂 測試圖片 : {test_dir}")
    print(f"📁 結果輸出 : {result_dir}")

    for epoch in range(start_epoch, end_epoch + 1, args.step):
        inference_for_epoch(epoch, device, snapshot_dir, test_dir, result_dir)

    print("🎉 全部完成！")
