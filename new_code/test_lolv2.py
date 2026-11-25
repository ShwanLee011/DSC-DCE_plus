import torch
import torchvision
import os
import numpy as np
from PIL import Image
import glob
import re
import model  # DSE-DCE+ 架構


def natural_key(s):
    return [int(c) if c.isdigit() else c for c in re.split(r'([0-9]+)', s)]


def process_lolv2_batch(dataset_type, device, snapshot_path, output_base_dir, project_root):
    """
    dataset_type: 'Real_captured' 或 'Synthetic'
    對 LOLv2/{dataset_type}/Test/Low 下所有圖做推論，結果存到 output_base_dir 子資料夾
    """
    input_dir = os.path.join(project_root, "LOLv2", dataset_type, "Test", "Low")

    if not os.path.exists(input_dir):
        print(f"❌ 找不到輸入資料夾 -> {os.path.abspath(input_dir)}")
        return

    img_list = sorted([f for f in glob.glob(os.path.join(input_dir, "*.*"))
                       if f.lower().endswith(('.png', '.jpg', '.jpeg'))])

    if not img_list:
        print(f"⚠️  {dataset_type}/Test/Low 內沒有找到任何有效影像")
        return

    # 輸出子資料夾以 snapshot 檔名命名
    model_name = os.path.basename(snapshot_path).replace('.pth', '')
    output_dir = os.path.join(output_base_dir, f"result_lolv2_{dataset_type}_{model_name}")
    os.makedirs(output_dir, exist_ok=True)

    print(f"   🔄 [{dataset_type}] {model_name} → {os.path.basename(output_dir)}")

    # ── 載入模型（只在此處做一次，不在迴圈裡重建）────────────────
    DCE_net = model.enhance_net_nosci().to(device)
    DCE_net.load_state_dict(
        torch.load(snapshot_path, map_location=device, weights_only=True))
    DCE_net.eval()

    with torch.no_grad():
        for image_path in img_list:
            img_name = os.path.basename(image_path)

            # 讀圖 → tensor
            data_lowlight = Image.open(image_path).convert('RGB')
            t = torch.from_numpy(np.asarray(data_lowlight) / 255.0).float()
            t = t.permute(2, 0, 1).unsqueeze(0).to(device)

            # Forward
            output = DCE_net(t)
            enhanced_image = output[0] if isinstance(output, (list, tuple)) else output
            enhanced_image = torch.clamp(enhanced_image, 0, 1)

            # 儲存（保留原始副檔名）
            save_path = os.path.join(output_dir, img_name)
            torchvision.utils.save_image(enhanced_image, save_path)

    print(f"   ✅ 完成，共 {len(img_list)} 張")


if __name__ == '__main__':
    script_dir   = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)   # D:\My_Master_Project\
    device       = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔥 使用裝置: {device}")
    print(f"📁 project_root: {project_root}")

    # ── 要跑的 snapshot 資料夾清單（直接填絕對路徑）────────────
    snapshot_dirs = [
        #r"D:\My_Master_Project\snapshot_20261014_090700_HE2.5_lol2"
        r"D:\My_Master_Project\snapshot_ablation_20261024_231556_A_noHE",
        r"D:\My_Master_Project\snapshot_ablation_20261024_234614_B_noHE",
        r"D:\My_Master_Project\snapshot_ablation_20261025_075512_D_HE",
        r"D:\My_Master_Project\snapshot_ablation_20261025_084520_E_HE"
        #r"D:\My_Master_Project\snapshot_20261014_131009_HE2.5_lol12"
    ]

    for s_dir in snapshot_dirs:
        if not os.path.exists(s_dir):
            print(f"❌ 找不到權重資料夾，跳過 -> {s_dir}")
            continue

        # pth 檔案排序（Epoch5 排在 Epoch10 前面）
        pth_files = sorted(
            glob.glob(os.path.join(s_dir, "Epoch*.pth")),
            key=lambda x: natural_key(os.path.basename(x))
        )

        if not pth_files:
            print(f"⚠️  資料夾內沒有任何 .pth 檔案 -> {os.path.basename(s_dir)}")
            continue

        # output 根目錄：snapshot_ 前綴換成 result_lol2_snapshot_
        folder_name     = os.path.basename(s_dir).replace("snapshot_", "result_lol2_snapshot_")
        output_base_dir = os.path.join(project_root, "data", folder_name)
        os.makedirs(output_base_dir, exist_ok=True)

        print(f"\n{'='*57}")
        print(f"📂 權重資料夾 : {os.path.basename(s_dir)}")
        print(f"📂 輸出根目錄 : {output_base_dir}")
        print(f"{'='*57}")

        for pth_path in pth_files:
            print(f"📦 處理權重: {os.path.basename(pth_path)}")
            process_lolv2_batch("Real_captured", device, pth_path, output_base_dir, project_root)
            process_lolv2_batch("Synthetic",     device, pth_path, output_base_dir, project_root)

    print(f"\n🎉 所有快照資料夾的轉圖分裝已全部完成！")