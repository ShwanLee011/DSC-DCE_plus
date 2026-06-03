import torch
import torchvision
import os
import numpy as np
from PIL import Image
import glob
import re
import model

def natural_key(s):
    return [int(c) if c.isdigit() else c for c in re.split(r'([0-9]+)', s)]

@torch.no_grad()
def process_velol_branch(device, snapshot_path, input_dir, output_epoch_dir):
    img_list = sorted(
        [f for f in glob.glob(os.path.join(input_dir, "*.*"))
         if f.lower().endswith(('.png', '.jpg', '.jpeg'))],
        key=lambda x: natural_key(os.path.basename(x))
    )

    if not img_list:
        print(f"⚠️  找不到任何圖片 -> {input_dir}")
        return

    os.makedirs(output_epoch_dir, exist_ok=True)
    DCE_net = model.enhance_net_nosci().to(device)
    DCE_net.load_state_dict(torch.load(snapshot_path, map_location=device, weights_only=True))
    DCE_net.eval()

    for idx, image_path in enumerate(img_list):
        img_name = os.path.basename(image_path)
        t = torch.from_numpy(
            np.asarray(Image.open(image_path).convert('RGB')) / 255.0
        ).float().permute(2, 0, 1).unsqueeze(0).to(device)

        output = DCE_net(t)
        enhanced = output[0] if isinstance(output, (list, tuple)) else output
        enhanced = torch.clamp(enhanced, 0, 1)

        out_name = os.path.splitext(img_name)[0] + '.png'
        torchvision.utils.save_image(enhanced, os.path.join(output_epoch_dir, out_name))

if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔥 使用裝置: {device}")

    # 🎯 修正：對齊你的 VS Code 截圖，拿掉多餘的 "VE-LOL" 父資料夾
    velol_base = os.path.join(project_root, "VE-LOL-L")
    cap_input = os.path.join(velol_base, "VE-LOL-L-Cap-Full", "VE-LOL-L-Cap-Low_test")
    syn_input = os.path.join(velol_base, "VE-LOL-L-Syn", "VE-LOL-L-Syn-Low_test")

    if not os.path.exists(cap_input) or not os.path.exists(syn_input):
        print(f"❌ 找不到 VE-LOL 輸入資料夾，請確認路徑結構！")
        print(f"   💡 預期 Cap 路徑: {cap_input}")
        print(f"   💡 預期 Syn 路徑: {syn_input}")
        exit(1)

    # ── 你的權重資料夾 ──────────────────────────
    snapshot_dirs = [
        os.path.join(project_root, "snapshot_20260531_133129_7L_HE5.0"),
        os.path.join(project_root, "snapshot_20260531_113624_7L_HE2.5"),
    ]

    for s_dir in snapshot_dirs:
        if not os.path.exists(s_dir):
            continue

        pth_files = sorted(glob.glob(os.path.join(s_dir, "Epoch*.pth")), key=lambda x: natural_key(os.path.basename(x)))
        if not pth_files: continue

        snapshot_name = os.path.basename(s_dir).replace("snapshot_", "")
        
        # 將結果存在 VE-LOL-L 資料夾內
        result_root = os.path.join(velol_base, f"result_velol_{snapshot_name}")
        os.makedirs(result_root, exist_ok=True)

        print(f"\n{'='*57}\n📂 處理 snapshot: {snapshot_name}\n{'='*57}")

        for pth_path in pth_files:
            epoch_name = os.path.basename(pth_path).replace('.pth', '')
            
            # 分別推論 Cap (Real) 與 Syn
            print(f"📦 {epoch_name} -> Cap & Syn")
            process_velol_branch(device, pth_path, cap_input, os.path.join(result_root, f"{epoch_name}_Cap"))
            process_velol_branch(device, pth_path, syn_input, os.path.join(result_root, f"{epoch_name}_Syn"))

    print(f"\n🎉 所有 VE-LOL 雙支線推論完成！")