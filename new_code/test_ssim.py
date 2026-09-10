import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr


def load_image(path):
    img = Image.open(path).convert("RGB")
    img = np.asarray(img).astype(np.float32) / 255.0
    return img


def evaluate(name, enhanced_path, gt_path):

    enhanced = load_image(enhanced_path)
    gt = load_image(gt_path)

    if enhanced.shape != gt.shape:
        raise ValueError(
            f"Image size mismatch:\n"
            f"Enhanced: {enhanced.shape}\n"
            f"GT: {gt.shape}"
        )

    ssim_value = ssim(
        gt,
        enhanced,
        data_range=1.0,
        channel_axis=2
    )

    psnr_value = psnr(
        gt,
        enhanced,
        data_range=1.0
    )

    mae_value = np.mean(np.abs(gt - enhanced))


    print("=" * 50)
    print(f"Model : {name}")
    print(f"Image : {enhanced_path}")
    print("-" * 50)
    print(f"SSIM : {ssim_value:.6f}")
    print(f"PSNR : {psnr_value:.4f} dB")
    print(f"MAE  : {mae_value:.6f}")
    print("=" * 50)



if __name__ == "__main__":

    enhanced_path_1 = r"D:\My_Master_Project\result_ablation_LOLv2_20260602_210231_E_HE\Epoch105\low00775.png"

    enhanced_path_2 = r"D:\My_Master_Project\result_ablation_LOLv2_20260602_210231_E_HE\Epoch195\low00775.png"

    gt_path = r"D:\My_Master_Project\data\test_lolv2_real_gt\normal00775.png"


    evaluate(
        "Epoch105",
        enhanced_path_1,
        gt_path
    )

    evaluate(
        "Epoch190",
        enhanced_path_2,
        gt_path
    )