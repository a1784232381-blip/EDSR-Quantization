import cv2
import argparse
import numpy as np
from skimage.metrics import structural_similarity as ssim

def load_image(path, gray=False):
    if gray:
        return cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    else:
        return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)

def compute_ssim(img1, img2, gray=False):
    if gray:
        return ssim(img1, img2)
    else:
        return ssim(img1, img2, channel_axis=-1)  # or multichannel=True in old versions

def compute_psnr(img1, img2):
    mse = np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2)
    if mse == 0:
        return float('inf')
    PIXEL_MAX = 255.0
    return 20 * np.log10(PIXEL_MAX / np.sqrt(mse))

def main():
    parser = argparse.ArgumentParser(description="Compute SSIM and PSNR between two images.")
    parser.add_argument("image1", help="Path to the first image")
    parser.add_argument("image2", help="Path to the second image")
    parser.add_argument("--gray", action="store_true", help="Use grayscale images for metrics")

    args = parser.parse_args()

    # Load images
    img1 = load_image(args.image1, args.gray)
    img2 = load_image(args.image2, args.gray)

    if img1 is None or img2 is None:
        print(f"[ERROR] Failed to read one or both images.")
        return

    if img1.shape != img2.shape:
        print(f"[ERROR] Image size mismatch: {img1.shape} vs {img2.shape}")
        return

    # Compute SSIM
    score_ssim = compute_ssim(img1, img2, args.gray)
    print(f"SSIM: {score_ssim:.4f}")

    # Compute PSNR
    score_psnr = compute_psnr(img1, img2)
    print(f"PSNR: {score_psnr:.2f} dB")

if __name__ == "__main__":
    main()
