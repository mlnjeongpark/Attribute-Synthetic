"""Degrade images recursively and save adjacent *_degraded.jpg files."""

import argparse
import hashlib
from pathlib import Path
import cv2
import numpy as np
import random


# ============================================================
# 1. Basic Degradation Functions
# ============================================================

def add_gaussian_noise(img, sigma=8):
    """Add Gaussian noise to an image."""
    noise = np.random.normal(
        0, sigma, img.shape
    ).astype(np.float32)

    noisy = img.astype(np.float32) + noise

    return np.clip(noisy, 0, 255).astype(np.uint8)


def add_motion_blur(img, ksize=7, angle=0):
    """Apply directional motion blur."""
    kernel = np.zeros((ksize, ksize), dtype=np.float32)

    kernel[ksize // 2, :] = 1.0

    M = cv2.getRotationMatrix2D(
        (ksize / 2, ksize / 2),
        angle,
        1.0
    )

    kernel = cv2.warpAffine(
        kernel,
        M,
        (ksize, ksize)
    )

    kernel /= (kernel.sum() + 1e-8)

    return cv2.filter2D(img, -1, kernel)


def jpeg_compress(img, quality=30):
    """Apply JPEG compression artifacts."""
    encode_param = [
        int(cv2.IMWRITE_JPEG_QUALITY),
        quality
    ]

    success, encimg = cv2.imencode(
        ".jpg",
        img,
        encode_param
    )

    if not success:
        return img

    return cv2.imdecode(encimg, cv2.IMREAD_COLOR)


def change_brightness_contrast(img, alpha=0.9, beta=-10):
    """Adjust brightness and contrast."""
    return cv2.convertScaleAbs(
        img,
        alpha=alpha,
        beta=beta
    )


def apply_gamma(img, gamma=1.2):
    """Apply gamma correction."""
    inv_gamma = 1.0 / gamma

    table = np.array([
        ((i / 255.0) ** inv_gamma) * 255
        for i in range(256)
    ]).astype(np.uint8)

    return cv2.LUT(img, table)


def desaturate(img, sat_scale=0.85):
    """Reduce image saturation."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    hsv = hsv.astype(np.float32)

    hsv[:, :, 1] *= sat_scale
    hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)

    hsv = hsv.astype(np.uint8)

    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


# ============================================================
# 2. Severity Configuration
# ============================================================

DEGRADATION_CONFIG = {

    "light": {
        "scale_range": (0.45, 0.70),
        "blur_choices": [3, 5],
        "noise_range": (3, 8),
        "jpeg_range": (35, 55),
        "alpha_range": (0.90, 1.00),
        "beta_range": (-12, 5),
        "gamma_range": (1.00, 1.15),
        "sat_range": (0.85, 1.00),
    },

    "medium": {
        "scale_range": (0.28, 0.50),
        "blur_choices": [3, 5, 7],
        "noise_range": (5, 12),
        "jpeg_range": (22, 40),
        "alpha_range": (0.82, 0.98),
        "beta_range": (-20, 3),
        "gamma_range": (1.05, 1.25),
        "sat_range": (0.75, 0.95),
    },

    "strong": {
        "scale_range": (0.18, 0.35),
        "blur_choices": [5, 7, 9],
        "noise_range": (8, 18),
        "jpeg_range": (15, 30),
        "alpha_range": (0.75, 0.95),
        "beta_range": (-30, 0),
        "gamma_range": (1.10, 1.35),
        "sat_range": (0.60, 0.85),
    }
}


# ============================================================
# 3. Main CCTV Degradation Function
# ============================================================

def cctv_degrade(img, severity="medium"):
    """
    Apply CCTV-style image degradation.

    Args:
        img: Input BGR image (uint8).
        severity: 'light', 'medium', or 'strong'.

    Returns:
        Degraded BGR image.
    """

    if severity not in DEGRADATION_CONFIG:
        raise ValueError(
            "severity must be light, medium, or strong"
        )

    cfg = DEGRADATION_CONFIG[severity]

    h, w = img.shape[:2]

    # --------------------------------------------------------
    # 1. Downsampling and Upsampling
    # --------------------------------------------------------

    scale = random.uniform(*cfg["scale_range"])

    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    img = cv2.resize(
        img,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    img = cv2.resize(
        img,
        (w, h),
        interpolation=cv2.INTER_LINEAR
    )

    # --------------------------------------------------------
    # 2. Motion Blur
    # --------------------------------------------------------

    ksize = random.choice(cfg["blur_choices"])

    img = add_motion_blur(
        img,
        ksize=ksize
    )

    # --------------------------------------------------------
    # 3. Gaussian Noise
    # --------------------------------------------------------

    sigma = random.uniform(*cfg["noise_range"])

    img = add_gaussian_noise(
        img,
        sigma=sigma
    )

    # --------------------------------------------------------
    # 4. JPEG Compression
    # --------------------------------------------------------

    quality = random.randint(*cfg["jpeg_range"])

    img = jpeg_compress(
        img,
        quality=quality
    )

    # --------------------------------------------------------
    # 5. Brightness and Contrast
    # --------------------------------------------------------

    alpha = random.uniform(*cfg["alpha_range"])
    beta = random.uniform(*cfg["beta_range"])

    img = change_brightness_contrast(
        img,
        alpha=alpha,
        beta=beta
    )

    # --------------------------------------------------------
    # 6. Gamma Correction
    # --------------------------------------------------------

    gamma = random.uniform(*cfg["gamma_range"])

    img = apply_gamma(
        img,
        gamma=gamma
    )

    # --------------------------------------------------------
    # 7. Desaturation
    # --------------------------------------------------------

    sat_scale = random.uniform(*cfg["sat_range"])

    img = desaturate(
        img,
        sat_scale=sat_scale
    )

    return img


# ============================================================
# 4. Batch Processing
# ============================================================

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def degrade_directory(input_dir, severity="medium", seed=0, overwrite=False):
    """Process all source images once, preserving their paths and dimensions."""
    input_dir = Path(input_dir).expanduser().resolve()
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {input_dir}")
    if severity not in DEGRADATION_CONFIG:
        raise ValueError("severity must be light, medium, or strong")

    sources = sorted(
        path for path in input_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
        and not path.stem.lower().endswith("_degraded")
    )
    if not sources:
        raise FileNotFoundError(f"No input images found in: {input_dir}")

    destinations = {}
    for source in sources:
        destination = source.with_name(f"{source.stem}_degraded.jpg")
        if destination in destinations:
            raise ValueError(
                f"Inputs share the same output name: {destinations[destination]} and {source}"
            )
        destinations[destination] = source

    processed = 0
    skipped = 0
    for destination, source in destinations.items():
        if destination.exists() and not overwrite:
            skipped += 1
            continue
        img = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Cannot load image: {source}")

        # Keep each image reproducible even when other outputs already exist.
        relative_path = source.relative_to(input_dir).as_posix()
        image_seed = int.from_bytes(
            hashlib.sha256(f"{seed}:{relative_path}".encode("utf-8")).digest()[:4],
            "big",
        )
        random.seed(image_seed)
        np.random.seed(image_seed)
        degraded = cctv_degrade(img, severity=severity)
        if not cv2.imwrite(str(destination), degraded, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError(f"Cannot save image: {destination}")
        processed += 1
        print(f"[{processed}] {destination}")

    return {"processed": processed, "skipped": skipped}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, required=True, help="Directory containing source images")
    parser.add_argument("--severity", choices=sorted(DEGRADATION_CONFIG), default="medium")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing *_degraded.jpg outputs")
    args = parser.parse_args()
    try:
        result = degrade_directory(args.input_dir, args.severity, args.seed, args.overwrite)
    except (FileNotFoundError, ValueError, OSError) as error:
        parser.error(str(error))
    print(f'CCTV degradation completed: {result["processed"]} saved, {result["skipped"]} existing outputs skipped.')


if __name__ == "__main__":
    main()
