import cv2
import numpy as np
import matplotlib.pyplot as plt


def compress_channel(channel, k):
    U, S, Vt = np.linalg.svd(channel, full_matrices=False)
    A_k = U[:, :k] @ np.diag(S[:k]) @ Vt[:k, :]
    energy = (np.sum(S[:k]**2) / np.sum(S**2)) * 100
    return A_k, energy

# 1. Load image and set rank k
img = cv2.imread('photo.jpg', cv2.IMREAD_COLOR)
k = int(input("Please input value of K\n"))

if img is None:
    print("Error: Image not found!")
else:
    # Get image height (m), width (n), and number of channels
    m, n = img.shape[:2]
    channels = 1 if img.ndim == 2 else 3

    # Calculate storage sizes in KB (1 element = 1 byte for uint8 comparison)
    original_elements = m * n * channels
    compressed_elements = k * (m + n + 1) * channels

    orig_kb = original_elements / 1024
    comp_kb = compressed_elements / 1024
    space_saved = (1 - (compressed_elements / original_elements)) * 100

    # Check if grayscale (2D) or color (3D)
    if img.ndim == 2:
        original = img.astype(float)
        A_k, energy = compress_channel(original, k)
        color_map = 'gray'

    elif img.ndim == 3:
        original = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(float)
        R = original[:, :, 0]
        G = original[:, :, 1]
        B = original[:, :, 2]

        R_k, e_r = compress_channel(R, k)
        G_k, e_g = compress_channel(G, k)
        B_k, e_b = compress_channel(B, k)
        
        A_k = np.stack([R_k, G_k, B_k], axis=2)  # height * width * depth
        energy = (e_r + e_g + e_b) / 3
        color_map = None

    A_k_display = np.clip(A_k, 0, 255).astype(np.uint8)

    # compare old vs. compressed new
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].imshow(original.astype(np.uint8), cmap=color_map)
    axes[0].set_title(f"Original Image ({m}x{n})\nSize: {orig_kb:.1f} KB")
    axes[0].axis("off")

    axes[1].imshow(A_k_display, cmap=color_map)
    axes[1].axis("off")
    axes[1].set_title(
        f"Compressed (k = {k}) | Size: {comp_kb:.1f} KB\n"
        f"Energy Preserved: {energy:.2f}% | Space Saved: {space_saved:.2f}%"
    )

    plt.tight_layout()
    plt.show()