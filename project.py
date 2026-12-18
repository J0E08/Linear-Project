import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps


def compress_channel(channel, k):
  U, S, Vt = np.linalg.svd(channel, full_matrices=False)
  A_k = U[:, :k] @ np.diag(S[:k]) @ Vt[:k, :]
  energy = (np.sum(S[:k] ** 2) / np.sum(S**2)) * 100
  return A_k, energy


# 1. Load image, auto-rotate using phone EXIF data, and keep original channels (L, LA, RGB, RGBA)
try:
  pil_img = ImageOps.exif_transpose(Image.open('photo.jpg'))
  img = np.array(pil_img)
except FileNotFoundError:
  img = None

k = int(input('Please input value of K\n'))

if img is None:
  print('Error: Image not found!')
else:
  # Get image height (m), width (n), and number of channels
  m, n = img.shape[:2]
  channels = 1 if img.ndim == 2 else img.shape[2]

  # Calculate storage sizes in KB (1 element = 1 byte for uint8 comparison)
  original_elements = m * n * channels
  compressed_elements = k * (m + n + 1) * channels

  orig_kb = original_elements / 1024
  comp_kb = compressed_elements / 1024
  space_saved = (1 - (compressed_elements / original_elements)) * 100

  # Grayscale (L, c = 1)
  if channels == 1:
    original = img.astype(float)
    A_k, energy = compress_channel(original, k)
    orig_display = original.astype(np.uint8)
    A_k_display = np.clip(A_k, 0, 255).astype(np.uint8)
    color_map = 'gray'

  # Transparent Grayscale (LA, c = 2)
  elif channels == 2:
    L = img[:, :, 0].astype(float)
    A = img[:, :, 1].astype(float)

    L_k, e_l = compress_channel(L, k)
    A_ch_k, e_a = compress_channel(A, k)

    # Stack as RGBA so matplotlib renders grayscale with transparency correctly
    orig_display = np.stack([L, L, L, A], axis=2).astype(np.uint8)
    L_k_disp = np.clip(L_k, 0, 255).astype(np.uint8)
    A_ch_k_disp = np.clip(A_ch_k, 0, 255).astype(np.uint8)
    A_k_display = np.stack([L_k_disp, L_k_disp, L_k_disp, A_ch_k_disp], axis=2)

    energy = (e_l + e_a) / 2
    color_map = None

  # Colored (RGB, c = 3)
  elif channels == 3:
    original = img.astype(float)
    R, G, B = original[:, :, 0], original[:, :, 1], original[:, :, 2]

    R_k, e_r = compress_channel(R, k)
    G_k, e_g = compress_channel(G, k)
    B_k, e_b = compress_channel(B, k)

    A_k = np.stack([R_k, G_k, B_k], axis=2)
    orig_display = original.astype(np.uint8)
    A_k_display = np.clip(A_k, 0, 255).astype(np.uint8)

    energy = (e_r + e_g + e_b) / 3
    color_map = None

  # Transparent Colored (RGBA, c = 4)
  elif channels == 4:
    original = img.astype(float)
    R, G, B, A = (
        original[:, :, 0],
        original[:, :, 1],
        original[:, :, 2],
        original[:, :, 3],
    )

    R_k, e_r = compress_channel(R, k)
    G_k, e_g = compress_channel(G, k)
    B_k, e_b = compress_channel(B, k)
    A_ch_k, e_a = compress_channel(A, k)

    A_k = np.stack([R_k, G_k, B_k, A_ch_k], axis=2)
    orig_display = original.astype(np.uint8)
    A_k_display = np.clip(A_k, 0, 255).astype(np.uint8)

    energy = (e_r + e_g + e_b + e_a) / 4
    color_map = None

  # Compare old vs. compressed new
  fig, axes = plt.subplots(1, 2, figsize=(11, 5))
  axes[0].imshow(orig_display, cmap=color_map)
  axes[0].set_title(f'Original Image ({m}x{n})\nSize: {orig_kb:.1f} KB')
  axes[0].axis('off')

  axes[1].imshow(A_k_display, cmap=color_map)
  axes[1].axis('off')
  axes[1].set_title(
      f'Compressed (k = {k}) | Size: {comp_kb:.1f} KB\n'
      f'Energy Preserved: {energy:.2f}% | Space Saved: {space_saved:.2f}%'
  )

  plt.tight_layout()
  plt.show()
