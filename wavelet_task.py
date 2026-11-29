# %% [markdown]
# # Wavelet Transform

# %%
import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import pywt

os.makedirs("output_figures", exist_ok=True)

# %% [markdown]
# ## 1. Read the image

# %%
img = Image.open("image.png").convert("L")
img_array = np.array(img, dtype=np.float64)

plt.imshow(img_array, cmap="gray")
plt.title("Original")
plt.axis("off")
plt.savefig("output_figures/01_original.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 2. 1-level 2D DWT (Haar)

# %%
LL, (LH, HL, HH) = pywt.dwt2(img_array, "haar")

# %% [markdown]
# ## 3. Display the 4 sub-bands

# %%
def show_subbands(LL, LH, HL, HH, filename):
    titles = [
        "LL: approximation (low frequency)",
        "LH: horizontal details",
        "HL: vertical details",
        "HH: diagonal details",
    ]
    bands = [LL, np.abs(LH), np.abs(HL), np.abs(HH)]
    plt.figure(figsize=(9, 9))
    for i, (band, title) in enumerate(zip(bands, titles), start=1):
        plt.subplot(2, 2, i)
        plt.imshow(band, cmap="gray")
        plt.title(title)
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.show()

show_subbands(LL, LH, HL, HH, "output_figures/02_haar_subbands.png")

# %% [markdown]
# ## 4. Full reconstruction

# %%
img_rec = pywt.idwt2((LL, (LH, HL, HH)), "haar")
img_rec = img_rec[:img_array.shape[0], :img_array.shape[1]]

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.imshow(img_array, cmap="gray")
plt.title("Original")
plt.axis("off")
plt.subplot(1, 2, 2)
plt.imshow(img_rec, cmap="gray")
plt.title("Full reconstruction")
plt.axis("off")
plt.savefig("output_figures/03_full_reconstruction.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 5. LL-only reconstruction

# %%
Z = np.zeros_like(LH)
img_LL = pywt.idwt2((LL, (Z, Z, Z)), "haar")
img_LL = img_LL[:img_array.shape[0], :img_array.shape[1]]

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.imshow(img_array, cmap="gray")
plt.title("Original")
plt.axis("off")
plt.subplot(1, 2, 2)
plt.imshow(img_LL, cmap="gray")
plt.title("LL-only reconstruction")
plt.axis("off")
plt.savefig("output_figures/04_LL_only_reconstruction.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 6. DWT with db2

# %%
LL2, (LH2, HL2, HH2) = pywt.dwt2(img_array, "db2")
show_subbands(LL2, LH2, HL2, HH2, "output_figures/05_db2_subbands.png")

# %% [markdown]
# ## 7. Noisy image and wavelet denoising

# %%
def psnr(a, b):
    return 10 * np.log10(255.0 ** 2 / np.mean((a - b) ** 2))

rng = np.random.default_rng(0)
noisy = np.clip(img_array + rng.normal(0, 25, img_array.shape), 0, 255)

coeffs = pywt.wavedec2(noisy, "db2", level=2)
sigma = np.median(np.abs(coeffs[-1][2])) / 0.6745
thr = sigma * np.sqrt(2 * np.log(noisy.size))

coeffs_thr = [coeffs[0]] + [
    tuple(pywt.threshold(c, thr, mode="soft") for c in level) for level in coeffs[1:]
]
denoised = pywt.waverec2(coeffs_thr, "db2")
denoised = np.clip(denoised[:img_array.shape[0], :img_array.shape[1]], 0, 255)

print(f"PSNR noisy    : {psnr(img_array, noisy):.2f} dB")
print(f"PSNR denoised : {psnr(img_array, denoised):.2f} dB")

plt.figure(figsize=(15, 5))
for i, (im, title) in enumerate(
    [(img_array, "Original"), (noisy, "Noisy"), (denoised, "Denoised")], start=1
):
    plt.subplot(1, 3, i)
    plt.imshow(im, cmap="gray", vmin=0, vmax=255)
    plt.title(title)
    plt.axis("off")
plt.savefig("output_figures/06_denoising.png", dpi=150, bbox_inches="tight")
plt.show()
