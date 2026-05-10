import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

os.makedirs('resultados', exist_ok=True)


img_pil = Image.open('carro-trab2.jpeg').convert('L')
img_pil = img_pil.resize((256, 256), Image.LANCZOS)
img = np.array(img_pil, dtype=np.float64)


Image.fromarray(img.astype(np.uint8)).save('resultados/original_cinza.png')
print(f"Imagem carregada: {img.shape}, dtype={img.dtype}")


def convolve2d_manual(image, kernel):
    H, W = image.shape
    kH, kW = kernel.shape
    pH = kH // 2   
    pW = kW // 2   

    padded = np.pad(image, ((pH, pH), (pW, pW)), mode='constant', constant_values=0)

    output = np.zeros_like(image, dtype=np.float64)

    for i in range(H):
        for j in range(W):
            region = padded[i:i+kH, j:j+kW]
            output[i, j] = np.sum(region * kernel)

    return output

def convolve2d_fast(image, kernel):
    H, W = image.shape
    kH, kW = kernel.shape
    pH = kH // 2
    pW = kW // 2

    padded = np.pad(image, ((pH, pH), (pW, pW)), mode='constant', constant_values=0)

    from numpy.lib.stride_tricks import as_strided
    shape_out = (H, W, kH, kW)
    strides_out = (padded.strides[0], padded.strides[1], padded.strides[0], padded.strides[1])
    windows = as_strided(padded, shape=shape_out, strides=strides_out)

    output = np.einsum('ijkl,kl->ij', windows, kernel)
    return output

def apply_and_clip(image, kernel, abs_mode=False):
    result = convolve2d_fast(image, kernel)
    if abs_mode:
        result = np.abs(result)
    return np.clip(result, 0, 255)

h1 = np.array([
    [ 0,  0, -1,  0,  0],
    [ 0, -1, -2, -1,  0],
    [-1, -2, 16, -2, -1],
    [ 0, -1, -2, -1,  0],
    [ 0,  0, -1,  0,  0]
], dtype=np.float64)

h2 = (1/256) * np.array([
    [ 1,  4,  6,  4,  1],
    [ 4, 16, 24, 16,  4],
    [ 6, 24, 36, 24,  6],
    [ 4, 16, 24, 16,  4],
    [ 1,  4,  6,  4,  1]
], dtype=np.float64)

h3 = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
], dtype=np.float64)

h4 = np.array([
    [-1, -2, -1],
    [ 0,  0,  0],
    [ 1,  2,  1]
], dtype=np.float64)

h5 = np.array([
    [-1, -1, -1],
    [-1,  8, -1],
    [-1, -1, -1]
], dtype=np.float64)

h6 = (1/9) * np.ones((3, 3), dtype=np.float64)

h7 = np.array([
    [-1, -1,  2],
    [-1,  2, -1],
    [ 2, -1, -1]
], dtype=np.float64)

h8 = np.array([
    [ 2, -1, -1],
    [-1,  2, -1],
    [-1, -1,  2]
], dtype=np.float64)

h9_base = np.eye(9, dtype=np.float64)
h9 = (1/9) * h9_base

h10 = (1/8) * np.array([
    [-1, -1, -1, -1, -1],
    [-1,  2,  2,  2, -1],
    [-1,  2,  8,  2, -1],
    [-1,  2,  2,  2, -1],
    [-1, -1, -1, -1, -1]
], dtype=np.float64)

h11 = np.array([
    [-1, -1,  0],
    [-1,  0,  1],
    [ 0,  1,  1]
], dtype=np.float64)

filters = {
    'h1_laplaciano5x5': (h1, True, 'h1 – Laplaciano 5x5'),
    'h2_gaussiano5x5':  (h2, False, 'h2 – Gaussiano 5x5'),
    'h3_sobel_horiz':   (h3, True, 'h3 – Sobel Horizontal'),
    'h4_sobel_vert':    (h4, True, 'h4 – Sobel Vertical'),
    'h5_laplaciano3x3': (h5, True, 'h5 – Laplaciano 3x3'),
    'h6_media3x3':      (h6, False, 'h6 – Média 3x3'),
    'h7_emboss_diag1':  (h7, True, 'h7 – Emboss Diagonal'),
    'h8_emboss_diag2':  (h8, True, 'h8 – Emboss Diagonal 2'),
    'h9_identidade9x9': (h9, False, 'h9 – Identidade 9x9'),
    'h10_nitidez5x5':   (h10, False, 'h10 – Nitidez/Unsharp 5x5'),
    'h11_prewitt_diag': (h11, True, 'h11 – Prewitt Diagonal'),
}

results = {}
print("Aplicando filtros espaciais...")
for name, (kernel, abs_mode, label) in filters.items():
    print(f"  Processando {label}...")
    filtered = apply_and_clip(img, kernel, abs_mode=abs_mode)
    results[name] = (filtered, label)
    out_img = Image.fromarray(filtered.astype(np.uint8))
    out_img.save(f'resultados/{name}.png')

fig, axes = plt.subplots(3, 4, figsize=(16, 12))
fig.suptitle('Parte 1 – Filtragem no Domínio Espacial', fontsize=16, fontweight='bold')

axes[0, 0].imshow(img, cmap='gray', vmin=0, vmax=255)
axes[0, 0].set_title('Original (256×256)', fontsize=10)
axes[0, 0].axis('off')

for idx, (name, (filtered, label)) in enumerate(results.items()):
    r, c = divmod(idx + 1, 4)
    axes[r, c].imshow(filtered, cmap='gray', vmin=0, vmax=255)
    axes[r, c].set_title(label, fontsize=9)
    axes[r, c].axis('off')

plt.tight_layout()
plt.savefig('resultados/parte1_comparativo.png', dpi=150, bbox_inches='tight')
plt.close()
print("Figura comparativa salva: parte1_comparativo.png")

for name, (filtered, label) in results.items():
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(img, cmap='gray', vmin=0, vmax=255)
    axes[0].set_title('Original')
    axes[0].axis('off')
    axes[1].imshow(filtered, cmap='gray', vmin=0, vmax=255)
    axes[1].set_title(label)
    axes[1].axis('off')
    plt.tight_layout()
    plt.savefig(f'resultados/comp_{name}.png', dpi=120, bbox_inches='tight')
    plt.close()

print("Todas as imagens da Parte 1 salvas!")
print("Arquivos em /resultados")
