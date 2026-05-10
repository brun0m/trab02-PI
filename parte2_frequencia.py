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
H, W = img.shape
print(f"Imagem: {H}x{W}")


def fft1d_manual(x):
    N = len(x)
    if N <= 1:
        return x.copy().astype(complex)

    if N & (N - 1) != 0:

        return dft1d_manual(x)

    even = fft1d_manual(x[0::2])
    odd  = fft1d_manual(x[1::2])

    k = np.arange(N // 2)
    twiddle = np.exp(-2j * np.pi * k / N)

    T = twiddle * odd
    return np.concatenate([even + T, even - T])

def dft1d_manual(x):
    N = len(x)
    n = np.arange(N)
    k = n.reshape((N, 1))
    M = np.exp(-2j * np.pi * k * n / N)
    return M @ x.astype(complex)

def ifft1d_manual(X):
    N = len(X)
    return np.conj(fft1d_manual(np.conj(X))) / N

def fft2d_manual(image):
    H, W = image.shape
    row_fft = np.zeros((H, W), dtype=complex)
    for i in range(H):
        row_fft[i, :] = fft1d_manual(image[i, :])
    col_fft = np.zeros((H, W), dtype=complex)
    for j in range(W):
        col_fft[:, j] = fft1d_manual(row_fft[:, j])
    return col_fft

def ifft2d_manual(F):
    H, W = F.shape
    col_ifft = np.zeros((H, W), dtype=complex)
    for j in range(W):
        col_ifft[:, j] = ifft1d_manual(F[:, j])
    row_ifft = np.zeros((H, W), dtype=complex)
    for i in range(H):
        row_ifft[i, :] = ifft1d_manual(col_ifft[i, :])
    return row_ifft

def fftshift_manual(F):
    H, W = F.shape
    return np.roll(np.roll(F, H // 2, axis=0), W // 2, axis=1)

def ifftshift_manual(F):
    H, W = F.shape
    return np.roll(np.roll(F, -(H // 2), axis=0), -(W // 2), axis=1)

print("Calculando FFT 2D manual...")
F = fft2d_manual(img)
F_shifted = fftshift_manual(F)

magnitude = np.abs(F_shifted)
log_magnitude = np.log1p(magnitude)  

log_mag_norm = (log_magnitude / log_magnitude.max() * 255).astype(np.uint8)
Image.fromarray(log_mag_norm).save('resultados/espectro_magnitude.png')
print("Espectro salvo.")

def make_mask_lowpass(H, W, r):
    cy, cx = H // 2, W // 2
    Y, X = np.ogrid[:H, :W]
    dist = np.sqrt((Y - cy)**2 + (X - cx)**2)
    return (dist <= r).astype(np.float64)

def make_mask_highpass(H, W, r):
    return 1.0 - make_mask_lowpass(H, W, r)

def make_mask_bandpass(H, W, r_low, r_high):
    cy, cx = H // 2, W // 2
    Y, X = np.ogrid[:H, :W]
    dist = np.sqrt((Y - cy)**2 + (X - cx)**2)
    return ((dist >= r_low) & (dist <= r_high)).astype(np.float64)

def make_mask_bandreject(H, W, r_low, r_high):
    return 1.0 - make_mask_bandpass(H, W, r_low, r_high)

# Parâmetros dos raios
R_LP  = 30     # passa-baixa
R_HP  = 30     # passa-alta
R_BP1 = 20     # passa-faixa interno
R_BP2 = 60     # passa-faixa externo
R_BR1 = 20     # rejeita-faixa interno
R_BR2 = 60     # rejeita-faixa externo

mask_lp = make_mask_lowpass (H, W, R_LP)
mask_hp = make_mask_highpass(H, W, R_HP)
mask_bp = make_mask_bandpass(H, W, R_BP1, R_BP2)
mask_br = make_mask_bandreject(H, W, R_BR1, R_BR2)

def apply_freq_filter(F_shifted, mask):
    F_filtered = F_shifted * mask
    F_back = ifftshift_manual(F_filtered)
    img_back = ifft2d_manual(F_back)
    img_real = np.real(img_back)
    return np.clip(img_real, 0, 255)

print("Aplicando filtros no domínio da frequência...")

filtered_lp = apply_freq_filter(F_shifted, mask_lp)
filtered_hp = apply_freq_filter(F_shifted, mask_hp)
filtered_bp = apply_freq_filter(F_shifted, mask_bp)
filtered_br = apply_freq_filter(F_shifted, mask_br)

for name, arr in [('filtro_passabaixa', filtered_lp),
                  ('filtro_passaalta',  filtered_hp),
                  ('filtro_passafaixa', filtered_bp),
                  ('filtro_rejeitafaixa', filtered_br)]:
    Image.fromarray(arr.astype(np.uint8)).save(f'resultados/{name}.png')

print("Filtros frequência aplicados.")

fig, axes = plt.subplots(3, 4, figsize=(18, 14))
fig.suptitle('Parte 2 – Filtragem no Domínio da Frequência', fontsize=16, fontweight='bold')

axes[0, 0].imshow(img, cmap='gray', vmin=0, vmax=255)
axes[0, 0].set_title('Imagem Original (256×256)')
axes[0, 0].axis('off')

axes[0, 1].imshow(log_mag_norm, cmap='gray')
axes[0, 1].set_title('Espectro de Magnitude (log)')
axes[0, 1].axis('off')

img_reconstructed = apply_freq_filter(F_shifted, np.ones((H, W)))
axes[0, 2].imshow(img_reconstructed, cmap='gray', vmin=0, vmax=255)
axes[0, 2].set_title('Reconstrução (IFFT s/ filtro)')
axes[0, 2].axis('off')
axes[0, 3].axis('off')

for i, (mask, title) in enumerate([(mask_lp, 'Máscara Passa-Baixa'),
                                     (mask_hp, 'Máscara Passa-Alta'),
                                     (mask_bp, 'Máscara Passa-Faixa'),
                                     (mask_br, 'Máscara Rejeita-Faixa')]):
    axes[1, i].imshow(mask, cmap='gray', vmin=0, vmax=1)
    axes[1, i].set_title(title, fontsize=10)
    axes[1, i].axis('off')

for i, (arr, title) in enumerate([(filtered_lp, 'Após Passa-Baixa'),
                                    (filtered_hp, 'Após Passa-Alta'),
                                    (filtered_bp, 'Após Passa-Faixa'),
                                    (filtered_br, 'Após Rejeita-Faixa')]):
    axes[2, i].imshow(arr, cmap='gray', vmin=0, vmax=255)
    axes[2, i].set_title(title, fontsize=10)
    axes[2, i].axis('off')

plt.tight_layout()
plt.savefig('resultados/parte2_frequencia.png', dpi=150, bbox_inches='tight')
plt.close()
print("Figura frequência salva.")

print("Realizando compressão...")

magnitudes = np.abs(F)

threshold = np.percentile(magnitudes, 90)
F_compressed = F.copy()
F_compressed[magnitudes < threshold] = 0

img_compressed_complex = ifft2d_manual(F_compressed)
img_compressed = np.clip(np.real(img_compressed_complex), 0, 255)

Image.fromarray(img_compressed.astype(np.uint8)).save('resultados/imagem_comprimida.png')

total_coef = F.size
nonzero_coef = np.count_nonzero(F_compressed)
pct_mantidos = 100 * nonzero_coef / total_coef
print(f"Coeficientes mantidos: {pct_mantidos:.1f}%")


def compute_histogram_manual(image, bins=256):
    hist = np.zeros(bins, dtype=int)
    flat = image.astype(int).ravel()
    for val in flat:
        v = max(0, min(bins - 1, val))
        hist[v] += 1
    return hist

print("Calculando histogramas...")
hist_orig = compute_histogram_manual(img.astype(np.uint8))
hist_comp = compute_histogram_manual(img_compressed.astype(np.uint8))

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Compressão no Domínio da Frequência', fontsize=14, fontweight='bold')

axes[0, 0].imshow(img, cmap='gray', vmin=0, vmax=255)
axes[0, 0].set_title('Imagem Original')
axes[0, 0].axis('off')

axes[0, 1].imshow(img_compressed, cmap='gray', vmin=0, vmax=255)
axes[0, 1].set_title(f'Imagem Comprimida\n({pct_mantidos:.1f}% coef. mantidos)')
axes[0, 1].axis('off')

axes[1, 0].bar(range(256), hist_orig, color='steelblue', width=1)
axes[1, 0].set_title('Histograma – Original')
axes[1, 0].set_xlabel('Nível de intensidade')
axes[1, 0].set_ylabel('Contagem de pixels')

axes[1, 1].bar(range(256), hist_comp, color='tomato', width=1)
axes[1, 1].set_title('Histograma – Comprimida')
axes[1, 1].set_xlabel('Nível de intensidade')
axes[1, 1].set_ylabel('Contagem de pixels')

plt.tight_layout()
plt.savefig('resultados/parte2_compressao_histogramas.png', dpi=150, bbox_inches='tight')
plt.close()

print("Tudo salvo! Parte 2 concluída.")
print(f"PSNR estimado: verificar visualmente a imagem comprimida.")
