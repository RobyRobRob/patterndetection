import numpy as np

def compute_c1c2c3(img):
    # img: RGB float32 Array (z. B. dein normalisiertes Bild)
    R = img[..., 0].astype(np.float32)
    G = img[..., 1].astype(np.float32)
    B = img[..., 2].astype(np.float32)

    eps = 1e-6  # verhindert Division durch 0

    c1 = np.arctan(R / np.maximum(np.maximum(G, B), eps))
    c2 = np.arctan(G / np.maximum(np.maximum(R, B), eps))
    c3 = np.arctan(B / np.maximum(np.maximum(R, G), eps))

    c123 = np.stack([c1, c2, c3], axis=-1)
    c123_norm = c123 / (np.pi / 2)
    return c123_norm