import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
import skfuzzy as fuzz

# Immer relativer Pfad zum Skriptordner
script_dir = os.path.dirname(os.path.abspath(__file__))
img_path = os.path.join(script_dir, "scene.png")

print("Lade Bild von:", img_path)
img = cv2.imread(img_path)

if img is None:
    raise FileNotFoundError(f"Bild konnte nicht geladen werden: {img_path}")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)

# Min- und Max-Werte pro Kanal
Imin = img.reshape(-1, 3).min(axis=0)
Imax = img.reshape(-1, 3).max(axis=0)

# Normalisierung pro Kanal
Inorm = (img - Imin) / np.maximum((Imax - Imin), 1e-6) * 255.0
Inorm = np.clip(Inorm, 0, 255).astype(np.uint8)

# Normalisiertes Bild abspeichern
cv2.imwrite("patterndetection/normalized.png",cv2.cvtColor(Inorm, cv2.COLOR_RGB2BGR))

# RGB Verhältnis der einzelnen Pixel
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
    return c123

c123 = compute_c1c2c3(Inorm)
c123_norm = c123 / (np.pi / 2)




# Erkennung der eigentlichen Farbe des Pixels
def fuzzy_c_means(X, c=6, m=2.0, max_iter=100, tol=1e-5):
    # X: (features, samples) z.B. (3, N)
    n = X.shape[1]
    
    # Zufällige Initialisierung der Membership-Matrix
    U = np.random.rand(c, n)
    U = U / np.sum(U, axis=0, keepdims=True)
    
    for iteration in range(max_iter):
        # (8) Update Clusterzentren
        um = U ** m
        V = (um @ X.T) / np.sum(um, axis=1, keepdims=True)

        # (7) Update Membership-Matrix
        dist = np.zeros((c, n))
        for i in range(c):
            dist[i] = np.linalg.norm(X.T - V[i], axis=1) ** 2
        dist = np.fmax(dist, 1e-6)
        newU = 1.0 / np.sum((dist[:, None, :] / dist[None, :, :]) ** (1 / (m - 1)), axis=1)
        newU = newU.reshape(c, n)

        # Abbruchbedingung
        if np.linalg.norm(newU - U) < tol:
            break
        U = newU

    return V, U

# c123 ist (H, W, 3)
X = c123.reshape(-1, 3).T  # (3, N)
V, U = fuzzy_c_means(X, c=6, m=2.0)

# Label pro Pixel:
labels = np.argmax(U, axis=0).reshape(c123.shape[:2])

# deine sechs Farben, in derselben Reihenfolge wie die Cluster
color_map = np.array([
    [255, 0, 0],      # 0 → Rot
    [0, 255, 0],      # 1 → Grün
    [0, 0, 255],      # 2 → Blau
    [255, 255, 0],    # 3 → Gelb
    [255, 0, 255],    # 4 → Magenta
    [0, 255, 255],    # 5 → Cyan
], dtype=np.uint8)

# jedes Label auf seine Farbe mappen
cluster_img = color_map[np.clip(labels, 0, 5)]

# anzeigen
plt.imshow(cluster_img)
plt.title("Farb-Clusterbild")
plt.axis("off")
plt.show()
