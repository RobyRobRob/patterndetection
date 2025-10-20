import cv2
import numpy as np

def normalize(img):
    # Min- und Max-Werte pro Kanal
    Imin = img.reshape(-1, 3).min(axis=0)
    Imax = img.reshape(-1, 3).max(axis=0)
    # Normalisierung pro Kanal
    Inorm = (img - Imin) / np.maximum((Imax - Imin), 1e-6) * 255.0
    Inorm = np.clip(Inorm, 0, 255).astype(np.uint8)
    # Normalisiertes Bild abspeichern
    cv2.imwrite("patterndetection/normalized.png",cv2.cvtColor(Inorm, cv2.COLOR_RGB2BGR))
    return Inorm