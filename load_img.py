import os
import cv2
import numpy as np

def load(name):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    img_path = os.path.join(script_dir, name)
    print("Lade Bild von:", img_path)
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Bild konnte nicht geladen werden: {img_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
    return img