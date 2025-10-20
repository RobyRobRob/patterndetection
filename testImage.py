from PIL import Image
import os
import cv2

def createTestImage(labels):
    # Bild öffnen, um Breite und Höhe zu bestimmen
    script_dir = os.path.dirname(os.path.abspath(__file__))
    img_path = os.path.join(script_dir, "normalized.png")
    # Öffne das vorhandene Bild, um Größe zu übernehmen
    original = Image.open(img_path)
    width, height = original.size

    # Deine Liste mit Farb-Labels (0–5)
    #labels = [0, 1, 0, 0, 2, 4, 5, 4, 3, 1, 5, 3, 2, 4]  # Beispiel

    # Überprüfen, ob die Länge passt
    expected_len = width * height
    if len(labels) != expected_len:
        raise ValueError(f"Liste hat {len(labels)} Elemente, aber Bild braucht {expected_len}")

    # Farbzuordnung (RGBYMC)
    colors = [
        (255, 0, 0),     # 0 = Rot
        (0, 255, 0),     # 1 = Grün
        (0, 0, 255),     # 2 = Blau
        (255, 255, 0),   # 3 = Gelb
        (255, 0, 255),   # 4 = Magenta
        (0, 255, 255),   # 5 = Cyan
        (0, 0, 0)        # 6 = Black
    ]

    # Neues RGB-Bild erzeugen
    img = Image.new("RGB", (width, height))
    pixels = img.load()

    # Liste in Bild umwandeln
    index = 0
    for y in range(height):
        for x in range(width):
            pixels[x, y] = colors[labels[index]]
            index += 1

    # Bild anzeigen oder speichern
    img.show()
    img.save("scene_colorized.png")
    # img.save("label_colored.png")