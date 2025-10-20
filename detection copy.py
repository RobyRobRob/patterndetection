import compute_c123
import normalize
import load_img
import kmeans
import testImage
import clustering
import colors

# Bild aus Ordner Laden
img = load_img.load("scene.png")

# Bild normalisieren
Inorm = normalize.normalize(img)

# RGB Verhältnis der einzelnen Pixel bestimmen
c123_norm = compute_c123.compute_c1c2c3(Inorm)

# Pixel den 6 Farben zuordnen
# labels, cntr = kmeans.kmeans(c123_norm)
cntr = clustering.optimizing(c123_norm, 7, len(c123_norm), 2, 4)
print("Final cluster centers:\n", cntr)

#set colors
color = colors.set_colors(c123_norm, cntr)

# Test Bild generieren
testImage.createTestImage(color)