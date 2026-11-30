import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import data

img = data.coins()
plt.imshow(img, cmap='gray')
plt.show()

blur = cv2.GaussianBlur(img, (5, 5), 0)

_, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

kernel = np.ones((3, 3), np.uint8)

opening = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, kernel)
closing = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, kernel)

plt.figure(figsize=(10, 10))
plt.subplot(2, 3, 1)
plt.imshow(img, cmap='gray')
plt.title("Orignal")

plt.subplot(2, 3, 2)
plt.imshow(blur, cmap='gray')
plt.title("Gaussian Blur Image")

plt.subplot(2, 3, 3)
plt.imshow(otsu, cmap='gray')
plt.title("Otsu")

plt.subplot(2, 3, 4)
plt.imshow(opening, cmap='gray')
plt.title("Opening")

plt.subplot(2, 3, 5)
plt.imshow(closing, cmap='gray')
plt.title("Closing")

plt.tight_layout()
plt.show()



