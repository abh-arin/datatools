import cv2
import matplotlib.pyplot as plt
from skimage import data

img = data.astronaut()
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


print(img.shape)
h, w = rgb.shape[:2]

sampled_50 = cv2.resize(rgb, (w//2, h//2))
sampled_25 = cv2.resize(rgb, (w//4, h//4))

plt.figure(figsize=(10, 8))

plt.subplot(2, 2, 1)
plt.imshow(rgb)
plt.title('Orignal Image')

plt.subplot(2, 2, 2)
plt.imshow(gray, cmap='gray')
plt.title('Gray Image')

plt.subplot(2, 2, 3)
plt.imshow(sampled_50)
plt.title('50% Sampled Image')

plt.subplot(2, 2, 4)
plt.imshow(sampled_25)
plt.title('25% Sampled Image')

plt.tight_layout()
plt.show()



