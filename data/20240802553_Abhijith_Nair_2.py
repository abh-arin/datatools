import cv2
import matplotlib.pyplot as plt
from skimage import data

img = data.astronaut()
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
ycbcr = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)

hsv_rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
ycbcr_rgb = cv2.cvtColor(ycbcr, cv2.COLOR_YCrCb2RGB)

H, S, V = cv2.split(hsv)
Y, Cr, Cb = cv2.split(ycbcr)

plt.figure(figsize=(12, 10))
plt.subplot(3, 3, 1)
plt.imshow(rgb)
plt.title('Orignal Image')

plt.subplot(3, 3, 2)
plt.imshow(hsv_rgb)
plt.title('HSV to RGB')

plt.subplot(3, 3, 3)
plt.imshow(ycbcr_rgb)
plt.title('YCbCr to RGB')

plt.subplot(3, 3, 4)
plt.imshow(H, cmap='gray')
plt.title('Hue')

plt.subplot(3, 3, 5)
plt.imshow(S, cmap='gray')
plt.title('Saturation')

plt.subplot(3, 3, 6)
plt.imshow(V, cmap='gray')
plt.title('Value')

plt.subplot(3, 3, 7)
plt.imshow(Y, cmap='gray')
plt.title('Y')

plt.subplot(3, 3, 8)
plt.imshow(Cr, cmap='gray')
plt.title('Cr')

plt.subplot(3, 3, 9)
plt.imshow(Cb, cmap='gray')
plt.title('Cb')

plt.tight_layout()
plt.show()



