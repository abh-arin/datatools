import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import data

img = data.stereo_motorcycle()[0]
gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

pseudo = cv2.applyColorMap(gray, cv2.COLORMAP_JET)
pseudo = cv2.cvtColor(pseudo, cv2.COLOR_BGR2RGB)

hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
H, S, V = cv2.split(hsv)
V_enhanced = cv2.equalizeHist(V)
hsv = cv2.merge((H, S, V_enhanced))
enhanced = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

lower_red1 = np.array([0, 100, 50])
upper_red1 = np.array([10, 255, 255])

lower_red2 = np.array([160, 100, 50])
upper_red2 = np.array([180, 255, 255])

mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
mask = cv2.bitwise_or(mask1, mask2)
segmented = cv2.bitwise_and(img, img, mask=mask)

plt.figure(figsize=(12, 8))

plt.subplot(2, 3, 1)
plt.imshow(img)
plt.title('Orignal Image')
plt.axis('off')

plt.subplot(2, 3, 2)
plt.imshow(pseudo)
plt.title('Pseudo Color')
plt.axis('off')

plt.subplot(2, 3, 3)
plt.imshow(enhanced)
plt.title('Enhanced Image')
plt.axis('off')

plt.subplot(2, 3, 4)
plt.imshow(segmented)
plt.title('Segmented Image')
plt.axis('off')


plt.tight_layout()
plt.show()









