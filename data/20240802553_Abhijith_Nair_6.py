import cv2
import matplotlib.pyplot as plt
from skimage import data

img1, img2, _ = data.stereo_motorcycle()
gray1 = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY)
gray2 = cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY)

sift = cv2.SIFT_create()
kp1, des1 = sift.detectAndCompute(gray1, None)
kp2, des2 = sift.detectAndCompute(gray2, None)

print("Left Keypoints: ", len(kp1))
print("Right Keypoints: ", len(kp2))

bf = cv2.BFMatcher()
matches = bf.knnMatch(des1, des2, k=2)

good = []
for m, n in matches:
    if m.distance < 0.75 * n.distance:
      good.append([m])

result = cv2.drawMatchesKnn(
    img1, kp1, img2, kp2, good, None, flags=2
)

plt.figure(figsize=(12, 8))
plt.imshow(result)
plt.title("SIFT Feature Matching")
plt.axis("off")
plt.show()



