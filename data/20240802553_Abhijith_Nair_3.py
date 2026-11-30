import cv2
import matplotlib.pyplot as plt
from skimage import data

img = data.astronaut()
gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

blur = cv2.GaussianBlur(gray, (5, 5), 0)

sobel_x = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
sobel_y = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)

sobel = cv2.magnitude(sobel_x, sobel_y)

canny = cv2.Canny(blur, 100, 200)

cv2.imwrite("grayscale.jpg", gray)
cv2.imwrite("blur.jpg", blur)
cv2.imwrite("sobel.jpg", sobel)
cv2.imwrite("canny.jpg", canny)


plt.figure(figsize=(10, 10))
plt.subplot(2, 3, 1)
plt.imshow(img)
plt.title("Orignal Image")

plt.subplot(2, 3, 2)
plt.imshow(gray, cmap='gray')
plt.title("Grayscale Image")

plt.subplot(2, 3, 3)
plt.imshow(blur, cmap='gray')
plt.title("Gaussian Blur")

plt.subplot(2, 3, 4)
plt.imshow(sobel, cmap='gray')
plt.title("Sobel Edge Detection")

plt.subplot(2, 3, 5)
plt.imshow(canny, cmap='gray')
plt.title("Canny Edge Detection")

plt.tight_layout()
plt.show()



