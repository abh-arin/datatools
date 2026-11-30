%pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless
%pip install opencv-python==4.12.0.88
import cv2
import matplotlib.pyplot as plt
from skimage import data

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

img = data.astronaut()
gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))

for (x, y, w, h) in faces:
  cv2.rectangle(
      img, (x, y), (x + w, y + h), (0, 255, 0), 2
  )

print(f"Faces detected: {len(faces)}")

plt.imshow(img)
plt.title("Face detection")
plt.axis("off")
plt.show()



