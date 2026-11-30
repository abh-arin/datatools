!pip install ultralytics
from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt
from skimage import data

model = YOLO("yolov8n.pt")

img = data.stereo_motorcycle()[0]
img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
results = model(img, conf=0.5)

for result in results:
  for box in result.boxes:
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    confidence = float(box.conf[0])
    class_id = int(box.cls[0])
    label = model.names[class_id]

    print(f"{label}: {confidence:.2f}")

    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(img, f"{label} : {confidence:.2f}", (x1, max(y1 - 10, 20)), cv2.FONT_HERSHEY_COMPLEX, 0.6, (0, 255, 0), 2)

cv2.imwrite("output.jpg", img)

plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title("Detected objects")
plt.axis("off")
plt.show()

