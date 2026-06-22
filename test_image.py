import cv2
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

# Load the trained model
model = load_model("face_detector_model.keras")

# Enter the path of the image you want to test
image_path = "sample.jpg"

# Read image
image = cv2.imread(image_path)

if image is None:
    print("Image not found!")
    exit()

original = image.copy()

h, w = image.shape[:2]

# Resize image
img = cv2.resize(image, (224, 224))
img = img.astype(np.float32) / 255.0
img = np.expand_dims(img, axis=0)

# Predict bounding box
prediction = model.predict(img, verbose=0)[0]

cx, cy, bw, bh = prediction

# Convert normalized values to pixels
cx *= w
cy *= h
bw *= w
bh *= h

x1 = int(cx - bw / 2)
y1 = int(cy - bh / 2)
x2 = int(cx + bw / 2)
y2 = int(cy + bh / 2)

# Draw rectangle
cv2.rectangle(original, (x1, y1), (x2, y2), (0, 255, 0), 2)

# Display
plt.imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.show()