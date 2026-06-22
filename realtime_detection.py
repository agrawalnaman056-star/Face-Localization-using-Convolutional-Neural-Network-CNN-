import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load trained model
model = load_model("face_detector_model.keras")

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

while True:

    ret, frame = cap.read()

    if not ret:
        print("Failed to grab frame.")
        break

    display = frame.copy()

    h, w = frame.shape[:2]

    # Resize for the model
    img = cv2.resize(frame, (224, 224))
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)

    # Predict bounding box
    prediction = model.predict(img, verbose=0)[0]

    cx, cy, bw, bh = prediction

    # Convert normalized coordinates to pixels
    cx *= w
    cy *= h
    bw *= w
    bh *= h

    x1 = max(0, int(cx - bw / 2))
    y1 = max(0, int(cy - bh / 2))
    x2 = min(w, int(cx + bw / 2))
    y2 = min(h, int(cy + bh / 2))

    # Draw rectangle
    cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)

    cv2.imshow("Face Localization", display)

    # Exit when Q is pressed
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()