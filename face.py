import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'   # Hide warnings

import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# -------------------------------
# Emotion Labels
# -------------------------------
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# -------------------------------
# Load Pretrained Model
# -------------------------------
# -------------------------------
# Load Pretrained Model
# -------------------------------
from tensorflow.keras.models import load_model

model = load_model('emotion_model.hdf5', compile=False)

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# -------------------------------
# Load Face Detector
# -------------------------------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# -------------------------------
# Start Webcam
# -------------------------------
cap = cv2.VideoCapture(0)

print("Press 'q' to exit")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Webcam not working")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect Faces
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]

        try:
            face = cv2.resize(face, (64, 64))
        except:
            continue

        face = face.astype("float") / 255.0
        face = np.reshape(face, (1, 64, 64, 1))

        # Predict Emotion
        preds = model.predict(face, verbose=0)
        emotion = emotion_labels[np.argmax(preds)]

        # Draw Rectangle
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)

        # Show Emotion
        cv2.putText(frame, emotion, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0,255,0), 2)

    cv2.imshow("Face Emotion Detection", frame)

    # Exit key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# -------------------------------
# Cleanup
# -------------------------------
cap.release()
cv2.destroyAllWindows()