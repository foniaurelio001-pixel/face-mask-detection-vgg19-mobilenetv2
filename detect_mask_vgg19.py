import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import VGG19
from tensorflow.keras.layers import Input, Flatten, Dense, Dropout
from tensorflow.keras.models import Model

# 1. BUILD THE VGG19 STRUCTURE
def build_model_vgg():
    # Load base VGG19 
    base = VGG19(weights=None, include_top=False, input_tensor=Input(shape=(224, 224, 3)))
    
    head = base.output
    head = Flatten()(head)
    head = Dense(256, activation="relu")(head) 
    head = Dropout(0.5)(head)
    head = Dense(3, activation="softmax")(head) 
    
    return Model(inputs=base.input, outputs=head)

print("-" * 50)
print("[INFO] ARCHITECTURE: VGG19")
print("[INFO] Rebuilding VGG19 structure...")
model = build_model_vgg()

# 2. LOAD WEIGHTS VGG19
try:
    model.load_weights("vgg19_best.h5", by_name=True, skip_mismatch=True)
    print("[INFO] VGG19 Weights loaded successfully!")
    print("-" * 50)
except Exception as e:
    print(f"[ERROR] Failed load weights VGG: {e}")
    exit()

# 3. SETUP OPENCV
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
video_capture = cv2.VideoCapture(0)

labels = {0: "Incorrect Mask", 1: "With Mask", 2: "No Mask"}
colors = {0: (0, 255, 255), 1: (0, 255, 0), 2: (0, 0, 255)}

print("[INFO] Open Camera VGG19...")
while True:
    ret, frame = video_capture.read()
    frame = cv2.flip(frame, 1)
    if not ret: break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]
        face = cv2.resize(face, (224, 224))
        
        # Preprocessing VGG19 (Manual Scale 0-1)
        face = face.astype("float32")
        face = face / 255.0 
        face = np.expand_dims(face, axis=0)

        prediction = model.predict(face, verbose=0)
        idx = np.argmax(prediction)
        confidence = np.max(prediction) * 100 # Skor akurasi
        
        label_text = f"{labels[idx]} ({confidence:.1f}%)"
        
        cv2.rectangle(frame, (x, y), (x+w, y+h), colors[idx], 2)
        cv2.putText(frame, label_text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colors[idx], 2)

    cv2.imshow("VGG19 - Mask Detection Live", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'): break

print("[INFO] Close VGG19...")
video_capture.release()
cv2.destroyAllWindows()