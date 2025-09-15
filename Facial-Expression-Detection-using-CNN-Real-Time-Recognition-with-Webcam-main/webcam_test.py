import os
import cv2
import numpy as np
from tensorflow.keras.models import model_from_json
from tensorflow.keras.preprocessing import image

#load model

# Absolute paths for model and resources
base_path = r"c:\Users\bhush\Downloads\Facial-Expression-Detection-using-CNN-Real-Time-Recognition-with-Webcam-main\Facial-Expression-Detection-using-CNN-Real-Time-Recognition-with-Webcam-main"
model_json_path = os.path.join(base_path, "Facial Expression Recognition.json")
model_weights_path = os.path.join(base_path, "fer.h5")
haar_cascade_path = os.path.join(base_path, "haarcascade_frontalface_default.xml")

# Verify resource files exist
missing = []
if not os.path.exists(model_json_path):
    missing.append(model_json_path)
if not os.path.exists(model_weights_path):
    missing.append(model_weights_path)
if not os.path.exists(haar_cascade_path):
    missing.append(haar_cascade_path)
if missing:
    print("Missing resource files:\n" + "\n".join(missing))
    raise SystemExit(1)

with open(model_json_path, "r") as f:
    model = model_from_json(f.read())
model.load_weights(model_weights_path)
face_haar_cascade = cv2.CascadeClassifier(haar_cascade_path)


cap=cv2.VideoCapture(0)

while True:
    ret,test_img=cap.read()# captures frame and returns boolean value and captured image
    if not ret:
        continue
    gray_img= cv2.cvtColor(test_img, cv2.COLOR_BGR2GRAY)

    faces_detected = face_haar_cascade.detectMultiScale(gray_img, 1.32, 5)


    for (x,y,w,h) in faces_detected:
        cv2.rectangle(test_img,(x,y),(x+w,y+h),(255,0,0),thickness=7)
        roi_gray=gray_img[y:y+w,x:x+h]#cropping region of interest i.e. face area from  image
        roi_gray=cv2.resize(roi_gray,(48,48))
        img_pixels = image.img_to_array(roi_gray)
        img_pixels = np.expand_dims(img_pixels, axis = 0)
        img_pixels /= 255

        predictions = model.predict(img_pixels)

        #find max indexed array
        max_index = np.argmax(predictions[0])

        emotions = ('angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral')
        predicted_emotion = emotions[max_index]

        cv2.putText(test_img, predicted_emotion, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

    resized_img = cv2.resize(test_img, (1300, 800))
    cv2.imshow('Facial emotion analysis ',resized_img)



    if cv2.waitKey(10) == ord('q'):#wait until 'q' key is pressed
        break

cap.release()
cv2.destroyAllWindows()