import cv2
import os
from datetime import datetime

from deepface import DeepFace

# TODO: refactor to raspberry pi (e.g. GPIO pins)
# TODO: photo delay with 3 2 1 countdown, on smile detection 
# TODO: 


file_count = 0
countdown_secs = 3
folder_path = 'imgs' # images destination

os.makedirs(folder_path, exist_ok=True)

cv2.namedWindow("preview")
vc = cv2.VideoCapture(0)

if not vc.isOpened():
    print("Error: Webcam not found")
    exit(1)

while True: 
    key = cv2.waitKey(20)
    rval, frame = vc.read()
    if not rval:
        print("Error: Failed to capture frame")
        break

    analyze = DeepFace.analyze(frame, actions=['emotion', 'age', 'gender', 'race'])
    for face in analyze:
        x, y, w, h = face['region']
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.imshow("preview", frame)

    if key == 27: # exit on ESC
        break
    if key == ord('q'):
        # Get the current time 
        current_time = datetime.now().strftime("%m_%d_%Y") # %H%M%S = hours mins secs
        # Construct the file path
        file_name = os.path.join(folder_path, f'IMG_{current_time}.jpg')

        while os.path.exists(file_name):
            file_count += 1
            file_name = os.path.join(folder_path, f'IMG_{current_time}_{file_count}.jpg')
        
        cv2.imwrite(file_name, frame)
        print("Photo Success!")

vc.release()
cv2.destroyWindow("preview")
