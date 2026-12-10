import cv2
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from deepface import DeepFace

# TODO: refactor to raspberry pi (e.g. GPIO pins)
# TODO: photo delay with 3 2 1 countdown, on smile detection 
# TODO: 

countdown_secs = 3
folder_path = 'imgs' # images destination

def analyze_frame(frame):
    return DeepFace.analyze(
        frame, 
        actions=['emotion', 'age', 'gender', 'race'], 
        enforce_detection=False,
        silent=True,
        )
    
def draw_boxes(image, faces):
    for face in faces:
        if face.get('face_confidence', 1) == 0:
            continue
        region = face['region']
        x, y, w, h = region['x'], region['y'], region['w'], region['h']
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
        label = f"{face['dominant_emotion']}, {face['age']}"
        cv2.putText(image, label, (x, max(y - 10,20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0),2)

def save_cheese(frame):
    current_time = datetime.now().strftime("%m_%d_%Y") # %H%M%S = hours mins secs
    file_name = os.path.join(folder_path, f'IMG_{current_time}.jpg')

    file_count = 0
    while os.path.exists(file_name):
        file_count += 1
        file_name = os.path.join(folder_path, f'IMG_{current_time}_{file_count}.jpg')
    
    if cv2.imwrite(file_name, frame):
        print(f"Photo Success! {file_name}")
    else:
        print("Error: Failed to save photo")

def main():
    os.makedirs(folder_path, exist_ok=True)
    
    vc = cv2.VideoCapture(0)
    if not vc.isOpened():
        print("Error: Webcam not found")
        exit(1)

    cv2.namedWindow("preview")

    executor = ThreadPoolExecutor(max_workers=1)
    pending = None
    faces = [] 

    while True: 
        rval, frame = vc.read()
        if not rval:
            print("Error: Failed to capture frame")
            break

        # Checks if analyze_frame is finished, if not continues
        if pending is not None and pending.done():
            try:
                faces = pending.result()
                # print(faces)
            except Exception as e:
                print(f"Error: Analysis failed: {e}")
            pending = None

        # Start the next one only when the previous one is done
        if pending is None:
            pending = executor.submit(analyze_frame, frame.copy())

        preview = frame.copy()
        draw_boxes(preview, faces)
        cv2.imshow("preview", preview)

        key = cv2.waitKey(1) & 0xFF
        if key == 27: # exit on ESC
            break
        if key == ord('q'):
            save_cheese(frame)

    vc.release()
    cv2.destroyAllWindows()
    executor.shutdown(wait=False, cancel_futures=True)

if __name__ == "__main__":
    main()

