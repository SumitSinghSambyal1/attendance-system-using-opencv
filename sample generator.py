# import cv2
# import os

# # Initialize webcam
# cam = cv2.VideoCapture(0)
# cam.set(3, 640)  # Set width
# cam.set(4, 480)  # Set height

# # Load the face detection classifier
# detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# # Create the samples folder if it doesn't exist
# if not os.path.exists("samples"):
#     os.makedirs("samples")

# face_id = input("Enter a Numeric user ID here: ")
# name= input("enter user name")
# print("Taking samples, look at the camera...")

# count = 0


# while True:
#     ret, img = cam.read()
#     if not ret:
#         print("Failed to grab frame")
#         break

#     converted_image = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # Corrected function name
#     faces = detector.detectMultiScale(converted_image, 1.3, 5)

#     for (x, y, w, h) in faces:
#         cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)
#         count += 1

#         # Save face samples
#         cv2.imwrite(f"samples/face.{face_id}.{count}.jpg", converted_image[y:y + h, x:x + w])

#     cv2.imshow('Capturing Face Samples', img)  # Corrected function name

#     k = cv2.waitKey(100) & 0xFF
#     if k == 27:  # Press 'ESC' to exit
#         break
#     elif count >= 50:  # Collect 10 samples
#         break

# print("Samples taken. Closing the program...")
# cam.release()
# cv2.destroyAllWindows()
import cv2
import cv2
import os
import numpy as np
import pyttsx3
import csv
import pandas as pd
import time
import firebase_admin
from firebase_admin import credentials, firestore

# ======== SETUP ========
SAMPLES_DIR = "samples"
CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
os.makedirs(SAMPLES_DIR, exist_ok=True)

# Firebase setup
cred = credentials.Certificate("serviceAccountKey.json")  # Replace with your Firebase key path
firebase_admin.initialize_app(cred)
db = firestore.client()

# TTS
engine = pyttsx3.init()
engine.setProperty('rate', 150)
engine.setProperty('volume', 1.0)

def speak(text):
    engine.say(text)
    engine.runAndWait()

detector = cv2.CascadeClassifier(CASCADE_PATH)

# ======== Collect Samples ========
def collect_samples():
    face_id = input("Enter a numeric user ID: ")
    name = input("Enter user name: ")
    user_dir = os.path.join(SAMPLES_DIR, f"{face_id}_{name}")
    os.makedirs(user_dir, exist_ok=True)

    cam = cv2.VideoCapture(0)
    cam.set(3, 640)
    cam.set(4, 480)

    print("📸 Taking samples, look at the camera...")
    speak("Taking samples, please look at the camera.")
    count = 0

    while True:
        ret, img = cam.read()
        if not ret:
            break
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, 1.3, 5)
        for (x, y, w, h) in faces:
            count += 1
            face_img = gray[y:y+h, x:x+w]
            cv2.imwrite(f"{user_dir}/face.{face_id}.{count}.jpg", face_img)
            cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)
        cv2.imshow('Capturing Face Samples', img)

        k = cv2.waitKey(100) & 0xFF
        if k == 27 or count >= 100:
            break

    print("✅ Samples taken.")
    speak("Samples taken successfully.")
    cam.release()
    cv2.destroyAllWindows()

# ======== Train Model ========
def train_model():
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    faces, ids = [], []
    label_map = []

    for idx, user_folder in enumerate(os.listdir(SAMPLES_DIR)):
        label_map.append(user_folder)
        user_path = os.path.join(SAMPLES_DIR, user_folder)
        for img_name in os.listdir(user_path):
            img_path = os.path.join(user_path, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            faces.append(img)
            ids.append(idx)

    recognizer.train(faces, np.array(ids))
    recognizer.save("trainer.yml")

    with open("labels.txt", "w") as f:
        for name in label_map:
            f.write(name + "\n")

    print("✅ Model trained.")
    speak("Training complete.")

# ======== Mark Attendance ========
def mark_attendance(save_to="csv"):
    if not os.path.exists("trainer.yml") or not os.path.exists("labels.txt"):
        print("❌ Model not trained. Train the model first.")
        speak("Model not trained. Please train the model first.")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read("trainer.yml")
    labels = open("labels.txt").read().splitlines()
    all_users = set(labels)  # all trained users
    present = set()

    cam = cv2.VideoCapture(0)
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    attendance_data = []

    print("🟢 Attendance started. Press 'q' to stop.")
    speak("Starting attendance. Press Q to stop.")

    while True:
        ret, frame = cam.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, 1.2, 5)
        for (x, y, w, h) in faces:
            id_, conf = recognizer.predict(gray[y:y+h, x:x+w])
            if conf < 90:
                name = labels[id_]
                if name not in present:
                    print(f"✅ Recognized: {name}")
                    speak(f"{name} is present")
                    present.add(name)
                    attendance_data.append([name, timestamp, "Present"])
                cv2.putText(frame, name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("Attendance", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()

    # Find absentees
    absentees = all_users - present
    for name in absentees:
        print(f"❌ Absent: {name}")
        speak(f"{name} is absent")
        attendance_data.append([name, timestamp, "Absent"])

    # Save to Firebase
    for row in attendance_data:
        db.collection("attendance").add({"name": row[0], "time": row[1], "status": row[2]})

    # Save to file
    if save_to == "csv":
        with open('attendance.csv', mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['Name', 'Timestamp', 'Status'])  # Header
            writer.writerows(attendance_data)  # Data
        print("✅ Attendance saved to 'attendance.csv'.")
        speak("Attendance saved to CSV file.")

    elif save_to == "excel":
        df = pd.DataFrame(attendance_data, columns=['Name', 'Timestamp', 'Status'])
        df.to_excel('attendance.xlsx', index=False)
        print("✅ Attendance saved to 'attendance.xlsx'.")
        speak("Attendance saved to Excel file.")

# ======== MAIN MENU ========
if __name__ == "__main__":
    while True:
        print("\n=== 🤖 Smart Attendance System ===")
        print("1. Collect face samples")
        print("2. Train face model")
        print("3. Start attendance (Save to CSV)")
        print("4. Start attendance (Save to Excel)")
        print("5. Exit")
        choice = input("Choose option (1-5): ")

        if choice == '1':
            collect_samples()
        elif choice == '2':
            train_model()
        elif choice == '3':
            mark_attendance(save_to="csv")
        elif choice == '4':
            mark_attendance(save_to="excel")
        elif choice == '5':
            speak("Goodbye!")
            print("👋 Exiting...")
            break
        else:
            print("❌ Invalid choice.")
            speak("Invalid choice.")
