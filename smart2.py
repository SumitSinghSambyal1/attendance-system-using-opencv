# # import cv2
# # import os
# # import numpy as np
# # import pyttsx3
# # import csv
# # import pandas as pd
# # import time
# # import firebase_admin
# # from firebase_admin import credentials, firestore, storage
# # import yagmail
# # import matplotlib.pyplot as plt
# # from telegram import Bot
# # import asyncio
# # from datetime import datetime

# # # ======== SETUP ========
# # SAMPLES_DIR = "samples"
# # CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
# # os.makedirs(SAMPLES_DIR, exist_ok=True)

# # # Firebase setup
# # cred = credentials.Certificate("serviceAccountKey.json")  # Replace with your Firebase key path
# # firebase_admin.initialize_app(cred, {
# #     'storageBucket': 'your-project-id.appspot.com'
# # })
# # db = firestore.client()

# # EMAIL_USER = 'your_email@gmail.com'
# # EMAIL_PASSWORD = 'your_app_password'

# # # TTS
# # engine = pyttsx3.init()
# # engine.setProperty('rate', 150)
# # engine.setProperty('volume', 1.0)

# # def speak(text):
# #     engine.say(text)
# #     engine.runAndWait()

# # detector = cv2.CascadeClassifier(CASCADE_PATH)

# # # ======== TELEGRAM/EMAIL ALERTS ========

# # def send_email_alert(absentees):
# #     if not absentees:
# #         return
# #     yag = yagmail.SMTP(EMAIL_USER, EMAIL_PASSWORD)
# #     subject = "Absent Students Report"
# #     body = "The following students were marked absent:\n" + "\n".join(absentees)
# #     yag.send(to=EMAIL_USER, subject=subject, contents=body)

# # def plot_attendance_graph(present_list, all_students):
# #     labels = ['Present', 'Absent']
# #     values = [len(present_list), len(set(all_students) - set(present_list))]
# #     plt.figure(figsize=(6, 4))
# #     plt.bar(labels, values, color=['green', 'red'])
# #     plt.title('Attendance Report')
# #     plt.ylabel('Count')
# #     plt.savefig("attendance_graph.png")
# #     plt.show()

# # def upload_to_firebase(file_path):
# #     bucket = storage.bucket()
# #     blob = bucket.blob(os.path.basename(file_path))
# #     blob.upload_from_filename(file_path)
# #     print(f"\U0001F4E4 Uploaded {file_path} to Firebase Storage.")

# # # ======== Collect Samples ========
# # def collect_samples():
# #     face_id = input("Enter a numeric user ID: ")
# #     name = input("Enter user name: ")
# #     user_dir = os.path.join(SAMPLES_DIR, f"{face_id}_{name}")
# #     os.makedirs(user_dir, exist_ok=True)

# #     cam = cv2.VideoCapture(0)
# #     cam.set(3, 640)
# #     cam.set(4, 480)

# #     print("📸 Taking samples, look at the camera...")
# #     speak("Taking samples, please look at the camera.")
# #     count = 0

# #     while True:
# #         ret, img = cam.read()
# #         if not ret:
# #             break
# #         gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
# #         faces = detector.detectMultiScale(gray, 1.3, 5)
# #         for (x, y, w, h) in faces:
# #             count += 1
# #             face_img = gray[y:y+h, x:x+w]
# #             cv2.imwrite(f"{user_dir}/face.{face_id}.{count}.jpg", face_img)
# #             cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)
# #         cv2.imshow('Capturing Face Samples', img)

# #         k = cv2.waitKey(100) & 0xFF
# #         if k == 27 or count >= 100:
# #             break

# #     print("✅ Samples taken.")
# #     speak("Samples taken successfully.")
# #     cam.release()
# #     cv2.destroyAllWindows()

# # # ======== Train Model ========
# # def train_model():
# #     recognizer = cv2.face.LBPHFaceRecognizer_create()
# #     faces, ids = [], []
# #     label_map = []

# #     for idx, user_folder in enumerate(os.listdir(SAMPLES_DIR)):
# #         label_map.append(user_folder)
# #         user_path = os.path.join(SAMPLES_DIR, user_folder)
# #         for img_name in os.listdir(user_path):
# #             img_path = os.path.join(user_path, img_name)
# #             img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
# #             faces.append(img)
# #             ids.append(idx)

# #     recognizer.train(faces, np.array(ids))
# #     recognizer.save("trainer.yml")

# #     with open("labels.txt", "w") as f:
# #         for name in label_map:
# #             f.write(name + "\n")

# #     print("✅ Model trained.")
# #     speak("Training complete.")

# # # ======== Mark Attendance ========
# # def mark_attendance(save_to="csv"):
# #     if not os.path.exists("trainer.yml") or not os.path.exists("labels.txt"):
# #         print("❌ Model not trained. Train the model first.")
# #         speak("Model not trained. Please train the model first.")
# #         return

# #     recognizer = cv2.face.LBPHFaceRecognizer_create()
# #     recognizer.read("trainer.yml")
# #     labels = open("labels.txt").read().splitlines()
# #     all_users = set(labels)
# #     present = set()

# #     cam = cv2.VideoCapture(0)
# #     timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
# #     attendance_data = []

# #     print("🟢 Attendance started. Press 'q' to stop.")
# #     speak("Starting attendance. Press Q to stop.")

# #     while True:
# #         ret, frame = cam.read()
# #         if not ret:
# #             break
# #         gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
# #         faces = detector.detectMultiScale(gray, 1.2, 5)
# #         for (x, y, w, h) in faces:
# #             id_, conf = recognizer.predict(gray[y:y+h, x:x+w])
# #             if conf < 90:
# #                 name = labels[id_]
# #                 if name not in present:
# #                     print(f"✅ Recognized: {name}")
# #                     speak(f"{name} is present")
# #                     present.add(name)
# #                     attendance_data.append([name, timestamp, "Present"])
# #                 cv2.putText(frame, name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
# #         cv2.imshow("Attendance", frame)
# #         if cv2.waitKey(1) & 0xFF == ord('q'):
# #             break

# #     cam.release()
# #     cv2.destroyAllWindows()

# #     # Find absentees
# #     all_students = [label.split('_', 1)[-1] for label in labels]  # Extract only names (no numeric prefix)
# #     present_students = [name.split('_', 1)[-1] for name in present]  # Extract names from present list

# #     # Compare and identify absentees
# #     absent_students = list(set(all_students) - set(present_students))

# #     # Print and speak each absentee's name correctly
# #     for absent in absent_students:
# #         print(f"❌ Absent: {absent}")
# #         speak(f"{absent} is absent")
# #         attendance_data.append([absent, timestamp, "Absent"])

# #     # Save to Firebase
# #     for row in attendance_data:
# #         db.collection("attendance").add({"name": row[0], "time": row[1], "status": row[2]})

# #     # Save to file
# #     if save_to == "csv":
# #         with open('attendance.csv', mode='w', newline='') as file:
# #             writer = csv.writer(file)
# #             writer.writerow(['Name', 'Timestamp', 'Status'])
# #             writer.writerows(attendance_data)
# #         print("✅ Attendance saved to 'attendance.csv'.")
# #         speak("Attendance saved to CSV file.")

# #     elif save_to == "excel":
# #         df = pd.DataFrame(attendance_data, columns=['Name', 'Timestamp', 'Status'])
# #         df.to_excel('attendance.xlsx', index=False)
# #         print("✅ Attendance saved to 'attendance.xlsx'.")
# #         speak("Attendance saved to Excel file.")

# #     # Alerts, graph, and upload
# #     if absent_students:
      
# #         send_email_alert(absent_students)
# #         plot_attendance_graph(present, all_users)
# #         upload_to_firebase("attendance_graph.png")
# # if __name__ == "__main__":
# #  while True:
# #         print("\n=== \U0001F916 Smart Attendance System ===")
# #         print("1. Collect face samples")
# #         print("2. Train face model")
# #         print("3. Start attendance (Save to CSV)")
# #         print("4. Start attendance (Save to Excel)")
# #         print("5. Exit")
# #         choice = input("Choose option (1-5): ")

# #         if choice == '1':
# #             collect_samples()
# #         elif choice == '2':
# #             train_model()
# #         elif choice == '3':
# #             mark_attendance(save_to="csv")
# #         elif choice == '4':
# #             mark_attendance(save_to="excel")
# #         elif choice == '5':
# #             speak("Goodbye!")
# #             break
# #         else:
# #             speak("Invalid choice.")
# # import cv2
# # import os
# # import numpy as np
# # import pyttsx3
# # import csv
# # import pandas as pd
# # import time
# # import firebase_admin
# # from firebase_admin import credentials, firestore, storage
# # import yagmail
# # import matplotlib.pyplot as plt
# # from telegram import Bot
# # import asyncio
# # from datetime import datetime

# # # ======== SETUP ========
# # SAMPLES_DIR = "samples"
# # CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
# # os.makedirs(SAMPLES_DIR, exist_ok=True)

# # # Firebase setup
# # cred = credentials.Certificate("serviceAccountKey.json")  # Replace with your Firebase key path
# # firebase_admin.initialize_app(cred, {
# #     'storageBucket': 'your-project-id.appspot.com'
# # })
# # db = firestore.client()

# # EMAIL_USER = 'sharmavansh969@gmail.com'
# # EMAIL_PASSWORD = ''

# # # TTS setup
# # engine = pyttsx3.init()
# # engine.setProperty('rate', 150)
# # engine.setProperty('volume', 1.0)

# # def speak(text):
# #     engine.say(text)
# #     engine.runAndWait()

# # detector = cv2.CascadeClassifier(CASCADE_PATH)

# # # ======== TELEGRAM/EMAIL ALERTS ========
# # def send_email_alert(absentees, email_addresses):
# #     if not absentees:
# #         return
# #     yag = yagmail.SMTP(EMAIL_USER, EMAIL_PASSWORD)
# #     subject = "Absent Students Report"
# #     for absentee, email in zip(absentees, email_addresses):
# #         body = f"Dear {absentee},\n\nYou were marked absent in today's attendance."
# #         yag.send(to=email, subject=subject, contents=body)
# #         print(f"Email sent to {email} for absentee {absentee}")

# # def plot_attendance_graph(present_list, all_students):
# #     labels = ['Present', 'Absent']
# #     values = [len(present_list), len(set(all_students) - set(present_list))]
# #     plt.figure(figsize=(6, 4))
# #     plt.bar(labels, values, color=['green', 'red'])
# #     plt.title('Attendance Report')
# #     plt.ylabel('Count')
# #     plt.savefig("attendance_graph.png")
# #     plt.show()

# # def upload_to_firebase(file_path):
# #     bucket = storage.bucket()
# #     blob = bucket.blob(os.path.basename(file_path))
# #     blob.upload_from_filename(file_path)
# #     print(f"\U0001F4E4 Uploaded {file_path} to Firebase Storage.")

# # # ======== Collect Samples ========
# # def collect_samples():
# #     face_id = input("Enter a numeric user ID: ")
# #     name = input("Enter user name: ")
# #     email = input("Enter your email address: ")
# #     user_dir = os.path.join(SAMPLES_DIR, f"{face_id}_{name}")
# #     os.makedirs(user_dir, exist_ok=True)

# #     # Store the email in Firebase
# #     db.collection("students").document(face_id).set({"name": name, "email": email})

# #     cam = cv2.VideoCapture(0)
# #     cam.set(3, 640)
# #     cam.set(4, 480)

# #     print("📸 Taking samples, look at the camera...")
# #     speak("Taking samples, please look at the camera.")
# #     count = 0

# #     while True:
# #         ret, img = cam.read()
# #         if not ret:
# #             break
# #         gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
# #         faces = detector.detectMultiScale(gray, 1.3, 5)
# #         for (x, y, w, h) in faces:
# #             count += 1
# #             face_img = gray[y:y+h, x:x+w]
# #             cv2.imwrite(f"{user_dir}/face.{face_id}.{count}.jpg", face_img)
# #             cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)
# #         cv2.imshow('Capturing Face Samples', img)

# #         k = cv2.waitKey(100) & 0xFF
# #         if k == 27 or count >= 100:
# #             break

# #     print("✅ Samples taken.")
# #     speak("Samples taken successfully.")
# #     cam.release()
# #     cv2.destroyAllWindows()

# # # ======== Train Model ========
# # def train_model():
# #     recognizer = cv2.face.LBPHFaceRecognizer_create()
# #     faces, ids = [], []
# #     label_map = []

# #     for idx, user_folder in enumerate(os.listdir(SAMPLES_DIR)):
# #         label_map.append(user_folder)
# #         user_path = os.path.join(SAMPLES_DIR, user_folder)
# #         for img_name in os.listdir(user_path):
# #             img_path = os.path.join(user_path, img_name)
# #             img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
# #             faces.append(img)
# #             ids.append(idx)

# #     recognizer.train(faces, np.array(ids))
# #     recognizer.save("trainer.yml")

# #     with open("labels.txt", "w") as f:
# #         for name in label_map:
# #             f.write(name + "\n")

# #     print("✅ Model trained.")
# #     speak("Training complete.")

# # # ======== Mark Attendance ========
# # def mark_attendance(save_to="csv"):
# #     if not os.path.exists("trainer.yml") or not os.path.exists("labels.txt"):
# #         print("❌ Model not trained. Train the model first.")
# #         speak("Model not trained. Please train the model first.")
# #         return

# #     recognizer = cv2.face.LBPHFaceRecognizer_create()
# #     recognizer.read("trainer.yml")
# #     labels = open("labels.txt").read().splitlines()
# #     all_users = set(labels)
# #     present = set()
# #     email_addresses = []  # List to store emails for absentees

# #     cam = cv2.VideoCapture(0)
# #     timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
# #     attendance_data = []

# #     print("🟢 Attendance started. Press 'q' to stop.")
# #     speak("Starting attendance. Press Q to stop.")

# #     while True:
# #         ret, frame = cam.read()
# #         if not ret:
# #             break
# #         gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
# #         faces = detector.detectMultiScale(gray, 1.2, 5)
# #         for (x, y, w, h) in faces:
# #             id_, conf = recognizer.predict(gray[y:y+h, x:x+w])
# #             if conf < 90:
# #                 name = labels[id_]
# #                 if name not in present:
# #                     print(f"✅ Recognized: {name}")
# #                     speak(f"{name} is present")
# #                     present.add(name)
# #                     attendance_data.append([name, timestamp, "Present"])

# #                     # Fetch email for the recognized student
# #                     student_data = db.collection("students").document(str(id_)).get()
# #                     if student_data.exists:
# #                         email_addresses.append(student_data.to_dict().get("email"))
# #                 cv2.putText(frame, name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
# #         cv2.imshow("Attendance", frame)
# #         if cv2.waitKey(1) & 0xFF == ord('q'):
# #             break

# #     cam.release()
# #     cv2.destroyAllWindows()

# #     # Find absentees
# #     all_students = [label.split('_', 1)[-1] for label in labels]  # Extract only names (no numeric prefix)
# #     present_students = [name.split('_', 1)[-1] for name in present]  # Extract names from present list

# #     # Compare and identify absentees
# #     absent_students = list(set(all_students) - set(present_students))

# #     # Print and speak each absentee's name correctly
# #     for absent in absent_students:
# #         print(f"❌ Absent: {absent}")
# #         speak(f"{absent} is absent")
# #         attendance_data.append([absent, timestamp, "Absent"])

# #         # Get the email for the absentee from Firebase
# #         absentee_data = db.collection("students").document(absent).get()
# #         if absentee_data.exists:
# #             email_addresses.append(absentee_data.to_dict().get("email"))

# #     # Save to Firebase
# #     for row in attendance_data:
# #         db.collection("attendance").add({"name": row[0], "time": row[1], "status": row[2]})

# #     # Save to file
# #     if save_to == "csv":
# #         with open('attendance.csv', mode='w', newline='') as file:
# #             writer = csv.writer(file)
# #             writer.writerow(['Name', 'Timestamp', 'Status'])
# #             writer.writerows(attendance_data)
# #         print("✅ Attendance saved to 'attendance.csv'.")
# #         speak("Attendance saved to CSV file.")

# #     elif save_to == "excel":
# #         df = pd.DataFrame(attendance_data, columns=['Name', 'Timestamp', 'Status'])
# #         df.to_excel('attendance.xlsx', index=False)
# #         print("✅ Attendance saved to 'attendance.xlsx'.")
# #         speak("Attendance saved to Excel file.")

# #     # Alerts, graph, and upload
# #     if absent_students:
# #         send_email_alert(absent_students, email_addresses)
# #         plot_attendance_graph(present, all_users)
# #         upload_to_firebase("attendance_graph.png")

# # if __name__ == "__main__":
# #     while True:
# #         print("\n=== \U0001F916 Smart Attendance System ===")
# #         print("1. Collect face samples")
# #         print("2. Train face model")
# #         print("3. Start attendance (Save to CSV)")
# #         print("4. Start attendance (Save to Excel)")
# #         print("5. Exit")
# #         choice = input("Choose option (1-5): ")

# #         if choice == '1':
# #             collect_samples()
# #         elif choice == '2':
# #             train_model()
# #         elif choice == '3':
# #             mark_attendance(save_to="csv")
# #         elif choice == '4':
# #             mark_attendance(save_to="excel")
       
# #         elif choice == '5':
# #             speak("Goodbye!")
# #             break
# #         else:
# #             speak("Invalid choice.")

# import cv2
# import os
# import numpy as np
# import pyttsx3
# import csv
# import pandas as pd
# import time
# import firebase_admin
# from firebase_admin import credentials, firestore, storage
# import yagmail
# import matplotlib.pyplot as plt
# from telegram import Bot
# import asyncio
# from datetime import datetime

# # ======== SETUP ========
# SAMPLES_DIR = "samples"
# CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
# os.makedirs(SAMPLES_DIR, exist_ok=True)

# # Firebase setup
# cred = credentials.Certificate("serviceAccountKey.json")  # Replace with your Firebase key path
# firebase_admin.initialize_app(cred, {
#     'storageBucket': 'your-project-id.appspot.com'  # Replace with your Firebase project ID
# })
# db = firestore.client()

# EMAIL_USER = 'sharmavansh969@gmail.com'
# EMAIL_PASSWORD = ''  # Replace with your email app password

# # TTS setup
# engine = pyttsx3.init()
# engine.setProperty('rate', 150)
# engine.setProperty('volume', 1.0)

# def speak(text):
#     engine.say(text)
#     engine.runAndWait()

# detector = cv2.CascadeClassifier(CASCADE_PATH)
# if detector.empty():
#     print("❌ Error: Could not load Haar Cascade file.")
#     exit()

# # ======== TELEGRAM/EMAIL ALERTS ========
# def send_email_alert(absentees, email_addresses):
#     if not absentees:
#         return
#     yag = yagmail.SMTP(EMAIL_USER, EMAIL_PASSWORD)
#     subject = "Absent Students Report"
#     for absentee, email in zip(absentees, email_addresses):
#         body = f"Dear {absentee},\n\nYou were marked absent in today's attendance."
#         yag.send(to=email, subject=subject, contents=body)
#         print(f"Email sent to {email} for absentee {absentee}")

# def plot_attendance_graph(present_list, all_students):
#     labels = ['Present', 'Absent']
#     values = [len(present_list), len(set(all_students) - set(present_list))]
#     plt.figure(figsize=(6, 4))
#     plt.bar(labels, values, color=['green', 'red'])
#     plt.title('Attendance Report')
#     plt.ylabel('Count')
#     plt.savefig("attendance_graph.png")
#     plt.show()

# def upload_to_firebase(file_path):
#     bucket = storage.bucket()
#     blob = bucket.blob(os.path.basename(file_path))
#     blob.upload_from_filename(file_path)
#     print(f"\U0001F4E4 Uploaded {file_path} to Firebase Storage.")

# # ======== Collect Samples ========
# def collect_samples():
#     face_id = input("Enter a numeric user ID: ")
#     name = input("Enter user name: ")
#     email = input("Enter your email address: ")
#     user_dir = os.path.join(SAMPLES_DIR, f"{face_id}_{name}")
#     os.makedirs(user_dir, exist_ok=True)

#     # Store the email in Firebase
#     db.collection("students").document(face_id).set({"name": name, "email": email})

#     cam = cv2.VideoCapture(1)
#     if not cam.isOpened():
#         print("❌ Error: Could not open camera.")
#         speak("Error: Could not open camera.")
#         return
#     cam.set(3, 640)
#     cam.set(4, 480)

#     print("📸 Taking samples, look at the camera...")
#     speak("Taking samples, please look at the camera.")
#     count = 0

#     while True:
#         ret, img = cam.read()
#         if not ret:
#             print("❌ Failed to capture frame.")
#             speak("Failed to capture frame.")
#             break
#         gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#         faces = detector.detectMultiScale(gray, 1.1, 3)  # Adjusted for better detection
#         for (x, y, w, h) in faces:
#             count += 1
#             face_img = gray[y:y+h, x:x+w]
#             file_path = f"{user_dir}/face.{face_id}.{count}.jpg"
#             cv2.imwrite(file_path, face_img)
#             print(f"Saved sample {count}: {file_path}")
#             cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)
#         cv2.imshow('Capturing Face Samples', img)
#         k = cv2.waitKey(100) & 0xFF
#         if k == 27 or count >= 30:  # Reduced to 30 for testing
#             break

#     print("✅ Samples taken.")
#     speak("Samples taken successfully.")
#     cam.release()
#     cv2.destroyAllWindows()

# # ======== Train Model ========
# def train_model():
#     recognizer = cv2.face.LBPHFaceRecognizer_create()
#     faces, ids = [], []
#     label_map = []

#     for idx, user_folder in enumerate(os.listdir(SAMPLES_DIR)):
#         label_map.append(user_folder)
#         user_path = os.path.join(SAMPLES_DIR, user_folder)
#         for img_name in os.listdir(user_path):
#             img_path = os.path.join(user_path, img_name)
#             img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
#             faces.append(img)
#             ids.append(idx)

#     recognizer.train(faces, np.array(ids))
#     recognizer.save("trainer.yml")

#     with open("labels.txt", "w") as f:
#         for name in label_map:
#             f.write(name + "\n")

#     print("✅ Model trained.")
#     speak("Training complete.")

# # ======== Mark Attendance ========
# def mark_attendance(save_to="csv"):
#     if not os.path.exists("trainer.yml") or not os.path.exists("labels.txt"):
#         print("❌ Model not trained. Train the model first.")
#         speak("Model not trained. Please train the model first.")
#         return

#     recognizer = cv2.face.LBPHFaceRecognizer_create()
#     recognizer.read("trainer.yml")
#     labels = open("labels.txt").read().splitlines()
#     all_users = set(labels)
#     present = set()
#     email_addresses = []  # List to store emails for absentees

#     cam = cv2.VideoCapture(0)
#     timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
#     attendance_data = []

#     print("🟢 Attendance started. Press 'q' to stop.")
#     speak("Starting attendance. Press Q to stop.")

#     while True:
#         ret, frame = cam.read()
#         if not ret:
#             break
#         gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#         faces = detector.detectMultiScale(gray, 1.2, 5)
#         for (x, y, w, h) in faces:
#             id_, conf = recognizer.predict(gray[y:y+h, x:x+w])
#             if conf < 90:
#                 name = labels[id_]
#                 if name not in present:
#                     print(f"✅ Recognized: {name}")
#                     speak(f"{name} is present")
#                     present.add(name)
#                     attendance_data.append([name, timestamp, "Present"])

#                     # Fetch email for the recognized student
#                     student_data = db.collection("students").document(str(id_)).get()
#                     if student_data.exists:
#                         email_addresses.append(student_data.to_dict().get("email"))
#                 cv2.putText(frame, name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
#         cv2.imshow("Attendance", frame)
#         if cv2.waitKey(1) & 0xFF == ord('q'):
#             break

#     cam.release()
#     cv2.destroyAllWindows()

#     # Find absentees
#     all_students = [label.split('_', 1)[-1] for label in labels]  # Extract only names
#     present_students = [name.split('_', 1)[-1] for name in present]  # Extract names from present list
#     absent_students = list(set(all_students) - set(present_students))

#     # Print and speak each absentee's name
#     for absent in absent_students:
#         print(f"❌ Absent: {absent}")
#         speak(f"{absent} is absent")
#         attendance_data.append([absent, timestamp, "Absent"])

#         # Get the email for the absentee from Firebase
#         absentee_data = db.collection("students").document(absent).get()
#         if absentee_data.exists:
#             email_addresses.append(absentee_data.to_dict().get("email"))

#     # Save to Firebase
#     for row in attendance_data:
#         db.collection("attendance").add({"name": row[0], "time": row[1], "status": row[2]})

#     # Save to file
#     if save_to == "csv":
#         with open('attendance.csv', mode='w', newline='') as file:
#             writer = csv.writer(file)
#             writer.writerow(['Name', 'Timestamp', 'Status'])
#             writer.writerows(attendance_data)
#         print("✅ Attendance saved to 'attendance.csv'.")
#         speak("Attendance saved to CSV file.")

#     elif save_to == "excel":
#         df = pd.DataFrame(attendance_data, columns=['Name', 'Timestamp', 'Status'])
#         df.to_excel('attendance.xlsx', index=False)
#         print("✅ Attendance saved to 'attendance.xlsx'.")
#         speak("Attendance saved to Excel file.")

#     # Alerts, graph, and upload
#     if absent_students:
#         send_email_alert(absent_students, email_addresses)
#         plot_attendance_graph(present, all_users)
#         upload_to_firebase("attendance_graph.png")

# if __name__ == "__main__":
#     while True:
#         print("\n=== \U0001F916 Smart Attendance System ===")
#         print("1. Collect face samples")
#         print("2. Train face model")
#         print("3. Start attendance (Save to CSV)")
#         print("4. Start attendance (Save to Excel)")
#         print("5. Exit")
#         choice = input("Choose option (1-5): ")

#         if choice == '1':
#             collect_samples()
#         elif choice == '2':
#             train_model()
#         elif choice == '3':
#             mark_attendance(save_to="csv")
#         elif choice == '4':
#             mark_attendance(save_to="excel")
#         elif choice == '5':
#             speak("Goodbye!")
#             break
#         else:
#             speak("Invalid choice.")

import cv2
import os
import numpy as np
import pyttsx3
import csv
import pandas as pd
import time
import firebase_admin
from firebase_admin import credentials, firestore, storage
import yagmail
import matplotlib.pyplot as plt
from telegram import Bot
import asyncio
from datetime import datetime


SAMPLES_DIR = "samples"
CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
os.makedirs(SAMPLES_DIR, exist_ok=True)
cred = credentials.Certificate("serviceAccountKey.json")  
firebase_admin.initialize_app(cred, {
    'storageBucket': 'your-project-id.appspot.com' 
})
db = firestore.client()

EMAIL_USER = 'sharmavansh969@gmail.com'
EMAIL_PASSWORD = ''  # Replace with your email app password

engine = pyttsx3.init()
engine.setProperty('rate', 150)
engine.setProperty('volume', 1.0)

def speak(text):
    engine.say(text)
    engine.runAndWait()

detector = cv2.CascadeClassifier(CASCADE_PATH)
if detector.empty():
    print(" Error: Could not load Haar Cascade file.")
    exit()

def send_email_alert(absentees, email_addresses):
    if not absentees:
        return
    yag = yagmail.SMTP(EMAIL_USER, EMAIL_PASSWORD)
    subject = "Absent Students Report"
    for absentee, email in zip(absentees, email_addresses):
        body = f"Dear {absentee},\n\nYou were marked absent in today's attendance."
        yag.send(to=email, subject=subject, contents=body)
        print(f"Email sent to {email} for absentee {absentee}")

def plot_attendance_graph(present_list, all_students):
    labels = ['Present', 'Absent']
    values = [len(present_list), len(set(all_students) - set(present_list))]
    plt.figure(figsize=(6, 4))
    plt.bar(labels, values, color=['green', 'red'])
    plt.title('Attendance Report')
    plt.ylabel('Count')
    plt.savefig("attendance_graph.png")
    plt.show()

def upload_to_firebase(file_path):
    bucket = storage.bucket()
    blob = bucket.blob(os.path.basename(file_path))
    blob.upload_from_filename(file_path)
    print(f"\U0001F4E4 Uploaded {file_path} to Firebase Storage.")


def collect_samples():
    face_id = input("Enter a numeric user ID: ")
    name = input("Enter user name: ")

    user_dir = os.path.join(SAMPLES_DIR, f"{face_id}_{name}")
    os.makedirs(user_dir, exist_ok=True)

    cam = cv2.VideoCapture(1, cv2.CAP_DSHOW) 
    if not cam.isOpened():
        print("Error: Could not open camera.")
        speak("Error: Could not open camera.")
        return
    cam.set(3, 640)
    cam.set(4, 480)

    # Define angles and samples per angle
    angles = [
        ("Front", "Look straight at the camera"),
        ("Left", "Turn your face to the left"),
        ("Right", "Turn your face to the right"),
        ("Up", "Tilt your face upward"),
        ("Down", "Tilt your face downward")
    ]


#sample kitne chahiye


    samples_per_angle = 20 
    total_samples = len(angles) * samples_per_angle  





    print("📸 Starting sample collection for multiple angles...")
    speak("Starting sample collection. Please follow the instructions.")
    count = 0

    for angle_name, instruction in angles:
        print(f"Collecting {samples_per_angle} samples for {angle_name} angle...")
        speak(instruction)
        angle_count = 0

        while angle_count < samples_per_angle:
            ret, img = cam.read()
            if not ret:
                print("Failed to capture frame.")
                speak("Failed to capture frame.")
                break

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(gray, 1.1, 3)

            for (x, y, w, h) in faces:
                angle_count += 1
                count += 1
                face_img = gray[y:y+h, x:x+w]
                file_path = f"{user_dir}/face.{face_id}.{count}_{angle_name}.jpg"
                cv2.imwrite(file_path, face_img)
                print(f"Saved sample {count}/{total_samples}: {file_path}")
                cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)

            # Display the current instruction on the video feed
            cv2.putText(img, f"Angle: {angle_name} ({angle_count}/{samples_per_angle})", 
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow('Capturing Face Samples', img)

            k = cv2.waitKey(100) & 0xFF
            if k == 27:  # Exit with ESC key
                break

        if k == 27:
            break

    print("✅ Sample collection completed.")
    speak(f"Collected {count} samples successfully.")
    cam.release()
    cv2.destroyAllWindows()
# def collect_samples():
#     face_id = input("Enter a numeric user ID: ")
#     name = input("Enter user name: ")

#     user_dir = os.path.join(SAMPLES_DIR, f"{face_id}_{name}")
#     os.makedirs(user_dir, exist_ok=True)

 
  

#     cam = cv2.VideoCapture(1,cv2.CAP_DSHOW) 
#     if not cam.isOpened():
#         print(" Error: Could not open camera.")
#         speak("Error: Could not open camera.")
#         return
#     cam.set(3, 640)
#     cam.set(4, 480)

#     print("📸 Taking samples, look at the camera...")
#     speak("Taking samples, please look at the camera.")
#     count = 0

#     while True:
#         ret, img = cam.read()
#         if not ret:
#             print(" Failed to capture frame.")
#             speak("Failed to capture frame.")
#             break
#         gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#         faces = detector.detectMultiScale(gray, 1.1, 3)  
#         for (x, y, w, h) in faces:
#             count += 1
#             face_img = gray[y:y+h, x:x+w]
#             file_path = f"{user_dir}/face.{face_id}.{count}.jpg"
#             cv2.imwrite(file_path, face_img)
#             print(f"Saved sample {count}: {file_path}")
#             cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)
#         cv2.imshow('Capturing Face Samples', img)
#         k = cv2.waitKey(100) & 0xFF
#         if k == 27 or count >= 30: 
#             break

#     print("Samples taken.")
#     speak("Samples taken successfully.")
#     cam.release()
#     cv2.destroyAllWindows()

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
            if img is not None: 
                faces.append(img)
                ids.append(idx)

    if not faces:  
        print(" Error: No valid face samples found for training.")
        speak("Error: No valid face samples found for training.")
        return

    recognizer.train(faces, np.array(ids))
    recognizer.save("trainer.yml")

    with open("labels.txt", "w") as f:
        for name in label_map:
            f.write(name + "\n")

    print(" Model trained with", len(label_map), "labels.")
    speak("Training complete.")


def mark_attendance(save_to="csv"):
    if not os.path.exists("trainer.yml") or not os.path.exists("labels.txt"):
        print(" Model not trained. Train the model first.")
        speak("Model not trained. Please train the model first.")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read("trainer.yml")
    labels = open("labels.txt").read().splitlines()
    if not labels:
        print(" Error: Labels file is empty.")
        speak("Error: Labels file is empty.")
        return

    all_users = set(labels)
    present = set()
    email_addresses = []

    cam = cv2.VideoCapture(1,cv2.CAP_DSHOW)
    if not cam.isOpened():
        print(" Error: Could not open camera.")
        speak("Error: Could not open camera.")
        return
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    attendance_data = []

    print(" Attendance started. Press 'q' to stop.")
    speak("Starting attendance. Press Q to stop.")

    while True:
        ret, frame = cam.read()
        if not ret:
            print(" Failed to capture frame.")
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, 1.2, 5)
        for (x, y, w, h) in faces:
            id_, conf = recognizer.predict(gray[y:y+h, x:x+w])
            if conf < 90 and 0 <= id_ < len(labels):  
                name = labels[id_]
                if name not in present:
                    print(f" Recognized: {name} (ID: {id_}, Confidence: {conf:.2f})")
                    speak(f"{name} is present")
                    present.add(name)
                    attendance_data.append([name, timestamp, "Present"])
                    student_data = db.collection("students").document(str(id_)).get()
                    if student_data.exists:
                        email_addresses.append(student_data.to_dict().get("email", ""))
                cv2.putText(frame, name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            else:
                print(f"⚠️ Unrecognized face (ID: {id_}, Confidence: {conf:.2f})")
                cv2.putText(frame, "Unknown", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imshow("Attendance", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()
#absenties yha se pta lgenege
    all_students = [label.split('_', 1)[-1] for label in labels]
    present_students = [name.split('_', 1)[-1] for name in present]
    absent_students = list(set(all_students) - set(present_students))

   #print and speak absenties name
    for absent in absent_students:
        print(f"❌ Absent: {absent}")
        speak(f"{absent} is absent")
        attendance_data.append([absent, timestamp, "Absent"])
        for label in labels:
            if absent in label:
                id_part = label.split('_')[0]
                absentee_data = db.collection("students").document(id_part).get()
                if absentee_data.exists:
                    email_addresses.append(absentee_data.to_dict().get("email", ""))
                break
    for row in attendance_data:
        db.collection("attendance").add({"name": row[0], "time": row[1], "status": row[2]})

    if save_to == "csv":
        with open('attendance.csv', mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['Name', 'Timestamp', 'Status'])
            writer.writerows(attendance_data)
        print(" Attendance saved to 'attendance.csv'.")
        speak("Attendance saved to CSV file.")

    elif save_to == "excel":
        df = pd.DataFrame(attendance_data, columns=['Name', 'Timestamp', 'Status'])
        df.to_excel('attendance.xlsx', index=False)
        print(" Attendance saved to 'attendance.xlsx'.")
        speak("Attendance saved to Excel file.")

    if absent_students:
        send_email_alert(absent_students, email_addresses)
        plot_attendance_graph(present, all_users)
        upload_to_firebase("attendance_graph.png")

if __name__ == "__main__":
    while True:
        print("\n=== \U0001F916 Smart Attendance System ===")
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
            break
        else:
            speak("Invalid choice.")