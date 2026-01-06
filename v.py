import face_recognition
import cv2
import numpy as np
import os
import pandas as pd
from datetime import datetime

# Known faces ke samples collect karna ('s' key)
def collect_samples(known_faces_dir):
    if not os.path.exists(known_faces_dir):
        os.makedirs(known_faces_dir)
        print(f"'{known_faces_dir}' folder banaya gaya")

    cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)  # External webcam with DirectShow
    if not cap.isOpened():
        print("Webcam access nahi hua. Default webcam try kar raha hoon...")
        cap = cv2.VideoCapture(0)  # Fallback to default webcam
        if not cap.isOpened():
            print("Default webcam bhi access nahi hua")
            return False

    print("Sample collection shuru. Ek-ek karke naam daalein.")
    print("'c' dabayein capture ke liye, 'q' dabayein agle person ke liye")
    
    while True:
        name = input("Person ka naam daalein (khali chhodkar Enter dabayein khatam karne ke liye): ")
        if not name:
            break
        
        image_path = os.path.join(known_faces_dir, f"{name}.jpg")
        if os.path.exists(image_path):
            print(f"{name} ka sample pehle se hai. Overwrite karna chahte hain? (y/n)")
            if input().lower() != 'y':
                continue

        print(f"{name} ka sample le rahe hain...")
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Frame capture nahi hua")
                break
                
            cv2.imshow('Camera - c for capture', frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('c'):
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                # Ensure uint8 format before saving
                if rgb_frame.dtype != np.uint8:
                    rgb_frame = rgb_frame.astype(np.uint8)
                cv2.imwrite(image_path, cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR))
                print(f"{name} ka sample saved as {image_path}")
                break
            elif key == ord('q'):
                print("Capture cancelled for this person")
                break

    cap.release()
    cv2.destroyAllWindows()
    return True

# Known faces load aur train karna ('t' key)
def train_known_faces(known_faces_dir):
    known_encodings = []
    known_names = []
    
    files = [f for f in os.listdir(known_faces_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    if not files:
        print(f"'{known_faces_dir}' mein koi sample nahi mila")
        return known_encodings, known_names

    print(f"Training shuru. {len(files)} sample(s) mile...")
    
    for filename in files:
        image_path = os.path.join(known_faces_dir, filename)
        print(f"Training: {filename}")
        
        # Load image using OpenCV for more control
        bgr_image = cv2.imread(image_path)
        if bgr_image is None:
            print(f"{filename} load nahi hua - Corrupt ya invalid file")
            continue

        # Convert to RGB and ensure 8-bit format
        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        if rgb_image.dtype != np.uint8:
            rgb_image = rgb_image.astype(np.uint8)

        try:
            encodings = face_recognition.face_encodings(rgb_image)
            if encodings:
                known_encodings.append(encodings[0])
                known_names.append(os.path.splitext(filename)[0])
                print(f"{filename} trained successfully")
            else:
                print(f"{filename} mein face nahi mila")
        except Exception as e:
            print(f"Error processing {filename}: {str(e)}")

    return known_encodings, known_names

# Attendance mark karna
def mark_attendance(name, csv_file='attendance.csv'):
    now = datetime.now()
    dt_string = now.strftime('%Y-%m-%d %H:%M:%S')
    if os.path.exists(csv_file):
        df = pd.read_csv(csv_file)
    else:
        df = pd.DataFrame(columns=['Name', 'Time'])

    if name not in df['Name'].values:
        new_entry = pd.DataFrame([[name, dt_string]], columns=['Name', 'Time'])
        df = pd.concat([df, new_entry], ignore_index=True)
        df.to_csv(csv_file, index=False)
        print(f"{name} ki attendance marked at {dt_string}")
    else:
        print(f"{name} pehle se present hai")

# Live face recognition aur attendance ('a' key)
def recognize_and_mark_attendance(known_encodings, known_names):
    cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)  # External webcam with DirectShow
    if not cap.isOpened():
        print("Webcam access nahi hua. Default webcam try kar raha hoon...")
        cap = cv2.VideoCapture(0)  # Fallback to default webcam
        if not cap.isOpened():
            print("Default webcam bhi access nahi hua")
            return

    print("Attendance shuru. 'q' dabayein khatam karne ke liye")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Frame capture nahi hua")
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if rgb_frame.dtype != np.uint8:
            rgb_frame = rgb_frame.astype(np.uint8)

        try:
            # Get only the first face location
            face_locations = face_recognition.face_locations(rgb_frame, model="hog")
            if face_locations:
                # Take only the first face
                face_location = face_locations[0]
                face_encoding = face_recognition.face_encodings(rgb_frame, [face_location])[0]
                
                matches = face_recognition.compare_faces(known_encodings, face_encoding)
                face_distances = face_recognition.face_distance(known_encodings, face_encoding)

                if any(matches):
                    best_match_index = np.argmin(face_distances)
                    if matches[best_match_index]:
                        name = known_names[best_match_index]
                        mark_attendance(name)
                        top, right, bottom, left = face_location
                        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                        cv2.putText(frame, name, (left, top - 10), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
                else:
                    # If no match found, show "Unknown"
                    top, right, bottom, left = face_location
                    cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
                    cv2.putText(frame, "Unknown", (left, top - 10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            else:
                # Display message when no face is detected
                cv2.putText(frame, "No face detected", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

        except Exception as e:
            print(f"Error in face detection: {str(e)}")
            continue

        cv2.imshow('Attendance System', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# Main menu with key controls
def main():
    known_faces_dir = "known_faces"
    known_encodings = []
    known_names = []
    
    while True:
        print("\n=== Smart Attendance System ===")
        print("Press 's' to collect samples")
        print("Press 't' to train faces")
        print("Press 'a' to start attendance")
        print("Press 'q' to quit")
        
        key = input("Enter your choice (s/t/a/q): ").lower()

        if key == 's':
            print("\nStarting Sample Collection...")
            if collect_samples(known_faces_dir):
                print("Samples collection complete")
                
        elif key == 't':
            print("\nStarting Training...")
            known_encodings, known_names = train_known_faces(known_faces_dir)
            if not known_encodings:
                print("Koi faces train nahi hue")
            else:
                print("Training complete")
                
        elif key == 'a':
            if not known_encodings:
                print("\nPehle faces train karein!")
            else:
                print("\nStarting Attendance...")
                recognize_and_mark_attendance(known_encodings, known_names)
                
        elif key == 'q':
            print("Program band ho raha hai...")
            break
            
        else:
            print("Galat choice! 's', 't', 'a', ya 'q' dabayein")

if __name__ == "__main__":
    main()