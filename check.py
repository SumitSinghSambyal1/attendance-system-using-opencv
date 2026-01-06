import cv2
import os
import numpy as np

def calculate_accuracy(test_dir, recognizer, detector, threshold=70):
    """
    Function to calculate the accuracy of the trained model.
    
    Parameters:
    test_dir (str): Directory containing the test dataset.
    recognizer (cv2.face_LBPHFaceRecognizer): Trained face recognizer.
    detector (cv2.CascadeClassifier): Face detection model.
    threshold (int): Minimum confidence threshold for valid recognition.
    
    Returns:
    accuracy (float): Accuracy percentage of the face recognition model.
    """
    faces = []
    labels = []
    correct_predictions = 0
    total_predictions = 0
    test_directory = r"C:/Users/hp/3D Objects/attendance/test_samples"  # Use raw string literal for paths

    # Loop through the test dataset directory
    for person_name in os.listdir(test_dir):
        person_path = os.path.join(test_dir, person_name)
        
        # Process each image in the person's directory
        if os.path.isdir(person_path):
            for image_name in os.listdir(person_path):
                img_path = os.path.join(person_path, image_name)
                gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)  # Convert image to grayscale
                
                # Detect faces
                detected_faces = detector.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
                
                for (x, y, w, h) in detected_faces:
                    face_roi = gray[y:y+h, x:x+w]
                    predicted_id, confidence = recognizer.predict(face_roi)
                    
                    # Check if the prediction is correct based on the confidence threshold
                    if confidence < threshold:
                        if os.path.basename(img_path) == f"face.{predicted_id}.jpg":
                            correct_predictions += 1
                        total_predictions += 1
    
    # Calculate accuracy
    if total_predictions > 0:
        accuracy = (correct_predictions / total_predictions) * 100
        print(f"Accuracy: {accuracy:.2f}%")
    else:
        print("No valid predictions were made.")
    
    return accuracy

# Test the function
if __name__ == "__main__":
    # Initialize face recognizer and face detector
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read("trainer.yml")  # Load the trained model
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    # Call the accuracy function
    test_directory = "test_samples"  # Folder with test images
    accuracy = calculate_accuracy(test_directory, recognizer, detector)
