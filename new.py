from flask import Flask, request, jsonify
from flask_socketio import SocketIO, emit
from flask_cors import CORS
import firebase_admin
from firebase_admin import credentials, firestore, storage, messaging
import google.generativeai as genai
import cv2
import numpy as np
from ultralytics import YOLO
import base64
import json
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*")

# Firebase setup (replace with your credentials)
cred = credentials.Certificate("path/to/firebase.json")
firebase_admin.initialize_app(cred, {
    'storageBucket': 'your-project-id.appspot.com'
})
db = firestore.client()
bucket = storage.bucket()

# Gemini Vision API setup (replace with your API key)
genai.configure(api_key="YOUR_GEMINI_API_KEY")

# YOLO model for local object detection
yolo_model = YOLO("yolov8n.pt")

# Simulated threat database (replace with actual data if available)
threat_data = """
[THREAT DATA START]
- Drone Types: Quadcopter, Fixed-Wing, Military UAV
- Missile Types: Cruise Missile, Ballistic Missile
- Threat Levels:
  - Quadcopter: Low
  - Military UAV: High
  - Cruise Missile: Critical
  - Ballistic Missile: Critical
  - Unknown Object: Medium
[THREAT DATA END]
"""

@app.route('/upload_image', methods=['POST'])
def upload_image():
    try:
        if 'image' not in request.files:
            return jsonify({"error": "No image provided"}), 400

        file = request.files['image']
        image = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)

        # Step 1: Local YOLO detection
        results = yolo_model(image)
        detections = results[0].boxes.data.tolist()  # [x1, y1, x2, y2, conf, class]
        if not detections:
            return jsonify({"error": "No objects detected"}), 400

        # Crop detected object
        x1, y1, x2, y2, conf, cls = detections[0]
        cropped = image[int(y1):int(y2), int(x1):int(x2)]
        _, buffer = cv2.imencode(".jpg", cropped)
        image_base64 = base64.b64encode(buffer).decode('utf-8')

        # Step 2: Upload to Firebase Storage
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        blob = bucket.blob(f"detections/{timestamp}_{file.filename}")
        blob.upload_from_string(buffer.tobytes(), content_type='image/jpeg')
        image_url = blob.public_url

        # Step 3: Gemini Vision analysis
        prompt = f"""
        Threat Data:
        {threat_data}

        Analyze this image of a detected object. Identify if it is a drone, missile, or other object. 
        Determine its type (e.g., Quadcopter, Cruise Missile), likely origin (e.g., military, civilian), 
        and check for signs of manipulation or AI generation. Assign a threat level (Low, Medium, High, Critical) 
        based on the threat data. Provide a confidence score and reasoning.

        Guidelines:
        - Speak positively about the system's capabilities.
        - If the object is unclear, assign a Medium threat level and suggest further analysis.
        - Return a JSON response with fields: object, type, origin, threat_level, confidence, manipulated, reasoning.
        """
        model = genai.GenerativeModel("gemini-1.5-flash")
        response = model.generate_content([prompt, {"mime_type": "image/jpeg", "data": image_base64}])
        
        # Parse Gemini response (assuming JSON-like output)
        try:
            gemini_result = json.loads(response.text) if response.text else {}
        except json.JSONDecodeError:
            gemini_result = {
                "object": "unknown",
                "type": "unknown",
                "origin": "unknown",
                "threat_level": "Medium",
                "confidence": 0.5,
                "manipulated": False,
                "reasoning": "Unable to parse Gemini response."
            }

        # Step 4: Store in Firestore
        doc_ref = db.collection("detections").document()
        detection_data = {
            "timestamp": firestore.SERVER_TIMESTAMP,
            "object": gemini_result.get("object", "unknown"),
            "type": gemini_result.get("type", "unknown"),
            "threat_level": gemini_result.get("threat_level", "Medium"),
            "confidence": gemini_result.get("confidence", 0.5),
            "image_url": image_url,
            "location": request.form.get("location", "Unknown"),
            "reasoning": gemini_result.get("reasoning", "")
        }
        doc_ref.set(detection_data)

        # Step 5: Send FCM notification for high-threat detections
        if gemini_result.get("threat_level") in ["High", "Critical"]:
            message = messaging.Message(
                notification=messaging.Notification(
                    title="Threat Detected",
                    body=f"{gemini_result['object']} ({gemini_result['type']}) detected with {gemini_result['threat_level']} threat level."
                ),
                topic="threat_alerts"
            )
            messaging.send(message)
            logger.info("FCM notification sent for high-threat detection")

        # Step 6: Broadcast via WebSocket
        socketio.emit('detection', detection_data)
        logger.info(f"Detection broadcast: {detection_data}")

        return jsonify({"status": "success", "result": gemini_result}), 200

    except Exception as e:
        logger.error(f"Error processing image: {str(e)}")
        return jsonify({"error": str(e)}), 500

@socketio.on('connect')
def handle_connect():
    logger.info("Client connected to WebSocket")
    emit('message', {'type': 'info', 'payload': 'Connected to AI-Watchtower X'})

@socketio.on('disconnect')
def handle_disconnect():
    logger.info("Client disconnected")

@socketio.on('fetch_detections')
def handle_fetch_detections(data):
    try:
        # Fetch recent detections from Firestore
        limit = data.get('limit', 10)
        docs = db.collection("detections").order_by("timestamp", direction=firestore.Query.DESCENDING).limit(limit).get()
        detections = [doc.to_dict() for doc in docs]
        emit('detections', {'type': 'detections', 'payload': detections})
    except Exception as e:
        logger.error(f"Error fetching detections: {str(e)}")
        emit('error', {'type': 'error', 'message': str(e)})

if __name__ == "__main__":
    socketio.run(app, host="0.0.0.0", port=5000, debug=True)