import cv2
import os
import numpy as np
import tensorflow as tf
import json
import time
import requests
from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO
from twilio.rest import Client
from collections import Counter
import threading

app = Flask(__name__)
socketio = SocketIO(app)

# Twilio credentials (loaded from environment variables)
TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN")
TWILIO_WHATSAPP_NUMBER = os.getenv("TWILIO_WHATSAPP_NUMBER")
TEACHER_WHATSAPP_NUMBER = os.getenv("TEACHER_WHATSAPP_NUMBER")

client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)

# Load the fine-tuned ResNet model
MODEL_PATH = r"C:\Users\Mahesh\Downloads\emotion_project\emotion_project\models\daisee_resnet50_finetuned.h5"
model = tf.keras.models.load_model(MODEL_PATH)

# Define emotions
EMOTIONS = ["boredom", "confusion", "engagement", "frustration"]

# Emotion-based suggestions
SUGGESTIONS = {
    "boredom": "Try using more engaging activities or storytelling.",
    "confusion": "Clarify concepts with more examples or break down the topic.",
    "engagement": "Keep up the great work! Encourage discussion.",
    "frustration": "Slow down, allow students to ask questions, and provide reassurance."
}

emotion_counts = Counter()

@app.route("/")
def index():
    return render_template("dashboard.html")

@app.route("/update_emotion", methods=["POST"])
def update_emotion():
    data = request.get_json()
    emotion = data["emotion"]
    suggestion = SUGGESTIONS.get(emotion, "No suggestion available.")
    
    # Update frontend dashboard
    socketio.emit("update_dashboard", {"emotion": emotion, "suggestion": suggestion})
    return jsonify({"message": "Emotion updated"})

# Function to preprocess frame
def preprocess_frame(frame):
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # Convert to RGB
    frame = cv2.resize(frame, (224, 224))  # Resize to ResNet input size
    frame = frame.astype("float32") / 255.0  # Normalize
    frame = np.expand_dims(frame, axis=0)  # Add batch dimension
    return frame

# Function to detect emotions in real-time
def detect_emotions():
    cap = cv2.VideoCapture(0)
    global emotion_counts

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        processed_frame = preprocess_frame(frame)
        predictions = model.predict(processed_frame)
        predicted_emotion = EMOTIONS[np.argmax(predictions)]

        emotion_counts[predicted_emotion] += 1
        print(f"Detected emotion: {predicted_emotion}")

        cv2.putText(frame, predicted_emotion, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Emotion Detection", frame)

        requests.post("http://localhost:5000/update_emotion", json={"emotion": predicted_emotion})

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# Function to send WhatsApp notifications every 5 minutes
def send_periodic_notifications():
    while True:
        if emotion_counts:
            most_common_emotion = emotion_counts.most_common(1)[0][0]
            message = f"ALERT: Students are showing {most_common_emotion} in class. Suggestion: {SUGGESTIONS.get(most_common_emotion, 'No suggestion available.')}"
            
            try:
                message_response = client.messages.create(
                    from_=TWILIO_WHATSAPP_NUMBER,
                    body=message,
                    to=TEACHER_WHATSAPP_NUMBER
                )
                print(f"✅ Message sent successfully! SID: {message_response.sid}")
            except Exception as e:
                print(f"❌ Error sending message: {str(e)}")

        time.sleep(120)  # Wait for 5 minutes (300 seconds)

# Start the Flask server and emotion detection
if __name__ == "__main__":
    socketio.start_background_task(target=detect_emotions)  # Run emotion detection
    socketio.start_background_task(target=send_periodic_notifications)  # Send messages every 5 min
    socketio.run(app, debug=True, port=5000)
