from flask import Flask, render_template, request
import cv2
import os
import numpy as np

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
PHOTO_FOLDER = "static/fest_photos"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PHOTO_FOLDER, exist_ok=True)

# Load the face detection cascade classifier
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def has_face(image_path):
    try:
        # Read the image
        img = cv2.imread(image_path)
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # Detect faces
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        return len(faces) > 0
    except Exception as e:
        print(f"Error processing {image_path}: {str(e)}")
        return False

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    file = request.files["file"]
    
    if not file:
        return render_template("results.html", error="No file uploaded")
        
    path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(path)

    # Check if the uploaded image has a face
    if not has_face(path):
        return render_template("results.html", error="No face detected in the uploaded image")
    
    # Return all photos from the fest_photos directory
    results = []
    for filename in os.listdir(PHOTO_FOLDER):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            results.append(f"/static/fest_photos/{filename}")
            
    return render_template("results.html", photos=results)

if __name__ == "__main__":
    app.run(debug=True)
