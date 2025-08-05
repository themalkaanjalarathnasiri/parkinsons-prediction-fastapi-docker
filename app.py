import os
import librosa
import numpy as np
import pickle
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
import scipy.signal

# Initialize FastAPI
app = FastAPI()

# Load the pre-trained model from .pkl file
with open('deep_learning_model_80.pkl', 'rb') as f:
    model = pickle.load(f)

# Load the pre-fitted scaler from scaler.pkl
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Helper function to clean and preprocess audio
def clean_audio(file_path, sr=22050):
    y, _ = librosa.load(file_path, sr=sr)

    # Normalize audio (keep amplitude between -1 and 1)
    y = y / np.max(np.abs(y) + 1e-9)

    # Trim silence (leading and trailing silence)
    y, _ = librosa.effects.trim(y, top_db=20)

    # Apply a bandpass filter (80Hz - 8000Hz)
    sos = scipy.signal.butter(10, [80, 8000], btype='bandpass', fs=sr, output='sos')
    y = scipy.signal.sosfilt(sos, y)

    return y

# Helper function to extract MFCC features
def extract_mfcc(audio, sr=22050, n_mfcc=13):
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
    return np.mean(mfcc.T, axis=0)  # Averaging over time frames

# Serve the index.html page at the root URL
@app.get("/", response_class=HTMLResponse)
async def index():
    with open("index.html", "r") as f:
        return f.read()

# Define the API route for uploading files
@app.post("/upload/")
async def upload_file(file: UploadFile = File(...)):
    # Save the uploaded file
    file_path = os.path.join('uploads', file.filename)
    with open(file_path, 'wb') as f:
        f.write(file.file.read())

    # Preprocess audio and extract MFCCs
    audio = clean_audio(file_path)
    mfcc_features = extract_mfcc(audio)

    # Ensure the MFCC features are in the correct shape for the model
    mfcc_features = mfcc_features.reshape(1, -1)  # Ensure it's 2D (n_samples, n_features)

    # Scale features using the pre-fitted scaler
    mfcc_features_scaled = scaler.transform(mfcc_features)

    # Make prediction
    prediction = model.predict(mfcc_features_scaled)

    # For binary classification (0 or 1)
    if len(prediction.shape) > 1 and prediction.shape[1] > 1:  # multi-class output (probabilities)
        predicted_class = np.argmax(prediction, axis=1)[0]  # Get the class with the highest probability
    else:
        predicted_class = prediction[0]  # Binary classification

    # Return the result as a JSON response
    result = "Healthy" if predicted_class == 0 else "Parkinson's Disease"
    
    return {"prediction": result}
