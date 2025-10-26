import whisper
import pyaudio
import wave
import os
import librosa
import numpy as np
import joblib

# --- Audio Recording Parameters ---
CHUNK = 1024
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000
RECORD_SECONDS = 5  # Shorter chunks for a more "real-time" feel
TEMP_WAV_FILE = "temp_audio.wav"

# --- Initialize PyAudio ---
p = pyaudio.PyAudio()

# --- Load Whisper Model ---
try:
    model_whisper = whisper.load_model("base")
    print("Whisper 'base' model loaded.")
except Exception as e:
    print(f"Error loading Whisper model: {e}\nCheck ffmpeg installation.")
    exit()

# --- Load Mood Analysis Model ---
try:
    model_mood = joblib.load('mood_model.joblib')
    print("Mood analysis model 'mood_model.joblib' loaded.")
except Exception as e:
    print(f"Error loading mood model: {e}\nDid you run train_mood_model.py first?")
    exit()

# --- Feature Extraction Function (Copied from training script) ---
def extract_features(file_path):
    try:
        y, sr = librosa.load(file_path, duration=3, offset=0.5)
        
        mfcc = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0)
        
        pitches, magnitudes = librosa.core.piptrack(y=y, sr=sr)
        pitch = np.mean(pitches[magnitudes > np.median(magnitudes)])
        if np.isnan(pitch):
            pitch = 0.0

        rms = np.mean(librosa.feature.rms(y=y))
        
        features = np.hstack((mfcc, pitch, rms))
        
        # Ensure feature vector is the correct shape
        # Our model was trained on 42 features (40 MFCCs + 1 pitch + 1 RMS)
        if features.shape[0] != 42: 
             print(f"Feature shape mismatch: {features.shape}. Skipping.")
             return None
             
        return features
    
    except Exception as e:
        print(f"Error extracting features from {file_path}: {e}")
        return None

# --- Main Application Loop ---
print("\n--- Starting Real-Time Summarizer & Mood Analyzer ---")
print("Speak into your microphone. Press Ctrl+C to stop.")

try:
    while True:
        print(f"\nListening for {RECORD_SECONDS} seconds...")
        
        stream = p.open(format=FORMAT, channels=CHANNELS, rate=RATE,
                        input=True, frames_per_buffer=CHUNK)
        frames = []

        for i in range(0, int(RATE / CHUNK * RECORD_SECONDS)):
            data = stream.read(CHUNK)
            frames.append(data)

        stream.stop_stream()
        stream.close()

        wf = wave.open(TEMP_WAV_FILE, 'wb')
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(p.get_sample_size(FORMAT))
        wf.setframerate(RATE)
        wf.writeframes(b''.join(frames))
        wf.close()

        # --- 1. Get Transcription ---
        transcript = "[Transcription failed]"
        try:
            result = model_whisper.transcribe(TEMP_WAV_FILE, fp16=False)
            transcript = result['text'].strip()
        except Exception as e:
            print(f"Transcription Error: {e}")

        # --- 2. Get Mood ---
        mood = "[Mood analysis failed]"
        try:
            features = extract_features(TEMP_WAV_FILE)
            
            if features is not None:
                # Reshape for a single prediction
                features = features.reshape(1, -1)
                
                # Make prediction
                prediction = model_mood.predict(features)
                mood = prediction[0]
            else:
                mood = "[Feature extraction failed]"
                
        except Exception as e:
            print(f"Mood Analysis Error: {e}")

        # --- 3. Display Results ---
        print("------------------------------------------")
        print(f"  MOOD: {mood.upper()}")
        print(f"  TEXT: {transcript if transcript else '[No speech detected]'}")
        print("------------------------------------------")

except KeyboardInterrupt:
    print("\n--- Stopping Application ---")

finally:
    p.terminate()
    if os.path.exists(TEMP_WAV_FILE):
        os.remove(TEMP_WAV_FILE)