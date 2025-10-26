import librosa
import numpy as np
import pandas as pd
import os
import glob
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# --- 1. Define Feature Extraction Function ---
# This function takes a file path, loads the audio,
# and extracts features like MFCC, pitch, and energy.

def extract_features(file_path):
    try:
        # Load audio file
        y, sr = librosa.load(file_path, duration=3, offset=0.5)
        
        # --- Extract Features ---
        
        # MFCC (Mel-Frequency Cepstral Coefficients)
        mfcc = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0)
        
        # Pitch (Fundamental Frequency)
        pitches, magnitudes = librosa.core.piptrack(y=y, sr=sr)
        pitch = np.mean(pitches[magnitudes > np.median(magnitudes)])
        if np.isnan(pitch):
            pitch = 0.0

        # Energy (Root Mean Square - RMS)
        rms = np.mean(librosa.feature.rms(y=y))
        
        # Combine features into a single array
        features = np.hstack((mfcc, pitch, rms))
        
        return features
    
    except Exception as e:
        print(f"Error extracting features from {file_path}: {e}")
        return None

# --- 2. Define RAVDESS Emotion Labels ---
# We'll simplify the 8 RAVDESS emotions into 4 key moods
def get_simplified_emotion(label):
    if label == '03':
        return 'energetic' # Happy
    if label == '05':
        return 'tense'     # Angry
    if label == '04':
        return 'sad'
    if label in ['01', '02']:
        return 'calm'      # Neutral/Calm
    return None # Ignore fearful, disgust, surprised for this example


# --- 3. Load Data and Extract Features ---
print("Starting feature extraction...")

# *** IMPORTANT: Update this path to where you extracted RAVDESS ***
RAVDESS_PATH = "/Users/varun/Downloads/Audio_Speech_Actors_01-24" 

# Check if the path is valid
if RAVDESS_PATH == "path/to/your/Audio_Speech_Actors_01-24":
    print("="*50)
    print("ERROR: Please update the 'RAVDESS_PATH' variable")
    print("in train_mood_model.py to the location of")
    print("your 'Audio_Speech_Actors_01-24' folder.")
    print("="*50)
    exit()

X, y = [], []

for actor_folder in os.listdir(RAVDESS_PATH):
    actor_path = os.path.join(RAVDESS_PATH, actor_folder)
    if not os.path.isdir(actor_path):
        continue

    print(f"Processing {actor_folder}...")
    for file in glob.glob(os.path.join(actor_path, "*.wav")):
        basename = os.path.basename(file)
        parts = basename.split('-')
        
        if len(parts) < 7:
            continue
            
        emotion_code = parts[2]
        emotion = get_simplified_emotion(emotion_code)
        
        if emotion:
            features = extract_features(file)
            if features is not None:
                X.append(features)
                y.append(emotion)

print(f"Extracted features for {len(X)} files.")

# --- 4. Create DataFrame and Split Data ---
df = pd.DataFrame(X)
df['emotion'] = y
df = df.dropna()

X = df.drop('emotion', axis=1)
y = df['emotion']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 5. Train the Model ---
print("Training the mood analysis model...")

model = RandomForestClassifier(n_estimators=300, random_state=42)
model.fit(X_train, y_train)

# --- 6. Evaluate the Model ---
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel training complete.")
print(f"Accuracy on test set: {accuracy * 100:.2f}%")

# --- 7. Save the Model ---
joblib.dump(model, 'mood_model.joblib')
print("Model saved to 'mood_model.joblib'")