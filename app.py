import streamlit as st
import whisper
import pyaudio
import wave
import os
import librosa
import numpy as np
import joblib
import time

# --- Load Models (Do this once) ---
# Use Streamlit's cache to load models only once
@st.cache_resource
def load_models():
    print("Loading models...")
    try:
        model_whisper = whisper.load_model("base")
    except Exception as e:
        st.error(f"Error loading Whisper model: {e}. Check ffmpeg.")
        return None, None
    
    try:
        model_mood = joblib.load('mood_model.joblib')
    except Exception as e:
        st.error(f"Error loading mood model: {e}. Run train_mood_model.py.")
        return None, None
        
    print("Models loaded successfully.")
    return model_whisper, model_mood

model_whisper, model_mood = load_models()

# --- Feature Extraction Function (Same as before) ---
def extract_features(file_path):
    try:
        y, sr = librosa.load(file_path, duration=3, offset=0.5)
        mfcc = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0)
        pitches, magnitudes = librosa.core.piptrack(y=y, sr=sr)
        pitch = np.mean(pitches[magnitudes > np.median(magnitudes)])
        if np.isnan(pitch): pitch = 0.0
        rms = np.mean(librosa.feature.rms(y=y))
        features = np.hstack((mfcc, pitch, rms))
        if features.shape[0] != 42: return None
        return features
    except Exception:
        return None

# --- Audio Recording Parameters ---
CHUNK = 1024
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000
RECORD_SECONDS = 5
TEMP_WAV_FILE = "temp_audio.wav"

# Initialize PyAudio (do this once)
@st.cache_resource
def get_pyaudio_instance():
    return pyaudio.PyAudio()

p = get_pyaudio_instance()

# --- Streamlit App ---
st.title("Real-Time Meeting Summarizer & Mood Analyzer 🗣️")

# Initialize session state
if 'running' not in st.session_state:
    st.session_state.running = False
if 'transcript' not in st.session_state:
    st.session_state.transcript = []
if 'mood' not in st.session_state:
    st.session_state.mood = "calm" # Default mood

# --- UI Layout ---
col1, col2 = st.columns([3, 1])

with col1:
    st.header("Live Transcript")
    transcript_placeholder = st.empty()

with col2:
    st.header("Current Mood")
    mood_placeholder = st.empty()
    
    start_button = st.button("Start Listening", key="start", use_container_width=True)
    stop_button = st.button("Stop Listening", key="stop", use_container_width=True)

if start_button:
    st.session_state.running = True
    st.success("Listening... Speak into your microphone.")

if stop_button:
    st.session_state.running = False
    st.info("Stopped listening.")

# --- Main Processing Loop ---
while st.session_state.running:
    if not model_whisper or not model_mood:
        st.error("Models not loaded. Stopping.")
        st.session_state.running = False
        break

    stream = p.open(format=FORMAT, channels=CHANNELS, rate=RATE,
                    input=True, frames_per_buffer=CHUNK)
    frames = []

    # Record
    for _ in range(0, int(RATE / CHUNK * RECORD_SECONDS)):
        data = stream.read(CHUNK)
        frames.append(data)

    stream.stop_stream()
    stream.close()

    # Save temp file
    wf = wave.open(TEMP_WAV_FILE, 'wb')
    wf.setnchannels(CHANNELS)
    wf.setsampwidth(p.get_sample_size(FORMAT))
    wf.setframerate(RATE)
    wf.writeframes(b''.join(frames))
    wf.close()

    # --- 1. Get Transcription ---
    transcript = ""
    try:
        result = model_whisper.transcribe(TEMP_WAV_FILE, fp16=False)
        transcript = result['text'].strip()
    except Exception as e:
        print(f"Transcription error: {e}")
        transcript = "[Transcription error]"

    # --- 2. Get Mood ---
    mood = st.session_state.mood # Default to last known mood
    try:
        features = extract_features(TEMP_WAV_FILE)
        if features is not None:
            features = features.reshape(1, -1)
            prediction = model_mood.predict(features)
            mood = prediction[0]
            st.session_state.mood = mood # Update session state
    except Exception as e:
        print(f"Mood analysis error: {e}")
        mood = "[Analysis error]"

    # --- 3. Update UI ---
    if transcript and not transcript.startswith("["):
        st.session_state.transcript.append(f"**[{mood.upper()}]** {transcript}")
    
    # Display the last 10 entries
    transcript_placeholder.markdown("\n\n".join(st.session_state.transcript[-10:]))
    
    # Update mood emoji
    mood_emoji_map = {
        'energetic': '😄',
        'tense': '😠',
        'sad': '😢',
        'calm': '😌',
    }
    mood_placeholder.markdown(f"<h1 style='text-align: center; font-size: 5em;'>{mood_emoji_map.get(st.session_state.mood, '😐')}</h1>", unsafe_allow_html=True)
    mood_placeholder.markdown(f"<h3 style='text-align: center;'>{st.session_state.mood.capitalize()}</h3>", unsafe_allow_html=True)

    # Rerun the script to create a loop
    time.sleep(0.1) # Short delay
    st.rerun()

# Clean up on exit (though Streamlit handles this well)
if os.path.exists(TEMP_WAV_FILE):
    os.remove(TEMP_WAV_FILE)