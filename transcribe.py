import whisper
import pyaudio
import wave
import os

# --- Audio Recording Parameters ---
CHUNK = 1024             # Samples per frame
FORMAT = pyaudio.paInt16   # Audio format (16-bit)
CHANNELS = 1               # Mono audio
RATE = 16000               # Sample rate (Hz), 16kHz is good for speech
RECORD_SECONDS = 10        # Duration of each recording chunk
TEMP_WAV_FILE = "temp_audio.wav"

# --- Initialize PyAudio ---
p = pyaudio.PyAudio()

# --- Load Whisper Model ---
# 'tiny' is fast but less accurate. 'base' is a good balance.
# 'small', 'medium', 'large' are more accurate but slower.
try:
    model = whisper.load_model("base")
    print("Whisper 'base' model loaded.")
except Exception as e:
    print(f"Error loading Whisper model: {e}")
    print("Please ensure you have ffmpeg installed (https://ffmpeg.org/download.html).")
    exit()

print("\n--- Starting Real-Time Transcription ---")
print("Speak into your microphone. Press Ctrl+C to stop.")

try:
    while True:
        print(f"\nListening for {RECORD_SECONDS} seconds...")
        
        stream = p.open(format=FORMAT,
                        channels=CHANNELS,
                        rate=RATE,
                        input=True,
                        frames_per_buffer=CHUNK)

        frames = []

        # --- Record Audio Chunk ---
        for i in range(0, int(RATE / CHUNK * RECORD_SECONDS)):
            data = stream.read(CHUNK)
            frames.append(data)

        # --- Stop and Close Stream ---
        stream.stop_stream()
        stream.close()

        # --- Save Audio Chunk to a Temporary WAV File ---
        wf = wave.open(TEMP_WAV_FILE, 'wb')
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(p.get_sample_size(FORMAT))
        wf.setframerate(RATE)
        wf.writeframes(b''.join(frames))
        wf.close()

        # --- Transcribe the Audio File with Whisper ---
        try:
            result = model.transcribe(TEMP_WAV_FILE, fp16=False)
            transcript = result['text'].strip()
            
            if transcript:
                print(f"Transcription: {transcript}")
            else:
                print("Transcription: [No speech detected or unclear audio]")

        except Exception as e:
            print(f"Error during transcription: {e}")

except KeyboardInterrupt:
    print("\n--- Stopping Transcription ---")

finally:
    # --- Cleanup ---
    p.terminate()
    if os.path.exists(TEMP_WAV_FILE):
        os.remove(TEMP_WAV_FILE)