import sys
import queue
import threading
import time
from scipy.signal import resample
import sounddevice as sd
import numpy as np
from faster_whisper import WhisperModel
from transformers import pipeline

# Configure standard output to use UTF-8 to prevent UnicodeEncodeError with emojis on Windows
sys.stdout.reconfigure(encoding='utf-8')

print("Loading emotion model...")
emotion_model = pipeline(
    "audio-classification",
    model="ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"
)

# Load Faster Whisper model with GPU/CPU fallback
try:
    print("Loading Faster Whisper model (GPU)...")
    model = WhisperModel("small", device="cuda", compute_type="float16")
except Exception as e:
    print(f"Warning: CUDA model initialization failed ({e}). Falling back to CPU Whisper model...")
    model = WhisperModel("small", device="cpu", compute_type="int8")

# Constants
INPUT_SAMPLE_RATE = 48000
TARGET_SAMPLE_RATE = 16000
SILENCE_THRESHOLD = 0.02
SILENCE_LIMIT_SEC = 1.5      # Seconds of silence after speech to trigger transcription
MAX_SPEECH_LIMIT_SEC = 15.0   # Maximum seconds of speech before auto-transcribing

audio_queue = queue.Queue()
speech_buffer = []
silence_duration = 0.0
is_speaking = False

print("\n🎤 Syncore Streaming Started... Speak now\n")

# Audio callback to capture microphone input
def audio_callback(indata, frames, time_info, status):
    if status:
        print(f"Audio Callback Status Warning: {status}", file=sys.stderr)
    audio_queue.put(indata.copy())

# Start microphone stream with fallback to default device
try:
    stream = sd.InputStream(
        device=9,  
        channels=1,
        samplerate=INPUT_SAMPLE_RATE,
        callback=audio_callback
    )
    print("Opened input stream on Device 9 (Microphone Array WASAPI).")
except Exception as e:
    print(f"Warning: Could not open Device 9 ({e}). Falling back to system default input device.")
    stream = sd.InputStream(
        channels=1,
        samplerate=INPUT_SAMPLE_RATE,
        callback=audio_callback
    )

stream.start()

def processing_loop():
    global speech_buffer, silence_duration, is_speaking

    while True:
        chunks_processed = 0
        
        # Drain all available chunks in the queue to eliminate latency backlog
        while not audio_queue.empty():
            try:
                new_chunk = audio_queue.get_nowait().flatten()
            except queue.Empty:
                break
            
            # Amplify audio slightly and clip to legal ranges
            amplified_chunk = np.clip(new_chunk * 2.0, -1.0, 1.0)
            volume = np.sqrt(np.mean(amplified_chunk**2))  # RMS calculation
            
            chunk_duration = len(new_chunk) / INPUT_SAMPLE_RATE
            chunks_processed += 1
            
            if volume > SILENCE_THRESHOLD:
                if not is_speaking:
                    print("🗣️ [Speech Detected]")
                    is_speaking = True
                speech_buffer.append(amplified_chunk)
                silence_duration = 0.0
            else:
                if is_speaking:
                    speech_buffer.append(amplified_chunk)
                    silence_duration += chunk_duration

        # Calculate current accumulated speech duration
        speech_time = sum(len(c) for c in speech_buffer) / INPUT_SAMPLE_RATE if speech_buffer else 0.0

        # Trigger transcription if speech has ended OR reached maximum duration limit
        if is_speaking and (silence_duration >= SILENCE_LIMIT_SEC or speech_time >= MAX_SPEECH_LIMIT_SEC):
            print(f"🔍 Processing speech ({round(speech_time, 2)}s)...")

            speech_audio = np.concatenate(speech_buffer)

            # Reset state variables immediately to avoid double-processing
            speech_buffer = []
            is_speaking = False
            silence_duration = 0.0

            # Resample audio to 16000 Hz for the AI models
            num_samples_target = int(len(speech_audio) * TARGET_SAMPLE_RATE / INPUT_SAMPLE_RATE)
            audio_resampled = resample(speech_audio, num_samples_target).astype(np.float32)

            # Transcribe if length is meaningful (at least 0.5s)
            if len(audio_resampled) > int(TARGET_SAMPLE_RATE * 0.5):
                try:
                    segments, _ = model.transcribe(audio_resampled, language="en")
                    text = " ".join([seg.text.strip() for seg in segments])

                    if text.strip():
                        # Detect speaker emotion
                        emotion_result = emotion_model(audio_resampled)
                        top_emotion = emotion_result[0]["label"]
                        confidence = round(emotion_result[0]["score"], 2)

                        print(f"\n🧠 [{top_emotion.upper()} - {confidence}]")
                        print(f"🗣️ {text}\n")
                except Exception as e:
                    print(f"Error during audio inference: {e}", file=sys.stderr)
            else:
                print("Speech audio too short, skipping transcription.")

        # Sleep briefly if there is no audio arriving to keep CPU usage low
        if chunks_processed == 0:
            time.sleep(0.05)
        else:
            time.sleep(0.005)

# Run processing in a background daemon thread
thread = threading.Thread(target=processing_loop, daemon=True)
thread.start()

# Keep main thread alive and support clean KeyboardInterrupt exit
try:
    while True:
        time.sleep(0.5)
except KeyboardInterrupt:
    print("\n🛑 Syncore Streaming Stopped.")
finally:
    stream.stop()
    stream.close()

