import numpy as np
from transformers import pipeline

print("Loading emotion model...")
emotion_model = pipeline(
    "audio-classification",
    model="ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"
)

# Generate 3 seconds of dummy audio at 16000 Hz
dummy_audio = np.random.uniform(-0.1, 0.1, 16000 * 3).astype(np.float32)

print("Running inference...")
result = emotion_model(dummy_audio)
print("Result:")
print(result)
