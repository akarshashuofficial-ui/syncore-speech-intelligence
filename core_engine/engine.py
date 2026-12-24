import sys
import time
import math
import numpy as np
import torch
from scipy.signal import resample_poly, resample
from faster_whisper import WhisperModel
from transformers import pipeline

# Enforce UTF-8 console encoding
try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

class SyncoreEngine:
    """
    High-Performance AI Engine Manager for Whisper speech-to-text 
    and Wav2Vec2 speech emotion classification.
    """
    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(SyncoreEngine, cls).__new__(cls)
            cls._instance._initialized = False
            cls._instance.whisper_models = {}
        return cls._instance

    def initialize(self, default_model_size="base.en"):
        if self._initialized:
            return

        # Determine PyTorch device for Wav2Vec2 Emotion Model
        self.torch_device = 0 if torch.cuda.is_available() else -1
        device_name = f"CUDA GPU (device 0)" if self.torch_device == 0 else "CPU"
        print(f"⚡ Loading Syncore Emotion Model on {device_name}...")

        model_name = "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"
        try:
            from transformers import AutoModelForAudioClassification, AutoFeatureExtractor
            ext = AutoFeatureExtractor.from_pretrained(model_name, local_files_only=True)
            mod = AutoModelForAudioClassification.from_pretrained(model_name, local_files_only=True)
            self.emotion_model = pipeline(
                "audio-classification",
                model=mod,
                feature_extractor=ext,
                device=self.torch_device
            )
        except Exception:
            self.emotion_model = pipeline(
                "audio-classification",
                model=model_name,
                device=self.torch_device
            )

        # Pre-load default Whisper model
        self.get_whisper_model(default_model_size)
        self._initialized = True

    def get_whisper_model(self, model_size: str = "base.en") -> WhisperModel:
        """Fetch cached WhisperModel or load it on demand with robust CUDA/cuBLAS verification."""
        if model_size not in self.whisper_models:
            print(f"⚡ Loading Faster Whisper Model ('{model_size}')...")
            model = None
            try:
                candidate = WhisperModel(model_size, device="cuda", compute_type="float16")
                # Perform a micro dummy encode test to verify cuBLAS/CUDA runtime DLLs exist
                dummy_audio = np.zeros(16000, dtype=np.float32)
                _ = list(candidate.transcribe(dummy_audio, beam_size=1)[0])
                model = candidate
                print(f"✅ Loaded Faster Whisper '{model_size}' on CUDA GPU (float16).")
            except Exception as e:
                print(f"⚠️ CUDA/cuBLAS initialization failed ({e}). Falling back to CPU Whisper model (int8)...")
                model = WhisperModel(model_size, device="cpu", compute_type="int8")
                print(f"✅ Loaded Faster Whisper '{model_size}' on CPU (int8).")
            
            self.whisper_models[model_size] = model
            
        return self.whisper_models[model_size]

    def process_audio(self, audio_16k: np.ndarray, model_size: str = "base.en") -> dict:
        """
        Ultra-fast processing for 16000 Hz float32 audio.
        Uses greedy decoding (beam_size=1) and Silero VAD filtering.
        """
        if not self._initialized:
            self.initialize(model_size)

        duration_sec = round(len(audio_16k) / 16000.0, 2)
        if duration_sec < 0.35:
            return None

        t_start = time.time()
        model = self.get_whisper_model(model_size)

        # 1. Fast Whisper Speech-to-Text (Greedy Decoding + VAD Filter)
        try:
            segments, _ = model.transcribe(
                audio_16k,
                language="en",
                beam_size=1,        # 3x-5x faster than beam_size=5
                best_of=1,
                temperature=0.0,
                vad_filter=True,    # Silero VAD
                vad_parameters=dict(min_silence_duration_ms=400)
            )
            text = " ".join([seg.text.strip() for seg in segments]).strip()
        except Exception as e:
            print(f"⚠️ Transcription error with '{model_size}' ({e}). Retrying with CPU fallback...")
            cpu_model = WhisperModel(model_size, device="cpu", compute_type="int8")
            self.whisper_models[model_size] = cpu_model
            segments, _ = cpu_model.transcribe(
                audio_16k,
                language="en",
                beam_size=1,
                best_of=1,
                temperature=0.0,
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=400)
            )
            text = " ".join([seg.text.strip() for seg in segments]).strip()
        if not text:
            return None

        # 2. Emotion Recognition
        emotion_result = self.emotion_model(audio_16k)
        top_emotion = emotion_result[0]["label"].upper()
        confidence = round(float(emotion_result[0]["score"]), 2)

        inference_time_ms = round((time.time() - t_start) * 1000, 1)

        return {
            "text": text,
            "emotion": top_emotion,
            "confidence": confidence,
            "duration_sec": duration_sec,
            "inference_time_ms": inference_time_ms,
            "model_used": model_size,
            "timestamp": round(time.time(), 3)
        }


def fast_resample(audio: np.ndarray, orig_sr: int, target_sr: int = 16000) -> np.ndarray:
    """
    Polyphase FIR resampling — 10x-20x faster than FFT resample.
    """
    if orig_sr == target_sr:
        return audio.astype(np.float32)

    gcd = math.gcd(orig_sr, target_sr)
    up = target_sr // gcd
    down = orig_sr // gcd

    try:
        resampled = resample_poly(audio, up, down)
        return resampled.astype(np.float32)
    except Exception:
        # Fallback if polyphase fails
        num_target = int(len(audio) * target_sr / orig_sr)
        return resample(audio, num_target).astype(np.float32)


class StreamSession:
    """
    Maintains low-latency voice activity detection (VAD) and speech buffer state.
    """
    def __init__(self, sample_rate=16000, silence_threshold=0.02, silence_limit_sec=0.8, max_speech_sec=12.0, model_size="base.en"):
        self.sample_rate = sample_rate
        self.silence_threshold = silence_threshold
        self.silence_limit_sec = silence_limit_sec
        self.max_speech_sec = max_speech_sec
        self.model_size = model_size

        self.speech_buffer = []
        self.silence_duration = 0.0
        self.is_speaking = False

    def feed_bytes(self, raw_bytes: bytes, sample_format: str = "int16") -> dict:
        if sample_format == "int16":
            int_data = np.frombuffer(raw_bytes, dtype=np.int16)
            float_chunk = int_data.astype(np.float32) / 32768.0
        elif sample_format == "float32":
            float_chunk = np.frombuffer(raw_bytes, dtype=np.float32)
        else:
            raise ValueError(f"Unsupported sample format: {sample_format}")

        return self.feed_chunk(float_chunk)

    def feed_chunk(self, float_chunk: np.ndarray) -> dict:
        if len(float_chunk) == 0:
            return None

        amplified = np.clip(float_chunk * 1.5, -1.0, 1.0)
        volume = float(np.sqrt(np.mean(amplified ** 2)))
        chunk_duration = len(amplified) / self.sample_rate

        if volume > self.silence_threshold:
            if not self.is_speaking:
                self.is_speaking = True
            self.speech_buffer.append(amplified)
            self.silence_duration = 0.0
        else:
            if self.is_speaking:
                self.speech_buffer.append(amplified)
                self.silence_duration += chunk_duration

        speech_time = sum(len(c) for c in self.speech_buffer) / self.sample_rate if self.speech_buffer else 0.0

        if self.is_speaking and (self.silence_duration >= self.silence_limit_sec or speech_time >= self.max_speech_sec):
            concatenated = np.concatenate(self.speech_buffer)

            # Reset session state
            self.speech_buffer = []
            self.is_speaking = False
            self.silence_duration = 0.0

            # Fast polyphase resample to 16000 Hz if needed
            audio_16k = fast_resample(concatenated, self.sample_rate, 16000)

            # Process through optimized Syncore Engine
            engine = SyncoreEngine()
            return engine.process_audio(audio_16k, model_size=self.model_size)

        return None
