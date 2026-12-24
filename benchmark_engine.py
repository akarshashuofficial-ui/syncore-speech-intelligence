import time
import numpy as np
from scipy.signal import resample
from core_engine.engine import SyncoreEngine, fast_resample

def benchmark_resampling():
    print("=== 1. Resampling Performance Benchmark ===")
    sample_rate = 48000
    duration_sec = 5.0
    audio_48k = np.random.uniform(-0.5, 0.5, int(sample_rate * duration_sec)).astype(np.float32)

    # Standard FFT Resample
    t0 = time.time()
    for _ in range(10):
        _ = resample(audio_48k, int(len(audio_48k) * 16000 / 48000))
    t_fft = (time.time() - t0) / 10 * 1000

    # Polyphase Fast Resample
    t0 = time.time()
    for _ in range(10):
        _ = fast_resample(audio_48k, 48000, 16000)
    t_poly = (time.time() - t0) / 10 * 1000

    print(f"Standard FFT Resample:      {t_fft:.2f} ms")
    print(f"Polyphase Fast Resample:  {t_poly:.2f} ms")
    print(f"🚀 Speedup Factor:          {t_fft / t_poly:.1f}x faster!\n")

def benchmark_engine_tiers():
    print("=== 2. Syncore AI Engine Latency Benchmark ===")
    engine = SyncoreEngine()
    engine.initialize("tiny.en")

    # Generate 3 seconds of synthetic 16kHz audio
    audio_16k = (np.sin(2 * np.pi * 440 * np.linspace(0, 3.0, 16000 * 3)) * 0.3).astype(np.float32)

    models = ["tiny.en", "base.en", "small"]
    for m in models:
        t0 = time.time()
        res = engine.process_audio(audio_16k, model_size=m)
        elapsed_ms = (time.time() - t0) * 1000
        print(f"Model Tier [{m:8s}]: Total Pipeline Latency = {elapsed_ms:.1f} ms")

if __name__ == "__main__":
    benchmark_resampling()
    benchmark_engine_tiers()
