import numpy as np
import librosa

def load_audio_file(file_path, sample_rate=16000, duration=60):
    """Load an audio file and preprocess it to a fixed length."""
    y, sr = librosa.load(file_path, sr=sample_rate)
    y, _ = librosa.effects.trim(y, top_db=20)
    target_length = sample_rate * duration
    if len(y) < target_length:
        y = np.pad(y, (0, target_length - len(y)), mode='constant')
    else:
        y = y[:target_length]
    return y

def extract_mel_spectrogram(y, sample_rate=16000, n_mels=40, frame_length=2048, hop_length=512):
    """Extract Mel spectrogram features from audio."""
    mel_spec = librosa.feature.melspectrogram(
        y=y, sr=sample_rate, n_fft=frame_length, 
        hop_length=hop_length, n_mels=n_mels
    )
    mel_feat = librosa.power_to_db(mel_spec, ref=np.max).mean(axis=1)
    return mel_feat

def preprocess_audio_file(file_path):
    """Load and preprocess an audio file to extract features."""
    y = load_audio_file(file_path)
    mel_features = extract_mel_spectrogram(y)
    return mel_features