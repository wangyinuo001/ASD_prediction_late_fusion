import numpy as np
import librosa

class AudioFeatureExtractor:
    def __init__(self, sample_rate=16000, frame_length=2048, hop_length=512, n_mels=40):
        self.sample_rate = sample_rate
        self.frame_length = frame_length
        self.hop_length = hop_length
        self.n_mels = n_mels

    def extract_mel_spectrogram(self, audio_file):
        """Extracts the Mel spectrogram features from an audio file."""
        y, sr = librosa.load(audio_file, sr=self.sample_rate)
        mel_spec = librosa.feature.melspectrogram(
            y=y, sr=sr, n_fft=self.frame_length, 
            hop_length=self.hop_length, n_mels=self.n_mels
        )
        mel_feat = librosa.power_to_db(mel_spec, ref=np.max).mean(axis=1)
        return mel_feat

    def extract_rms(self, audio_file):
        """Extracts the Root Mean Square (RMS) energy from an audio file."""
        y, sr = librosa.load(audio_file, sr=self.sample_rate)
        rms = librosa.feature.rms(y=y, frame_length=self.frame_length, hop_length=self.hop_length)
        return rms.flatten()

    def extract_features(self, audio_file):
        """Extracts a comprehensive feature set from an audio file."""
        mel_feat = self.extract_mel_spectrogram(audio_file)
        rms_feat = self.extract_rms(audio_file)
        return np.concatenate([mel_feat, rms_feat])

# Example usage:
# extractor = AudioFeatureExtractor()
# features = extractor.extract_features('path_to_audio_file.wav')