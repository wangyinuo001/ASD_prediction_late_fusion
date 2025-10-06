import numpy as np
import os
from src.audio.autism_speech_model_struct import AutismSpeechAnalyzerStruct
from src.vision.autism_detector import AutismDetectionSystemONNX
from src.fusion.late_fusion import LateFusion  # Assuming you have a LateFusion class for combining predictions
from sklearn.preprocessing import StandardScaler

class MultimodalFusionTrainer:
    def __init__(self, audio_model_path, vision_model_path):
        self.audio_model = AutismSpeechAnalyzerStruct()
        self.audio_model.load_params_from_pkl(audio_model_path)

        self.vision_model = AutismDetectionSystemONNX(vision_model_path)

        self.scaler = StandardScaler()  # For scaling features if needed

    def preprocess_data(self, audio_paths, video_paths):
        audio_features = self.audio_model.extract_three_audio_features(audio_paths)
        video_emotion_matrix = self.vision_model.create_emotion_matrix(video_paths)

        # Flatten and scale features
        audio_features_scaled = self.scaler.fit_transform(audio_features.reshape(1, -1))
        video_emotion_matrix_flat = video_emotion_matrix.flatten().reshape(1, -1)
        
        return audio_features_scaled, video_emotion_matrix_flat

    def train_fusion_model(self, audio_paths, video_paths):
        audio_features, video_features = self.preprocess_data(audio_paths, video_paths)

        # Combine features for late fusion
        combined_features = np.concatenate((audio_features, video_features), axis=1)

        # Here you can implement your training logic for the fusion model
        # For example, using a simple classifier or a more complex model
        # This is a placeholder for the actual training process
        print("Training fusion model with combined features...")
        # Implement your training logic here

    def predict(self, audio_paths, video_paths):
        audio_features, video_features = self.preprocess_data(audio_paths, video_paths)

        # Combine features for prediction
        combined_features = np.concatenate((audio_features, video_features), axis=1)

        # Here you can implement your prediction logic
        # This is a placeholder for the actual prediction process
        print("Making predictions with combined features...")
        # Implement your prediction logic here

if __name__ == "__main__":
    audio_model_path = "intermediate_results/svm_model_params.pkl"
    vision_model_path = "autism_model.onnx"

    trainer = MultimodalFusionTrainer(audio_model_path, vision_model_path)

    # Example paths (replace with actual paths)
    audio_paths = ["data/audio/audio1.wav", "data/audio/audio2.wav", "data/audio/audio3.wav"]
    video_paths = ["data/video/video1.mp4", "data/video/video2.mp4", "data/video/video3.mp4"]

    trainer.train_fusion_model(audio_paths, video_paths)
    trainer.predict(audio_paths, video_paths)