from src.audio.autism_speech_model_struct import AutismSpeechAnalyzerStruct
from src.vision.autism_detector import AutismDetectionSystemONNX
import numpy as np

class MultimodalFusion:
    def __init__(self, audio_model_path, video_model_path):
        self.audio_model = AutismSpeechAnalyzerStruct()
        self.audio_model.load_params_from_pkl(audio_model_path)
        
        self.video_model = AutismDetectionSystemONNX(video_model_path)

    def preprocess_audio(self, audio_paths):
        return self.audio_model.extract_three_audio_features(audio_paths)

    def preprocess_video(self, video_paths):
        return self.video_model.create_emotion_matrix(video_paths)

    def predict(self, audio_paths, video_paths):
        audio_features = self.preprocess_audio(audio_paths)
        video_features = self.preprocess_video(video_paths)

        # Combine features for late fusion
        combined_features = np.concatenate((audio_features, video_features.flatten()))

        # Make predictions
        audio_prediction = self.audio_model.predict(audio_paths)
        video_prediction = self.video_model.predict_autism(video_paths)

        # Late fusion logic (simple averaging of probabilities)
        final_prediction = {
            'prediction': int(audio_prediction['分类结果'] == "自闭症" or video_prediction['prediction'] == 1),
            'probability': {
                'normal': (audio_prediction['非自闭症概率'] + video_prediction['probability']['normal']) / 2,
                'autism': (audio_prediction['自闭症概率'] + video_prediction['probability']['autism']) / 2
            }
        }

        return final_prediction