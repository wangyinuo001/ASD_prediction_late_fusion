import numpy as np
from src.audio.autism_speech_model_struct import AutismSpeechAnalyzerStruct
from src.vision.autism_detector import AutismDetectionSystemONNX
from src.fusion.late_fusion import LateFusion

class MultimodalInference:
    def __init__(self, audio_model_path, video_model_path, scaler_path):
        self.audio_model = AutismSpeechAnalyzerStruct()
        self.audio_model.load_params_from_pkl(audio_model_path, scaler_path)
        
        self.video_model = AutismDetectionSystemONNX(video_model_path)
        
        self.late_fusion = LateFusion()

    def predict(self, audio_paths, video_paths):
        # Predict audio features
        audio_prediction = self.audio_model.predict(audio_paths)
        
        # Predict video features
        video_prediction = self.video_model.predict_autism(video_paths)
        
        # Combine predictions using late fusion
        fused_result = self.late_fusion.fuse(audio_prediction, video_prediction)
        
        return {
            "audio_prediction": audio_prediction,
            "video_prediction": video_prediction,
            "fused_result": fused_result
        }

if __name__ == "__main__":
    audio_model_path = "intermediate_results/svm_model_params.pkl"
    scaler_path = "intermediate_results/scaler_params.pkl"
    video_model_path = "autism_model.onnx"
    
    audio_paths = ["path/to/audio1.wav", "path/to/audio2.wav", "path/to/audio3.wav"]
    video_paths = ["path/to/video1.mp4", "path/to/video2.mp4", "path/to/video3.mp4"]
    
    inference = MultimodalInference(audio_model_path, video_model_path, scaler_path)
    results = inference.predict(audio_paths, video_paths)
    
    print("Audio Prediction:", results["audio_prediction"])
    print("Video Prediction:", results["video_prediction"])
    print("Fused Result:", results["fused_result"])