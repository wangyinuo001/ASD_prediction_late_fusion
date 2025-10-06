from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

from src.audio.autism_speech_model_struct import AutismSpeechAnalyzerStruct
from src.face.face_classifier import FaceAutismOnnxRuntime
from src.vision.autism_detector import AutismDetectionSystemONNX
from src.vision.austere_detection import AutismDetectionSystem


class LateFusion:
    """后期融合：支持音频 + 情绪视频 + 面部ONNX的三模态融合。"""

    def __init__(
        self,
        audio_model_path: Optional[str] = None,
        audio_scaler_path: Optional[str] = None,
        video_model_path: Optional[str] = None,
        face_model_path: Optional[str] = None,
        weights: Optional[Dict[str, float]] = None,
    ) -> None:
        default_weights = {"audio": 0.34, "video": 0.33, "face": 0.33}
        if weights:
            default_weights.update({k: float(v) for k, v in weights.items()})
        total = sum(max(v, 0.0) for v in default_weights.values())
        if total <= 0:
            total = 1.0
            default_weights = {k: 1.0 / 3 for k in default_weights}
        self.weights = {k: max(v, 0.0) / total for k, v in default_weights.items()}

        self.audio_model = AutismSpeechAnalyzerStruct()
        if audio_model_path and audio_scaler_path:
            try:
                self.audio_model.load_params_from_pkl(audio_model_path, audio_scaler_path)
            except Exception as exc:
                print(f"⚠️ 加载音频模型失败：{exc}")

        self.video_model = AutismDetectionSystemONNX(model_path=video_model_path) if video_model_path else AutismDetectionSystemONNX()
        self.video_model_fallback = AutismDetectionSystem()
        self.video_model_fallback.load_models()

        self.face_runtime: Optional[FaceAutismOnnxRuntime] = None
        if face_model_path:
            try:
                self.face_runtime = FaceAutismOnnxRuntime(face_model_path)
            except Exception as exc:
                print(f"⚠️ 加载面部ONNX失败，将忽略面部模态：{exc}")

    def _safe_average(self, probs: np.ndarray) -> np.ndarray:
        if probs.ndim == 1:
            return probs
        return probs.mean(axis=0)

    def _face_probability(self, face_image_paths: Optional[Sequence[str]]) -> np.ndarray:
        if self.face_runtime is None or not face_image_paths:
            return np.array([0.5, 0.5], dtype=np.float32)
        try:
            probs = self.face_runtime.predict_from_paths(face_image_paths)
            probs = np.asarray(probs, dtype=np.float32)
            probs = self._safe_average(probs)
            if probs.size < 2:
                probs = np.array([1.0 - float(probs[0]), float(probs[0])], dtype=np.float32)
            return probs
        except Exception as exc:
            print(f"⚠️ 面部推理失败，使用均匀概率：{exc}")
            return np.array([0.5, 0.5], dtype=np.float32)

    def predict(
        self,
        audio_paths: Sequence[str],
        video_paths: Sequence[str],
        face_image_paths: Optional[Sequence[str]] = None,
    ) -> Dict[str, Dict[str, float]]:
        audio_prob = self.audio_model.predict_proba(audio_paths)

        try:
            video_pred = self.video_model.predict_autism(video_paths)
        except Exception as exc:
            print(f"⚠️ 视觉ONNX推理失败：{exc}")
            video_pred = None
        if (video_pred is None) or (video_pred.get("probability", {}).get("autism") is None):
            try:
                video_pred = self.video_model_fallback.predict_autism(video_paths)
            except Exception as exc:
                print(f"⚠️ 视觉回退模型亦失败：{exc}")
                video_pred = {"probability": {"normal": 0.5, "autism": 0.5}}
        video_prob = np.array(
            [
                float(video_pred["probability"].get("normal", 0.5)),
                float(video_pred["probability"].get("autism", 0.5)),
            ],
            dtype=np.float32,
        )

        face_prob = self._face_probability(face_image_paths)

        weight_audio = self.weights.get("audio", 0.0)
        weight_video = self.weights.get("video", 0.0)
        weight_face = self.weights.get("face", 0.0)

        fused = (
            weight_audio * audio_prob
            + weight_video * video_prob
            + weight_face * face_prob
        )
        fused = np.clip(fused, 1e-6, 1.0)
        fused = fused / fused.sum()
        idx = int(np.argmax(fused))
        label_map = {0: "非自闭症", 1: "自闭症"}

        return {
            "分类结果": label_map[idx],
            "最终概率": {"非自闭症": float(round(fused[0], 4)), "自闭症": float(round(fused[1], 4))},
            "音频概率": {"非自闭症": float(round(audio_prob[0], 4)), "自闭症": float(round(audio_prob[1], 4))},
            "视觉概率": {"非自闭症": float(round(video_prob[0], 4)), "自闭症": float(round(video_prob[1], 4))},
            "面部概率": {"非自闭症": float(round(face_prob[0], 4)), "自闭症": float(round(face_prob[1], 4))},
            "权重": {
                "audio": float(round(weight_audio, 3)),
                "video": float(round(weight_video, 3)),
                "face": float(round(weight_face, 3)),
            },
        }

if __name__ == "__main__":
    audio_model_path = "intermediate_results/svm_model_params.pkl"
    audio_scaler_path = "intermediate_results/scaler_params.pkl"
    video_model_path = "autism_model.onnx"
    face_model_path = "models/onnx/face_xception.onnx"

    fusion_model = LateFusion(
        audio_model_path=audio_model_path,
        audio_scaler_path=audio_scaler_path,
        video_model_path=video_model_path,
        face_model_path=face_model_path,
    )

    audio_paths = ["sim_audio1.wav", "sim_audio2.wav", "sim_audio3.wav"]
    video_paths = ["data/001/1.mp4", "data/001/2.mp4", "data/001/3.mp4"]
    face_paths = ["face_example_1.jpg", "face_example_2.jpg", "face_example_3.jpg"]

    result = fusion_model.predict(audio_paths, video_paths, face_paths)

    print("\n📌 多模态融合预测结果:")
    for key, value in result.items():
        print(f"  {key}: {value}")