from __future__ import annotations

import json
import pickle
import warnings
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

# 可选依赖：librosa 可能未安装，做兼容处理
try:
    import librosa
except Exception:
    librosa = None

try:
    import onnxruntime as ort
except Exception:
    ort = None

try:
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
except Exception:
    convert_sklearn = None  # type: ignore
    FloatTensorType = None  # type: ignore

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


warnings.filterwarnings('ignore')

class AutismSpeechAnalyzerStruct:
    def __init__(self, onnx_path: Optional[str] = None):
        self.sample_rate = 16000
        self.frame_length = 2048
        self.hop_length = 512
        self.n_mels = 40
        self.feature_dim = 141  # 3个音频×47维/音频
        self.scaler = None
        self.model = None
        self.class_labels: Sequence[int] = (0, 1)
        self.onnx_session: Optional[Any] = None
        self.onnx_input_name: Optional[str] = None
        self.onnx_output_names: Optional[Sequence[str]] = None

        if onnx_path:
            self.load_onnx_model(onnx_path)

    def preprocess_audio(self, audio_file):
        """加载音频并做统一化处理；支持以 sim_ 开头的模拟音频。"""
        if isinstance(audio_file, str) and audio_file.startswith("sim_"):
            duration = 60
            sample_points = self.sample_rate * duration
            y = (np.random.randn(sample_points).astype(np.float32) * 0.1)
            return y, self.sample_rate

        if librosa is None:
            raise RuntimeError("未安装 librosa，无法加载真实音频。请先安装：pip install librosa")

        y, sr = librosa.load(audio_file, sr=self.sample_rate, mono=True)
        y, _ = librosa.effects.trim(y, top_db=20)
        target_length = self.sample_rate * 60
        if len(y) < target_length:
            y = np.pad(y, (0, target_length - len(y)), mode='constant')
        else:
            y = y[:target_length]
        return y, self.sample_rate

    def extract_single_audio_features(self, audio_file):
        """提取单段音频的 47 维特征：40 梅尔均值 + 3 元音/辅音统计 + 4 基频统计。"""
        y, _ = self.preprocess_audio(audio_file)

        if librosa is None:
            # 回退：在缺少 librosa 时返回稳定的占位特征，便于流程跑通
            mel_feat = np.zeros(self.n_mels, dtype=np.float32)
            vc_feat = np.array([0.5, 0.5, 1.0], dtype=np.float32)
            pitch_feat = np.zeros(4, dtype=np.float32)
            return np.concatenate([mel_feat, vc_feat, pitch_feat])

        mel_spec = librosa.feature.melspectrogram(
            y=y, sr=self.sample_rate, n_fft=self.frame_length,
            hop_length=self.hop_length, n_mels=self.n_mels, power=2.0
        )
        mel_db = librosa.power_to_db(mel_spec, ref=np.max)
        mel_feat = mel_db.mean(axis=1).astype(np.float32)

        energy = librosa.feature.rms(y=y, frame_length=self.frame_length, hop_length=self.hop_length).flatten()
        threshold = float(np.mean(energy) * 0.7)
        is_vowel = energy > threshold
        total_frames = len(is_vowel)
        vowel_frames = int(np.sum(is_vowel))
        consonant_frames = int(total_frames - vowel_frames)
        vc_feat = np.array([
            vowel_frames / total_frames if total_frames > 0 else 0.0,
            consonant_frames / total_frames if total_frames > 0 else 0.0,
            vowel_frames / (consonant_frames + 1e-6)
        ], dtype=np.float32)

        # 基频估计
        try:
            f0, voiced_flag, _ = librosa.pyin(
                y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'),
                frame_length=self.frame_length, hop_length=self.hop_length
            )
            voiced_f0 = f0[~np.isnan(f0)]
        except Exception:
            voiced_f0 = np.array([], dtype=np.float32)

        if voiced_f0.size < 2:
            pitch_feat = np.array([0, 0, 0, 0], dtype=np.float32)
        else:
            mean_f0 = float(np.mean(voiced_f0))
            std_f0 = float(np.std(voiced_f0))
            rng_f0 = float(np.max(voiced_f0) - np.min(voiced_f0))
            jitter = float(np.mean(np.abs(np.diff(voiced_f0))) / (mean_f0 + 1e-6))
            pitch_feat = np.array([mean_f0, std_f0, rng_f0, jitter], dtype=np.float32)

        return np.concatenate([mel_feat, vc_feat, pitch_feat])

    def extract_three_audio_features(self, audio_paths):
        if len(audio_paths) != 3:
            raise ValueError("audio_paths 必须包含 3 个音频文件路径")
        feat1 = self.extract_single_audio_features(audio_paths[0])
        feat2 = self.extract_single_audio_features(audio_paths[1])
        feat3 = self.extract_single_audio_features(audio_paths[2])
        return np.concatenate([feat1, feat2, feat3]).reshape(1, -1).astype(np.float32)

    def load_params_from_pkl(self, model_param_path, scaler_param_path):
        with open(model_param_path, 'rb') as f:
            self.model = pickle.load(f)
        with open(scaler_param_path, 'rb') as f:
            self.scaler = pickle.load(f)
        if hasattr(self.model, "classes_"):
            self.class_labels = tuple(self.model.classes_)
        print(f"✅ 成功从pkl加载音频通道参数：")
        print(f"  - 模型类型: {type(self.model).__name__}")
        print(f"  - 标准化器类型: {type(self.scaler).__name__}")

    def load_onnx_model(self, onnx_model_path: str):
        if ort is None:
            raise RuntimeError("未安装 onnxruntime，无法加载ONNX模型。请先安装 onnxruntime。")

        if not Path(onnx_model_path).exists():
            raise FileNotFoundError(f"未找到音频ONNX模型：{onnx_model_path}")

        self.onnx_session = ort.InferenceSession(onnx_model_path)
        self.onnx_input_name = self.onnx_session.get_inputs()[0].name
        self.onnx_output_names = [out.name for out in self.onnx_session.get_outputs()]
        print(f"✅ 已加载音频ONNX模型: {onnx_model_path}")

    def predict_proba(self, audio_paths):
        """返回二分类概率 [p_non_autism, p_autism]。若未加载模型/标准化器，返回均匀概率。"""
        feat = self.extract_three_audio_features(audio_paths)
        # 优先使用ONNX
        if self.onnx_session is not None and self.onnx_input_name is not None:
            outputs = self.onnx_session.run(self.onnx_output_names, {self.onnx_input_name: feat.astype(np.float32)})
            proba = None
            for out in outputs:
                if out.ndim == 2 and out.shape[1] >= 2:
                    proba = out[0]
                    break
            if proba is not None:
                return np.asarray(proba, dtype=np.float32)

        if self.model is None or self.scaler is None:
            print("⚠️ 音频模型或标准化器未加载，将返回均匀概率。")
            return np.array([0.5, 0.5], dtype=np.float32)

        feat_scaled = self.scaler.transform(feat)

        if hasattr(self.model, "predict_proba"):
            prob = self.model.predict_proba(feat_scaled)[0]
            return prob.astype(np.float32)

        if hasattr(self.model, "decision_function"):
            dec = self.model.decision_function(feat_scaled).ravel()
            p1 = 1.0 / (1.0 + np.exp(-dec[0]))
            return np.array([1 - p1, p1], dtype=np.float32)

        return np.array([0.5, 0.5], dtype=np.float32)

    def predict(self, audio_paths):
        prob = self.predict_proba(audio_paths)
        label_idx = int(np.argmax(prob))
        label_map = {0: "非自闭症", 1: "自闭症"}
        return {
            "分类结果": label_map.get(label_idx, str(label_idx)),
            "非自闭症概率": float(round(prob[0], 4)),
            "自闭症概率": float(round(prob[1], 4)),
        }

    @staticmethod
    def export_to_onnx(model_param_path: str, scaler_param_path: str, onnx_output_path: str, feature_dim: int = 141,
                       overwrite: bool = True) -> str:
        """将SVC+StandardScaler导出为ONNX，用于硬件加速部署。"""
        if convert_sklearn is None or FloatTensorType is None:
            raise RuntimeError("缺少 skl2onnx 依赖，无法导出ONNX。请先安装 skl2onnx。")

        model_path = Path(model_param_path)
        scaler_path = Path(scaler_param_path)
        output_path = Path(onnx_output_path)

        if not model_path.exists():
            raise FileNotFoundError(f"未找到音频模型pkl: {model_path}")
        if not scaler_path.exists():
            raise FileNotFoundError(f"未找到音频标准化器pkl: {scaler_path}")
        if output_path.exists() and not overwrite:
            return str(output_path)

        with model_path.open('rb') as f:
            model = pickle.load(f)
        with scaler_path.open('rb') as f:
            scaler = pickle.load(f)

        if not isinstance(model, SVC):
            raise TypeError(f"期望模型为 sklearn.svm.SVC，实际为 {type(model)}")
        if not isinstance(scaler, StandardScaler):
            raise TypeError(f"期望标准化器为 sklearn.preprocessing.StandardScaler，实际为 {type(scaler)}")

        pipeline = Pipeline([
            ('scaler', scaler),
            ('svc', model)
        ])

        initial_type = [('audio_features', FloatTensorType([None, feature_dim]))]
        options = {id(model): {"probabilities": True}}
        onnx_model = convert_sklearn(pipeline, initial_types=initial_type, options=options)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open('wb') as f:
            f.write(onnx_model.SerializeToString())

        meta_path = output_path.with_suffix('.meta.json')
        meta_path.write_text(
            json.dumps({"class_labels": list(getattr(model, "classes_", [0, 1]))}),
            encoding='utf-8'
        )
        print(f"✅ 已导出音频ONNX模型: {output_path}")
        return str(output_path)