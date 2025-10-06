from __future__ import annotations

import json
import os
import pickle
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import cv2
except Exception:
    cv2 = None

_deepface_offline_dir = os.environ.get("DEEPFACE_HOME") or os.environ.get("DEEPFACE_OFFLINE_DIR")
if _deepface_offline_dir:
    candidate = Path(_deepface_offline_dir)
    if candidate.exists():
        os.environ["DEEPFACE_HOME"] = str(candidate)
else:
    default_cache = Path(__file__).resolve().parents[2] / "offline_assets" / "deepface"
    if default_cache.exists():
        os.environ["DEEPFACE_HOME"] = str(default_cache)

try:
    from deepface import DeepFace
except Exception:
    DeepFace = None

try:
    import onnxruntime as ort
except Exception:
    ort = None

try:
    import pandas as pd
except Exception:
    pd = None

try:
    from transformers import pipeline as hf_pipeline
except Exception:
    hf_pipeline = None

try:
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
except Exception:
    convert_sklearn = None  # type: ignore
    FloatTensorType = None  # type: ignore

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore")


class AutismDetectionSystemONNX:
    """视频情绪模态分析器，支持DeepFace、HuggingFace与ONNX运行时。"""

    EMOTION_LABELS: Sequence[str] = (
        "angry",
        "disgust",
        "fear",
        "happy",
        "sad",
        "surprise",
        "neutral",
    )

    def __init__(
        self,
        model_path: Optional[str] = None,
        scaler_path: Optional[str] = None,
        huggingface_model_id: Optional[str] = None,
        huggingface_device: Optional[int] = None,
    ) -> None:
        self.emotion_labels = list(self.EMOTION_LABELS)
        self.session: Optional[Any] = None
        self.model_path = model_path
        self.scaler: Optional[StandardScaler] = None
        self.autism_model: Optional[RandomForestClassifier] = None
        self.hf_classifier = None
        self._face_detector = self._init_face_detector()

        if huggingface_model_id and hf_pipeline is not None:
            try:
                device = huggingface_device if huggingface_device is not None else -1
                self.hf_classifier = hf_pipeline(
                    "image-classification",
                    model=huggingface_model_id,
                    top_k=None,
                    device=device,
                )
                print(f"✅ 已加载HuggingFace模型: {huggingface_model_id}")
            except Exception as exc:
                print(f"⚠️ 加载HuggingFace模型失败: {exc}")
                self.hf_classifier = None
        elif huggingface_model_id and hf_pipeline is None:
            print("⚠️ 未安装 transformers，无法加载HuggingFace模型。")

        if scaler_path and Path(scaler_path).exists():
            with open(scaler_path, "rb") as f:
                self.scaler = pickle.load(f)

        if model_path and Path(model_path).exists():
            try:
                self.load_onnx_model(model_path)
            except Exception as exc:
                print(f"⚠️ 加载ONNX模型失败: {exc}")

    # ------------------------------------------------------------------
    # 特征提取
    # ------------------------------------------------------------------
    def extract_faces_from_video(self, video_path: str, max_frames: int = 30) -> List[np.ndarray]:
        if cv2 is None:
            print("⚠️ 未安装opencv-python，无法读取视频。")
            return []

        cap = cv2.VideoCapture(video_path)
        frames: List[np.ndarray] = []
        frame_count = 0
        accepted = 0

        if not cap.isOpened():
            print(f"无法打开视频文件: {video_path}")
            return frames

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        interval = max(1, total_frames // max_frames)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % interval == 0:
                if self._is_frontal_face(frame):
                    frames.append(frame)
                    accepted += 1
                elif accepted == 0:
                    # 若尚未找到正脸，先收集以免丢失全部帧
                    frames.append(frame)

            frame_count += 1
            if len(frames) >= max_frames:
                break

        cap.release()
        return frames

    def _init_face_detector(self) -> Optional[Any]:
        if cv2 is None:
            return None
        data_module = getattr(cv2, "data", None)
        cascade_root = getattr(data_module, "haarcascades", None) if data_module is not None else None
        if not cascade_root:
            return None
        cascade_file = Path(cascade_root) / "haarcascade_frontalface_default.xml"
        if not cascade_file.exists():
            return None
        detector = cv2.CascadeClassifier(str(cascade_file))
        if detector.empty():
            return None
        return detector

    def _detect_frontal_face(self, frame: np.ndarray) -> Tuple[bool, Optional[Tuple[int, int, int, int]]]:
        if self._face_detector is None or frame is None:
            return False, None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self._face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
        if len(faces) == 0:
            return False, None
        h, w = gray.shape
        cx_frame, cy_frame = w / 2.0, h / 2.0
        best_face = None
        best_score = float("inf")
        for (x, y, fw, fh) in faces:
            cx_face, cy_face = x + fw / 2.0, y + fh / 2.0
            norm_dx = abs(cx_face - cx_frame) / w
            norm_dy = abs(cy_face - cy_frame) / h
            aspect = fw / float(fh)
            score = norm_dx + norm_dy + abs(aspect - 0.85)
            if score < best_score:
                best_score = score
                best_face = (x, y, fw, fh)
        if best_face is None:
            return False, None
        # 接受标准：中心偏移不超过15%，宽高比在[0.6,1.4]
        (x, y, fw, fh) = best_face
        cx_face, cy_face = x + fw / 2.0, y + fh / 2.0
        norm_dx = abs(cx_face - cx_frame) / w
        norm_dy = abs(cy_face - cy_frame) / h
        aspect = fw / float(fh)
        frontal = norm_dx <= 0.15 and norm_dy <= 0.15 and 0.6 <= aspect <= 1.4
        return frontal, best_face if frontal else None

    def _is_frontal_face(self, frame: np.ndarray) -> bool:
        frontal, _ = self._detect_frontal_face(frame)
        return frontal

    def _uniform_emotion(self) -> Dict[str, float]:
        value = 1.0 / len(self.emotion_labels)
        return {emotion: value for emotion in self.emotion_labels}

    def _hf_scores_to_distribution(self, result: Any) -> Optional[Dict[str, float]]:
        if not result:
            return None
        scores: Dict[str, float] = {}
        if isinstance(result, list):
            payload = result[0] if result and isinstance(result[0], list) else result
            for item in payload:
                if isinstance(item, dict) and "label" in item and "score" in item:
                    label = str(item["label"]).lower()
                    scores[label] = float(item["score"])
        if not scores:
            return None
        vec = np.zeros(len(self.emotion_labels), dtype=np.float32)
        for idx, label in enumerate(self.emotion_labels):
            vec[idx] = scores.get(label, scores.get(label.lower(), scores.get(label.upper(), 0.0)))
        total = float(vec.sum())
        if total <= 0:
            return None
        vec /= total
        return dict(zip(self.emotion_labels, vec.tolist()))

    def analyze_emotion_in_frame(self, frame: np.ndarray) -> Dict[str, float]:
        if frame is None:
            return self._uniform_emotion()

        # HuggingFace管线
        if self.hf_classifier is not None:
            try:
                rgb_frame = frame
                if isinstance(frame, np.ndarray) and cv2 is not None:
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                scores = self._hf_scores_to_distribution(self.hf_classifier(rgb_frame))
                if scores:
                    return scores
            except Exception as exc:
                print(f"HuggingFace情绪分析失败: {exc}")

        # DeepFace回退
        if DeepFace is None:
            return self._uniform_emotion()

        try:
            result = DeepFace.analyze(
                img_path=frame,
                actions=["emotion"],
                enforce_detection=False,
                silent=True,
            )
            payload = result[0] if isinstance(result, list) else result
            emotions = payload.get("emotion", {})
            vec = np.array([
                float(emotions.get(label, 0.0)) for label in self.emotion_labels
            ], dtype=np.float32)
            total = float(vec.sum())
            if total <= 0:
                return self._uniform_emotion()
            vec /= total
            return dict(zip(self.emotion_labels, vec.tolist()))
        except Exception as exc:
            print(f"DeepFace情感分析失败: {exc}")
            return self._uniform_emotion()

    def process_single_video(self, video_path: str) -> np.ndarray:
        print(f"正在处理视频: {video_path}")

        if not Path(video_path).exists():
            print(f"错误: 视频文件不存在: {video_path}")
            return np.zeros(len(self.emotion_labels), dtype=np.float32)

        frames = self.extract_faces_from_video(video_path)
        if not frames:
            print(f"警告: 无法从视频 {video_path} 中提取帧")
            return np.zeros(len(self.emotion_labels), dtype=np.float32)

        aggregated = np.zeros(len(self.emotion_labels), dtype=np.float32)
        for idx, frame in enumerate(frames):
            emotions = self.analyze_emotion_in_frame(frame)
            aggregated += np.array([
                float(emotions.get(label, 0.0)) for label in self.emotion_labels
            ], dtype=np.float32)
            if (idx + 1) % 10 == 0:
                print(f"  已处理 {idx + 1}/{len(frames)} 帧")

        aggregated /= max(len(frames), 1)
        print(f"视频情感分析完成: {dict(zip(self.emotion_labels, aggregated.tolist()))}")
        return aggregated.astype(np.float32)

    def create_emotion_matrix(self, video_paths: Sequence[str]) -> np.ndarray:
        if len(video_paths) != 3:
            raise ValueError("需要提供恰好3个视频文件")

        matrix = []
        for idx, path in enumerate(video_paths):
            print(f"\n=== 处理第 {idx + 1} 个视频 ===")
            matrix.append(self.process_single_video(path))
        return np.asarray(matrix, dtype=np.float32)

    # ------------------------------------------------------------------
    # 训练与导出
    # ------------------------------------------------------------------
    def train_and_convert_to_onnx(
        self,
        training_data_path: str,
        onnx_model_path: str = "autism_model.onnx",
        scaler_output_path: Optional[str] = None,
    ) -> RandomForestClassifier:
        if pd is None:
            raise RuntimeError("未安装 pandas，无法加载训练数据。")

        print("开始训练自闭症检测模型...")
        data = pd.read_csv(training_data_path)
        feature_columns = [
            f"video{i + 1}_{emotion}"
            for i in range(3)
            for emotion in self.emotion_labels
        ]

        X = data[feature_columns].values
        y = data["label"].values

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42, stratify=y
        )

        model = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            max_depth=10,
        )
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"模型准确率: {accuracy:.4f}")
        print("\n分类报告:")
        print(classification_report(y_test, y_pred))

        self.autism_model = model
        self.scaler = scaler

        self.export_model_to_onnx(model, scaler, onnx_model_path)

        scaler_path = (
            scaler_output_path
            if scaler_output_path is not None
            else str(Path(onnx_model_path).with_name("scaler.pkl"))
        )
        with open(scaler_path, "wb") as f:
            pickle.dump(scaler, f)
        print(f"已保存标准化器: {scaler_path}")
        return model

    @classmethod
    def export_model_to_onnx(
        cls,
        model: RandomForestClassifier,
        scaler: StandardScaler,
        output_path: str,
        overwrite: bool = True,
    ) -> str:
        if convert_sklearn is None or FloatTensorType is None:
            raise RuntimeError("缺少 skl2onnx 依赖，无法导出ONNX。")

        output = Path(output_path)
        if output.exists() and not overwrite:
            return str(output)

        pipeline = Pipeline([
            ("scaler", scaler),
            ("rf", model),
        ])
        feature_dim = len(cls.EMOTION_LABELS) * 3
        initial_type = [("emotion_features", FloatTensorType([None, feature_dim]))]
        options = {id(model): {"probabilities": True}}
        onnx_model = convert_sklearn(pipeline, initial_types=initial_type, options=options)

        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("wb") as f:
            f.write(onnx_model.SerializeToString())
        print(f"ONNX模型已保存: {output}")

        meta_path = output.with_suffix(".meta.json")
        meta_path.write_text(
            json.dumps({"class_labels": list(getattr(model, "classes_", [0, 1]))}),
            encoding="utf-8",
        )
        return str(output)

    @classmethod
    def export_from_pickle(
        cls,
        model_pkl_path: str,
        scaler_pkl_path: str,
        output_path: str,
        overwrite: bool = True,
    ) -> str:
        model_path = Path(model_pkl_path)
        scaler_path = Path(scaler_pkl_path)
        if not model_path.exists():
            raise FileNotFoundError(f"未找到视觉模型pkl: {model_path}")
        if not scaler_path.exists():
            raise FileNotFoundError(f"未找到视觉标准化器pkl: {scaler_path}")

        with model_path.open("rb") as f:
            model = pickle.load(f)
        with scaler_path.open("rb") as f:
            scaler = pickle.load(f)

        if not isinstance(model, RandomForestClassifier):
            raise TypeError(f"期望 RandomForestClassifier，实际为 {type(model)}")
        if not isinstance(scaler, StandardScaler):
            raise TypeError(f"期望 StandardScaler，实际为 {type(scaler)}")

        return cls.export_model_to_onnx(model, scaler, output_path, overwrite=overwrite)

    # ------------------------------------------------------------------
    # 推理
    # ------------------------------------------------------------------
    def load_onnx_model(self, model_path: str) -> None:
        if ort is None:
            raise RuntimeError("未安装 onnxruntime，无法加载ONNX模型。")

        session = ort.InferenceSession(model_path)
        self.session = session
        self.model_path = model_path
        print(f"ONNX模型加载成功: {model_path}")

        meta_path = Path(model_path).with_suffix(".meta.json")
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                labels = meta.get("class_labels")
                if labels:
                    self.emotion_labels = [str(lbl) for lbl in labels]
            except Exception:
                pass

    def load_pickled_models(self, model_path: str, scaler_path: str) -> bool:
        try:
            with open(model_path, "rb") as f:
                self.autism_model = pickle.load(f)
            with open(scaler_path, "rb") as f:
                self.scaler = pickle.load(f)
            print("视觉pkl模型加载成功。")
            return True
        except FileNotFoundError:
            print("未找到视觉pkl模型或标准化器。")
            return False

    def predict_with_onnx(self, features: np.ndarray) -> np.ndarray:
        if self.session is None:
            raise ValueError("ONNX模型未加载")
        input_name = self.session.get_inputs()[0].name
        outputs = [out.name for out in self.session.get_outputs()]
        result = self.session.run(outputs, {input_name: features.astype(np.float32)})
        for arr in result:
            if arr.ndim == 2 and arr.shape[0] == 1:
                return arr[0].astype(np.float32)
        if result:
            return np.asarray(result[0]).astype(np.float32).flatten()
        raise RuntimeError("ONNX模型未返回推理结果")

    def predict_autism(self, video_paths: Sequence[str]) -> Dict[str, Any]:
        emotion_matrix = self.create_emotion_matrix(video_paths)
        features = emotion_matrix.flatten().reshape(1, -1).astype(np.float32)

        if self.session is not None:
            proba = self.predict_with_onnx(features)
            if proba.size < 2:
                proba = np.array([1.0 - float(proba[0]), float(proba[0])], dtype=np.float32)
            p0, p1 = float(proba[0]), float(proba[1])
            pred = int(np.argmax([p0, p1]))
            return {
                "prediction": pred,
                "probability": {"normal": p0, "autism": p1},
                "emotion_matrix": emotion_matrix.tolist(),
            }

        if self.autism_model is not None and self.scaler is not None:
            feat_scaled = self.scaler.transform(features)
            if hasattr(self.autism_model, "predict_proba"):
                proba = self.autism_model.predict_proba(feat_scaled)[0]
                p0, p1 = float(proba[0]), float(proba[1])
            else:
                pred_label = int(self.autism_model.predict(feat_scaled)[0])
                p1 = float(pred_label)
                p0 = 1.0 - p1
            pred = int(np.argmax([p0, p1]))
            return {
                "prediction": pred,
                "probability": {"normal": p0, "autism": p1},
                "emotion_matrix": emotion_matrix.tolist(),
            }

        print("⚠️ 视觉ONNX未就绪且无pkl回退，返回均匀概率。")
        return {
            "prediction": 0,
            "probability": {"normal": 0.5, "autism": 0.5},
            "emotion_matrix": emotion_matrix.tolist(),
        }