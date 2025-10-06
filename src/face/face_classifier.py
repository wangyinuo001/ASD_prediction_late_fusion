from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

try:
    import tensorflow as tf
except Exception:
    tf = None

try:
    import tf2onnx
except Exception:
    tf2onnx = None

try:
    from huggingface_hub import hf_hub_download
except Exception:
    hf_hub_download = None

try:
    import onnxruntime as ort
except Exception:
    ort = None

try:
    import cv2
except Exception:
    cv2 = None

try:
    from PIL import Image
except Exception:
    Image = None


class FaceAutismClassifier:
    """面部模态分类器，封装Keras构建与ONNX导出。"""

    def __init__(
        self,
        input_shape: Sequence[int] = (224, 224, 3),
        class_count: int = 2,
        base_weights_path: Optional[str] = None,
        fine_tuned_weights_path: Optional[str] = None,
        huggingface_repo: Optional[str] = None,
        huggingface_filename: Optional[str] = None,
    ) -> None:
        if tf is None:
            raise RuntimeError("未安装TensorFlow，无法构建面部模型。")

        self.input_shape = tuple(input_shape)
        self.class_count = class_count
        self.base_weights_path = self._resolve_weight_path(base_weights_path, huggingface_repo, huggingface_filename)
        self.fine_tuned_weights_path = self._resolve_weight_path(
            fine_tuned_weights_path,
            huggingface_repo,
            huggingface_filename,
        )

        self.model = self._build_model()
        if self.fine_tuned_weights_path:
            self._load_fine_tuned_weights()

    @staticmethod
    def _resolve_weight_path(
        local_path: Optional[str],
        huggingface_repo: Optional[str],
        huggingface_filename: Optional[str],
    ) -> Optional[Path]:
        if local_path:
            candidate = Path(local_path)
            if candidate.exists():
                return candidate
        if huggingface_repo and huggingface_filename:
            if hf_hub_download is None:
                print("⚠️ 未安装 huggingface-hub，无法下载预训练权重。")
                return None
            try:
                downloaded = hf_hub_download(repo_id=huggingface_repo, filename=huggingface_filename)
                print(f"✅ 已从HuggingFace下载权重: {downloaded}")
                return Path(downloaded)
            except Exception as exc:
                print(f"⚠️ 从HuggingFace下载权重失败: {exc}")
        return Path(local_path) if local_path else None

    def _build_model(self):
        base_model = tf.keras.applications.Xception(
            include_top=False,
            weights=None,
            input_shape=self.input_shape,
            pooling="max",
        )

        if self.base_weights_path:
            try:
                base_model.load_weights(str(self.base_weights_path), by_name=True)
                print(f"✅ 成功加载Xception基础权重: {self.base_weights_path}")
            except Exception as exc:
                print(f"⚠️ 加载基础权重失败，将使用随机初始化: {exc}")

        x = base_model.output
        x = tf.keras.layers.BatchNormalization(axis=-1, momentum=0.99, epsilon=0.002)(x)
        x = tf.keras.layers.Dense(128, activation="relu")(x)
        x = tf.keras.layers.Dropout(rate=0.45, seed=42)(x)
        outputs = tf.keras.layers.Dense(self.class_count, activation="softmax")(x)

        model = tf.keras.Model(inputs=base_model.input, outputs=outputs)
        return model

    def _load_fine_tuned_weights(self) -> None:
        if not self.fine_tuned_weights_path:
            return

        suffix = self.fine_tuned_weights_path.suffix.lower()
        try:
            if suffix in {".h5", ".keras"}:
                self.model.load_weights(str(self.fine_tuned_weights_path))
            elif suffix == ".pkl":
                with self.fine_tuned_weights_path.open("rb") as f:
                    weights = pickle.load(f)
                if isinstance(weights, dict):
                    weights = weights.get("weights") or weights.get("model_weights") or weights.get("params")
                if isinstance(weights, (list, tuple)):
                    self.model.set_weights(weights)
                else:
                    raise ValueError("无法从pkl文件解析权重")
            else:
                raise ValueError(f"不支持的权重文件格式: {suffix}")
            print(f"✅ 成功加载面部微调权重: {self.fine_tuned_weights_path}")
        except Exception as exc:
            print(f"⚠️ 面部权重加载失败，将使用基础模型: {exc}")

    def predict_proba(self, images: np.ndarray) -> np.ndarray:
        if tf is None:
            raise RuntimeError("TensorFlow未安装，无法推理。")
        images = images.astype(np.float32)
        return self.model.predict(images)

    def export_to_onnx(self, output_path: str, overwrite: bool = True, opset: int = 13) -> str:
        if tf2onnx is None or tf is None:
            raise RuntimeError("缺少 tf2onnx 或 TensorFlow 依赖，无法导出ONNX。")

        output = Path(output_path)
        if output.exists() and not overwrite:
            return str(output)

        spec = (tf.TensorSpec((None,) + tuple(self.input_shape), tf.float32, name="input"),)
        model_proto, _ = tf2onnx.convert.from_keras(self.model, input_signature=spec, opset=opset)

        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("wb") as f:
            f.write(model_proto.SerializeToString())
        print(f"✅ 面部ONNX模型已导出: {output}")

        meta_path = output.with_suffix(".meta.json")
        meta_path.write_text(
            json.dumps({"class_labels": [0, 1], "input_shape": list(self.input_shape)}),
            encoding="utf-8",
        )
        return str(output)

    @classmethod
    def export_with_paths(
        cls,
        input_shape: Sequence[int],
        base_weights_path: Optional[str],
        fine_tuned_weights_path: Optional[str],
        output_path: str,
        huggingface_repo: Optional[str] = None,
        huggingface_filename: Optional[str] = None,
        overwrite: bool = True,
    ) -> str:
        instance = cls(
            input_shape=input_shape,
            class_count=2,
            base_weights_path=base_weights_path,
            fine_tuned_weights_path=fine_tuned_weights_path,
            huggingface_repo=huggingface_repo,
            huggingface_filename=huggingface_filename,
        )
        return instance.export_to_onnx(output_path, overwrite=overwrite)


class FaceAutismOnnxRuntime:
    """面部ONNX推理包装器。"""

    def __init__(self, onnx_path: str, input_shape: Sequence[int] = (224, 224, 3)) -> None:
        if ort is None:
            raise RuntimeError("未安装 onnxruntime，无法加载面部ONNX模型。")
        self.input_shape = tuple(input_shape)
        self.session = ort.InferenceSession(onnx_path)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [out.name for out in self.session.get_outputs()]
        print(f"✅ 面部ONNX模型加载成功: {onnx_path}")

    def _load_image(self, path: Path) -> np.ndarray:
        width, height = self.input_shape[1], self.input_shape[0]
        if cv2 is not None:
            img = cv2.imread(str(path))
            if img is None:
                raise FileNotFoundError(f"无法读取图像: {path}")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (width, height))
            return img.astype(np.float32)
        if Image is not None:
            with Image.open(path) as img:
                img = img.convert("RGB")
                img = img.resize((width, height))
                return np.asarray(img, dtype=np.float32)
        raise RuntimeError("加载图像需要 pillow 或 opencv-python 依赖。")

    def _preprocess(self, path: Path) -> np.ndarray:
        arr = self._load_image(path)
        arr = arr / 127.5 - 1.0  # Xception 预处理
        return arr

    def predict_from_paths(self, image_paths: Sequence[str]) -> np.ndarray:
        images = [self._preprocess(Path(p)) for p in image_paths]
        batch = np.stack(images, axis=0).astype(np.float32)
        outputs = self.session.run(self.output_names, {self.input_name: batch})
        for out in outputs:
            if out.ndim == 2:
                return out
        return outputs[0]
