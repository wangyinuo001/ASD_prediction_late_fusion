from __future__ import annotations

from pathlib import Path

from src.audio.autism_speech_model_struct import AutismSpeechAnalyzerStruct
from src.face import FaceAutismClassifier
from src.vision.autism_detector import AutismDetectionSystemONNX


def _first_existing(*candidates: Path) -> Path | None:
    for path in candidates:
        if path and path.exists():
            return path
    return None


def export_audio(root: Path) -> None:
    audio_model = _first_existing(
        root / "models" / "audio" / "svm_model_params.pkl",
        root.parent / "voice" / "svm_model_params.pkl",
        root.parent / "voice" / "model_files" / "svm_model_params.pkl",
    )
    audio_scaler = _first_existing(
        root / "models" / "audio" / "scaler.pkl",
        root.parent / "voice" / "scaler_params.pkl",
        root.parent / "voice" / "model_files" / "scaler_params.pkl",
    )
    if not audio_model or not audio_scaler:
        print("⚠️ 未找到音频通道pkl文件，跳过ONNX导出。")
        return

    output = root / "models" / "onnx" / "audio_svm.onnx"
    AutismSpeechAnalyzerStruct.export_to_onnx(str(audio_model), str(audio_scaler), str(output))


def export_emotion(root: Path) -> None:
    vision_model = _first_existing(
        root / "models" / "vision" / "autism_model.pkl",
        root.parent / "Emotions" / "autism_model.pkl",
    )
    vision_scaler = _first_existing(
        root / "models" / "vision" / "scaler.pkl",
        root.parent / "Emotions" / "scaler.pkl",
    )
    if not vision_model or not vision_scaler:
        print("⚠️ 未找到视觉pkl模型或scaler，跳过ONNX导出。")
        return

    output = root / "models" / "onnx" / "vision_rf.onnx"
    AutismDetectionSystemONNX.export_from_pickle(str(vision_model), str(vision_scaler), str(output))


def export_face(root: Path) -> None:
    base_weights = _first_existing(
        root / "models" / "keras" / "xception_weights.h5",
        root.parent / "face" / "xception_weights_tf_dim_ordering_tf_kernels_notop (1).h5",
    )
    fine_tuned = _first_existing(
        root / "models" / "face" / "autism_model_weights.pkl",
        root.parent / "face" / "model_files" / "autism_model_weights.pkl",
    )

    if base_weights is None and fine_tuned is None:
        print("⚠️ 未找到面部权重文件，跳过ONNX导出。")
        return

    output = root / "models" / "onnx" / "face_xception.onnx"
    FaceAutismClassifier.export_with_paths(
        input_shape=(224, 224, 3),
        base_weights_path=str(base_weights) if base_weights else None,
        fine_tuned_weights_path=str(fine_tuned) if fine_tuned else None,
        output_path=str(output),
    )


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    (root / "models" / "onnx").mkdir(parents=True, exist_ok=True)

    export_audio(root)
    export_emotion(root)
    export_face(root)


if __name__ == "__main__":
    main()
