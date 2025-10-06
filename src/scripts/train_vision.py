import os
from pathlib import Path

from src.utils.logging import setup_logging
from src.vision.autism_detector import AutismDetectionSystemONNX


def train_vision_model(training_csv_path):
    setup_logging()
    if not os.path.exists(training_csv_path):
        raise FileNotFoundError(f"未找到训练CSV: {training_csv_path}")

    output_dir = Path("models/onnx")
    output_dir.mkdir(parents=True, exist_ok=True)

    onnx_output = output_dir / "vision_rf.onnx"
    scaler_output = output_dir.parent / "vision" / "scaler.pkl"
    scaler_output.parent.mkdir(parents=True, exist_ok=True)

    system = AutismDetectionSystemONNX()
    system.train_and_convert_to_onnx(
        training_data_path=training_csv_path,
        onnx_model_path=str(onnx_output),
        scaler_output_path=str(scaler_output),
    )
    print(f"训练完成，ONNX模型写入 {onnx_output}")


if __name__ == "__main__":
    training_csv_path = "sample_training_data.csv"  # CSV 列包含 video1_angry...video3_neutral, label
    train_vision_model(training_csv_path)