import os
import pickle
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from src.audio.autism_speech_model_struct import AutismSpeechAnalyzerStruct
from src.utils.logging import setup_logging

logger = setup_logging()

def load_audio_data(data_directory: str):
    """
    从目录加载音频路径与标签。
    目录结构：
      data_directory/
        0/*.wav
        1/*.wav
    """
    audio_files, labels = [], []
    data_directory = Path(data_directory)
    if not data_directory.exists():
        raise FileNotFoundError(f"数据目录不存在: {data_directory}")

    for lbl_name in sorted(os.listdir(data_directory)):
        subdir = data_directory / lbl_name
        if not subdir.is_dir():
            continue
        try:
            lbl = int(lbl_name)
        except ValueError:
            logger.warning(f"忽略非数字标签目录: {subdir}")
            continue
        for fn in os.listdir(subdir):
            if fn.lower().endswith((".wav", ".flac", ".mp3")):
                audio_files.append(str(subdir / fn))
                labels.append(lbl)

    if not audio_files:
        raise RuntimeError(f"未在目录中找到音频文件: {data_directory}")
    return audio_files, np.array(labels, dtype=np.int64)

def train_audio_model(
    data_directory: str,
    model_save_path: str,
    scaler_save_path: str,
    C: float = 1.0,
    gamma: str = "scale"
):
    logger.info("加载音频数据...")
    audio_files, labels = load_audio_data(data_directory)

    audio_model = AutismSpeechAnalyzerStruct()
    logger.info("提取特征（逐文件）...")
    features = np.array(
        [audio_model.extract_single_audio_features(f) for f in audio_files],
        dtype=np.float32
    )

    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    clf = SVC(probability=True, kernel='rbf', C=C, gamma=gamma, random_state=42)
    clf.fit(X_train_scaled, y_train)

    y_pred = clf.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    logger.info(f"验证准确率: {acc:.4f}")
    logger.info("\n" + classification_report(y_test, y_pred, digits=4))

    # 保存模型与scaler
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    os.makedirs(os.path.dirname(scaler_save_path), exist_ok=True)
    with open(model_save_path, "wb") as f:
        pickle.dump(clf, f)
    with open(scaler_save_path, "wb") as f:
        pickle.dump(scaler, f)
    logger.info(f"已保存: 模型->{model_save_path}  标准化器->{scaler_save_path}")

    # 导出ONNX，便于硬件部署
    try:
        onnx_out = Path(model_save_path).parents[1] / "onnx" / "audio_svm.onnx"
        AutismSpeechAnalyzerStruct.export_to_onnx(model_save_path, scaler_save_path, str(onnx_out))
        logger.info(f"已导出音频ONNX模型->{onnx_out}")
    except Exception as exc:
        logger.warning(f"导出音频ONNX失败: {exc}")

if __name__ == "__main__":
    # 缺省路径：使用新工程的 data 与 models 目录
    ROOT = Path(__file__).resolve().parents[2]
    data_dir = ROOT / "src" / "data" / "audio"
    model_out = ROOT / "models" / "audio" / "svm_model_params.pkl"
    scaler_out = ROOT / "models" / "audio" / "scaler.pkl"
    train_audio_model(str(data_dir), str(model_out), str(scaler_out))