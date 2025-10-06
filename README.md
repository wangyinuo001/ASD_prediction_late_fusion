# autism-multimodal-fusion/README.md

# Autism Multimodal Fusion Project

This project aims to develop a multimodal system for autism detection using audio and video data. The system leverages machine learning techniques to analyze emotional and speech patterns from audio inputs and visual cues from video inputs.

## Project Structure

The project is organized into several directories and files, each serving a specific purpose:

- **src/**: Contains the main source code for the project.
  - **audio/**: Contains modules related to audio processing and analysis.
    - `autism_speech_model_struct.py`: Implements audio preprocessing, feature extraction, and prediction using a trained model.
    - `preprocess.py`: Functions for preprocessing audio data.
    - `features.py`: Functions or classes for extracting features from audio data.
  - **vision/**: Contains modules related to video情绪分析与ONNX推理。
    - `austere_detection.py`: 传统RandomForest+pkl流程（作为回退）。
    - `autism_detector.py`: 全新的情绪分析器，支持DeepFace、HuggingFace及ONNX导出/推理，并在帧抽取阶段优先保留正脸直视画面。
    - `autism_model_structure.py`: 构建基于Xception的Keras视觉模型骨架。
    - `inference.py`: 多模态推理辅助函数。
  - **face/**: 面部模态模型代码。
    - `face_classifier.py`: 封装Xception面部模型构建、权重加载（本地或HuggingFace）与ONNX导出。
  - **emotion/**:（预留）可扩展的情绪特征处理模块。
  - **fusion/**: Contains modules for combining predictions from different modalities.
    - `late_fusion.py`: Implements late fusion techniques for integrating audio and video predictions.
  - **configs/**: Contains configuration files for the project.
    - `default.yaml`: Configuration settings for model parameters and paths.
  - **scripts/**: Training / 导出 / 推理脚本。
    - `train_audio.py`: 训练+自动导出音频SVM ONNX。
    - `train_vision.py`: 训练视觉情绪RandomForest模型并可配合导出。
    - `train_fusion.py`: 训练多模态后期融合权重。
    - `infer_multimodal.py`: 运行三模态推理。
    - `export_models_to_onnx.py`: 一键导出音频/情绪/面部三个模态的ONNX模型。
  - **utils/**: Contains utility functions for logging and path management.
  - **data/**: Contains directories for audio and video data, each with its own README file.

- **models/**: Contains directories for storing trained models and ONNX models.
- **requirements.txt**: Lists the dependencies required for the project.
- **pyproject.toml**: Configuration file for Python projects, specifying project metadata and dependencies.
- **.gitignore**: Specifies files and directories to be ignored by version control.
- **README.md**: Documentation for the overall project.
- **docs/**: Supplementary guides（如《environment_and_run_guide.md》详细描述依赖、环境策略与运行流程）。
- **requirements/**: 分环境依赖清单（`audio.txt` / `visual.txt` / `fusion.txt`），配合 `build_envs.py` 创建独立虚拟环境。

## Getting Started

To get started with the project, follow these steps:

1. Clone the repository:
   ```
   git clone <repository-url>
   cd autism-multimodal-fusion
   ```

2. Create and activate a virtual environment, then install dependencies（推荐使用 Python 3.10）:

  ```powershell
  python -m venv .venv_infer
  .\.venv_infer\Scripts\Activate.ps1
  python -m pip install --upgrade pip
  pip install -r requirements.txt
  ```

  如需 GPU 版本的 PyTorch，可追加：

  ```powershell
  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
  ```

  或者运行多环境脚本：

  ```powershell
  python build_envs.py
  ```

  将自动在 `envs/` 下生成 `audio_env` / `visual_env` / `fusion_env`，分别安装 `requirements/*.txt` 中的依赖。

3. Prepare your audio and video data according to the structure defined in the `data/` directory.

4. （可选）Train the audio / vision 模型：

  ```powershell
  python src/scripts/train_audio.py
  python src/scripts/train_vision.py
  ```

5. （可选）导出三个模态的ONNX（会自动在 `models/onnx/` 下生成/更新）：

  ```powershell
  python src/scripts/export_models_to_onnx.py
  ```

6. Run multimodal inference using the trained models:

  ```powershell
  python src/scripts/infer_multimodal.py
  ```

Notes:
- 三个模态默认读取路径可在 `src/configs/default.yaml` 中调整，并支持指定HuggingFace仓库/文件以自动下载权重。
- 若缺少 DeepFace/librosa/transformers/onnxruntime 等依赖，代码会自动降级到均匀概率或占位特征，便于快速联调。
- 导出的ONNX旁会生成 `.meta.json`，记录类别标签等元信息，方便硬件团队集成。建议在开发机执行 `python src/scripts/export_models_to_onnx.py`，然后仅分发 `models/onnx/*.onnx` 与对应的 `.meta.json` 给硬件环境。
- 若在离线环境使用 DeepFace，请将 `.deepface/weights` 目录拷贝到目标机器，并设置环境变量 `DEEPFACE_HOME` 或 `DEEPFACE_OFFLINE_DIR` 指向该目录，脚本会自动复用本地缓存。
- 更详细的环境配置、依赖说明与完整运行顺序请参见 `docs/environment_and_run_guide.md`。

## Contributing

Contributions to the project are welcome! Please feel free to submit a pull request or open an issue for any suggestions or improvements.

## License

This project is licensed under the MIT License. See the LICENSE file for more details.