# 多模态自闭症识别项目环境与运行指南

## 1. 系统与硬件需求
- **操作系统**：Windows 10/11、Ubuntu 20.04+ 或 macOS 12+（需可用 Python 3.10）。
- **Python 版本**：强烈建议使用 Python 3.10.x。
- **内存**：至少 8 GB，推荐 16 GB 以便同时处理音频与视频流。
- **存储空间**：约 5 GB（包含虚拟环境、模型权重、离线资源与缓存）。
- **GPU（可选）**：NVIDIA CUDA Compute Capability ≥ 6.0。若使用 GPU，需预先安装匹配的驱动与 CUDA/cuDNN；若仅 CPU 推理可忽略。

## 2. 虚拟环境策略
| 角色 | 目录建议 | 说明 |
| --- | --- | --- |
| 推理环境 | `.venv_infer/` | 只安装推理所需依赖，体积最小，适合部署。 |
| 训练环境（可选） | `.venv_train/` | 若需要重新训练音频/视觉/融合模型，再安装训练与导出工具。 |
| 多环境脚本 | `build_envs.py` | 一键构建 `envs/audio_env`、`envs/visual_env`、`envs/fusion_env`，分别使用 `requirements/audio.txt`、`visual.txt`、`fusion.txt`，避免库冲突。缺少子模块清单时会退回根目录 `requirements.txt`。 |

> ✅ 推荐方案：
> - **独立多环境**：运行 `python build_envs.py`，在 `envs/audio_env`、`envs/visual_env`、`envs/fusion_env` 中分别执行音频/视觉/融合脚本。
> - **单环境快速体验**：仍可手动创建 `.venv_infer` 并安装根目录 `requirements.txt`，适合快速联调或部署到统一环境。

## 3. Python 依赖
### 3.1 必备软件包
| 模块 | 版本建议 | 作用 |
| --- | --- | --- |
| `tensorflow==2.11.0` | 与现有模型兼容的版本，负责视觉/面部模型的加载。 |
| `keras==2.11.0` | 与 TensorFlow 匹配。 |
| `opencv-python==4.5.5.64` | 图像与视频读取。 |
| `deepface==0.0.65` | 面部特征提取。
| `librosa==0.9.2` | 音频特征提取。 |
| `scikit-learn==1.0.2` | 音频 SVM、融合层依赖。 |
| `pandas==1.4.2` | 数据处理。 |
| `numpy==1.23.5` | 与 TensorFlow 2.11 兼容的稳定版本（官方要求 `<1.24`）。 |
| `onnxruntime==1.16.3` | 统一的 ONNX 推理后端。 |
| `skl2onnx==1.10.0` | scikit-learn 模型导出成 ONNX。 |
| `tf2onnx==1.14.0` | TensorFlow 模型导出成 ONNX（训练/导出时使用）。 |
| `Pillow==9.5.0` | 图像格式支持。 |
| `transformers==4.44.0`, `huggingface-hub==0.23.4` | 仅在使用额外 NLP/情绪模型时需要，可视情况安装。 |

> ⚠️ 注意：若曾执行 `pip install -U numpy==1.26.4`，请在 TensorFlow 环境中将 numpy 降级到 `1.23.5` 以内，否则可能出现二进制兼容问题：
> ```powershell
> pip install numpy==1.23.5 --force-reinstall
> ```

### 3.2 GPU 相关（可选）
- GPU 推理或训练需额外安装对应 CUDA/cuDNN 版本的 `torch`。
- `build_envs.py` 会自动检测 `nvidia-smi`：若存在，会通过 `https://download.pytorch.org/whl/cu121` 安装 GPU 版 `torch`；否则安装 CPU 版。

## 4. 辅助资源
| 目录 | 内容 | 备注 |
| --- | --- | --- |
| `models/onnx/` | 预训练的 ONNX 模型（音频 SVM、面部 Xception、融合 Random Forest）。 |
| `models/audio/`、`models/vision/` | scikit-learn / pickle 格式的传统模型。 |
| `offline_assets/` | DeepFace 的 RetinaFace 权重与表情识别权重，保证离线运行。 |
| `src/utils/paths.py` | 定义了模型与资源的默认查找路径。 |

确保上述文件在正确位置，否则推理脚本会报缺失错误。

## 5. 设置与运行顺序
### 5.1 推理流程（推荐）
1. **创建并激活虚拟环境**（单环境流程；若已执行 `build_envs.py` 可改用 `source /root/autodl-tmp/envs/fusion_env/bin/activate` 等多环境路径）
   ```powershell
   cd D:\WYN_COLLEGE\s20\ASD\autism-multimodal-fusion
   python -m venv .venv_infer
   .\.venv_infer\Scripts\Activate.ps1
   ```
2. **安装依赖**
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   pip install numpy==1.23.5 --force-reinstall
   ```
   如需 GPU 版 PyTorch，可追加：
   ```powershell
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
   ```
3. **准备输入数据**：将待测音频、视频文件放入可访问路径（示例放入 `src/data/video/`）。
4. **运行多模态推理脚本**
   ```powershell
   python src/scripts/infer_multimodal.py --audio_path path\to\sample.wav --video_path path\to\sample.mp4
   ```
5. **查看输出**：程序会在控制台打印三个子模型及融合层的预测结果，可在 `logs/`（若启用）或命令行查看。

### 5.2 训练或导出模型（按需）
1. 创建并激活训练环境（可复用推理环境）：
   ```powershell
   python -m venv .venv_train
   .\.venv_train\Scripts\Activate.ps1
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
2. 运行对应训练脚本：
   ```powershell
   python src/scripts/train_audio.py
   python src/scripts/train_vision.py
   python src/scripts/train_fusion.py
   ```
3. 若需导出 ONNX：
   ```powershell
   python src/scripts/export_models_to_onnx.py
   ```
4. 将生成的权重放回 `models/` 目录后，再使用推理流程验证。

### 5.3 使用 `build_envs.py` 构建三套环境
- 在项目根目录执行：
   ```powershell
   python build_envs.py
   ```
- 生成目录：
   - `envs/audio_env/`：包含音频特征提取与 SVM 推理所需库（librosa、scikit-learn、onnxruntime）。
   - `envs/visual_env/`：包含视觉侧依赖（OpenCV、DeepFace、可选 GPU 版 PyTorch）。
   - `envs/fusion_env/`：聚合三模态推理所需的音视频预处理 + ONNX 运行时。
- 各环境调用方式：
   - Linux / WSL：`source envs/audio_env/bin/activate`
   - Windows：`envs\audio_env\Scripts\Activate.ps1`
- 若希望自定义依赖，可直接修改 `requirements/audio.txt` 等清单后重新运行脚本。
- 多环境工作流示例：
   1. 在 `audio_env` 中运行 `python src/scripts/train_audio.py` 或导出音频 ONNX。
   2. 在 `visual_env` 中处理视频 / 导出视觉 ONNX。
   3. 在 `fusion_env` 中执行 `python src/scripts/infer_multimodal.py`，整合各模态结果。

## 6. 常见问题
- **numpy 与 TensorFlow 不兼容**：请确认 numpy 版本低于 1.24（推荐 1.23.5）。
- **onnxruntime 无法加载 GPU**：当前 `onnxruntime==1.16.3` 为 CPU 版本；若需 GPU，请改装 `onnxruntime-gpu==1.16.3` 并确保 CUDA 环境完整。
- **离线模型未找到**：检查 `src/utils/paths.py` 中的路径，必要时修改或在运行命令中提供绝对路径参数。
- **DeepFace 缺少权重**：确认 `offline_assets/retinaface.h5`、`offline_assets/facial_expression_model_weights.h5` 与项目保持相对位置。

---
如在执行过程中遇到新的依赖冲突或运行异常，可记录报错并反馈，以便进一步调整依赖或脚本配置。
