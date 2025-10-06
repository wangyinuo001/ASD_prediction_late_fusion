# Offline Assets Layout

离线部署时，请按照以下结构放置模型权重和缓存：

```
offline_assets/
├── deepface/
│   └── weights/
│       ├── retinaface.h5
│       ├── facial_expression_model_weights.h5
│       └── ...
├── huggingface/
│   └── <model_id>/
│       └── <downloaded files>
└── emotion/
    └── vision_rf.onnx  (可选，若硬件侧只部署ONNX)
```

## DeepFace
- 将 `.deepface/weights` 中的所有文件拷贝到 `offline_assets/deepface/weights/`。
- 运行前设置环境变量（PowerShell 示例）：
  ```powershell
  $env:DEEPFACE_HOME = "$PWD/offline_assets/deepface"
  ```
  若未设置，代码会自动检测 `offline_assets/deepface` 并用作默认缓存。

## HuggingFace
- 若使用 HuggingFace 的情绪或面部模型，可在本地先用 `huggingface-cli download` 或手动下载。
- 将下载好的模型文件放入 `offline_assets/huggingface/<model_id>/`，并在运行前设置：
  ```powershell
  $env:HF_HOME = "$PWD/offline_assets/huggingface"
  ```

## Vision / Face 模型
- `models/onnx/` 中已包含导出的 `vision_rf.onnx`、`audio_svm.onnx`、`face_xception.onnx`。
- 如需保留 pkl 或 keras 权重，可放入 `models/face/`、`models/vision/` 对应目录。
