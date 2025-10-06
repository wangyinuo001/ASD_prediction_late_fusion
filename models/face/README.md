# Face Model Artifacts

Place fine-tuned face classifier weights here. Supported formats:

- `autism_model_weights.pkl`: pickled list/dict produced by `model.get_weights()`.
- `.h5` / `.keras`: Keras weight checkpoints.

If the file is missing, the exporter will attempt to download from the configured HuggingFace repo (see `src/configs/default.yaml`).
