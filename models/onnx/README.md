# File: /autism-multimodal-fusion/models/onnx/README.md

# ONNX Models for Autism Detection

This directory contains the ONNX models used for autism detection based on multimodal data, specifically audio and video inputs. The models are designed to facilitate efficient inference and deployment in various environments.

## Overview

- **ONNX (Open Neural Network Exchange)** is an open format built to represent machine learning models. It allows models to be transferred between different frameworks, enabling interoperability and optimization.

## Contents

- **Model Files**: This directory will contain the ONNX model files that have been converted from the original training frameworks (e.g., TensorFlow, PyTorch, or scikit-learn).
  
- **Model Conversion**: The models are typically converted from their original formats to ONNX using tools like `tf2onnx` for TensorFlow models or `skl2onnx` for scikit-learn models.

## Usage

To use the ONNX models in your application, you will need to:

1. **Install ONNX Runtime**: Ensure you have the ONNX Runtime installed in your environment. You can install it using pip:

   ```
   pip install onnxruntime
   ```

2. **Load the Model**: Use the ONNX Runtime to load the model and perform inference. Here is a basic example:

   ```python
   import onnxruntime as ort

   # Load the ONNX model
   session = ort.InferenceSession("path_to_your_model.onnx")

   # Prepare input data
   input_name = session.get_inputs()[0].name
   input_data = ...  # Your input data here

   # Run inference
   result = session.run(None, {input_name: input_data})
   ```

3. **Make Predictions**: After loading the model and preparing the input data, you can make predictions and process the results as needed.

## Model Training and Conversion

The ONNX models are generated from the training scripts located in the `src/scripts` directory. Ensure that the models are trained and converted properly before using them in this directory.

## Contribution

If you have improvements or additional models to contribute, please follow the project's contribution guidelines and submit a pull request.

## License

This project is licensed under the MIT License. See the LICENSE file for more details.