# File: /autism-multimodal-fusion/models/README.md

# Models Directory

This directory contains the models used for autism detection through multimodal approaches, specifically focusing on audio and video data.

## Overview

The models implemented in this project leverage both audio and visual data to enhance the accuracy of autism detection. The following sections provide details about the models and their functionalities.

### Audio Models

- **AutismSpeechAnalyzerStruct**: This class is responsible for audio preprocessing, feature extraction, and prediction using a trained model. It includes methods for loading model parameters, extracting audio features, and making predictions based on audio input.

### Vision Models

- **AutismDetectionSystem**: This class detects autism based on video input. It includes methods for extracting faces from video, analyzing emotions in frames, processing videos, training a model, and making predictions.

- **AutismDetectionSystemONNX**: Similar to `AutismDetectionSystem`, this class focuses on using an ONNX model for predictions. It includes methods for training, converting models to ONNX format, and making predictions.

- **Model Structure**: The `build_autism_model` function constructs a Keras model using the Xception architecture for autism detection, including methods for loading pre-trained weights and defining the model structure.

### Fusion Models

The fusion models will integrate the predictions from both audio and video modalities to provide a comprehensive assessment of autism risk. The late fusion techniques will be implemented to combine the outputs from the respective models effectively.

## Usage

To utilize the models in this directory, ensure that the necessary dependencies are installed and the models are properly trained. Refer to the respective model documentation for specific usage instructions.

## Future Work

Future enhancements may include exploring different fusion techniques, optimizing model architectures, and expanding the dataset for improved performance.