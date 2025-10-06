import numpy as np
import onnxruntime as ort

class ONNXFeatureAdapter:
    """ONNX 特征适配器"""
    
    @staticmethod
    def adapt_for_audio(features, target_dim=141):
        """适配音频特征到目标维度"""
        if len(features) < target_dim:
            # 填充到目标维度
            padded = np.zeros(target_dim, dtype=np.float32)
            padded[:len(features)] = features
            return padded.reshape(1, -1)
        elif len(features) > target_dim:
            # 截断到目标维度
            return features[:target_dim].reshape(1, -1)
        else:
            return features.reshape(1, -1)
    
    @staticmethod
    def adapt_for_vision(emotion_dict, target_dim=21):
        """适配视觉特征到目标维度"""
        # 基础情感特征
        emotions = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
        base_features = np.array([emotion_dict.get(e, 0.0) for e in emotions], dtype=np.float32)
        
        if len(base_features) < target_dim:
            # 重复特征来填充
            repeats = (target_dim + len(base_features) - 1) // len(base_features)
            padded = np.tile(base_features, repeats)[:target_dim]
            return padded.reshape(1, -1)
        else:
            return base_features[:target_dim].reshape(1, -1)
    
    @staticmethod
    def test_onnx_inference():
        """测试ONNX推理"""
        print("测试ONNX模型推理...")
        
        # 测试音频模型
        try:
            audio_session = ort.InferenceSession('models/onnx/audio_svm.onnx')
            audio_input_name = audio_session.get_inputs()[0].name
            audio_input_dim = audio_session.get_inputs()[0].shape[1]
            
            # 创建适配的输入
            dummy_audio_features = np.random.randn(3).astype(np.float32)
            adapted_audio = ONNXFeatureAdapter.adapt_for_audio(dummy_audio_features, audio_input_dim)
            
            audio_result = audio_session.run(None, {audio_input_name: adapted_audio})
            print(f"✅ 音频ONNX推理成功: {adapted_audio.shape} -> {audio_result[0].shape}")
        except Exception as e:
            print(f"❌ 音频ONNX推理失败: {e}")
        
        # 测试视觉模型
        try:
            vision_session = ort.InferenceSession('models/onnx/vision_rf.onnx')
            vision_input_name = vision_session.get_inputs()[0].name
            vision_input_dim = vision_session.get_inputs()[0].shape[1]
            
            # 创建适配的输入
            dummy_vision_features = {'angry': 0.1, 'disgust': 0.2, 'fear': 0.3, 'happy': 0.4, 
                                   'sad': 0.5, 'surprise': 0.6, 'neutral': 0.7}
            adapted_vision = ONNXFeatureAdapter.adapt_for_vision(dummy_vision_features, vision_input_dim)
            
            vision_result = vision_session.run(None, {vision_input_name: adapted_vision})
            print(f"✅ 视觉ONNX推理成功: {adapted_vision.shape} -> {vision_result[0].shape}")
        except Exception as e:
            print(f"❌ 视觉ONNX推理失败: {e}")

if __name__ == "__main__":
    ONNXFeatureAdapter.test_onnx_inference()
