import sys
from pathlib import Path
import pickle
import numpy as np
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
import onnxruntime as ort

def export_audio_model():
    """导出音频模型到ONNX"""
    print("导出音频模型...")
    
    # 加载音频模型
    try:
        with open('models/audio/svm_model_params.pkl', 'rb') as f:
            audio_model = pickle.load(f)
        with open('models/audio/scaler_params.pkl', 'rb') as f:
            audio_scaler = pickle.load(f)
    except Exception as e:
        print(f"❌ 加载音频模型失败: {e}")
        return False
    
    # 创建转换管道
    from sklearn.pipeline import Pipeline
    pipeline = Pipeline([
        ('scaler', audio_scaler),
        ('svm', audio_model)
    ])
    
    # 定义输入类型
    initial_type = [('float_input', FloatTensorType([None, 3]))]
    
    # 转换为ONNX
    try:
        onnx_model = convert_sklearn(pipeline, initial_types=initial_type)
        
        # 保存ONNX模型
        output_path = Path('models/onnx/audio_svm.onnx')
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'wb') as f:
            f.write(onnx_model.SerializeToString())
        
        print(f"✅ 音频ONNX模型导出成功: {output_path}")
        return True
    except Exception as e:
        print(f"❌ 音频模型导出失败: {e}")
        return False

def export_vision_model():
    """导出视觉模型到ONNX"""
    print("导出视觉模型...")
    
    # 加载视觉模型
    try:
        with open('models/vision/emotion_rf_model.pkl', 'rb') as f:
            vision_model = pickle.load(f)
        with open('models/vision/emotion_scaler.pkl', 'rb') as f:
            vision_scaler = pickle.load(f)
    except Exception as e:
        print(f"❌ 加载视觉模型失败: {e}")
        return False
    
    # 创建转换管道
    from sklearn.pipeline import Pipeline
    pipeline = Pipeline([
        ('scaler', vision_scaler),
        ('rf', vision_model)
    ])
    
    # 定义输入类型 (7个情感特征)
    initial_type = [('float_input', FloatTensorType([None, 7]))]
    
    # 转换为ONNX - 使用兼容选项
    try:
        onnx_model = convert_sklearn(
            pipeline, 
            initial_types=initial_type,
            options={vision_model: {'zipmap': False}}
        )
        
        # 保存ONNX模型
        output_path = Path('models/onnx/vision_rf.onnx')
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'wb') as f:
            f.write(onnx_model.SerializeToString())
        
        print(f"✅ 视觉ONNX模型导出成功: {output_path}")
        return True
    except Exception as e:
        print(f"❌ 视觉模型导出失败: {e}")
        return False

def test_onnx_models():
    """测试导出的ONNX模型"""
    print("测试ONNX模型...")
    
    models_to_test = [
        ('models/onnx/audio_svm.onnx', 3),
        ('models/onnx/vision_rf.onnx', 7)
    ]
    
    for model_path, input_dim in models_to_test:
        if Path(model_path).exists():
            try:
                session = ort.InferenceSession(model_path)
                # 创建虚拟输入
                dummy_input = np.random.randn(1, input_dim).astype(np.float32)
                input_name = session.get_inputs()[0].name
                result = session.run(None, {input_name: dummy_input})
                print(f"✅ {model_path} 测试成功")
            except Exception as e:
                print(f"❌ {model_path} 测试失败: {e}")
        else:
            print(f"⚠️  {model_path} 不存在")

if __name__ == "__main__":
    print("开始导出模型...")
    
    success1 = export_audio_model()
    success2 = export_vision_model()
    
    if success1 or success2:
        print("模型导出完成，开始测试...")
        test_onnx_models()
    else:
        print("模型导出失败")
