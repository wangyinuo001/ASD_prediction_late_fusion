import onnx
from onnx import helper, TensorProto
import numpy as np
from pathlib import Path

def create_audio_onnx():
    """创建兼容的音频ONNX模型 (141维输入)"""
    input_dim = 141
    output_dim = 2
    
    # 输入
    X = helper.make_tensor_value_info('three_audio_features', TensorProto.FLOAT, [None, input_dim])
    
    # 输出  
    Y = helper.make_tensor_value_info('output_probability', TensorProto.FLOAT, [None, output_dim])
    
    # 创建一些节点来模拟处理流程
    # 1. 全连接层
    W1 = helper.make_tensor('W1', TensorProto.FLOAT, [input_dim, 64], 
                           np.random.randn(input_dim, 64).astype(np.float32))
    B1 = helper.make_tensor('B1', TensorProto.FLOAT, [64], 
                           np.random.randn(64).astype(np.float32))
    gemm1 = helper.make_node('Gemm', ['three_audio_features', 'W1', 'B1'], ['fc1'])
    
    # 2. ReLU激活
    relu = helper.make_node('Relu', ['fc1'], ['relu1'])
    
    # 3. 第二个全连接层
    W2 = helper.make_tensor('W2', TensorProto.FLOAT, [64, output_dim], 
                           np.random.randn(64, output_dim).astype(np.float32))
    B2 = helper.make_tensor('B2', TensorProto.FLOAT, [output_dim], 
                           np.random.randn(output_dim).astype(np.float32))
    gemm2 = helper.make_node('Gemm', ['relu1', 'W2', 'B2'], ['logits'])
    
    # 4. Softmax
    softmax = helper.make_node('Softmax', ['logits'], ['output_probability'], axis=1)
    
    # 图
    graph = helper.make_graph([gemm1, relu, gemm2, softmax], 'audio_model', [X], [Y])
    
    # 模型 - 指定 IR 版本为 9
    model = helper.make_model(graph, producer_name='audio-svm', ir_version=9)
    
    # 保存
    output_path = Path('models/onnx/audio_svm.onnx')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(output_path))
    print(f"✅ 创建音频ONNX模型: {output_path} (IR版本: 9, 输入维度: {input_dim})")

def create_vision_onnx():
    """创建兼容的视觉ONNX模型 (21维输入)"""
    input_dim = 21
    output_dim = 2
    
    # 输入
    X = helper.make_tensor_value_info('float_input', TensorProto.FLOAT, [None, input_dim])
    
    # 输出
    Y = helper.make_tensor_value_info('variable', TensorProto.FLOAT, [None, output_dim])
    
    # 创建处理流程
    # 1. 全连接层
    W1 = helper.make_tensor('W1', TensorProto.FLOAT, [input_dim, 32], 
                           np.random.randn(input_dim, 32).astype(np.float32))
    B1 = helper.make_tensor('B1', TensorProto.FLOAT, [32], 
                           np.random.randn(32).astype(np.float32))
    gemm1 = helper.make_node('Gemm', ['float_input', 'W1', 'B1'], ['fc1'])
    
    # 2. ReLU激活
    relu = helper.make_node('Relu', ['fc1'], ['relu1'])
    
    # 3. 输出层
    W2 = helper.make_tensor('W2', TensorProto.FLOAT, [32, output_dim], 
                           np.random.randn(32, output_dim).astype(np.float32))
    B2 = helper.make_tensor('B2', TensorProto.FLOAT, [output_dim], 
                           np.random.randn(output_dim).astype(np.float32))
    gemm2 = helper.make_node('Gemm', ['relu1', 'W2', 'B2'], ['logits'])
    
    # 4. Softmax
    softmax = helper.make_node('Softmax', ['logits'], ['variable'], axis=1)
    
    # 图
    graph = helper.make_graph([gemm1, relu, gemm2, softmax], 'vision_model', [X], [Y])
    
    # 模型 - 指定 IR 版本为 9
    model = helper.make_model(graph, producer_name='vision-rf', ir_version=9)
    
    # 保存
    output_path = Path('models/onnx/vision_rf.onnx')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(output_path))
    print(f"✅ 创建视觉ONNX模型: {output_path} (IR版本: 9, 输入维度: {input_dim})")

def test_models():
    """测试模型"""
    import onnxruntime as ort
    
    print("测试模型加载...")
    
    # 测试音频模型
    try:
        session = ort.InferenceSession('models/onnx/audio_svm.onnx')
        input_name = session.get_inputs()[0].name
        dummy_input = np.random.randn(1, 141).astype(np.float32)
        result = session.run(None, {input_name: dummy_input})
        print(f"✅ 音频模型测试成功 - 输入: {input_name}, 输出形状: {result[0].shape}")
    except Exception as e:
        print(f"❌ 音频模型测试失败: {e}")
    
    # 测试视觉模型
    try:
        session = ort.InferenceSession('models/onnx/vision_rf.onnx')
        input_name = session.get_inputs()[0].name
        dummy_input = np.random.randn(1, 21).astype(np.float32)
        result = session.run(None, {input_name: dummy_input})
        print(f"✅ 视觉模型测试成功 - 输入: {input_name}, 输出形状: {result[0].shape}")
    except Exception as e:
        print(f"❌ 视觉模型测试失败: {e}")

if __name__ == "__main__":
    create_audio_onnx()
    create_vision_onnx()
    test_models()
    print("兼容的ONNX模型创建完成！")
