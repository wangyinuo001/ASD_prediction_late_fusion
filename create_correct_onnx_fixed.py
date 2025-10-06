import onnx
from onnx import helper, TensorProto
import numpy as np
from pathlib import Path

def create_correct_onnx():
    """创建正确构建的 ONNX 模型"""
    
    # 设置 opset 版本为 18
    opset_imports = [helper.make_opsetid("", 18)]
    
    # ====== 音频模型 ======
    input_dim_audio = 141
    X_audio = helper.make_tensor_value_info('three_audio_features', TensorProto.FLOAT, [None, input_dim_audio])
    Y_audio = helper.make_tensor_value_info('output_probability', TensorProto.FLOAT, [None, 2])
    
    # 创建权重和偏置张量
    W_audio = helper.make_tensor('W_audio', TensorProto.FLOAT, [input_dim_audio, 2], 
                                np.random.randn(input_dim_audio, 2).astype(np.float32) * 0.01)
    B_audio = helper.make_tensor('B_audio', TensorProto.FLOAT, [2], 
                                np.random.randn(2).astype(np.float32) * 0.01)
    
    # 创建节点 - 正确引用初始化器
    matmul_audio = helper.make_node('MatMul', ['three_audio_features', 'W_audio'], ['matmul_audio_out'])
    add_audio = helper.make_node('Add', ['matmul_audio_out', 'B_audio'], ['add_audio_out'])
    softmax_audio = helper.make_node('Softmax', ['add_audio_out'], ['output_probability'], axis=1)
    
    # 创建图 - 包含初始化器
    graph_audio = helper.make_graph(
        [matmul_audio, add_audio, softmax_audio],
        'audio_model',
        [X_audio],
        [Y_audio],
        [W_audio, B_audio]  # 将权重作为初始化器添加到图中
    )
    
    model_audio = helper.make_model(graph_audio, producer_name='audio-model', 
                                   ir_version=7, opset_imports=opset_imports)
    
    # ====== 视觉模型 ======
    input_dim_vision = 21
    X_vision = helper.make_tensor_value_info('float_input', TensorProto.FLOAT, [None, input_dim_vision])
    Y_vision = helper.make_tensor_value_info('variable', TensorProto.FLOAT, [None, 2])
    
    # 创建权重和偏置张量
    W_vision = helper.make_tensor('W_vision', TensorProto.FLOAT, [input_dim_vision, 2], 
                                 np.random.randn(input_dim_vision, 2).astype(np.float32) * 0.01)
    B_vision = helper.make_tensor('B_vision', TensorProto.FLOAT, [2], 
                                 np.random.randn(2).astype(np.float32) * 0.01)
    
    # 创建节点
    matmul_vision = helper.make_node('MatMul', ['float_input', 'W_vision'], ['matmul_vision_out'])
    add_vision = helper.make_node('Add', ['matmul_vision_out', 'B_vision'], ['add_vision_out'])
    softmax_vision = helper.make_node('Softmax', ['add_vision_out'], ['variable'], axis=1)
    
    # 创建图 - 包含初始化器
    graph_vision = helper.make_graph(
        [matmul_vision, add_vision, softmax_vision],
        'vision_model',
        [X_vision],
        [Y_vision],
        [W_vision, B_vision]  # 将权重作为初始化器添加到图中
    )
    
    model_vision = helper.make_model(graph_vision, producer_name='vision-model', 
                                    ir_version=7, opset_imports=opset_imports)
    
    # 保存模型
    Path('models/onnx').mkdir(parents=True, exist_ok=True)
    onnx.save(model_audio, 'models/onnx/audio_svm.onnx')
    onnx.save(model_vision, 'models/onnx/vision_rf.onnx')
    
    print("✅ 创建正确构建的ONNX模型完成")
    print("   - 音频模型: 141维输入 -> 2维输出")
    print("   - 视觉模型: 21维输入 -> 2维输出")
    print("   - 权重已正确作为初始化器添加到图中")

def test_models():
    """测试模型加载和推理"""
    import onnxruntime as ort
    import numpy as np
    
    print("\n测试模型加载...")
    
    models = [
        ('models/onnx/audio_svm.onnx', 141),
        ('models/onnx/vision_rf.onnx', 21)
    ]
    
    for model_path, input_dim in models:
        try:
            session = ort.InferenceSession(model_path)
            print(f'✅ {model_path} 加载成功')
            
            # 测试推理
            input_name = session.get_inputs()[0].name
            dummy_input = np.random.randn(1, input_dim).astype(np.float32)
            result = session.run(None, {input_name: dummy_input})
            print(f'  推理成功: 输入 {dummy_input.shape} -> 输出 {result[0].shape}')
            
        except Exception as e:
            print(f'❌ {model_path} 失败: {e}')

if __name__ == "__main__":
    create_correct_onnx()
    test_models()
