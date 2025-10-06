import onnx
from onnx import helper, TensorProto
import numpy as np
from pathlib import Path

def create_opset18_model():
    """创建使用 opset 18 的兼容模型"""
    
    # 设置 opset 版本为 18 (更兼容)
    opset_imports = [helper.make_opsetid("", 18)]
    
    # 音频模型 - 使用更基础的运算
    input_dim_audio = 141
    X_audio = helper.make_tensor_value_info('three_audio_features', TensorProto.FLOAT, [None, input_dim_audio])
    Y_audio = helper.make_tensor_value_info('output_probability', TensorProto.FLOAT, [None, 2])
    
    # 使用 MatMul + Add 代替 Gemm (更兼容)
    W_audio = helper.make_tensor('W_audio', TensorProto.FLOAT, [input_dim_audio, 2], 
                                np.ones((input_dim_audio, 2), dtype=np.float32) * 0.01)
    B_audio = helper.make_tensor('B_audio', TensorProto.FLOAT, [1, 2], 
                                np.zeros((1, 2), dtype=np.float32))
    
    matmul_audio = helper.make_node('MatMul', ['three_audio_features', 'W_audio'], ['matmul_out'])
    add_audio = helper.make_node('Add', ['matmul_out', 'B_audio'], ['add_out'])
    softmax_audio = helper.make_node('Softmax', ['add_out'], ['output_probability'], axis=1)
    
    graph_audio = helper.make_graph([matmul_audio, add_audio, softmax_audio], 'simple_audio', [X_audio], [Y_audio])
    model_audio = helper.make_model(graph_audio, producer_name='simple-audio', 
                                   ir_version=7, opset_imports=opset_imports)
    
    # 视觉模型
    input_dim_vision = 21
    X_vision = helper.make_tensor_value_info('float_input', TensorProto.FLOAT, [None, input_dim_vision])
    Y_vision = helper.make_tensor_value_info('variable', TensorProto.FLOAT, [None, 2])
    
    W_vision = helper.make_tensor('W_vision', TensorProto.FLOAT, [input_dim_vision, 2], 
                                 np.ones((input_dim_vision, 2), dtype=np.float32) * 0.01)
    B_vision = helper.make_tensor('B_vision', TensorProto.FLOAT, [1, 2], 
                                 np.zeros((1, 2), dtype=np.float32))
    
    matmul_vision = helper.make_node('MatMul', ['float_input', 'W_vision'], ['matmul_vision_out'])
    add_vision = helper.make_node('Add', ['matmul_vision_out', 'B_vision'], ['add_vision_out'])
    softmax_vision = helper.make_node('Softmax', ['add_vision_out'], ['variable'], axis=1)
    
    graph_vision = helper.make_graph([matmul_vision, add_vision, softmax_vision], 'simple_vision', [X_vision], [Y_vision])
    model_vision = helper.make_model(graph_vision, producer_name='simple-vision', 
                                    ir_version=7, opset_imports=opset_imports)
    
    # 保存模型
    Path('models/onnx').mkdir(parents=True, exist_ok=True)
    onnx.save(model_audio, 'models/onnx/audio_svm.onnx')
    onnx.save(model_vision, 'models/onnx/vision_rf.onnx')
    
    print("✅ 创建 opset 18 兼容ONNX模型完成")
    print("   - 音频模型: 141维输入 -> 2维输出")
    print("   - 视觉模型: 21维输入 -> 2维输出") 
    print("   - IR版本: 7, Opset: 18 (最高兼容性)")

if __name__ == "__main__":
    create_opset18_model()
