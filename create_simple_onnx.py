import onnx
from onnx import helper, TensorProto
import numpy as np
from pathlib import Path

def create_simple_model():
    """创建最简单的兼容模型"""
    
    # 音频模型 - 最简单的线性模型
    input_dim_audio = 141
    X_audio = helper.make_tensor_value_info('three_audio_features', TensorProto.FLOAT, [None, input_dim_audio])
    Y_audio = helper.make_tensor_value_info('output_probability', TensorProto.FLOAT, [None, 2])
    
    # 使用简单的 Gemm + Softmax
    W_audio = helper.make_tensor('W_audio', TensorProto.FLOAT, [input_dim_audio, 2], 
                                np.ones((input_dim_audio, 2), dtype=np.float32))
    B_audio = helper.make_tensor('B_audio', TensorProto.FLOAT, [2], 
                                np.zeros(2, dtype=np.float32))
    gemm_audio = helper.make_node('Gemm', ['three_audio_features', 'W_audio', 'B_audio'], ['logits_audio'])
    softmax_audio = helper.make_node('Softmax', ['logits_audio'], ['output_probability'], axis=1)
    
    graph_audio = helper.make_graph([gemm_audio, softmax_audio], 'simple_audio', [X_audio], [Y_audio])
    model_audio = helper.make_model(graph_audio, producer_name='simple-audio', ir_version=8)
    
    # 视觉模型
    input_dim_vision = 21
    X_vision = helper.make_tensor_value_info('float_input', TensorProto.FLOAT, [None, input_dim_vision])
    Y_vision = helper.make_tensor_value_info('variable', TensorProto.FLOAT, [None, 2])
    
    W_vision = helper.make_tensor('W_vision', TensorProto.FLOAT, [input_dim_vision, 2], 
                                 np.ones((input_dim_vision, 2), dtype=np.float32))
    B_vision = helper.make_tensor('B_vision', TensorProto.FLOAT, [2], 
                                 np.zeros(2, dtype=np.float32))
    gemm_vision = helper.make_node('Gemm', ['float_input', 'W_vision', 'B_vision'], ['logits_vision'])
    softmax_vision = helper.make_node('Softmax', ['logits_vision'], ['variable'], axis=1)
    
    graph_vision = helper.make_graph([gemm_vision, softmax_vision], 'simple_vision', [X_vision], [Y_vision])
    model_vision = helper.make_model(graph_vision, producer_name='simple-vision', ir_version=8)
    
    # 保存模型
    Path('models/onnx').mkdir(parents=True, exist_ok=True)
    onnx.save(model_audio, 'models/onnx/audio_svm.onnx')
    onnx.save(model_vision, 'models/onnx/vision_rf.onnx')
    
    print("✅ 创建最简单的兼容ONNX模型完成")
    print("   - 音频模型: 141维输入 -> 2维输出")
    print("   - 视觉模型: 21维输入 -> 2维输出")
    print("   - IR版本: 8 (最高兼容性)")

if __name__ == "__main__":
    create_simple_model()
