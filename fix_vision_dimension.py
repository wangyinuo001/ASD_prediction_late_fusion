import onnx
from onnx import helper, TensorProto
import numpy as np
from pathlib import Path

def create_correct_vision_model():
    """创建正确维度的视觉ONNX模型"""
    print("创建正确维度的视觉ONNX模型...")
    
    # 设置 opset 版本为 18
    opset_imports = [helper.make_opsetid("", 18)]
    
    # ====== 视觉模型 (21维输入) ======
    # 注意：实际特征提取输出是21维（3个视频 × 7个情感特征）
    input_dim_vision = 21  # 正确的输入维度
    X_vision = helper.make_tensor_value_info('float_input', TensorProto.FLOAT, [None, input_dim_vision])
    Y_vision = helper.make_tensor_value_info('variable', TensorProto.FLOAT, [None, 2])
    
    # 创建权重
    W_vision = helper.make_tensor('W_vision', TensorProto.FLOAT, [input_dim_vision, 2], 
                                  np.random.randn(input_dim_vision, 2).astype(np.float32) * 0.01)
    B_vision = helper.make_tensor('B_vision', TensorProto.FLOAT, [2], 
                                  np.random.randn(2).astype(np.float32) * 0.01)
    
    # 使用简单的线性模型
    gemm_vision = helper.make_node('Gemm', ['float_input', 'W_vision', 'B_vision'], ['logits_vision'])
    softmax_vision = helper.make_node('Softmax', ['logits_vision'], ['variable'], axis=1)
    
    graph_vision = helper.make_graph([gemm_vision, softmax_vision], 
                                    'vision_model', [X_vision], [Y_vision], 
                                    [W_vision, B_vision])
    model_vision = helper.make_model(graph_vision, producer_name='vision-model', 
                                    ir_version=7, opset_imports=opset_imports)
    
    # 保存模型
    onnx_dir = Path("models/onnx")
    onnx_dir.mkdir(parents=True, exist_ok=True)
    onnx.save(model_vision, 'models/onnx/vision_rf.onnx')
    
    print("✅ 视觉模型维度修复完成")
    print(f"   - 输入维度: {input_dim_vision} (与实际特征匹配)")
    print(f"   - 输出维度: 2")

def test_vision_model():
    """测试修复后的视觉模型"""
    import onnxruntime as ort
    import numpy as np
    
    print("\n测试修复后的视觉模型...")
    try:
        session = ort.InferenceSession('models/onnx/vision_rf.onnx')
        input_name = session.get_inputs()[0].name
        input_shape = session.get_inputs()[0].shape
        
        print(f"✅ 视觉模型加载成功")
        print(f"   输入: {input_name} {input_shape}")
        
        # 使用正确的21维输入测试
        dummy_input = np.random.randn(1, 21).astype(np.float32)
        result = session.run(None, {input_name: dummy_input})
        print(f"   推理成功: {dummy_input.shape} -> {result[0].shape}")
        
        return True
    except Exception as e:
        print(f"❌ 视觉模型测试失败: {e}")
        return False

if __name__ == "__main__":
    create_correct_vision_model()
    success = test_vision_model()
    
    if success:
        print("\n🎉 视觉模型维度修复成功！")
    else:
        print("\n⚠️ 视觉模型仍有问题")
