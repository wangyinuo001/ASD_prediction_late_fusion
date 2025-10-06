import sys
from pathlib import Path

# 修复 autism_detector.py 中的 ONNX 导出问题
detector_file = Path("src/vision/autism_detector.py")

if detector_file.exists():
    content = detector_file.read_text(encoding='utf-8')
    
    # 替换有问题的选项
    old_code = "options = {id(model): {'probabilities': True}}"
    new_code = "options = {id(model): {'zipmap': False}}"
    
    if old_code in content:
        content = content.replace(old_code, new_code)
        detector_file.write_text(content, encoding='utf-8')
        print("✅ 已修复 autism_detector.py 中的 ONNX 选项")
    else:
        print("⚠️  未找到需要修复的代码，可能已修复或版本不同")
else:
    print("❌ 文件不存在:", detector_file)

print("修复完成")
