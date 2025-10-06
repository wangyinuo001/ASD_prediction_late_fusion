"""
Utility: generate_dummy_inputs.py
用于生成虚拟音频、视频、面部图像输入，以便在无真实数据时测试多模态推理。
"""

import os
import numpy as np
import cv2
import wave
from pathlib import Path


def create_silent_wav(filename: Path, duration_s=1.0, sample_rate=16000):
    """生成空白音频（静音 WAV）"""
    num_samples = int(duration_s * sample_rate)
    data = np.zeros(num_samples, dtype=np.int16)
    with wave.open(str(filename), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        f.writeframes(data.tobytes())


def create_random_video(filename: Path, width=64, height=64, num_frames=10):
    """生成随机视频帧"""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(filename), fourcc, 5, (width, height))
    for _ in range(num_frames):
        frame = np.random.randint(0, 256, (height, width, 3), dtype=np.uint8)
        out.write(frame)
    out.release()


def create_random_image(filename: Path, width=64, height=64):
    """生成随机人脸图像"""
    img = np.random.randint(0, 256, (height, width, 3), dtype=np.uint8)
    cv2.imwrite(str(filename), img)


def generate_dummy_inputs(output_dir="data/demo_inputs", num_samples=3):
    """
    生成一组虚拟音频/视频/面部数据，用于测试 infer_multimodal。
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for i in range(1, num_samples + 1):
        audio_path = output_dir / f"sim_a{i}.wav"
        video_path = output_dir / f"sim_v{i}.mp4"
        face_path = output_dir / f"sim_face{i}.jpg"

        create_silent_wav(audio_path)
        create_random_video(video_path)
        create_random_image(face_path)

    print(f"已生成 {num_samples} 组虚拟输入文件于: {output_dir.resolve()}")
    for i in range(1, num_samples + 1):
        print(f"  sim_a{i}.wav, sim_v{i}.mp4, sim_face{i}.jpg")


if __name__ == "__main__":
    generate_dummy_inputs()
