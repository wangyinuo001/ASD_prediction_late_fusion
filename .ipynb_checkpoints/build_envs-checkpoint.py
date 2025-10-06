#!/usr/bin/env python3
import os
import shutil
import subprocess
import sys
from pathlib import Path

# ====== 全局配置 ======
ROOT = Path("/root/autodl-tmp")
ENVS_ROOT = ROOT / "envs"
TMP_DIR = ROOT / "tmp"
PIP_CACHE = ROOT / "pip_cache"
PROJECT_DIR = Path("/root/autism-multimodal-fusion")
REQ_FILE = PROJECT_DIR / "requirements.txt"

# ====== 辅助函数 ======
def run(cmd, check=True):
    """运行 shell 命令（强制字符串化所有参数）"""
    cmd = list(map(str, cmd))
    print(f">>> Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=check)

def detect_gpu():
    """检测是否存在 GPU"""
    try:
        subprocess.run(["nvidia-smi"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        print("🧠 GPU detected: CUDA")
        return True
    except subprocess.CalledProcessError:
        print("⚙️  No GPU detected, running on CPU mode.")
        return False

def clean_old_envs():
    """清理旧虚拟环境"""
    print(f"🧹 Cleaning old envs under {ENVS_ROOT} ...")
    if ENVS_ROOT.exists():
        shutil.rmtree(ENVS_ROOT)
    ENVS_ROOT.mkdir(parents=True, exist_ok=True)

def print_disk_usage():
    """打印磁盘空间信息"""
    print("\n💾 Disk usage summary:")
    run(["df", "-h", "/"], check=False)

def create_venv(env_path):
    """创建虚拟环境"""
    print(f"\n📦 Creating virtual environment: {env_path}")
    run([sys.executable, "-m", "venv", env_path])

def prepare_requirements(req_path):
    """修复 keras / tensorflow 冲突并生成临时 requirements"""
    print("⚙️  Auto-adjust: Removing keras==2.11.0 (TensorFlow >=2.20 already includes keras).")

    fixed_lines = []
    with open(req_path, "r") as f:
        for line in f:
            if "keras" in line.lower():
                continue  # 删除 keras 行
            fixed_lines.append(line)
    tmp_req = TMP_DIR / "tmp_req_fusion.txt"
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    tmp_req.write_text("".join(fixed_lines))
    return tmp_req

def install_requirements(python_exe, req_file, torch_cmd):
    """在虚拟环境中安装依赖"""
    print("\n📦 Installing requirements (using Aliyun mirror)...")
    run([python_exe, "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"])
    run([python_exe, "-m", "pip", "install", "--prefer-binary", "-r", req_file])

    # GPU 相关 PyTorch
    if torch_cmd:
        print("\n⚙️  Installing PyTorch GPU version ...")
        run([python_exe, "-m", "pip", "install"] + torch_cmd)

def generate_dummy_data():
    """生成虚拟输入数据"""
    print("\n🧪 Generating dummy multimodal input samples ...")
    demo_dir = PROJECT_DIR / "data" / "demo_inputs"
    demo_dir.mkdir(parents=True, exist_ok=True)
    for i in range(3):
        (demo_dir / f"sim_a{i+1}.wav").write_bytes(b"RIFF....WAVEfmt ")
        (demo_dir / f"sim_v{i+1}.mp4").write_bytes(b"ftypisom....mdat")
    print(f"Generated {len(list(demo_dir.glob('*')))//2} dummy samples in {demo_dir}")

# ====== 主逻辑 ======
def main():
    print_disk_usage()
    clean_old_envs()

    gpu_available = detect_gpu()
    env_path = ENVS_ROOT / "fusion"
    create_venv(env_path)
    python_exe = env_path / "bin" / "python"

    # 修正 requirements
    fixed_req = prepare_requirements(REQ_FILE)

    # PyTorch 安装命令
    torch_cmd = []
    if gpu_available:
        torch_cmd = [
            "torch==2.3.1",
            "torchvision==0.18.1",
            "torchaudio==2.3.1",
            "--index-url", "https://download.pytorch.org/whl/cu121"
        ]
    else:
        torch_cmd = [
            "torch==2.3.1",
            "torchvision==0.18.1",
            "torchaudio==2.3.1",
            "--index-url", "https://download.pytorch.org/whl/cpu"
        ]

    install_requirements(python_exe, fixed_req, torch_cmd)
    generate_dummy_data()
    print(f"\nAll envs processed. Envs root: {ENVS_ROOT}\nPIP cache: {PIP_CACHE}\nTMP dir: {TMP_DIR}")

if __name__ == "__main__":
    main()
