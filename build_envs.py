#!/usr/bin/env python3
import argparse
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
REQ_DIR = PROJECT_DIR / "requirements"
REQ_FILE = PROJECT_DIR / "requirements.txt"

ENV_MATRIX = {
    "audio_env": REQ_DIR / "audio.txt",
    "visual_env": REQ_DIR / "visual.txt",
    "fusion_env": REQ_DIR / "fusion.txt",
}

ENV_ALIASES = {
    "audio": "audio_env",
    "visual": "visual_env",
    "fusion": "fusion_env",
}

BOOTSTRAP_PYTHON: Path | None = None


# ====== 辅助函数 ======
def run(cmd, check=True):
    """运行 shell 命令（强制字符串化所有参数）"""
    cmd = list(map(str, cmd))
    print(f">>> Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=check)


def select_bootstrap_python(force: bool = False) -> Path:
    global BOOTSTRAP_PYTHON
    if BOOTSTRAP_PYTHON is not None and not force and BOOTSTRAP_PYTHON.exists():
        return BOOTSTRAP_PYTHON

    candidates: list[Path] = []

    try:
        candidates.append(Path(sys.executable).resolve())
    except Exception:
        pass

    env_orig = os.environ.get("PYTHON_ORIG_EXECUTABLE")
    if env_orig:
        candidates.append(Path(env_orig).resolve())

    for name in ("python3", "python"):
        path_str = shutil.which(name)
        if path_str:
            candidates.append(Path(path_str).resolve())

    for candidate in candidates:
        if candidate and candidate.exists() and ENVS_ROOT not in candidate.parents:
            BOOTSTRAP_PYTHON = candidate
            return candidate

    for candidate in candidates:
        if candidate and candidate.exists():
            BOOTSTRAP_PYTHON = candidate
            return candidate

    raise RuntimeError("未能找到可用的 Python 解释器，请在系统环境中运行该脚本。")


def detect_gpu():
    """检测是否存在 GPU"""
    try:
        subprocess.run(
            ["nvidia-smi"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        print("🧠 GPU detected: CUDA")
        return True
    except subprocess.CalledProcessError:
        print("⚙️  No GPU detected, running on CPU mode.")
        return False


def clean_old_envs(clear_cache: bool = False):
    """清理旧虚拟环境及可选的缓存目录"""
    print(f"🧹 Cleaning old envs under {ENVS_ROOT} ...")
    if ENVS_ROOT.exists():
        shutil.rmtree(ENVS_ROOT)
    ENVS_ROOT.mkdir(parents=True, exist_ok=True)

    if clear_cache:
        for path, label in ((PIP_CACHE, "pip cache"), (TMP_DIR, "temp directory")):
            if path.exists():
                print(f"🗑️  Removing {label}: {path}")
                shutil.rmtree(path)


def ensure_support_dirs():
    for path in (ENVS_ROOT, TMP_DIR, PIP_CACHE):
        path.mkdir(parents=True, exist_ok=True)


def print_disk_usage():
    """打印磁盘空间信息"""
    print("\n💾 Disk usage summary:")
    run(["df", "-h", "/"], check=False)


def create_venv(env_path):
    """创建虚拟环境"""
    print(f"\n📦 Creating virtual environment: {env_path}")
    python_cmd = select_bootstrap_python()
    if not python_cmd.exists():
        python_cmd = select_bootstrap_python(force=True)
    run([python_cmd, "-m", "venv", env_path])


def prepare_requirements(req_path):
    """修复 keras / tensorflow 冲突并生成临时 requirements"""
    if not req_path.exists():
        raise FileNotFoundError(f"缺少 requirements 文件: {req_path}")

    print(f"⚙️  Using requirements file: {req_path}")
    fixed_lines = []
    with open(req_path, "r") as f:
        for line in f:
            if "keras" in line.lower():
                continue  # 删除 keras 行，避免 TF 安装冲突
            fixed_lines.append(line)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    tmp_req = TMP_DIR / f"tmp_req_{req_path.stem}.txt"
    tmp_req.write_text("".join(fixed_lines))
    return tmp_req


def install_requirements(python_exe, req_file, torch_cmd):
    """在虚拟环境中安装依赖"""
    print("\n📦 Installing requirements...")
    run([python_exe, "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"])
    run(
        [
            python_exe,
            "-m",
            "pip",
            "install",
            "--prefer-binary",
            "--no-build-isolation",
            "-r",
            req_file,
        ]
    )

    # GPU 相关 PyTorch
    if torch_cmd:
        print("\n⚙️  Installing PyTorch ...")
        run([python_exe, "-m", "pip", "install"] + torch_cmd)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build multi-environment setup for autism multimodal fusion project."
    )
    parser.add_argument(
        "--env",
        action="append",
        dest="envs",
        choices=list(ENV_MATRIX.keys()) + list(ENV_ALIASES.keys()) + ["all"],
        help="Specify which environments to (re)build. Repeatable. Default: all environments.",
    )
    parser.add_argument(
        "--no-reset",
        action="store_false",
        dest="reset",
        help="Do not delete existing environments before installation.",
    )
    parser.add_argument(
        "--clear-cache",
        action="store_true",
        help="Remove pip cache and temporary requirement directory before installation.",
    )
    parser.set_defaults(reset=True)
    return parser.parse_args()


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
    args = parse_args()

    print_disk_usage()
    if args.reset:
        clean_old_envs(clear_cache=args.clear_cache)
    else:
        ensure_support_dirs()

    gpu_available = detect_gpu()
    torch_cmd_gpu = (
        [
            "torch==2.3.1",
            "torchvision==0.18.1",
            "torchaudio==2.3.1",
            "--index-url",
            "https://download.pytorch.org/whl/cu121",
        ]
        if gpu_available
        else [
            "torch==2.3.1",
            "torchvision==0.18.1",
            "torchaudio==2.3.1",
            "--index-url",
            "https://download.pytorch.org/whl/cpu",
        ]
    )

    requested_envs = []
    if not args.envs or "all" in args.envs:
        requested_envs = list(ENV_MATRIX.keys())
    else:
        for token in args.envs:
            if token in ENV_MATRIX:
                requested_envs.append(token)
            elif token in ENV_ALIASES:
                requested_envs.append(ENV_ALIASES[token])
        requested_envs = list(dict.fromkeys(requested_envs))  # 去重保持顺序

    if not requested_envs:
        print("⚠️ 未指定有效的环境名称，退出。")
        return

    for env_name in requested_envs:
        req_path = ENV_MATRIX[env_name]
        env_path = ENVS_ROOT / env_name
        if args.reset and env_path.exists():
            print(f"🗑️  Removing existing env: {env_path}")
            shutil.rmtree(env_path)

        create_venv(env_path)
        python_exe = env_path / "bin" / "python"
        req_src = req_path if req_path.exists() else REQ_FILE
        fixed_req = prepare_requirements(req_src)

        torch_cmd = torch_cmd_gpu if env_name == "visual_env" else []
        install_requirements(python_exe, fixed_req, torch_cmd)

    generate_dummy_data()
    print(
        f"\nAll envs processed. Envs root: {ENVS_ROOT}\nPIP cache: {PIP_CACHE}\nTMP dir: {TMP_DIR}"
    )


if __name__ == "__main__":
    main()
