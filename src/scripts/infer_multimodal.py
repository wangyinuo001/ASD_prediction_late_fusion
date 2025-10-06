from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fusion.late_fusion import LateFusion
DEFAULT_CONFIG = PROJECT_ROOT / "src" / "configs" / "default.yaml"


def _resolve_path(path_like: Optional[str]) -> Optional[Path]:
    if not path_like:
        return None
    path = Path(path_like)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def _first_existing(paths: Iterable[Optional[str]]) -> Optional[Path]:
    for candidate in paths:
        resolved = _resolve_path(candidate)
        if resolved and resolved.exists():
            return resolved
    return None


def _collect_from_dir(
    directory: Optional[str], patterns: Sequence[str], limit: Optional[int] = None
) -> List[Path]:
    if not directory:
        return []
    dir_path = _resolve_path(directory)
    if dir_path is None or not dir_path.is_dir():
        raise FileNotFoundError(f"目录不存在: {directory}")
    collected: List[Path] = []
    for pattern in patterns:
        collected.extend(sorted(dir_path.glob(pattern)))
    collected = sorted(collected)
    if limit is not None:
        collected = collected[:limit]
    return collected


def _ensure_count(items: Sequence[Path], expected: int, label: str) -> List[Path]:
    if len(items) < expected:
        raise ValueError(
            f"{label} 需要 {expected} 个文件，当前仅找到 {len(items)} 个: {items}"
        )
    if len(items) > expected:
        print(
            f"⚠️ 提供的 {label} 超过 {expected} 个，仅取前 {expected} 个。",
            file=sys.stderr,
        )
        items = items[:expected]
    return list(items)


def _load_config(path: Optional[str]) -> dict:
    cfg_path = _resolve_path(path) if path else DEFAULT_CONFIG
    if cfg_path is None or not cfg_path.exists():
        return {}
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _default_model_paths(config: dict) -> dict:
    audio_cfg = config.get("audio", {}) if isinstance(config, dict) else {}
    face_cfg = config.get("face", {}) if isinstance(config, dict) else {}
    emotion_cfg = config.get("emotion", {}) if isinstance(config, dict) else {}

    audio_model = _first_existing(
        [
            audio_cfg.get("model_path"),
            "models/audio/svm_model_params.pkl",
            "models/audio/autism_model.pkl",
        ]
    )
    audio_scaler = _first_existing(
        [
            audio_cfg.get("scaler_path"),
            "models/audio/scaler_params.pkl",
            "models/audio/scaler.pkl",
        ]
    )
    audio_onnx = _first_existing(
        [
            audio_cfg.get("onnx_path"),
            "models/onnx/audio_svm.onnx",
        ]
    )

    video_model = _first_existing(
        [
            emotion_cfg.get("onnx_path"),
            "models/onnx/vision_rf.onnx",
        ]
    )

    face_model = _first_existing(
        [
            face_cfg.get("onnx_path"),
            "models/onnx/face_xception.onnx",
        ]
    )

    return {
        "audio_model": audio_model,
        "audio_scaler": audio_scaler,
        "audio_onnx": audio_onnx,
        "video_model": video_model,
        "face_model": face_model,
    }


def _normalize_paths(inputs: Optional[Iterable[str]]) -> List[Path]:
    paths: List[Path] = []
    if not inputs:
        return paths
    for item in inputs:
        resolved = _resolve_path(item)
        if resolved is None or not resolved.exists():
            raise FileNotFoundError(f"文件不存在: {item}")
        paths.append(resolved)
    return paths


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="三模态自闭症检测推理脚本")
    parser.add_argument(
        "--audio",
        dest="audio",
        action="append",
        help="音频文件路径，需提供3个，可重复传入该参数。",
    )
    parser.add_argument(
        "--audio-dir",
        dest="audio_dir",
        help="包含音频文件的目录，将自动按字典序选取前3个 .wav 文件。",
    )
    parser.add_argument(
        "--video",
        dest="video",
        action="append",
        help="视频文件路径，需提供3个，可重复传入该参数。",
    )
    parser.add_argument(
        "--video-dir",
        dest="video_dir",
        help="包含视频文件的目录，将自动按字典序选取前3个视频文件。",
    )
    parser.add_argument(
        "--face", dest="face", action="append", help="面部图像路径，可提供多个。"
    )
    parser.add_argument(
        "--face-dir", dest="face_dir", help="包含面部图像的目录，将抓取常见图像格式。"
    )
    parser.add_argument("--config", dest="config", help="自定义配置文件路径 (YAML)。")
    parser.add_argument(
        "--output", dest="output", help="将推理结果保存到指定 JSON 文件。"
    )
    parser.add_argument(
        "--weights",
        dest="weights",
        nargs=3,
        metavar=("AUDIO", "VIDEO", "FACE"),
        type=float,
        help="自定义融合权重，顺序对应音频/视频/面部。",
    )
    parser.add_argument(
        "--verbose", dest="verbose", action="store_true", help="打印加载的模型路径。"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()

    config = _load_config(args.config)
    model_paths = _default_model_paths(config)

    weights = None
    if args.weights:
        audio_w, video_w, face_w = args.weights
        weights = {"audio": audio_w, "video": video_w, "face": face_w}

    audio_paths = _normalize_paths(args.audio)
    if args.audio_dir and len(audio_paths) < 3:
        audio_paths.extend(
            _collect_from_dir(
                args.audio_dir, ["*.wav", "*.mp3"], limit=3 - len(audio_paths)
            )
        )
    audio_paths = _ensure_count(audio_paths, 3, "音频文件")

    video_paths = _normalize_paths(args.video)
    if args.video_dir and len(video_paths) < 3:
        video_paths.extend(
            _collect_from_dir(
                args.video_dir, ["*.mp4", "*.avi", "*.mov"], limit=3 - len(video_paths)
            )
        )
    video_paths = _ensure_count(video_paths, 3, "视频文件")

    face_paths = _normalize_paths(args.face)
    if args.face_dir:
        face_paths.extend(
            _collect_from_dir(args.face_dir, ["*.jpg", "*.jpeg", "*.png"], limit=None)
        )
    face_paths = list(dict.fromkeys(face_paths))

    if args.verbose:
        print("=== 模型与资源路径 ===")
        for key, value in model_paths.items():
            print(f"{key}: {value if value else '未找到，将尝试回退'}")
        print("========================")

    fusion = LateFusion(
        audio_model_path=(
            str(model_paths["audio_model"]) if model_paths["audio_model"] else None
        ),
        audio_scaler_path=(
            str(model_paths["audio_scaler"]) if model_paths["audio_scaler"] else None
        ),
        video_model_path=(
            str(model_paths["video_model"]) if model_paths["video_model"] else None
        ),
        face_model_path=(
            str(model_paths["face_model"]) if model_paths["face_model"] else None
        ),
        weights=weights,
    )

    audio_onnx = model_paths.get("audio_onnx")
    if audio_onnx:
        try:
            fusion.audio_model.load_onnx_model(str(audio_onnx))
        except Exception as exc:
            print(f"⚠️ 音频ONNX加载失败，将回退到传统模型: {exc}")

    result = fusion.predict(
        [str(p) for p in audio_paths],
        [str(p) for p in video_paths],
        [str(p) for p in face_paths] if face_paths else None,
    )

    if args.output:
        output_path = _resolve_path(args.output)
        if output_path is None:
            raise FileNotFoundError(f"无法解析输出路径: {args.output}")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"✅ 推理结果已保存至: {output_path}")

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("用户中断。")
        sys.exit(130)
    except Exception as exc:
        print(f"❌ 运行失败: {exc}", file=sys.stderr)
        sys.exit(1)
