"""
Inference helper — морин хуур target extraction (BS-RoFormer 2-stem).

Хэрэглэх жишээ:
    # Нэг файлд
    python inference_morin_khuur.py \\
        --checkpoint results/best.ckpt \\
        --config training/config_bs_roformer_morin_khuur.yaml \\
        --input my_song.wav \\
        --output_dir outputs/

    # Folder бүхэлд
    python inference_morin_khuur.py \\
        --checkpoint results/best.ckpt \\
        --config training/config_bs_roformer_morin_khuur.yaml \\
        --input_dir my_recordings/ \\
        --output_dir outputs/

Output (folder тус бүрд):
    outputs/<song_name>/
        ├── morin_khuur.wav      # extracted target
        └── accompaniment.wav    # mixture - morin_khuur

Гол fix-уудтай:
- Зөвхөн audio файлуудыг (.wav, .mp3, .flac, .m4a, .ogg) processна
- YAML loader нь !!python/tuple-ыг handle хийнэ (BS-RoFormer-н беартype-д тохирно)
- list → tuple cast хийнэ (freqs_per_bands, multi_stft window sizes)
- Chunk-based OLA (overlap-and-add) — урт файл-ийг VRAM-аас гадуур process хийнэ
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
import yaml

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Audio extension-ууд — бусдыг skip хийнэ
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac", ".opus", ".wma"}


def safe_yaml_load(config_path: Path) -> dict:
    """!!python/tuple tag-ийг list-руу конвертлоод yaml.safe_load."""
    text = config_path.read_text(encoding="utf-8")
    # Tuple tag-ыг хасах (yaml.safe_load дэмждэггүй)
    text = text.replace("!!python/tuple", "")
    return yaml.safe_load(text)


def list_to_tuple_fields(cfg: dict) -> dict:
    """BS-RoFormer-н beartype-д шаардлагатай tuple field-уудыг list → tuple конвертна.

    BS-RoFormer-ийн __init__ нь beartype hint-аар Tuple[int, ...] хүлээдэг —
    yaml-аас list-аар уншигдсан байвал error буцаана. Энэ функц шууд бэлдэнэ.
    """
    model_cfg = dict(cfg.get("model", {}))
    for key in ("freqs_per_bands", "multi_stft_resolutions_window_sizes"):
        if key in model_cfg and isinstance(model_cfg[key], list):
            model_cfg[key] = tuple(model_cfg[key])
    cfg["model"] = model_cfg
    return cfg


def load_audio(path: Path, target_sr: int = 44100) -> tuple[torch.Tensor, int]:
    """Audio файлыг (2, T) stereo tensor болгож ачаална."""
    audio, src_sr = sf.read(str(path), dtype="float32", always_2d=True)
    audio = torch.from_numpy(audio.T)  # (C, T)

    # Resample
    if src_sr != target_sr:
        audio = torchaudio.functional.resample(audio, src_sr, target_sr)

    # Mono → stereo (channel duplicate)
    if audio.shape[0] == 1:
        audio = audio.repeat(2, 1)
    elif audio.shape[0] > 2:
        audio = audio[:2]  # 2-аас илүү бол эхний 2 сувгийг авна

    return audio, target_sr


def build_model(cfg: dict, checkpoint_path: Path, device: str = "cuda"):
    """BS-RoFormer моделыг config + checkpoint-аас build хийгээд буцаана."""
    here = Path(__file__).resolve().parent
    zfturbo_candidates = [
        here.parent / "training" / "zfturbo",   # Local D:\Hiceel\Diplom\
        here.parent / "zfturbo",                 # Colab /content/work/
        Path("/content/work/zfturbo"),
        Path("/content/zfturbo"),
        here / "zfturbo",
    ]
    zfturbo_dir = None
    for p in zfturbo_candidates:
        if (p / "models" / "bs_roformer" / "bs_roformer.py").exists():
            zfturbo_dir = p
            break
    if zfturbo_dir is None:
        tried = "\n    ".join(str(p) for p in zfturbo_candidates)
        raise RuntimeError(f"ZFTurbo олдсонгүй. Хайсан замууд:\n    {tried}")
    print(f"  ZFTurbo: {zfturbo_dir}")
    sys.path.insert(0, str(zfturbo_dir))
    from models.bs_roformer.bs_roformer import BSRoformer

    cfg = list_to_tuple_fields(cfg)

    # Model instance
    model_cfg = dict(cfg["model"])
    # Filter out non-init kwargs
    model = BSRoformer(**model_cfg)

    # Load checkpoint
    print(f"Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict):
        if "model_state_dict" in ckpt:
            state = ckpt["model_state_dict"]
        elif "state_dict" in ckpt:
            state = ckpt["state_dict"]
        elif "state" in ckpt:
            state = ckpt["state"]
        else:
            state = ckpt
    else:
        state = ckpt

    # Strip "module." prefix хэрэв DDP-аас бичсэн бол
    state = {k.replace("module.", ""): v for k, v in state.items()}

    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        warnings.warn(f"Missing keys ({len(missing)}): {missing[:3]}...")
    if unexpected:
        warnings.warn(f"Unexpected keys ({len(unexpected)}): {unexpected[:3]}...")

    model = model.to(device).eval()
    return model


@torch.no_grad()
def separate_chunked(model, audio: torch.Tensor, sr: int, chunk_size: int,
                     overlap: float = 0.5, device: str = "cuda",
                     batch_size: int = 4) -> torch.Tensor:
    """Chunk-based OLA inference. Урт audio-г жижиг chunk-уудаар process хийнэ.

    Args:
        audio: (2, T) tensor
        chunk_size: samples per chunk (config-ээс)
        overlap: 0-1, chunk-уудын overlap fraction
        batch_size: parallel chunks per forward pass

    Returns:
        target: (2, T) tensor — морин хуурын stem
    """
    audio = audio.to(device)
    T = audio.shape[-1]

    hop = int(chunk_size * (1 - overlap))
    if hop <= 0:
        hop = chunk_size

    # Pad-аар бүх chunk full size-тай байлгана
    pad = (chunk_size - (T % hop)) % hop if T % hop != 0 else 0
    if pad > 0:
        audio_padded = F.pad(audio, (0, pad))
    else:
        audio_padded = audio

    n_chunks = (audio_padded.shape[-1] - chunk_size) // hop + 1

    output = torch.zeros_like(audio_padded)
    weights = torch.zeros(audio_padded.shape[-1], device=device)

    # Triangular window for OLA
    window = torch.hann_window(chunk_size, device=device)

    # Batch chunks
    starts = [i * hop for i in range(n_chunks)]
    for batch_start in range(0, n_chunks, batch_size):
        batch_indices = starts[batch_start:batch_start + batch_size]
        chunks = torch.stack([audio_padded[:, s:s + chunk_size] for s in batch_indices])
        # (B, 2, chunk_size)
        pred = model(chunks)
        # BS-RoFormer output: (B, num_stems, 2, chunk_size). num_stems=1 (target only)
        if pred.dim() == 4:
            pred = pred[:, 0]  # (B, 2, chunk_size)

        for i, s in enumerate(batch_indices):
            output[:, s:s + chunk_size] += pred[i] * window
            weights[s:s + chunk_size] += window

    # Normalize by weights
    weights = weights.clamp(min=1e-8)
    output = output / weights

    # Crop padding
    return output[:, :T].cpu()


def collect_audio_files(input_path: Path) -> list[Path]:
    """Audio файлуудыг шүүнэ. Folder бол recursive scan."""
    if input_path.is_file():
        if input_path.suffix.lower() in AUDIO_EXTS:
            return [input_path]
        else:
            print(f"⚠ Skip (not audio): {input_path}")
            return []

    files = []
    for ext in AUDIO_EXTS:
        files.extend(input_path.rglob(f"*{ext}"))
        files.extend(input_path.rglob(f"*{ext.upper()}"))
    # Dedupe + sort
    return sorted(set(files))


def main():
    parser = argparse.ArgumentParser(description="BS-RoFormer 2-stem morin_khuur inference")
    parser.add_argument("--checkpoint", required=True, help=".ckpt файл")
    parser.add_argument("--config", required=True, help="config_bs_roformer_morin_khuur.yaml")
    parser.add_argument("--input", default=None, help="Нэг audio файл")
    parser.add_argument("--input_dir", default=None, help="Folder (recursive scan)")
    parser.add_argument("--output_dir", required=True, help="Output folder")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--batch_size", type=int, default=4)
    args = parser.parse_args()

    if args.input is None and args.input_dir is None:
        print("❌ --input эсвэл --input_dir-ийг заавал зааж өгнө")
        sys.exit(1)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load config
    cfg = safe_yaml_load(Path(args.config))
    sr = int(cfg["audio"]["sample_rate"])
    chunk_size = int(cfg["audio"]["chunk_size"])

    # Build model
    model = build_model(cfg, Path(args.checkpoint), device=device)
    print(f"Model ready on {device}, chunk_size={chunk_size}")

    # Collect files
    input_path = Path(args.input or args.input_dir)
    audio_files = collect_audio_files(input_path)
    if not audio_files:
        print("❌ Audio файл олдсонгүй")
        sys.exit(1)
    print(f"\nFound {len(audio_files)} audio file(s)")

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    for i, f in enumerate(audio_files, 1):
        print(f"\n[{i}/{len(audio_files)}] {f.name}")
        t0 = time.time()
        try:
            audio, _ = load_audio(f, target_sr=sr)
            dur = audio.shape[-1] / sr
            print(f"  Duration: {dur:.1f}s")

            target = separate_chunked(model, audio, sr, chunk_size,
                                       overlap=args.overlap, device=device,
                                       batch_size=args.batch_size)
            accompaniment = audio - target

            # Save
            out_dir = out_root / f.stem
            out_dir.mkdir(exist_ok=True)
            sf.write(str(out_dir / "morin_khuur.wav"), target.T.numpy(), sr, subtype="PCM_16")
            sf.write(str(out_dir / "accompaniment.wav"), accompaniment.T.numpy(), sr, subtype="PCM_16")
            print(f"  ✓ Done in {time.time()-t0:.1f}s → {out_dir}")
        except Exception as e:
            print(f"  ! Error: {e}")
            import traceback
            traceback.print_exc()

    print(f"\n✓ Бүх файл боловсруулсан. Output: {out_root}")


if __name__ == "__main__":
    main()
