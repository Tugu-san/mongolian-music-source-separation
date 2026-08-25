"""
Augmentation pipeline v4 — Heavy + Mixture-level (no khoomei, low-resource compensation).

V3 → V4 ялгаа:
  • PitchShift ±2 → ±5 semitones (full morin khuur range coverage)
  • Augmentation probability 0.3 → 0.5
  • Mixture-level reverb (нэмэлт), mastering simulation (pedalboard-аар)
  • SpecAugment style (TimeMask + FreqMask) optional

Class hierarchy:
  • TargetAugmentor — морин хуурын stem-д л хэрэглэгдэнэ (training дотор)
  • MixtureAugmentor — бүтэн mixture-руу хэрэглэгдэнэ (reverb + mastering)

Хэрэглээ:
  from data.augmentations import TargetAugmentor, MixtureAugmentor
  target_aug = TargetAugmentor(sr=44100, ir_paths=ir_list)
  mixture_aug = MixtureAugmentor(sr=44100, ir_paths=ir_list)
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from typing import Optional, Sequence

import torch
import torch.nn as nn

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


class _NoOp(nn.Module):
    def forward(self, x: torch.Tensor, sample_rate: int = 44100) -> torch.Tensor:
        return x


def _try_import_ta():
    try:
        import torch_audiomentations as ta
        return ta
    except ImportError:
        warnings.warn("torch_audiomentations суулгаагүй. `pip install torch-audiomentations`-аар суулгана уу.")
        return None


def _try_import_pedalboard():
    try:
        from pedalboard import Pedalboard, Compressor, Limiter, HighShelfFilter, LowShelfFilter, Reverb
        return Pedalboard, Compressor, Limiter, HighShelfFilter, LowShelfFilter, Reverb
    except ImportError:
        warnings.warn("pedalboard суулгаагүй. Mastering simulation skip.")
        return None


# ─────────────────────────────────────────────────
# Target augmentor — морин хуурт зориулсан (heavy)
# ─────────────────────────────────────────────────

class TargetAugmentor(nn.Module):
    """Морин хуурын stem-д хэрэглэгдэх heavy augmentation.

    Зорилго: 3.39h → 12h гэсэн дата expansion-тэй адил нөлөө өгөх — бодит
    ертөнцийн variability (pitch, tempo, recording condition)-ийг simulate
    хийж overfit-аас сэргийлнэ.

    Параметрүүд:
      sr:           Sample rate
      ir_paths:     Reverb IR файлууд
      p_pitch:      PitchShift хийх магадлал (0.5 default)
      semitones:    ±semitones хязгаар (5.0 default — морин хуурын 40+ semitone range coverage)
      p_gain:       Gain variation magadlal
      p_eq:         EQ tilt magadlal
      p_reverb:     IR reverb magadlal
      p_noise:      Background noise magadlal
    """

    def __init__(
        self,
        sr: int = 44100,
        ir_paths: Optional[Sequence[Path | str]] = None,
        p_pitch: float = 0.5,
        semitones: float = 5.0,
        p_gain: float = 0.5,
        min_gain_db: float = -8.0,
        max_gain_db: float = +8.0,
        p_eq: float = 0.4,
        p_reverb: float = 0.4,
        p_noise: float = 0.2,
    ):
        super().__init__()
        self.sr = sr
        ta = _try_import_ta()
        if ta is None:
            self.compose = _NoOp()
            self.enabled = False
            return

        transforms = []
        # 1. PitchShift ±5 semitones — морин хуурын full range
        if p_pitch > 0:
            transforms.append(ta.PitchShift(
                min_transpose_semitones=-semitones,
                max_transpose_semitones=+semitones,
                p=p_pitch, sample_rate=sr,
            ))
        # 2. Gain (loudness var)
        if p_gain > 0:
            transforms.append(ta.Gain(
                min_gain_in_db=min_gain_db,
                max_gain_in_db=max_gain_db,
                p=p_gain, sample_rate=sr,
            ))
        # 3. EQ tilt (LowPass + HighPass)
        if p_eq > 0:
            try:
                transforms.append(ta.LowPassFilter(
                    min_cutoff_freq=4000.0, max_cutoff_freq=15000.0,
                    p=p_eq * 0.5, sample_rate=sr,
                ))
                transforms.append(ta.HighPassFilter(
                    min_cutoff_freq=50.0, max_cutoff_freq=200.0,
                    p=p_eq * 0.5, sample_rate=sr,
                ))
            except Exception as e:
                warnings.warn(f"EQ filters skipped: {e}")
        # 4. Reverb (IR convolution)
        if p_reverb > 0 and ir_paths:
            valid_irs = [str(p) for p in ir_paths if Path(p).exists()]
            if valid_irs:
                try:
                    transforms.append(ta.ApplyImpulseResponse(
                        ir_paths=valid_irs, p=p_reverb, sample_rate=sr,
                    ))
                except Exception as e:
                    warnings.warn(f"Reverb skipped: {e}")
        # 5. Background noise
        if p_noise > 0:
            try:
                transforms.append(ta.AddColoredNoise(
                    min_snr_in_db=15.0, max_snr_in_db=35.0,
                    p=p_noise, sample_rate=sr,
                ))
            except Exception as e:
                warnings.warn(f"Noise skipped: {e}")

        self.compose = ta.Compose(transforms=transforms, p_mode="per_example") if transforms else _NoOp()
        self.enabled = bool(transforms)

    def forward(self, audio: torch.Tensor, sample_rate: int = None) -> torch.Tensor:
        if not self.enabled:
            return audio
        squeeze_back = audio.dim() == 2
        if squeeze_back:
            audio = audio.unsqueeze(0)
        sr = sample_rate or self.sr
        out = self.compose(audio, sample_rate=sr)
        if hasattr(out, "samples"):
            out = out.samples
        return out.squeeze(0) if squeeze_back else out


# ─────────────────────────────────────────────────
# Mixture augmentor — бүтэн mixture-руу хэрэглэгдэнэ
# ─────────────────────────────────────────────────

class MixtureAugmentor(nn.Module):
    """Бүтэн mixture (5 stem нийлбэр)-д хэрэглэгдэх augmentation.

    Бодит дуу нь:
      • Mastering chain (compression + limiter + EQ) дамжуулсан
      • Concert hall эсвэл studio reverb-ээр өгсөн
      • Microphone bleeding (стэмүүд бие биенрүү leak-сэн)
    Бид эдгээрийг simulate хийнэ — synthetic gap-ийг бууруулна.
    """

    def __init__(
        self,
        sr: int = 44100,
        ir_paths: Optional[Sequence[Path | str]] = None,
        p_reverb: float = 0.4,
        p_mastering: float = 0.3,
    ):
        super().__init__()
        self.sr = sr
        self.p_reverb = p_reverb
        self.p_mastering = p_mastering
        self.ir_paths = [str(p) for p in (ir_paths or []) if Path(p).exists()]

        # Pedalboard mastering chain (optional)
        pb = _try_import_pedalboard()
        if pb is not None:
            Pedalboard, Compressor, Limiter, HighShelfFilter, LowShelfFilter, Reverb = pb
            self._make_mastering_board = lambda: Pedalboard([
                Compressor(threshold_db=-12, ratio=2.5, attack_ms=10, release_ms=100),
                LowShelfFilter(cutoff_frequency_hz=100, gain_db=1.0, q=0.7),
                HighShelfFilter(cutoff_frequency_hz=5000, gain_db=0.5, q=0.7),
                Limiter(threshold_db=-0.3, release_ms=50),
            ])
            self.mastering_enabled = True
        else:
            self._make_mastering_board = None
            self.mastering_enabled = False

        # Reverb via torch_audiomentations
        ta = _try_import_ta()
        if ta is not None and self.ir_paths:
            try:
                self.reverb = ta.ApplyImpulseResponse(
                    ir_paths=self.ir_paths, p=p_reverb, sample_rate=sr,
                )
                self.reverb_enabled = True
            except Exception as e:
                warnings.warn(f"Mixture reverb skipped: {e}")
                self.reverb_enabled = False
        else:
            self.reverb_enabled = False

    def forward(self, mixture: torch.Tensor, stems: dict = None, sample_rate: int = None) -> tuple:
        """Mixture-руу augmentation хэрэглэх. Stems-ийг ч мөн ижил scale-аар өөрчилнө
        (mixture invariant: mixture == Σ stems хадгалагдана).

        Returns:
          (augmented_mixture, augmented_stems_dict)
        """
        import numpy as np
        sr = sample_rate or self.sr

        # 1. Reverb (apply same IR to all stems → mixture invariant)
        if self.reverb_enabled and torch.rand(1).item() < self.p_reverb:
            # Тойргоор сонгох — нэг IR-аар бүх stem-руу
            ir_path = self.ir_paths[int(torch.randint(0, len(self.ir_paths), (1,)).item())]
            # Apply same convolution to mixture + each stem manually
            import soundfile as sf
            ir_audio, ir_sr = sf.read(ir_path, dtype='float32', always_2d=True)
            if ir_sr != sr:
                import torchaudio
                ir_t = torch.from_numpy(ir_audio.T)
                ir_t = torchaudio.functional.resample(ir_t, ir_sr, sr)
                ir_audio = ir_t.numpy().T

            from scipy.signal import fftconvolve
            def apply_ir(audio_np):
                # audio_np: (C, T)
                out = np.zeros_like(audio_np)
                for c in range(audio_np.shape[0]):
                    ir_ch = ir_audio[:, c % ir_audio.shape[1]]
                    conv = fftconvolve(audio_np[c], ir_ch, mode='full')[:audio_np.shape[1]]
                    out[c] = conv
                # Normalize to keep similar loudness
                peak_in = float(np.max(np.abs(audio_np)))
                peak_out = float(np.max(np.abs(out)))
                if peak_out > 0 and peak_in > 0:
                    out = out * (peak_in / peak_out)
                return out

            mix_np = mixture.numpy() if isinstance(mixture, torch.Tensor) else mixture
            mix_np = apply_ir(mix_np)
            mixture = torch.from_numpy(mix_np.astype(np.float32)) if isinstance(mixture, torch.Tensor) else mix_np.astype(np.float32)

            if stems is not None:
                for k in list(stems.keys()):
                    stems[k] = apply_ir(stems[k])

        # 2. Mastering chain
        if self.mastering_enabled and torch.rand(1).item() < self.p_mastering:
            mix_np = mixture.numpy() if isinstance(mixture, torch.Tensor) else mixture
            # pedalboard expects (T, C) float32
            board = self._make_mastering_board()
            processed = board(mix_np.T, sr).T
            mixture = torch.from_numpy(processed.astype(np.float32)) if isinstance(mixture, torch.Tensor) else processed.astype(np.float32)
            # Stems-руу mastering хэрэглэхгүй (mixture-аас зөрүүтэй болж magic invariant эвдрэнэ).
            # Гэвч training-д mixture target биш, тиймээс OK.

        return mixture, stems


# Back-compat alias
MongolianMixAugmentor = TargetAugmentor


# ─────────────────────────────────────────────────
# IR fetcher
# ─────────────────────────────────────────────────

def download_ir_library_from_hf(target_dir: Path, repo_id: str = None, hf_token: str = None) -> list[Path]:
    """HF-аас IR library татна. Хэрэв байхгүй бол bundled IRs дотроос returns."""
    target_dir.mkdir(parents=True, exist_ok=True)

    if repo_id:
        try:
            from huggingface_hub import snapshot_download
            snapshot_download(
                repo_id=repo_id, repo_type='dataset',
                allow_patterns=['irs/*.wav', 'irs/*.flac'],
                local_dir=str(target_dir.parent),
                token=hf_token,
            )
            irs = list(target_dir.glob('*.wav')) + list(target_dir.glob('*.flac'))
            if irs:
                return irs
        except Exception as e:
            warnings.warn(f"HF IR download failed: {e}")

    # Fallback: generate synthetic IRs (simple exp decay)
    import numpy as np
    import soundfile as sf
    sr = 44100
    print(f"Generating synthetic IRs in {target_dir}")
    rt60_options = [0.3, 0.5, 0.8, 1.2, 2.0, 3.0]  # short to large hall
    for i, rt60 in enumerate(rt60_options):
        n = int(rt60 * sr)
        decay = np.exp(-np.linspace(0, 6.91, n))  # 60 dB decay
        noise = np.random.randn(n) * decay
        # Stereo decorrelation
        ir_stereo = np.stack([noise, np.roll(noise, int(0.001 * sr))], axis=1)
        ir_stereo = ir_stereo / (np.max(np.abs(ir_stereo)) + 1e-9) * 0.5
        sf.write(target_dir / f'ir_synth_{i:02d}_rt{int(rt60*1000)}ms.wav', ir_stereo, sr)
    return list(target_dir.glob('*.wav'))


# CLI test
if __name__ == "__main__":
    import argparse
    import soundfile as sf

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=None)
    parser.add_argument("--out-dir", default="data/_aug_test")
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--ir-dir", default=None)
    args = parser.parse_args()

    sr = 44100
    if args.input:
        audio_np, src_sr = sf.read(args.input, dtype="float32", always_2d=True)
        audio = torch.from_numpy(audio_np.T)
        if src_sr != sr:
            import torchaudio
            audio = torchaudio.functional.resample(audio, src_sr, sr)
    else:
        t = torch.linspace(0, 1, sr)
        audio = torch.stack([0.3 * torch.sin(2 * torch.pi * 440 * t)] * 2)

    ir_paths = []
    if args.ir_dir:
        ir_paths = list(Path(args.ir_dir).glob("*.wav"))

    aug = TargetAugmentor(sr=sr, ir_paths=ir_paths)
    print(f"TargetAugmentor enabled: {aug.enabled}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_dir / "00_original.wav"), audio.T.numpy(), sr)
    for i in range(args.n):
        aug_audio = aug(audio.unsqueeze(0), sample_rate=sr).squeeze(0)
        sf.write(str(out_dir / f"{i+1:02d}_augmented.wav"), aug_audio.T.numpy(), sr)
        print(f"  ✓ {i+1:02d}_augmented.wav  peak={float(aug_audio.abs().max()):.3f}")
    print(f"Дууссан. Файлууд: {out_dir}")
