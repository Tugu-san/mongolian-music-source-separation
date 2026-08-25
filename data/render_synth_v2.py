"""
Synthetic mixture renderer v2 — Mongolian context aware.

V1-ийн `render_synth.py`-аас ялгаа:
  • `extra_traditional` list-ийг recipe-аас уншиж "other" stem-руу нэмж дуудна
  • Recipe бүрд yatga + limbe сегментүүдийг "other"-руу sum хийгээд "Mongolian
    context"-той хольцыг үүсгэнэ
  • Renderer гаралт нь V1-тэй адил 5 stem: vocals/drums/bass/other/morin_khuur
    (extra_traditional нь "other"-руу нэмэгдсэн хэлбэрээр гарна)
  • Mixture invariant: mixture == sum(vocals + drums + bass + other + morin_khuur)
    "other" дотор extra_traditional ороод л-ийн

Folder layout (V1-тэй ижил):
    synth_dataset_v2/train/morin_khuur_v2_002250/
        ├── mixture.wav
        ├── vocals.wav, drums.wav, bass.wav, other.wav
        └── morin_khuur.wav

Хэрэглээ (CLI):
    python render_synth_v2.py --splits test --base-dir /content/data
    python render_synth_v2.py --splits train val test
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import shutil
from pathlib import Path
from typing import Optional

import numpy as np
import pyloudnorm as pyln
import soundfile as sf

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = Path(__file__).parent
SAMPLE_RATE = 44100

ACCOMPANIMENT_STEMS = ["vocals", "drums", "bass", "other"]


# ─────────────────────────────────────────────────
# Audio helpers (V1-тэй адил)
# ─────────────────────────────────────────────────

def load_audio_segment(path: Path, offset_sec: float, dur_sec: float, sr: int) -> np.ndarray:
    info = sf.info(str(path))
    src_sr = info.samplerate
    start = int(round(offset_sec * src_sr))
    frames = int(round(dur_sec * src_sr))
    audio, file_sr = sf.read(str(path), start=start, frames=frames, dtype="float32", always_2d=True)
    audio = audio.T  # (C, T)

    if file_sr != sr:
        import torch, torchaudio
        t = torch.from_numpy(audio)
        t = torchaudio.functional.resample(t, file_sr, sr)
        audio = t.numpy()

    if audio.shape[0] == 1:
        audio = np.repeat(audio, 2, axis=0)
    elif audio.shape[0] > 2:
        audio = audio[:2]

    target_len = int(round(dur_sec * sr))
    if audio.shape[1] < target_len:
        audio = np.pad(audio, ((0, 0), (0, target_len - audio.shape[1])))
    elif audio.shape[1] > target_len:
        audio = audio[:, :target_len]
    return audio


def apply_gain_db(audio: np.ndarray, gain_db: float) -> np.ndarray:
    return audio * (10.0 ** (gain_db / 20.0))


def lufs_normalize(audio: np.ndarray, sr: int, target_lufs: float, meter=None) -> tuple[np.ndarray, float, float]:
    if meter is None:
        meter = pyln.Meter(sr)
    interleaved = audio.T
    try:
        loudness = meter.integrated_loudness(interleaved)
    except Exception:
        return audio, float("-inf"), 0.0
    if not np.isfinite(loudness) or loudness < -60.0:
        return audio, loudness, 0.0
    gain_db = target_lufs - loudness
    return apply_gain_db(audio, gain_db), loudness, gain_db


def safe_peak_clip(audio: np.ndarray, max_peak: float = 0.99) -> tuple[np.ndarray, float]:
    peak = float(np.max(np.abs(audio)))
    if peak <= max_peak or peak <= 0.0:
        return audio, 0.0
    g = max_peak / peak
    return audio * g, 20.0 * np.log10(g)


# ─────────────────────────────────────────────────
# Recipe rendering v2
# ─────────────────────────────────────────────────

def render_recipe_v2(recipe: dict, base_dir: Path, sr: int, segment_sec: float,
                     lufs_target: float, meter=None) -> dict:
    """Recipe v2-аас mixture + 5 stem буцаана. Extra_traditional нь other-руу нэмэгдсэн."""
    target_name = recipe["target_instrument"]
    sources = recipe["sources"]
    segment_samples = int(round(segment_sec * sr))

    stems_out: dict[str, np.ndarray] = {}

    # 1. MUSDB accompaniment stems
    for s in ACCOMPANIMENT_STEMS:
        cfg = sources[s]
        if cfg["is_active"]:
            audio = load_audio_segment(base_dir / cfg["file"], cfg["offset_sec"], segment_sec, sr)
            audio = apply_gain_db(audio, cfg["gain_db"])
        else:
            audio = np.zeros((2, segment_samples), dtype=np.float32)
        stems_out[s] = audio.astype(np.float32)

    # 2. Extra traditional → "other" stem-руу нэмж дуудна
    extra = sources.get("extra_traditional", [])
    for e in extra:
        try:
            audio = load_audio_segment(base_dir / e["file"], e["offset_sec"], segment_sec, sr)
            audio = apply_gain_db(audio, e["gain_db"])
            stems_out["other"] = stems_out["other"] + audio.astype(np.float32)
        except Exception as ex:
            print(f"  ! extra_traditional skip ({e['instrument']}): {ex}")

    # 3. Target stem (морин хуур). Хэрэв is_active=False бол silent (negative example).
    tcfg = sources["target"]
    if tcfg.get("is_active", True):
        target_audio = load_audio_segment(base_dir / tcfg["file"], tcfg["offset_sec"], segment_sec, sr)
        target_audio = apply_gain_db(target_audio, tcfg["gain_db"])
    else:
        target_audio = np.zeros((2, segment_samples), dtype=np.float32)
    stems_out[target_name] = target_audio.astype(np.float32)

    # 4. Mixture = sum of all stems
    mixture = np.zeros_like(stems_out[target_name])
    for arr in stems_out.values():
        mixture = mixture + arr

    # 5. LUFS norm + peak safety (scale all stems consistently)
    mixture_norm, lufs_pre, lufs_gain_db = lufs_normalize(mixture, sr, lufs_target, meter=meter)
    mixture_safe, peak_gain_db = safe_peak_clip(mixture_norm)
    total_gain_db = lufs_gain_db + peak_gain_db
    if total_gain_db != 0.0:
        scale = 10.0 ** (total_gain_db / 20.0)
        for k in stems_out:
            stems_out[k] = stems_out[k] * scale
        mixture_safe = mixture * scale

    return {
        "mixture": mixture_safe.astype(np.float32),
        "stems": stems_out,
        "meta": {
            "mixture_lufs_pre": float(lufs_pre) if np.isfinite(lufs_pre) else None,
            "mixture_gain_db": round(float(total_gain_db), 3),
            "peak_after": float(np.max(np.abs(mixture_safe))),
            "n_extra_traditional": len(extra),
        },
    }


def write_recipe(rendered: dict, out_dir: Path, sr: int, target_name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_dir / "mixture.wav"), rendered["mixture"].T, sr, subtype="PCM_16")
    for name, arr in rendered["stems"].items():
        sf.write(str(out_dir / f"{name}.wav"), arr.T, sr, subtype="PCM_16")


# ─────────────────────────────────────────────────
# Optional: PyTorch Dataset (on-the-fly mixing + augmentation)
# ─────────────────────────────────────────────────

try:
    import torch
    from torch.utils.data import Dataset

    class SynthMixDatasetV2(Dataset):
        """On-the-fly synthetic mixture dataset (v2 — Mongolian context aware).

        Augmentation flag нь target stem (морин хуур) дээр л хэрэглэгдэнэ.

        Item:
          {
            'id': str, 'mix_type': str,
            'mixture': (2, T) torch.float32,
            'target':  (2, T) torch.float32,
            'stems':   (5, 2, T) torch.float32,         # if not target_only
            'stem_names': [...]
          }
        """

        def __init__(self, manifest: str | Path, base_dir: str | Path,
                     split: str = "train", target_only: bool = True,
                     augmentor=None):
            with open(manifest, "r", encoding="utf-8") as f:
                m = json.load(f)
            self.sample_rate = int(m["sample_rate"])
            self.segment_sec = float(m["segment_sec"])
            self.lufs_target = float(m["lufs_target"])
            self.target_name = m["instrument"]
            self.base_dir = Path(base_dir)
            self.recipes = [r for r in m["recipes"] if r["split"] == split]
            self.split = split
            self.target_only = target_only
            self.augmentor = augmentor
            self._meter = pyln.Meter(self.sample_rate)
            self._stem_names = ACCOMPANIMENT_STEMS + [self.target_name]

        def __len__(self):
            return len(self.recipes)

        def __getitem__(self, idx):
            r = self.recipes[idx]
            rendered = render_recipe_v2(r, self.base_dir, self.sample_rate,
                                        self.segment_sec, self.lufs_target, meter=self._meter)

            target = torch.from_numpy(rendered["stems"][self.target_name])
            # Augment target only (морин хуур-д бодит ертөнцийн variability simulate)
            if self.augmentor is not None and self.split == "train":
                target = self.augmentor(target.unsqueeze(0), sample_rate=self.sample_rate).squeeze(0)
                # Recompute mixture with augmented target
                # other stems-ийг оригинал хэвээр, target-ийг сольж нийтлэгчилнэ
                rendered["stems"][self.target_name] = target.numpy()
                rendered["mixture"] = sum(rendered["stems"].values()).astype(np.float32)

            mixture = torch.from_numpy(rendered["mixture"])
            out = {
                "id": r["id"],
                "mix_type": r["mix_type"],
                "mixture": mixture,
                "target": target,
            }
            if not self.target_only:
                stems = np.stack([rendered["stems"][n] for n in self._stem_names], axis=0)
                out["stems"] = torch.from_numpy(stems)
                out["stem_names"] = self._stem_names
            return out

except ImportError:
    SynthMixDatasetV2 = None


# ─────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Synthetic mixture renderer v2")
    parser.add_argument("--manifest", default=None,
                        help="Default: <base-dir>/synth_dataset_v2/manifest_morin_khuur_v2.json")
    parser.add_argument("--out", default=None,
                        help="Default: <base-dir>/synth_dataset_v2/<split>/<recipe_id>/")
    parser.add_argument("--base-dir", default=None)
    parser.add_argument("--splits", nargs="+", default=["test"],
                        choices=["train", "val", "test"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    base_dir = Path(args.base_dir) if args.base_dir else BASE_DIR
    manifest_path = Path(args.manifest) if args.manifest else base_dir / "synth_dataset_v2" / "manifest_morin_khuur_v2.json"

    if not manifest_path.exists():
        print(f"❌ Manifest олдсонгүй: {manifest_path}")
        sys.exit(1)

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    sr = int(manifest["sample_rate"])
    seg = float(manifest["segment_sec"])
    lufs = float(manifest["lufs_target"])
    target_name = manifest["instrument"]
    out_root = Path(args.out) if args.out else base_dir / "synth_dataset_v2"

    print("=" * 70)
    print(f"  Synth renderer v2 — {target_name}")
    print(f"  Base dir : {base_dir}")
    print(f"  Manifest : {manifest_path}")
    print(f"  Out root : {out_root}")
    print(f"  Splits   : {args.splits}")
    print(f"  Segment  : {seg}s @ {sr}Hz, target LUFS={lufs}")
    print("=" * 70)

    meter = pyln.Meter(sr)

    for split in args.splits:
        recipes = [r for r in manifest["recipes"] if r["split"] == split]
        if args.start:
            recipes = recipes[args.start:]
        if args.limit > 0:
            recipes = recipes[: args.limit]
        if not recipes:
            print(f"  ⚠ {split}: recipe үгүй")
            continue

        split_dir = out_root / split
        print(f"\n[{split}] {len(recipes)} recipe → {split_dir}")
        t_start = time.time()
        n_done = 0
        n_skip = 0
        n_err = 0
        for i, r in enumerate(recipes, 1):
            rec_dir = split_dir / r["id"]
            if rec_dir.exists() and not args.overwrite:
                expected = ["mixture.wav"] + [f"{n}.wav" for n in ACCOMPANIMENT_STEMS] + [f"{target_name}.wav"]
                if all((rec_dir / e).exists() for e in expected):
                    n_skip += 1
                    continue

            try:
                rendered = render_recipe_v2(r, base_dir, sr, seg, lufs, meter=meter)
                write_recipe(rendered, rec_dir, sr, target_name)
                n_done += 1
            except Exception as e:
                n_err += 1
                print(f"  ! {r['id']}: {e}")
                continue

            if i % 25 == 0 or i == len(recipes):
                elapsed = time.time() - t_start
                rate = (n_done + n_skip) / max(elapsed, 1e-3)
                eta = (len(recipes) - i) / max(rate, 1e-3)
                print(f"  [{i:4d}/{len(recipes)}] done={n_done} skip={n_skip} err={n_err}  "
                      f"({rate:.1f}/s, ETA {eta:.0f}s)")

        elapsed = time.time() - t_start
        print(f"  ✓ {split}: rendered={n_done}, skipped={n_skip}, errors={n_err} in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
