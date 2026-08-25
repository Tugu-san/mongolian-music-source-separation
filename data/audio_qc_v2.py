"""
Mongolian instrument audio QC v2.2 — BS-RoFormer only, optimized.

v2-аас ялгаа (v2.2):
  • HTDemucs бүрэн хассан (drums/bass ratio check устгасан)
    → GPU хугацаа ~40-50% хэмнэнэ
  • Early-exit: бүтэн файл RMS check → GPU модел ажиллуулахаас ӨМНӨ reject
  • Pitch detection хурдасгасан (hop_length 512→1024, ~2x хурд)
  • Report 1 файл тутамд хадгалдаг (crash-resistant)
  • --output-dir аргумент нэмсэн (HF upload-д зориулж)

Хэрэглээ:
    python audio_qc_v2.py morin_khuur                # бүх файл
    python audio_qc_v2.py morin_khuur --limit 5      # эхний 5 файл (тест)
    python audio_qc_v2.py morin_khuur --skip-existing # resume

Output:
    data/qc_report_<instrument>_v2.json   — per-file + per-window үр дүн
    data/clean_<instrument>_v2/           — цэвэр сегментүүдийн wav
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
import gc
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
import torch
import torchaudio
import librosa

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

# ─────────────────────────────────────────────────
#  Тохиргоо
# ─────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
INPUT_ROOT = BASE_DIR / "mgl-music-instruments-main-data"
MODELS_DIR = BASE_DIR.parent / "models"
SAMPLE_RATE = 44100

# Sliding window
WINDOW_SEC = 10.0
HOP_SEC = 5.0

# Сегментийн хамгийн бага урт
MIN_SEGMENT_SEC = 20.0

# Loudness
LUFS_MIN = -45.0
LUFS_MAX = -8.0

# Window-level RMS silence threshold
WINDOW_SILENCE_RMS = 0.003   # ~ -50 dBFS

# Early-exit: бүтэн файл RMS (GPU ажиллуулахгүйгээр reject)
FILE_SILENCE_RMS = 0.005

# vocals_ratio = vocals_RMS / instrumental_RMS (BS-RoFormer)
VOCALS_RATIO_MAX = 0.05

# Pitch coverage
PITCH_FMIN = 80.0
PITCH_FMAX = 1500.0
PITCH_COV_MIN = 0.60

# Pitch detection — librosa.pyin parameters (hop 1024 = 2x хурдан)
PYIN_FRAME_LENGTH = 2048
PYIN_HOP_LENGTH = 1024


# ─────────────────────────────────────────────────
#  Зэмсэг тус бүрд тохируулсан config
# ─────────────────────────────────────────────────
INSTRUMENT_CONFIG = {
    "morin_khuur": {"pitch_fmin": 80.0,  "pitch_fmax": 1500.0, "vocals_thr": 0.05},
    "yatga":       {"pitch_fmin": 80.0,  "pitch_fmax": 4000.0, "vocals_thr": 0.05},
    "limbe":       {"pitch_fmin": 200.0, "pitch_fmax": 4000.0, "vocals_thr": 0.10},
    "tovshuur":    {"pitch_fmin": 80.0,  "pitch_fmax": 3000.0, "vocals_thr": 0.05},
}


# ─────────────────────────────────────────────────
#  Utilities
# ─────────────────────────────────────────────────

def load_audio_mono(path: Path, target_sr: int = SAMPLE_RATE) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(str(path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != target_sr:
        t = torch.from_numpy(audio).unsqueeze(0)
        t = torchaudio.functional.resample(t, sr, target_sr)
        audio = t.squeeze(0).numpy()
        sr = target_sr
    return audio, sr


def rms(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(x ** 2) + 1e-12))


def squared_cumsum(x: np.ndarray) -> np.ndarray:
    """Cumulative power for fast repeated window RMS queries."""
    power = np.asarray(x, dtype=np.float64) ** 2
    return np.concatenate(([0.0], np.cumsum(power)))


def rms_from_cumsum(csum: np.ndarray, start: int, end: int) -> float:
    n = max(end - start, 1)
    return float(np.sqrt(max(csum[end] - csum[start], 0.0) / n + 1e-12))


def compute_lufs(audio: np.ndarray, sr: int) -> float:
    try:
        meter = pyln.Meter(sr)
        return float(meter.integrated_loudness(audio))
    except Exception:
        return float("nan")


def free_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ─────────────────────────────────────────────────
#  BS-RoFormer wrapper (HTDemucs хассан)
# ─────────────────────────────────────────────────

def bsroformer_separate(separator, audio_mono: np.ndarray, sr: int, work_dir: Path) -> dict[str, np.ndarray]:
    """BS-RoFormer-аар vocals+instrumental буцаана."""
    stereo = np.stack([audio_mono, audio_mono], axis=1)  # (N, 2)
    tmp_in = work_dir / "input.wav"
    sf.write(str(tmp_in), stereo, sr)

    out_files = separator.separate(str(tmp_in))

    result = {"vocals": None, "instrumental": None}
    for fn in out_files:
        p = work_dir / fn if not Path(fn).is_absolute() else Path(fn)
        if not p.exists():
            continue
        audio, _ = sf.read(str(p))
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if "vocals" in p.name.lower():
            result["vocals"] = audio.astype(np.float32)
        elif "instrumental" in p.name.lower():
            result["instrumental"] = audio.astype(np.float32)
        try:
            p.unlink()
        except OSError:
            pass

    try:
        tmp_in.unlink()
    except OSError:
        pass

    if result["vocals"] is None or result["instrumental"] is None:
        raise RuntimeError("BS-RoFormer-аас vocals/instrumental хоёулаа гараагүй")

    target_len = len(audio_mono)
    for k, v in result.items():
        if len(v) >= target_len:
            result[k] = v[:target_len]
        else:
            result[k] = np.pad(v, (0, target_len - len(v)))
    return result


# ─────────────────────────────────────────────────
#  Window analysis (BS-RoFormer only)
# ─────────────────────────────────────────────────

def pitch_coverage(audio: np.ndarray, sr: int, fmin: float = PITCH_FMIN, fmax: float = PITCH_FMAX) -> float:
    """Pyin-аар pitch detect хийж, fmin–fmax-д унасан frame-ийн хувийг буцаана."""
    if audio.size < PYIN_FRAME_LENGTH:
        return 0.0
    try:
        f0, voiced_flag, voiced_prob = librosa.pyin(
            audio,
            fmin=fmin,
            fmax=fmax,
            sr=sr,
            frame_length=PYIN_FRAME_LENGTH,
            hop_length=PYIN_HOP_LENGTH,
            fill_na=np.nan,
        )
    except Exception:
        return 0.0
    if f0 is None or len(f0) == 0:
        return 0.0
    valid = (~np.isnan(f0)) & (f0 >= fmin) & (f0 <= fmax)
    return float(valid.sum() / len(f0))


def pitch_valid_frames(
    audio: np.ndarray,
    sr: int,
    fmin: float = PITCH_FMIN,
    fmax: float = PITCH_FMAX,
) -> tuple[np.ndarray, np.ndarray]:
    """Run pyin once for the whole file and return frame times + valid flags."""
    if audio.size < PYIN_FRAME_LENGTH:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=bool)
    try:
        f0, voiced_flag, voiced_prob = librosa.pyin(
            audio,
            fmin=fmin,
            fmax=fmax,
            sr=sr,
            frame_length=PYIN_FRAME_LENGTH,
            hop_length=PYIN_HOP_LENGTH,
            fill_na=np.nan,
        )
    except Exception:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=bool)
    if f0 is None or len(f0) == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=bool)
    times = librosa.frames_to_time(
        np.arange(len(f0)),
        sr=sr,
        hop_length=PYIN_HOP_LENGTH,
        n_fft=PYIN_FRAME_LENGTH,
    )
    valid = (~np.isnan(f0)) & (f0 >= fmin) & (f0 <= fmax)
    return times.astype(np.float32), valid


def pitch_coverage_from_frames(
    frame_times: np.ndarray,
    valid_flags: np.ndarray,
    start_sec: float,
    end_sec: float,
) -> float:
    mask = (frame_times >= start_sec) & (frame_times < end_sec)
    n = int(mask.sum())
    if n == 0:
        return 0.0
    return float(valid_flags[mask].sum() / n)


def analyze_windows(
    mix: np.ndarray,
    bsr_stems: dict[str, np.ndarray],
    sr: int,
) -> list[dict]:
    """Sliding 10s window-аар per-window verdict (BS-RoFormer only)."""
    win_len = int(WINDOW_SEC * sr)
    hop_len = int(HOP_SEC * sr)
    n_samples = len(mix)

    windows = []
    if n_samples < win_len:
        return windows

    n_windows = (n_samples - win_len) // hop_len + 1
    mix_power = squared_cumsum(mix)
    vocals_power = squared_cumsum(bsr_stems["vocals"])
    inst_power = squared_cumsum(bsr_stems["instrumental"])
    pitch_needed = []
    for i in range(n_windows):
        start = i * hop_len
        end = start + win_len
        rec = {
            "idx": i,
            "start_sec": round(start / sr, 2),
            "end_sec": round(end / sr, 2),
        }

        rms_mix = rms_from_cumsum(mix_power, start, end)
        rec["rms_mix"] = round(rms_mix, 6)

        # Silent window
        if rms_mix < WINDOW_SILENCE_RMS:
            rec["verdict"] = "silent"
            windows.append(rec)
            continue

        # BS-RoFormer vocals ratio
        rms_voc = rms_from_cumsum(vocals_power, start, end)
        rms_inst = max(rms_from_cumsum(inst_power, start, end), 1e-9)
        vocals_ratio = rms_voc / rms_inst
        rec["vocals_ratio"] = round(vocals_ratio, 4)
        rec["rms_vocals"] = round(rms_voc, 6)

        if vocals_ratio > VOCALS_RATIO_MAX:
            rec["verdict"] = "vocals_present"
            rec["fail"] = ["vocals"]
            windows.append(rec)
            continue

        pitch_needed.append(rec)
        windows.append(rec)

    if pitch_needed:
        frame_times, valid_flags = pitch_valid_frames(mix, sr)
        for rec in pitch_needed:
            cov = pitch_coverage_from_frames(
                frame_times,
                valid_flags,
                rec["start_sec"],
                rec["end_sec"],
            )
            rec["pitch_cov"] = round(cov, 3)
            if cov < PITCH_COV_MIN:
                rec["verdict"] = "no_pitch"
                rec["fail"] = ["pitch"]
            else:
                rec["verdict"] = "clean"

    return windows


def merge_clean_segments(windows: list[dict], sr: int) -> list[dict]:
    """Зэргэлдээ цэвэр window-уудыг нэгтгэж сегмент болгоно."""
    segs = []
    cur_start_idx = None
    cur_last_idx = None

    for w in windows:
        if w["verdict"] != "clean":
            if cur_start_idx is not None:
                segs.append((cur_start_idx, cur_last_idx))
                cur_start_idx = None
                cur_last_idx = None
            continue
        if cur_start_idx is None:
            cur_start_idx = w["idx"]
        cur_last_idx = w["idx"]

    if cur_start_idx is not None:
        segs.append((cur_start_idx, cur_last_idx))

    hop_len = int(HOP_SEC * sr)
    win_len = int(WINDOW_SEC * sr)
    out = []
    for s_idx, e_idx in segs:
        start_sample = s_idx * hop_len
        end_sample = e_idx * hop_len + win_len
        dur_sec = (end_sample - start_sample) / sr
        if dur_sec >= MIN_SEGMENT_SEC:
            out.append({
                "start_sample": start_sample,
                "end_sample": end_sample,
                "start_sec": round(start_sample / sr, 2),
                "end_sec": round(end_sample / sr, 2),
                "duration_sec": round(dur_sec, 2),
                "n_windows": e_idx - s_idx + 1,
            })
    return out


# ─────────────────────────────────────────────────
#  Гол pipeline
# ─────────────────────────────────────────────────

def process_file(
    file_path: Path,
    bsroformer,
    bsr_work_dir: Path,
    device: str,
    output_dir: Path | None,
) -> dict:
    record = {
        "file": file_path.name,
        "size_mb": round(file_path.stat().st_size / 1024 ** 2, 2),
        "status": "unknown",
    }
    t_start = time.time()

    try:
        audio, sr = load_audio_mono(file_path)
    except Exception as e:
        record["status"] = "read_error"
        record["error"] = str(e)
        return record

    record["sr"] = sr
    record["duration"] = round(len(audio) / sr, 2)

    # Early-exit #1: Файл хэт богино
    if record["duration"] < MIN_SEGMENT_SEC:
        record["status"] = "too_short"
        return record

    # Early-exit #2: Бүтэн файл RMS (GPU-гүйгээр reject)
    file_rms = rms(audio)
    record["file_rms"] = round(file_rms, 6)
    if file_rms < FILE_SILENCE_RMS:
        record["status"] = "file_silent"
        return record

    # Early-exit #3: Loudness sanity
    lufs = compute_lufs(audio, sr)
    record["lufs"] = round(lufs, 2) if not np.isnan(lufs) else None
    if record["lufs"] is None or not (LUFS_MIN <= record["lufs"] <= LUFS_MAX):
        record["status"] = "bad_loudness"
        record["fail_reasons"] = [f"lufs={record['lufs']}"]
        return record

    # BS-RoFormer (GPU)
    try:
        t0 = time.time()
        bsr_stems = bsroformer_separate(bsroformer, audio, sr, bsr_work_dir)
        record["t_bsr"] = round(time.time() - t0, 1)
    except Exception as e:
        record["status"] = "bsroformer_error"
        record["error"] = str(e)
        return record

    # Early-exit #4: бүтэн файлын vocals_ratio шалгах
    file_voc_rms = rms(bsr_stems["vocals"])
    file_inst_rms = max(rms(bsr_stems["instrumental"]), 1e-9)
    file_vocals_ratio = file_voc_rms / file_inst_rms
    record["file_vocals_ratio"] = round(file_vocals_ratio, 4)

    if file_vocals_ratio > VOCALS_RATIO_MAX * 3:
        # Бүтэн файл vocals давамгайлж байвал window analysis шаардлагагүй
        record["status"] = "vocals_dominant"
        del bsr_stems
        free_cuda()
        return record

    # Window analysis (BS-RoFormer only)
    try:
        t0 = time.time()
        windows = analyze_windows(audio, bsr_stems, sr)
        record["t_analysis"] = round(time.time() - t0, 1)
    except Exception as e:
        record["status"] = "analysis_error"
        record["error"] = str(e)
        del bsr_stems
        free_cuda()
        return record

    record["n_windows"] = len(windows)
    record["window_verdicts"] = {}
    for w in windows:
        v = w["verdict"]
        record["window_verdicts"][v] = record["window_verdicts"].get(v, 0) + 1

    # Сегмент merge + хадгалах
    segments = merge_clean_segments(windows, sr)
    record["n_segments"] = len(segments)
    record["clean_dur_sec"] = round(sum(s["duration_sec"] for s in segments), 2)
    record["segments"] = segments

    if output_dir is not None and segments:
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = file_path.stem
        for i, seg in enumerate(segments, 1):
            seg_audio = audio[seg["start_sample"]:seg["end_sample"]]
            name = f"{stem}_{i:02d}_{int(seg['start_sec'])}-{int(seg['end_sec'])}s.wav"
            sf.write(str(output_dir / name), seg_audio, sr, subtype="PCM_16")
        record["output_dir"] = str(output_dir)

    # Status
    if record["n_segments"] > 0:
        record["status"] = "clean"
    elif record["window_verdicts"].get("clean", 0) > 0:
        record["status"] = "fragments_only"
    else:
        top = max(record["window_verdicts"].items(), key=lambda kv: kv[1])
        record["status"] = top[0]

    record["t_total"] = round(time.time() - t_start, 1)

    # Cleanup
    del bsr_stems
    free_cuda()

    return record


def save_report(report_path: Path, payload: dict):
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Mongolian instrument audio QC v2.2 (BSR-only)")
    parser.add_argument(
        "instrument",
        choices=["morin_khuur", "yatga", "tovshuur", "limbe"],
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-copy", action="store_true")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--skip-existing", action="store_true",
                        help="qc_report-д бүртгэлтэй файлуудыг алгасах")
    parser.add_argument("--files", nargs="*", help="Зөвхөн заасан файл нэрс дээр ажиллах")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Clean сегментүүдийн output directory (default: BASE_DIR/clean_<instr>_v2)")
    parser.add_argument("--pitch-fmin", type=float, default=None)
    parser.add_argument("--pitch-fmax", type=float, default=None)
    parser.add_argument("--vocals-thr", type=float, default=None)
    args = parser.parse_args()

    # Instrument-specific config
    cfg = INSTRUMENT_CONFIG.get(args.instrument, INSTRUMENT_CONFIG["morin_khuur"]).copy()
    if args.pitch_fmin is not None: cfg["pitch_fmin"] = args.pitch_fmin
    if args.pitch_fmax is not None: cfg["pitch_fmax"] = args.pitch_fmax
    if args.vocals_thr is not None: cfg["vocals_thr"] = args.vocals_thr

    global PITCH_FMIN, PITCH_FMAX, VOCALS_RATIO_MAX
    PITCH_FMIN = cfg["pitch_fmin"]
    PITCH_FMAX = cfg["pitch_fmax"]
    VOCALS_RATIO_MAX = cfg["vocals_thr"]

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    print("=" * 70)
    print(f"  Audio QC v2.2 (BSR-only) — {args.instrument}")
    print(f"  Device: {device}")
    if device == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  Config: pitch={PITCH_FMIN:.0f}-{PITCH_FMAX:.0f} Hz, "
          f"vocals_thr={VOCALS_RATIO_MAX}")
    print("=" * 70)

    input_dir = INPUT_ROOT / args.instrument
    if not input_dir.exists():
        print(f"❌ Input folder олдсонгүй: {input_dir}")
        return

    if args.output_dir:
        output_dir = Path(args.output_dir)
    elif args.no_copy:
        output_dir = None
    else:
        output_dir = BASE_DIR / f"clean_{args.instrument}_v2"

    report_path = BASE_DIR / f"qc_report_{args.instrument}_v2.json"

    files = sorted(input_dir.glob("*.wav"))
    if args.files:
        files = [f for f in files if f.name in set(args.files)]
    if args.limit > 0:
        files = files[: args.limit]

    existing = {}
    if args.skip_existing and report_path.exists():
        try:
            with open(report_path, "r", encoding="utf-8") as f:
                prev = json.load(f)
            for r in prev.get("records", []):
                existing[r["file"]] = r
            print(f"  Resume: {len(existing)} файл бүртгэлтэй")
        except Exception as e:
            print(f"  ⚠ Resume алдаа: {e}")

    print(f"  Input: {input_dir} ({len(files)} файл)")
    print(f"  Output: {output_dir if output_dir else '(disabled)'}")
    print(f"  Report: {report_path}")
    print()

    # BS-RoFormer ачаалах (HTDemucs хассан)
    print("Loading BS-RoFormer ...")
    t0 = time.time()
    from audio_separator.separator import Separator
    bsr_work_dir = Path(tempfile.mkdtemp(prefix="bsr_qc_v2_"))
    bsroformer = Separator(
        output_dir=str(bsr_work_dir),
        model_file_dir=str(MODELS_DIR / "bs_roformer"),
        log_level=40,
    )
    bsroformer.load_model(model_filename="model_bs_roformer_ep_317_sdr_12.9755.ckpt")
    print(f"  BS-RoFormer loaded in {time.time()-t0:.1f}s")
    print()

    records = list(existing.values()) if args.skip_existing else []
    n_clean = sum(1 for r in records if r.get("status") == "clean")
    n_rejected = sum(1 for r in records if r.get("status") not in ("clean", "fragments_only", "unknown"))
    n_fragments = sum(1 for r in records if r.get("status") == "fragments_only")
    n_failed = 0

    t_start = time.time()
    new_processed = 0
    total_clean_dur = sum(r.get("clean_dur_sec", 0.0) for r in records)
    total_segments = sum(r.get("n_segments", 0) for r in records)

    for i, fp in enumerate(files, 1):
        if args.skip_existing and fp.name in existing:
            continue

        t_file = time.time()
        try:
            record = process_file(fp, bsroformer, bsr_work_dir, device, output_dir)
        except Exception as e:
            record = {"file": fp.name, "status": "uncaught_error", "error": str(e)}
            free_cuda()

        elapsed = time.time() - t_file
        new_processed += 1

        status = record["status"]
        if status == "clean":
            n_clean += 1
            mark = "✓"
            total_clean_dur += record.get("clean_dur_sec", 0.0)
            total_segments += record.get("n_segments", 0)
        elif status == "fragments_only":
            n_fragments += 1
            mark = "~"
        elif "error" in status:
            n_failed += 1
            mark = "!"
        else:
            n_rejected += 1
            mark = "✗"

        info = ""
        if "n_segments" in record:
            info += f"seg={record['n_segments']}"
        if "clean_dur_sec" in record:
            info += f" cdur={record['clean_dur_sec']:.0f}s"
        if "duration" in record:
            info += f" /{record['duration']:.0f}s"

        print(
            f"  [{i:3d}/{len(files)}] {mark} {fp.name[:30]:30s} "
            f"{status:18s} {info}  ({elapsed:.1f}s)"
        )

        records.append(record)

        # Report хадгалах: файл бүрт (crash-resistant)
        save_report(
            report_path,
            {
                "instrument": args.instrument,
                "version": "2.2",
                "input_dir": str(input_dir),
                "output_dir": str(output_dir) if output_dir else None,
                "thresholds": {
                    "VOCALS_RATIO_MAX": VOCALS_RATIO_MAX,
                    "LUFS_MIN": LUFS_MIN,
                    "LUFS_MAX": LUFS_MAX,
                    "WINDOW_SEC": WINDOW_SEC,
                    "HOP_SEC": HOP_SEC,
                    "MIN_SEGMENT_SEC": MIN_SEGMENT_SEC,
                    "PITCH_FMIN": PITCH_FMIN,
                    "PITCH_FMAX": PITCH_FMAX,
                    "PITCH_COV_MIN": PITCH_COV_MIN,
                    "WINDOW_SILENCE_RMS": WINDOW_SILENCE_RMS,
                    "FILE_SILENCE_RMS": FILE_SILENCE_RMS,
                },
                "summary": {
                    "total_records": len(records),
                    "clean": n_clean,
                    "fragments_only": n_fragments,
                    "rejected": n_rejected,
                    "failed": n_failed,
                    "total_segments": total_segments,
                    "total_clean_dur_sec": round(total_clean_dur, 1),
                    "total_clean_dur_hr": round(total_clean_dur / 3600, 2),
                },
                "records": records,
            },
        )

    total_time = time.time() - t_start
    print()
    print("=" * 70)
    print(f"  ✓ Clean (≥{MIN_SEGMENT_SEC:.0f}s сегмент гарсан): {n_clean}")
    print(f"  ~ Fragments only (богино цэвэр window):           {n_fragments}")
    print(f"  ✗ Rejected:                                       {n_rejected}")
    print(f"  ! Failed:                                         {n_failed}")
    print(f"  Нийт сегмент: {total_segments}")
    print(f"  Нийт цэвэр аудио: {total_clean_dur:.0f}s = {total_clean_dur/3600:.2f} цаг")
    if new_processed > 0:
        print(f"  New: {new_processed} файл, {total_time:.1f}s ({total_time/new_processed:.1f}s/файл)")
    print(f"  Report: {report_path}")
    if output_dir:
        print(f"  Clean: {output_dir}")
    print("=" * 70)

    shutil.rmtree(bsr_work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
