"""
Synthetic mixture manifest builder v2 — Mongolian Context Aware.

V1-ээс ялгаа: ятга (yatga) + лимбэ (limbe) сегментүүдийг recipe бүрд
"other" stem-руу хольж бодит монгол хөгжмийн context-ыг simulate хийнэ.
Үүн дотроос загвар:
  • Морин хуурыг барууны pop-аас л биш, монгол ансамблийн дотроос ч
    салгаж сурна (бодит ертөнцийн use case-д тохирно)
  • Ятга/лимбэ-г "other"-руу нэмснээр out-of-domain confusion багасна

V1-ийн `sources` schema-г өргөтгөж "extra_traditional" гэсэн optional list нэмнэ:
{
  "id": "morin_khuur_v2_000000",
  "split": "train",
  "mix_type": "mongolian_traditional",
  "target_instrument": "morin_khuur",
  "target_video_id": "abc123",
  "sources": {
    "vocals": {...single MUSDB stem...},
    "drums":  {...},
    "bass":   {...},
    "other":  {...MUSDB other...},
    "target": {...morin_khuur clip...},
    "extra_traditional": [
      {"file": "clean_yatga_v2/...", "offset_sec": ..., "gain_db": ..., "instrument": "yatga"},
      {"file": "clean_limbe_v2/...", "offset_sec": ..., "gain_db": ..., "instrument": "limbe"}
    ]
  }
}

Render үед extra_traditional-ийн бүгдийг "other" stem-д нэмж дуудна (sum-аар).
Энэ нь V1-тэй back-compat — extra_traditional байхгүй recipe-ийг V1 шиг ажиллана.

Хэрэглээ:
  python build_manifest_v2.py --total 3500
  python build_manifest_v2.py --base-dir /content/data --total 3500
"""

from __future__ import annotations

import argparse
import json
import re
import random
import sys
from collections import defaultdict
from pathlib import Path

import soundfile as sf

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = Path(__file__).parent

CLEAN_NAME_RE = re.compile(r"^(.+)_(\d{2})_(\d+)-(\d+)s\.wav$")
SAMPLE_RATE = 44100
SEGMENT_SEC = 8.0
LUFS_TARGET = -20.0

# V3 mix-types (PLAN_V4): Mongolian context + negative examples
# Хөөмий ОРОХГҮЙ — vocals_ratio < 0.05 хатуу QC-р шүүсэн
DEFAULT_MIX_WEIGHTS = {
    # mongolian_traditional: morin_khuur + (1-2 yatga) + (0-1 limbe), NO MUSDB stems
    # → бодит монгол ансамбль (Хөсөгтөн-маягийн, хөөмийгүй)
    "mongolian_traditional": 0.25,
    # mongolian_fusion: morin_khuur + MUSDB (vocals/drums/bass) + traditional in "other"
    # → Морин хуур барууны хөгжимтэй + ятга/лимбэ "noise" болж
    "mongolian_fusion": 0.25,
    # western_only: morin_khuur + MUSDB 4-stem (V1-ийн full_band-тэй адил)
    "western_only": 0.25,
    # duo_traditional: morin_khuur + (yatga OR limbe), simpler
    "duo_traditional": 0.10,
    # acoustic_solo: morin_khuur + минимал MUSDB other л
    "acoustic_solo": 0.05,
    # negative_no_morin: morin_khuur=SILENT, accompaniment active
    # → модель "морин хуургүй input" дээр silent output буцаах сурна
    "negative_no_morin": 0.10,
}

DEFAULT_SPLITS = {"train": 0.80, "val": 0.10, "test": 0.10}

GAIN_DB_MIN = -3.0
GAIN_DB_MAX = +3.0
# Mongolian extra-traditional дуу нь background-аар хольно — морин хуурын дуунаас бага гарна
EXTRA_TRAD_GAIN_DB_MIN = -10.0
EXTRA_TRAD_GAIN_DB_MAX = -3.0
TARGET_PROMINENCE_DB_MIN = -6.0
TARGET_PROMINENCE_DB_MAX = +4.0


def parse_video_id(filename: str) -> str | None:
    m = CLEAN_NAME_RE.match(filename)
    return m.group(1) if m else None


def get_audio_duration(path: Path) -> float:
    info = sf.info(str(path))
    return info.frames / info.samplerate


def relpath(path: Path, base: Path) -> str:
    return str(path.relative_to(base)).replace("\\", "/")


def collect_clean_clips(base_dir: Path, instrument: str, segment_sec: float) -> tuple[list[dict], dict]:
    """clean_<instrument>_v2/ folder-аас сегментүүдийг цуглуулна.

    Returns: (clips_list, by_video_dict)
    """
    clean_dir = base_dir / f"clean_{instrument}_v2"
    if not clean_dir.exists():
        return [], {}

    clips = []
    by_video = defaultdict(list)
    for p in sorted(clean_dir.glob("*.wav")):
        vid = parse_video_id(p.name)
        if not vid:
            continue
        try:
            dur = get_audio_duration(p)
        except Exception:
            continue
        if dur < segment_sec:
            continue
        clip = {
            "path": relpath(p, base_dir),
            "video_id": vid,
            "duration": round(dur, 2),
            "instrument": instrument,
        }
        clips.append(clip)
        by_video[vid].append(clip)
    return clips, dict(by_video)


def split_video_ids(by_video: dict, splits: dict, rng: random.Random) -> dict[str, set]:
    """Видеоны ID-уудыг split-руу хуваана (no leakage)."""
    video_ids = sorted(by_video.keys())
    rng.shuffle(video_ids)
    n = len(video_ids)
    n_train = max(1, int(round(n * splits["train"])))
    n_val = max(1, int(round(n * splits["val"])))
    n_test = max(1, n - n_train - n_val)
    if n_train + n_val + n_test > n:
        n_train = n - n_val - n_test
    return {
        "train": set(video_ids[:n_train]),
        "val":   set(video_ids[n_train:n_train + n_val]),
        "test":  set(video_ids[n_train + n_val:n_train + n_val + n_test]),
    }


def index_musdb(musdb_dir: Path, segment_sec: float, base_dir: Path) -> dict[str, list[dict]]:
    out = {"train": [], "test": []}
    for split in ["train", "test"]:
        split_dir = musdb_dir / split
        if not split_dir.exists():
            continue
        for track_dir in sorted(split_dir.iterdir()):
            if not track_dir.is_dir():
                continue
            stems = {s: track_dir / f"{s}.wav" for s in ["mixture", "vocals", "drums", "bass", "other"]}
            if not all(p.exists() for p in stems.values()):
                continue
            try:
                dur = get_audio_duration(stems["mixture"])
            except Exception:
                continue
            if dur < segment_sec:
                continue
            out[split].append({
                "name": track_dir.name,
                "duration": round(dur, 2),
                "stems": {s: relpath(p, base_dir) for s, p in stems.items()},
            })
    return out


def make_offset(rng: random.Random, duration: float, segment_sec: float) -> float:
    max_off = max(0.0, duration - segment_sec)
    return round(rng.uniform(0.0, max_off), 3) if max_off > 0 else 0.0


def pick_extra_traditional(
    rng: random.Random,
    instrument: str,
    by_video: dict,
    allowed_videos: set,
    n_min: int,
    n_max: int,
    segment_sec: float,
) -> list[dict]:
    """allowed_videos дотроос instrument-ийн санамсаргүй сегментүүдийг сонгож гарна."""
    if not by_video or n_max == 0:
        return []
    available_videos = [v for v in by_video if v in allowed_videos]
    if not available_videos:
        return []
    n = rng.randint(n_min, n_max)
    out = []
    for _ in range(n):
        vid = rng.choice(available_videos)
        clip = rng.choice(by_video[vid])
        out.append({
            "file": clip["path"],
            "offset_sec": make_offset(rng, clip["duration"], segment_sec),
            "gain_db": round(rng.uniform(EXTRA_TRAD_GAIN_DB_MIN, EXTRA_TRAD_GAIN_DB_MAX), 2),
            "instrument": instrument,
        })
    return out


def main():
    parser = argparse.ArgumentParser(description="Synthetic mixture manifest builder v2 — Mongolian context")
    parser.add_argument("--base-dir", default=None,
                        help="Default: parent of this script. Colab-д --base-dir /content/data")
    parser.add_argument("--out", default=None)
    parser.add_argument("--total", type=int, default=3500, help="Recipe тоо (max)")
    parser.add_argument("--segment-sec", type=float, default=SEGMENT_SEC)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    base_dir = Path(args.base_dir) if args.base_dir else BASE_DIR
    rng = random.Random(args.seed)

    out_path = Path(args.out) if args.out else base_dir / "synth_dataset_v2" / "manifest_morin_khuur_v2.json"

    print("=" * 70)
    print(f"  Manifest builder v2 — Mongolian context")
    print(f"  Base dir: {base_dir}")
    print(f"  Output  : {out_path}")
    print(f"  Total   : {args.total} recipe (max)")
    print(f"  Seed    : {args.seed}")
    print("=" * 70)

    # 1. Clean clips цуглуулах (3 зэмсэг)
    print("\n[1/5] Цэвэр сегментүүдийг цуглуулах:")
    target_clips, target_by_video = collect_clean_clips(base_dir, "morin_khuur", args.segment_sec)
    yatga_clips, yatga_by_video = collect_clean_clips(base_dir, "yatga", args.segment_sec)
    limbe_clips, limbe_by_video = collect_clean_clips(base_dir, "limbe", args.segment_sec)

    for name, clips, by_vid in [
        ("morin_khuur", target_clips, target_by_video),
        ("yatga", yatga_clips, yatga_by_video),
        ("limbe", limbe_clips, limbe_by_video),
    ]:
        dur = sum(c["duration"] for c in clips) / 3600
        print(f"  {name:14s}: {len(clips):4d} clips, {len(by_vid):3d} videos, {dur:.2f}h")

    if len(target_by_video) < 3:
        print("❌ Морин хуурын видео хамгийн багадаа 3 шаардлагатай")
        sys.exit(1)

    has_traditional = bool(yatga_clips) or bool(limbe_clips)
    if not has_traditional:
        print("⚠ Yatga + limbe clean folder хоосон. Mongolian context хольцыг идэвхгүй болгоно.")

    # 2. Target-аар split хийх (морин хуурын видеогоор тогтооно — гол хяналт)
    print("\n[2/5] Морин хуурын видеогоор split:")
    splits = split_video_ids(target_by_video, DEFAULT_SPLITS, rng)
    for name in ["train", "val", "test"]:
        vids = splits[name]
        n_clips = sum(len(target_by_video[v]) for v in vids)
        n_dur = sum(c["duration"] for v in vids for c in target_by_video[v]) / 3600
        print(f"  {name:5s}: {len(vids):3d} videos, {n_clips:4d} clips, {n_dur:.2f}h")

    # Ятга/лимбэ-н split — мөн video ID-аар хуваана (data leakage-аас сэргийлнэ)
    # Train recipe-д train ятга/лимбэ-г, val recipe-д val-ыг ашиглах хэрэгтэй
    yatga_splits = split_video_ids(yatga_by_video, DEFAULT_SPLITS, random.Random(args.seed + 1)) if yatga_by_video else {"train": set(), "val": set(), "test": set()}
    limbe_splits = split_video_ids(limbe_by_video, DEFAULT_SPLITS, random.Random(args.seed + 2)) if limbe_by_video else {"train": set(), "val": set(), "test": set()}

    # 3. MUSDB indexing
    print("\n[3/5] MUSDB18-HQ index:")
    musdb_dir = base_dir / "musdb18hq"
    musdb_tracks = index_musdb(musdb_dir, args.segment_sec, base_dir)
    print(f"  train={len(musdb_tracks['train'])}, test={len(musdb_tracks['test'])}")
    if not musdb_tracks["train"] or not musdb_tracks["test"]:
        print("❌ MUSDB18-HQ оруулагдсангүй")
        sys.exit(1)

    # 4. Recipe targets per split
    print(f"\n[4/5] Recipe targets:")
    recipe_targets = {
        "train": int(round(args.total * DEFAULT_SPLITS["train"])),
        "val":   int(round(args.total * DEFAULT_SPLITS["val"])),
        "test":  args.total - int(round(args.total * DEFAULT_SPLITS["train"])) - int(round(args.total * DEFAULT_SPLITS["val"])),
    }
    print(f"  {recipe_targets}")

    # Хэрэв traditional folder хоосон бол mongolian_* mix-уудыг хасна
    mix_weights = dict(DEFAULT_MIX_WEIGHTS)
    if not has_traditional:
        # Mongolian-only mix-уудыг 0 болгож western_only-руу нь дамжуул
        traditional_weight = sum(v for k, v in mix_weights.items() if k.startswith("mongolian") or k.startswith("duo_traditional"))
        for k in list(mix_weights.keys()):
            if k.startswith("mongolian") or k.startswith("duo_traditional"):
                mix_weights[k] = 0.0
        mix_weights["western_only"] += traditional_weight
        print(f"  ⚠ Traditional хоосон тул mix-weights өөрчилсөн: {mix_weights}")

    mix_types = list(mix_weights.keys())
    mix_w = [mix_weights[k] for k in mix_types]

    # 5. Recipe үүсгэх
    print(f"\n[5/5] Recipe үүсгэх:")
    recipes = []
    rid = 0

    for split_name in ["train", "val", "test"]:
        target_n = recipe_targets[split_name]
        split_videos = splits[split_name]
        if not split_videos:
            continue
        split_target_clips = [c for v in split_videos for c in target_by_video[v]]
        split_yatga_videos = yatga_splits.get(split_name, set())
        split_limbe_videos = limbe_splits.get(split_name, set())
        musdb_pool = musdb_tracks["test"] if split_name == "test" else musdb_tracks["train"]

        # КРИТИК: negative_no_morin (target=silent) recipes ЗӨВХӨН TRAIN-Д.
        # Val/test-д target=zeros байх → SI-SDR / SDR = -inf (log(0) breakdown).
        # → Validation метрик инстабиль, scheduler буруу шийдвэр гаргана.
        # Шийдэл: val/test-д negative_no_morin-ыг 0% болгож бусдыг renormalize.
        if split_name in ("val", "test"):
            local_mix_w = [w if t != "negative_no_morin" else 0.0
                           for t, w in zip(mix_types, mix_w)]
            total = sum(local_mix_w)
            local_mix_w = [w / total for w in local_mix_w]  # renormalize
        else:
            local_mix_w = mix_w

        for _ in range(target_n):
            mt = rng.choices(mix_types, weights=local_mix_w, k=1)[0]
            clip = rng.choice(split_target_clips)
            mtrack = rng.choice(musdb_pool)

            target_off = make_offset(rng, clip["duration"], args.segment_sec)
            musdb_off = make_offset(rng, mtrack["duration"], args.segment_sec)

            # Active flags by mix_type
            # target_active = False бол морин хуур silent (negative example)
            target_active = True
            if mt == "mongolian_traditional":
                active = {"vocals": False, "drums": False, "bass": False, "other": False}
                n_yatga, n_limbe = (1, 2), (0, 1)
            elif mt == "mongolian_fusion":
                active = {"vocals": True, "drums": True, "bass": True, "other": True}
                n_yatga, n_limbe = (0, 1), (0, 1)
            elif mt == "western_only":
                active = {"vocals": True, "drums": True, "bass": True, "other": True}
                n_yatga, n_limbe = (0, 0), (0, 0)
            elif mt == "duo_traditional":
                # morin_khuur + 1 traditional (yatga OR limbe)
                active = {"vocals": False, "drums": False, "bass": False, "other": False}
                if rng.random() < 0.5 and yatga_by_video:
                    n_yatga, n_limbe = (1, 1), (0, 0)
                else:
                    n_yatga, n_limbe = (0, 0), (1, 1)
            elif mt == "acoustic_solo":
                active = {"vocals": False, "drums": False, "bass": False, "other": True}
                n_yatga, n_limbe = (0, 0), (0, 0)
            elif mt == "negative_no_morin":
                # Морин хуур SILENT, accompaniment active (random mix of MUSDB + traditional)
                target_active = False
                # Random: full_band/no_vocals/traditional accompaniment
                acc_pick = rng.random()
                if acc_pick < 0.4:
                    active = {"vocals": True, "drums": True, "bass": True, "other": True}
                    n_yatga, n_limbe = (0, 1), (0, 1)
                elif acc_pick < 0.7:
                    active = {"vocals": False, "drums": True, "bass": True, "other": True}
                    n_yatga, n_limbe = (0, 0), (0, 0)
                else:
                    active = {"vocals": False, "drums": False, "bass": False, "other": False}
                    n_yatga, n_limbe = (1, 2), (0, 1)
            else:
                raise RuntimeError(f"Unknown mix_type: {mt}")

            gains = {s: round(rng.uniform(GAIN_DB_MIN, GAIN_DB_MAX), 2)
                     for s in ["vocals", "drums", "bass", "other"]}
            target_gain = round(rng.uniform(GAIN_DB_MIN, GAIN_DB_MAX), 2)
            target_prom = round(rng.uniform(TARGET_PROMINENCE_DB_MIN, TARGET_PROMINENCE_DB_MAX), 2)
            recipe_seed = rng.randrange(2 ** 31)

            extra = []
            extra.extend(pick_extra_traditional(rng, "yatga", yatga_by_video, split_yatga_videos, n_yatga[0], n_yatga[1], args.segment_sec))
            extra.extend(pick_extra_traditional(rng, "limbe", limbe_by_video, split_limbe_videos, n_limbe[0], n_limbe[1], args.segment_sec))

            recipe = {
                "id": f"morin_khuur_v2_{rid:06d}",
                "split": split_name,
                "mix_type": mt,
                "musdb_track": mtrack["name"] if any(active.values()) else None,
                "musdb_split": "test" if split_name == "test" else "train",
                "target_instrument": "morin_khuur",
                "target_video_id": clip["video_id"],
                "sources": {
                    "vocals": {
                        "file": mtrack["stems"]["vocals"], "offset_sec": musdb_off,
                        "gain_db": gains["vocals"], "is_active": active["vocals"],
                    },
                    "drums": {
                        "file": mtrack["stems"]["drums"], "offset_sec": musdb_off,
                        "gain_db": gains["drums"], "is_active": active["drums"],
                    },
                    "bass": {
                        "file": mtrack["stems"]["bass"], "offset_sec": musdb_off,
                        "gain_db": gains["bass"], "is_active": active["bass"],
                    },
                    "other": {
                        "file": mtrack["stems"]["other"], "offset_sec": musdb_off,
                        "gain_db": gains["other"], "is_active": active["other"],
                    },
                    "target": {
                        "file": clip["path"], "offset_sec": target_off,
                        "gain_db": target_gain, "is_active": target_active,
                    },
                    "extra_traditional": extra,
                },
                "target_prominence_db": target_prom,
                "seed": recipe_seed,
            }
            recipes.append(recipe)
            rid += 1

    # 6. Manifest хадгалах
    summary = {
        "total": len(recipes),
        "by_split":   {s: sum(1 for r in recipes if r["split"] == s) for s in ["train", "val", "test"]},
        "by_type":    {t: sum(1 for r in recipes if r["mix_type"] == t) for t in mix_types},
        "split_videos": {s: len(splits[s]) for s in ["train", "val", "test"]},
        "n_target_clips":  len(target_clips),
        "n_target_videos": len(target_by_video),
        "n_yatga_clips":   len(yatga_clips),
        "n_limbe_clips":   len(limbe_clips),
        "n_musdb_train":   len(musdb_tracks["train"]),
        "n_musdb_test":    len(musdb_tracks["test"]),
        "recipes_with_extra_traditional": sum(1 for r in recipes if r["sources"].get("extra_traditional")),
    }
    manifest = {
        "instrument": "morin_khuur",
        "version": "v2-mongolian-context",
        "builder_seed": args.seed,
        "sample_rate": SAMPLE_RATE,
        "segment_sec": args.segment_sec,
        "lufs_target": LUFS_TARGET,
        "split_by": "video_id",
        "splits": DEFAULT_SPLITS,
        "mix_types": mix_weights,
        "gain_db_range": [GAIN_DB_MIN, GAIN_DB_MAX],
        "extra_traditional_gain_db_range": [EXTRA_TRAD_GAIN_DB_MIN, EXTRA_TRAD_GAIN_DB_MAX],
        "summary": summary,
        "recipes": recipes,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    size_mb = out_path.stat().st_size / 1024 ** 2
    print(f"\n✓ Manifest хадгалагдлаа: {out_path}  ({size_mb:.2f} MB)")
    print(f"  Recipes: {len(recipes)}")
    print(f"  With extra traditional: {summary['recipes_with_extra_traditional']}")
    print(f"  By split: {summary['by_split']}")
    print(f"  By type:")
    for k, v in summary["by_type"].items():
        print(f"    {k:24s}: {v}")


if __name__ == "__main__":
    main()
