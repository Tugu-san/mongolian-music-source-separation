"""
mgl-music-instruments-main-data доторх давхардсан аудио файлыг олж устгана.

Давхардлыг 2 түвшинд шалгана:
  1) Яг ижил агуулгатай файл (SHA-256 hash)
  2) Ижил YouTube video ID (metadata.json / файлын нэрээс олох)

Ажиллуулах:
    python deduplicate_audio.py              # Бүх хавтаст
    python deduplicate_audio.py --dry-run    # Устгахгүй, зөвхөн харуулна
"""

import hashlib
import re
import sys
from collections import defaultdict
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

BASE_DIR = Path(__file__).parent / "mgl-music-instruments-main-data"
INSTRUMENTS = ["morin_khuur", "tovshuur", "yatga", "limbe"]
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}
YT_ID_RE = re.compile(r"([A-Za-z0-9_-]{11})")


def file_hash(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def extract_yt_id(name: str) -> str | None:
    stem = Path(name).stem
    if len(stem) == 11 and YT_ID_RE.fullmatch(stem):
        return stem
    return None


def dedupe_folder(folder: Path, dry_run: bool = False) -> dict:
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS]
    if not files:
        return {"folder": folder.name, "total": 0, "removed": 0}

    print(f"\n📂 {folder.name}: {len(files)} файл шалгаж байна...")

    by_ytid: dict[str, list[Path]] = defaultdict(list)
    no_ytid: list[Path] = []
    for p in files:
        yid = extract_yt_id(p.name)
        if yid:
            by_ytid[yid].append(p)
        else:
            no_ytid.append(p)

    removed: list[Path] = []

    for yid, group in by_ytid.items():
        if len(group) > 1:
            group.sort(key=lambda p: (len(p.name), p.stat().st_mtime))
            keep = group[0]
            for dup in group[1:]:
                print(f"  🗑  YT-ID давхардал ({yid}): {dup.name}  (үлдээнэ: {keep.name})")
                removed.append(dup)

    hash_map: dict[str, Path] = {}
    candidates = [p for p in files if p not in removed]
    for p in candidates:
        try:
            h = file_hash(p)
        except OSError as e:
            print(f"  ⚠️  Унших алдаа: {p.name} — {e}")
            continue
        if h in hash_map:
            keeper = hash_map[h]
            print(f"  🗑  Hash давхардал: {p.name}  (үлдээнэ: {keeper.name})")
            removed.append(p)
        else:
            hash_map[h] = p

    if not dry_run:
        for p in removed:
            try:
                p.unlink()
            except OSError as e:
                print(f"  ⚠️  Устгах алдаа: {p.name} — {e}")

    action = "устгах байсан" if dry_run else "устгалаа"
    print(f"  ✅ {folder.name}: {len(removed)} давхардал {action}, {len(files) - len(removed)} үлдлээ")
    return {"folder": folder.name, "total": len(files), "removed": len(removed)}


def main():
    dry_run = "--dry-run" in sys.argv
    if not BASE_DIR.exists():
        print(f"❌ Хавтас олдсонгүй: {BASE_DIR}")
        return

    print("=" * 60)
    print("🧹 Аудио файлын давхардал шалгах")
    print(f"   Горим: {'DRY-RUN (зөвхөн харуулах)' if dry_run else 'Устгах'}")
    print(f"   Хавтас: {BASE_DIR}")
    print("=" * 60)

    results = []
    for name in INSTRUMENTS:
        folder = BASE_DIR / name
        if folder.is_dir():
            results.append(dedupe_folder(folder, dry_run=dry_run))

    print(f"\n{'=' * 60}")
    print("🎯 НИЙТ ДҮН")
    print(f"{'-' * 60}")
    total, removed = 0, 0
    for r in results:
        print(f"  {r['folder']:14s}: {r['total']:4d} нийт | {r['removed']:3d} давхардал")
        total += r["total"]
        removed += r["removed"]
    print(f"{'-' * 60}")
    print(f"  {'БҮГД':14s}: {total:4d} нийт | {removed:3d} давхардал")
    print("=" * 60)


if __name__ == "__main__":
    main()
