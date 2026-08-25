"""
Upload diploma dataset to HuggingFace Hub (private dataset repo).

PLAN_V3-д тохирсон cloud-first workflow.

Үндсэн folder бүтэц HF-д:
    <user>/mongolian_instruments_dataset/
    ├── raw/                                 ← TASK 0.3: 56 GB raw audio
    │   ├── morin_khuur/        (719 wav)
    │   ├── yatga/              (511 wav)
    │   ├── limbe/              (643 wav)
    │   └── tovshuur/           (484 wav)
    ├── clean_morin_khuur_v2/                ← V1-ийн QC үр дүн (1 GB, 259 segment)
    ├── synth_dataset/
    │   ├── manifest_morin_khuur.json       ← V1 manifest
    │   ├── test/              (250 recipe pre-rendered)
    │   └── val/               (250 recipe pre-rendered)
    └── README.md                            ← бичигдэх

Бэлтгэл:
  pip install -U huggingface_hub hf_transfer

  HF token авах (Write эрхтэй):
    https://huggingface.co/settings/tokens

Хэрэглээ:
  # Бүгдийг (raw + clean + synth) upload — анхдагч
  python upload_to_hf.py --user YOUR_USERNAME --token YOUR_HF_TOKEN

  # Хэсгээр upload (resume хийсэн юм шиг)
  python upload_to_hf.py --user X --token Y --only raw
  python upload_to_hf.py --user X --token Y --only clean
  python upload_to_hf.py --user X --token Y --only synth

  # Зэмсэг сонголттой raw upload
  python upload_to_hf.py --user X --token Y --only raw --instruments morin_khuur yatga

  # Тестийн dry-run (upload хийхгүй, зөвхөн ямар файл upload хийхийг харна)
  python upload_to_hf.py --user X --token Y --dry-run
"""

from __future__ import annotations

import argparse 
import os
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# hf_transfer хурдан upload (4-8x илүү)
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

BASE_DIR = Path(__file__).parent
DEFAULT_REPO_NAME = "mongolian_instruments_dataset"
INSTRUMENTS = ["morin_khuur", "yatga", "limbe", "tovshuur"]


def folder_stats(folder: Path) -> tuple[int, float]:
    """Folder доторх wav файлын тоо болон нийт хэмжээг (GB) буцаана."""
    if not folder.exists():
        return 0, 0.0
    n = sum(1 for _ in folder.rglob("*.wav"))
    total_gb = sum(f.stat().st_size for f in folder.rglob("*.wav") if f.is_file()) / 1024 ** 3
    return n, total_gb


def upload_folder_with_log(api, folder: Path, path_in_repo: str, repo_id: str,
                            commit_msg: str, dry_run: bool = False):
    """Folder-ыг HF-руу upload. Status print + dry-run support."""
    n, gb = folder_stats(folder)
    if n == 0:
        print(f"  ⚠ {folder} doторх .wav олдсонгүй, алгасна.")
        return
    print(f"  Uploading {folder.name}/ → {path_in_repo}/  ({n} files, {gb:.2f} GB)")
    if dry_run:
        print(f"    [DRY-RUN] api.upload_folder(folder_path={folder}, path_in_repo={path_in_repo})")
        return
    t0 = time.time()
    api.upload_folder(
        folder_path=str(folder),
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=commit_msg,
        ignore_patterns=["*.tmp", ".DS_Store", "__pycache__/*", "*.crdownload"],
    )
    elapsed = time.time() - t0
    rate = (gb * 1024) / max(elapsed, 1e-3)
    print(f"  ✓ {commit_msg} — {elapsed/60:.1f} min ({rate:.1f} MB/s)")


def upload_file_with_log(api, file: Path, path_in_repo: str, repo_id: str,
                          commit_msg: str, dry_run: bool = False):
    if not file.exists():
        print(f"  ⚠ Олдсонгүй: {file}")
        return
    mb = file.stat().st_size / 1024 ** 2
    print(f"  Uploading {file.name} → {path_in_repo}  ({mb:.1f} MB)")
    if dry_run:
        print(f"    [DRY-RUN]")
        return
    t0 = time.time()
    api.upload_file(
        path_or_fileobj=str(file),
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=commit_msg,
    )
    print(f"  ✓ Done in {time.time()-t0:.1f}s")


def write_readme(api, repo_id: str, dry_run: bool = False):
    """README.md-г HF-д үүсгэнэ."""
    readme = """---
language:
- mn
- en
license: cc-by-nc-sa-4.0
size_categories:
- 10K<n<100K
task_categories:
- audio-to-audio
tags:
- music-source-separation
- mongolian-traditional-instruments
- morin-khuur
- audio-dataset
---

# Mongolian Traditional Instruments Dataset for Music Source Separation

Diploma project: **Music Source Separation Using Deep Learning: A Study on Modern and Mongolian Traditional Instruments**

## Бүтэц

- `raw/` — YouTube-аас татсан түүхий аудио (4 зэмсэг)
  - `morin_khuur/` — 719 wav (морин хуур)
  - `yatga/` — 511 wav (ятга)
  - `limbe/` — 643 wav (лимбэ)
  - `tovshuur/` — 484 wav (товшуур)
- `clean_morin_khuur_v2/` — Audio QC v2 pipeline-аар цэвэр solo морин хуур сегмент (~1 GB)
- `synth_dataset/` — Synthetic mixture manifest + pre-rendered eval set
  - `manifest_morin_khuur.json` — 2,500 recipe (deterministic seed)
  - `test/` — 250 pre-rendered test mixture (8s × 6 stem)
  - `val/` — 250 pre-rendered val mixture

## Хэрэглээ

```python
from huggingface_hub import snapshot_download

# Бүтэн dataset татах
local_dir = snapshot_download(
    repo_id='REPO_ID_PLACEHOLDER',
    repo_type='dataset',
    local_dir='./data',
)
```

## Litsenz

CC BY-NC-SA 4.0 — судалгааны зориулалтаар л. YouTube эх сурвалжийн copyright нь анхны эзэмшигчид нь хадгалагдана.

## Acknowledgement

- MUSDB18-HQ ([Zenodo](https://zenodo.org/record/3338373)) — synthetic mixture-д ашиглагдсан
- Pretrained моделууд: HTDemucs, BS-RoFormer, Mel-RoFormer, Open-Unmix, MDX-Net
""".replace("REPO_ID_PLACEHOLDER", repo_id)

    if dry_run:
        print(f"  [DRY-RUN] README.md upload skipped")
        return
    api.upload_file(
        path_or_fileobj=readme.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Add README",
    )
    print(f"  ✓ README.md uploaded")


def main():
    parser = argparse.ArgumentParser(description="Upload diploma dataset to HF Hub")
    parser.add_argument("--user", required=True, help="HF username")
    parser.add_argument("--token", required=True, help="HF Write token")
    parser.add_argument("--repo-name", default=DEFAULT_REPO_NAME)
    parser.add_argument("--public", action="store_true", help="Default: private")
    parser.add_argument("--only", nargs="+", default=None,
                        choices=["raw", "clean", "synth", "manifest", "readme"],
                        help="Only upload specific groups (default: all)")
    parser.add_argument("--instruments", nargs="+", default=INSTRUMENTS,
                        choices=INSTRUMENTS, help="raw upload-д тохирно")
    parser.add_argument("--skip-musdb", action="store_true",
                        help="MUSDB18-HQ-г upload хийхгүй (default: skip — Zenodo-аас Colab дээр татах)")
    parser.add_argument("--dry-run", action="store_true", help="Plan-аа л хэвлэнэ, upload биш")
    args = parser.parse_args()

    only = set(args.only) if args.only else {"raw", "clean", "synth", "manifest", "readme"}

    try:
        from huggingface_hub import HfApi, login
    except ImportError:
        print("❌ pip install -U huggingface_hub hf_transfer")
        sys.exit(1)

    if not args.dry_run:
        print(f"Logging in as {args.user}...")
        login(token=args.token)
    api = HfApi(token=args.token)

    repo_id = f"{args.user}/{args.repo_name}"
    print("=" * 70)
    print(f"  HF Dataset Upload — {repo_id}")
    print(f"  Visibility: {'public' if args.public else 'private'}")
    print(f"  Sections : {sorted(only)}")
    print(f"  Mode     : {'DRY-RUN' if args.dry_run else 'LIVE'}")
    print("=" * 70)

    # 1. Repo үүсгэх
    if not args.dry_run:
        print("\n[1/5] Creating repo...")
        api.create_repo(
            repo_id=repo_id,
            repo_type="dataset",
            private=not args.public,
            exist_ok=True,
        )
        print(f"  ✓ https://huggingface.co/datasets/{repo_id}")

    # 2. README
    if "readme" in only:
        print("\n[2/5] README...")
        write_readme(api, repo_id, dry_run=args.dry_run)

    # 3. Manifest
    if "manifest" in only:
        print("\n[3/5] Manifest...")
        manifest = BASE_DIR / "synth_dataset" / "manifest_morin_khuur.json"
        upload_file_with_log(api, manifest, "synth_dataset/manifest_morin_khuur.json",
                              repo_id, "Add synthetic mixture manifest", dry_run=args.dry_run)

    # 4. Raw audio (mgl-music-instruments-main-data)
    if "raw" in only:
        print(f"\n[4/5] Raw audio ({len(args.instruments)} instruments):")
        raw_root = BASE_DIR / "mgl-music-instruments-main-data"
        if not raw_root.exists():
            print(f"  ⚠ {raw_root} олдсонгүй")
        else:
            for instr in args.instruments:
                folder = raw_root / instr
                if not folder.exists():
                    continue
                upload_folder_with_log(
                    api, folder, f"raw/{instr}", repo_id,
                    f"Upload raw {instr} audio", dry_run=args.dry_run
                )

    # 5. Clean (V2 — segment-based)
    if "clean" in only:
        print("\n[5/5] Clean folders (Audio QC v2 results):")
        for instr in args.instruments:
            folder = BASE_DIR / f"clean_{instr}_v2"
            if folder.exists():
                upload_folder_with_log(
                    api, folder, f"clean_{instr}_v2", repo_id,
                    f"Upload clean {instr} segments (QC v2)", dry_run=args.dry_run
                )

    # 6. Synth dataset (test + val pre-rendered)
    if "synth" in only:
        print("\n[6/6] Synth dataset (test + val pre-rendered):")
        for split in ["test", "val"]:
            folder = BASE_DIR / "synth_dataset" / split
            if folder.exists():
                upload_folder_with_log(
                    api, folder, f"synth_dataset/{split}", repo_id,
                    f"Upload synth {split} pre-rendered", dry_run=args.dry_run
                )

    # 7. MUSDB18-HQ (default skip)
    if not args.skip_musdb:
        print("\n[Optional] MUSDB18-HQ:")
        musdb = BASE_DIR / "musdb18hq"
        upload_folder_with_log(api, musdb, "musdb18hq", repo_id,
                                "Upload MUSDB18-HQ", dry_run=args.dry_run)

    print()
    print("=" * 70)
    print(f"✓ Upload {'(DRY-RUN)' if args.dry_run else ''} done.")
    print(f"  Dataset: https://huggingface.co/datasets/{repo_id}")
    print()
    print("Colab дотор татахдаа:")
    print(f"  from huggingface_hub import snapshot_download")
    print(f"  snapshot_download(repo_id='{repo_id}', repo_type='dataset', local_dir='/content/data')")
    print("=" * 70)


if __name__ == "__main__":
    main()
