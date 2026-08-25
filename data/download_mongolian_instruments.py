"""
Монгол уламжлалт хөгжмийн зэмсгийн аудио өгөгдөл YouTube-с татах скрипт.
Зэмсэг: Морин хуур, Товшуур, Ятга, Лимбэ

    python download_mongolian_instruments.py                  # Бүгдийг татах
    python download_mongolian_instruments.py morin_khuur      # Зөвхөн морин хуур
    python download_mongolian_instruments.py tovshuur         # Зөвхөн товшуур
    python download_mongolian_instruments.py yatga            # Зөвхөн ятга
    python download_mongolian_instruments.py limbe            # Зөвхөн лимбэ
"""

import subprocess
import json
import os
import sys
import time
import random
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

# ============ Тохиргоо ============
# Үндсэн өгөгдлийн хавтас — одоо байгаа өгөгдөлтэй нэг дор хадгална
BASE_DIR = Path(__file__).parent / "mgl-music-instruments-main-data"
FFMPEG_DIR = Path(__file__).parent.parent / "ffmpeg"
MAX_RESULTS_PER_QUERY = 50
SAMPLE_RATE = 44100
AUDIO_FORMAT = "wav"
# Сургалтад тохиромжтой уртын хязгаар (секунд)
MIN_DURATION = 30
MAX_DURATION = 900

# ============ Хөгжмийн зэмсэг бүрийн хайлтын түлхүүр үгс ============
INSTRUMENTS = {
    "morin_khuur": {
        "name_mn": "Морин хуур",
        "name_en": "Morin Khuur",
        "queries": [
            # Монгол
            "морин хуур тоглолт",
            "морин хуур хөгжим",
            "морин хуур ая",
            "морин хуур solo",
            "морин хуурын нэг хөгжимдөрийн тоглолт",
            "морин хуур instrumental",
            "морин хуур дуу",
            "морин хуур концерт",
            "морин хуур уртын дуу",
            "морин хуур бүжиг",
            "морин хуур сургалт",
            "морин хуур ардын дуу",
            "морин хуур хосолсон",
            "морин хуур чуулга",
            "морин хуур жороо морь",
            "морин хуур таван хошуу мал",
            # Англи
            "morin khuur solo",
            "morin khuur performance",
            "morin khuur music",
            "morin khuur instrumental",
            "morin khuur traditional mongolian",
            "horse head fiddle solo",
            "morin khuur concert",
            "mongolian horse fiddle",
            "morin khuur playing",
            "morin khuur mongolia",
            "morin khuur live",
            "morin khuur ensemble",
            "morin khuur orchestra",
            "morin khuur lesson",
            "morin khuur practice",
            "mongolian fiddle traditional",
        ],
    },
    "tovshuur": {
        "name_mn": "Товшуур",
        "name_en": "Tovshuur",
        "queries": [
            # Монгол
            "товшуур тоглолт",
            "товшуур хөгжим",
            "товшуур ая",
            "товшуур solo",
            "товшуур instrumental",
            "товшуур дуу",
            "товшуур концерт",
            "товшуурын хөгжим",
            "монгол товшуур",
            "товшуур хөөмий",
            "товшуур сургалт",
            "товшуур ардын дуу",
            "товшуур баатарлаг туульс",
            "товшуур өндөр хуучир",
            # Англи
            "tovshuur solo",
            "tovshuur performance",
            "tovshuur music",
            "tovshuur instrumental",
            "tovshuur mongolian",
            "mongolian tovshuur playing",
            "topshuur music",
            "topshur mongolian",
            "tovshuur traditional",
            "mongolian lute tovshuur",
            "tovshuur live",
            "tovshuur ensemble",
            "tovshuur epic song",
            "tovshuur kazakh mongolia",
            "altai tovshuur",
        ],
    },
    "yatga": {
        "name_mn": "Ятга",
        "name_en": "Yatga",
        "queries": [
            # Монгол
            "ятга тоглолт",
            "ятга хөгжим",
            "ятга ая",
            "ятга solo",
            "ятга instrumental",
            "ятга дуу",
            "ятга концерт",
            "ятгын хөгжим",
            "монгол ятга",
            "ятга уртын дуу",
            "ятга сургалт",
            "ятга ардын дуу",
            "ятга ганц",
            "ятга чуулга",
            "ятга хуур",
            # Англи
            "yatga solo",
            "yatga performance",
            "yatga music",
            "yatga instrumental",
            "yatga mongolian",
            "mongolian yatga playing",
            "mongolian zither yatga",
            "yatga traditional",
            "mongolian yatga concert",
            "yatuga mongolian instrument",
            "yatga live",
            "yatga ensemble",
            "mongolian zither traditional",
            "yatga classical mongolia",
            "yatga lesson",
        ],
    },
    "limbe": {
        "name_mn": "Лимбэ",
        "name_en": "Limbe",
        "queries": [
            # Монгол
            "лимбэ тоглолт",
            "лимбэ хөгжим",
            "лимбэ ая",
            "лимбэ solo",
            "лимбэ instrumental",
            "лимбэ дуу",
            "лимбэ концерт",
            "лимбэ хөгжмийн тоглолт",
            "монгол лимбэ",
            "лимбэ уртын дуу",
            "лимбэ сургалт",
            "лимбэ ардын дуу",
            "лимбэ хосолсон",
            "лимбэ чуулга",
            "лимбэ бичлэг",
            "лимбэчин тоглолт",
            "лимбэдэх арга",
            # Англи
            "limbe solo",
            "limbe performance",
            "limbe music",
            "limbe instrumental",
            "limbe mongolian flute",
            "mongolian limbe playing",
            "mongolian flute limbe traditional",
            "limbe concert",
            "limbe long song",
            "mongolian transverse flute",
            "limbe live",
            "limbe ensemble",
            "limbe circular breathing",
            "mongolian flute solo",
            "limbe lesson",
        ],
    },
}


# ============ Функцууд ============

def search_youtube(query, max_results=50):
    """YouTube-с видео хайж мэдээллийг буцаана."""
    print(f"  🔍 '{query}' (max {max_results})...")
    cmd = [
        "yt-dlp",
        f"ytsearch{max_results}:{query}",
        "--flat-playlist",
        "--print", "%(id)s\t%(duration)s\t%(title)s",
        "--no-warnings",
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        videos = []
        for line in result.stdout.strip().split("\n"):
            if not line.strip():
                continue
            parts = line.split("\t", 2)
            if len(parts) >= 3:
                vid_id = parts[0].strip()
                title = parts[2].strip()
                try:
                    duration = int(float(parts[1]))
                except (ValueError, TypeError):
                    duration = 0
                videos.append({
                    "id": vid_id,
                    "title": title,
                    "duration": duration,
                    "url": f"https://www.youtube.com/watch?v={vid_id}",
                })
        print(f"    -> {len(videos)} видео олдлоо")
        return videos
    except subprocess.TimeoutExpired:
        print(f"    ⚠️ Хугацаа хэтэрлээ")
        return []
    except Exception as e:
        print(f"    ❌ Алдаа: {e}")
        return []


def filter_videos(videos, min_duration=MIN_DURATION, max_duration=MAX_DURATION):
    """Тогтоосон хугацааны хязгаарт таарах видеог шүүнэ."""
    filtered = []
    for v in videos:
        if v["duration"] == 0 or min_duration <= v["duration"] <= max_duration:
            filtered.append(v)
    return filtered


def download_audio(video, output_dir):
    """Нэг видеоны аудиог WAV болгож татна."""
    vid_id = video["id"]
    output_path = output_dir / f"{vid_id}.{AUDIO_FORMAT}"

    if output_path.exists():
        print(f"    ⏭️  Аль хэдийн татсан: {vid_id}")
        return True

    cmd = [
        "yt-dlp",
        video["url"],
        "--extract-audio",
        "--audio-format", AUDIO_FORMAT,
        "--audio-quality", "0",
        "--postprocessor-args", f"-ar {SAMPLE_RATE} -ac 1",
        "--ffmpeg-location", str(FFMPEG_DIR),
        "-o", str(output_dir / f"{vid_id}.%(ext)s"),
        "--no-playlist",
        "--no-warnings",
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if result.returncode == 0 and output_path.exists():
            print(f"    ✅ {video['title'][:60]}")
            return True
        else:
            # Заримдаа .wav биш .wav.wav үүсдэг — шалгаж залруулна
            for f in output_dir.glob(f"{vid_id}.*"):
                if f.suffix == f".{AUDIO_FORMAT}":
                    return True
            print(f"    ❌ Татаж чадсангүй: {vid_id}")
            return False
    except subprocess.TimeoutExpired:
        print(f"    ⚠️ Хугацаа хэтэрлээ: {vid_id}")
        return False
    except Exception as e:
        print(f"    ❌ Алдаа: {vid_id} - {e}")
        return False


def save_metadata(videos, output_dir, instrument_key):
    """Metadata JSON хадгална."""
    meta_path = output_dir / "metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(videos, f, ensure_ascii=False, indent=2)
    print(f"  📋 Metadata: {meta_path}")


def load_existing_metadata(output_dir):
    """Өмнө татсан видеонуудын ID-г ачаална."""
    meta_path = output_dir / "metadata.json"
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {v["id"] for v in data}
    return set()


def process_instrument(key, info):
    """Нэг хөгжмийн зэмсгийн бүх өгөгдлийг татна."""
    output_dir = BASE_DIR / key
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 60}")
    print(f"🎵 {info['name_mn']} ({info['name_en']})")
    print(f"   Хавтас: {output_dir}")
    print(f"{'=' * 60}")

    # Өмнө татсан ID-ууд
    existing_ids = load_existing_metadata(output_dir)
    if existing_ids:
        print(f"  📦 Өмнө татсан: {len(existing_ids)} видео")

    # 1. Хайлт
    all_videos = {}
    for query in info["queries"]:
        videos = search_youtube(query, MAX_RESULTS_PER_QUERY)
        videos = filter_videos(videos)
        for v in videos:
            if v["id"] not in all_videos:
                all_videos[v["id"]] = v
        time.sleep(random.uniform(2, 5))

    unique_videos = list(all_videos.values())
    new_count = sum(1 for v in unique_videos if v["id"] not in existing_ids)
    print(f"\n  📊 Давхардалгүй: {len(unique_videos)} | Шинэ: {new_count}")

    # 2. Татах
    success, fail = 0, 0
    for i, video in enumerate(unique_videos, 1):
        print(f"\n  [{i}/{len(unique_videos)}] {video['title'][:65]}")
        if download_audio(video, output_dir):
            video["downloaded"] = True
            success += 1
        else:
            video["downloaded"] = False
            fail += 1
        time.sleep(random.uniform(1, 3))

    # 3. Metadata
    save_metadata(unique_videos, output_dir, key)

    # 4. WAV файлуудыг тоолох
    wav_count = len(list(output_dir.glob(f"*.{AUDIO_FORMAT}")))

    print(f"\n  {'─' * 40}")
    print(f"  {info['name_mn']}: ✅ {success} амжилттай | ❌ {fail} алдаатай | 📁 Нийт WAV: {wav_count}")

    return {"instrument": key, "success": success, "fail": fail, "total_wav": wav_count}


def main():
    # Аргумент шалгах
    valid_keys = list(INSTRUMENTS.keys())
    selected = valid_keys  # default: бүгд

    if len(sys.argv) > 1:
        arg = sys.argv[1].lower()
        if arg in valid_keys:
            selected = [arg]
        elif arg in ("--help", "-h"):
            print(__doc__)
            return
        else:
            print(f"❌ Тодорхойгүй зэмсэг: '{arg}'")
            print(f"   Боломжит сонголт: {', '.join(valid_keys)}")
            return

    BASE_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("🎻 Монгол уламжлалт хөгжмийн зэмсгийн аудио өгөгдөл татах")
    print(f"   Формат: {AUDIO_FORMAT} | {SAMPLE_RATE}Hz | mono")
    print(f"   Хавтас: {BASE_DIR}")
    print(f"   Зэмсэг: {', '.join(INSTRUMENTS[k]['name_mn'] for k in selected)}")
    print("=" * 60)

    results = []
    for key in selected:
        result = process_instrument(key, INSTRUMENTS[key])
        results.append(result)

    # Нийт дүгнэлт
    print(f"\n{'=' * 60}")
    print("🎉 БҮГД ДУУСЛАА!")
    print(f"{'─' * 60}")
    total_success, total_fail, total_wav = 0, 0, 0
    for r in results:
        name = INSTRUMENTS[r["instrument"]]["name_mn"]
        print(f"  {name:12s}: ✅ {r['success']:4d} | ❌ {r['fail']:3d} | 📁 {r['total_wav']} WAV")
        total_success += r["success"]
        total_fail += r["fail"]
        total_wav += r["total_wav"]
    print(f"{'─' * 60}")
    print(f"  {'НИЙТ':12s}: ✅ {total_success:4d} | ❌ {total_fail:3d} | 📁 {total_wav} WAV")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
