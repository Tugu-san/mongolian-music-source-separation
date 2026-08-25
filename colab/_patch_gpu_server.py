"""
gpu_server.ipynb-руу morin_khuur_v4 model + bs_roformer_target engine нэмэх patch.
Энэ скриптийг нэг л удаа ажиллуулна — нотбукийг in-place зөв edit хийнэ.

Run:
    python _patch_gpu_server.py
"""
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

NB_PATH = Path(__file__).parent / "gpu_server.ipynb"

with open(NB_PATH, encoding="utf-8") as f:
    nb = json.load(f)


def cell_source(idx: int) -> str:
    c = nb["cells"][idx]
    s = c.get("source", "")
    return "".join(s) if isinstance(s, list) else s


def set_cell_source(idx: int, new_src: str):
    nb["cells"][idx]["source"] = new_src.splitlines(keepends=True)


# ─────────────────────────────────────────────────
# 1. Cell 9 (model download) — add morin_khuur_v4 to Drive
# ─────────────────────────────────────────────────
cell9 = cell_source(9)
# Append morin_khuur_v4 setup at end (Drive folder expected to contain it)
if "morin_khuur_v4" not in cell9:
    addition = """

# ── Morin Khuur V4 (Diploma fine-tuned BS-RoFormer 2-stem) ──
# User-ийн training_result-аас Drive-руу copy хийгдсэн байх ёстой:
#   /content/drive/MyDrive/StemSplit/models/bs_roformer_morin_khuur/
#       ├── last_bs_roformer.ckpt
#       └── config.yaml
v4_dir = MODELS_DIR / 'bs_roformer_morin_khuur'
v4_dir.mkdir(parents=True, exist_ok=True)
v4_ckpt = v4_dir / 'last_bs_roformer.ckpt'
v4_cfg = v4_dir / 'config.yaml'
if v4_ckpt.exists() and v4_cfg.exists():
    print(f'[ok] morin_khuur_v4: {v4_ckpt.stat().st_size/1024**2:.1f} MB checkpoint')
else:
    print(f'⚠ morin_khuur_v4 хоосон. Drive-н {v4_dir}-руу:')
    print(f'   - last_bs_roformer.ckpt')
    print(f'   - config.yaml (config_bs_roformer_morin_khuur_INFER.yaml-аас copy)')

# ── ZFTurbo репог Drive-аас clone (BSRoformer class-руу хэрэгтэй) ──
ZFTURBO_DIR = MODELS_DIR.parent / 'zfturbo'
if not (ZFTURBO_DIR / 'models' / 'bs_roformer' / 'bs_roformer.py').exists():
    print('Cloning ZFTurbo (BS-RoFormer source)...')
    subprocess.run(['git', 'clone', '--depth', '1',
                    'https://github.com/ZFTurbo/Music-Source-Separation-Training.git',
                    str(ZFTURBO_DIR)], check=False)
print(f'ZFTurbo: {ZFTURBO_DIR}')
"""
    set_cell_source(9, cell9 + addition)
    print("✓ Cell 9 patched (morin_khuur_v4 Drive setup + ZFTurbo clone)")
else:
    print("ⓘ Cell 9 already has morin_khuur_v4")


# ─────────────────────────────────────────────────
# 2. Cell 11 (server logic) — add MODELS entry, engine, function
# ─────────────────────────────────────────────────
cell11 = cell_source(11)

# Patch 2a: Add morin_khuur_v4 to MODELS dict (before closing })
if "'morin_khuur_v4'" not in cell11:
    cell11 = cell11.replace(
        "    'open_unmix': {\n        'name': 'Open-Unmix (UMXL)',\n        'engine': 'openunmix',\n        'model_id': 'umxl',\n        'folder': 'open_unmix',\n        'description': 'Open-Unmix UMXL — Судалгааны baseline',\n        'sdr': '~6.3 dB',\n        'speed': 'Хурдан',\n        'stems': ['vocals', 'drums', 'bass', 'other'],\n        'category': 'openunmix',\n    },\n}",
        "    'open_unmix': {\n        'name': 'Open-Unmix (UMXL)',\n        'engine': 'openunmix',\n        'model_id': 'umxl',\n        'folder': 'open_unmix',\n        'description': 'Open-Unmix UMXL — Судалгааны baseline',\n        'sdr': '~6.3 dB',\n        'speed': 'Хурдан',\n        'stems': ['vocals', 'drums', 'bass', 'other'],\n        'category': 'openunmix',\n    },\n    # ─── V4 Diploma — Морин хуурын fine-tuned BS-RoFormer ───\n    'morin_khuur_v4': {\n        'name': 'Морин хуур (V4 Diploma)',\n        'engine': 'bs_roformer_target',\n        'model_id': 'last_bs_roformer.ckpt',\n        'config_file': 'config.yaml',\n        'folder': 'bs_roformer_morin_khuur',\n        'description': 'BS-RoFormer fine-tuned for Mongolian morin khuur target extraction (Diploma 2026)',\n        'sdr': '~8.6 dB',\n        'speed': 'Дунд',\n        'stems': ['morin_khuur', 'accompaniment'],\n        'category': 'diploma_v4',\n    },\n}",
    )
    print("✓ Added morin_khuur_v4 to MODELS dict")
else:
    print("ⓘ MODELS already has morin_khuur_v4")

# Patch 2b: STEM_LABELS — add accompaniment + morin_khuur
if "'accompaniment'" not in cell11:
    cell11 = cell11.replace(
        "    'instrumental': {'en': 'Instrumental', 'mn': 'Хөгжмийн зэмсэг'},\n}",
        "    'instrumental': {'en': 'Instrumental', 'mn': 'Хөгжмийн зэмсэг'},\n    'morin_khuur':   {'en': 'Morin Khuur',  'mn': 'Морин хуур'},\n    'accompaniment': {'en': 'Accompaniment', 'mn': 'Дагалдах хөгжим'},\n}",
    )
    print("✓ Added morin_khuur + accompaniment to STEM_LABELS")
else:
    print("ⓘ STEM_LABELS already updated")

# Patch 2c: check_engine — add bs_roformer_target
if "'bs_roformer_target'" not in cell11:
    cell11 = cell11.replace(
        "        elif engine == 'openunmix':\n            import openunmix; return True\n    except ImportError:",
        "        elif engine == 'openunmix':\n            import openunmix; return True\n        elif engine == 'bs_roformer_target':\n            import torch  # noqa\n            import yaml   # noqa\n            return True\n    except ImportError:",
    )
    print("✓ check_engine: bs_roformer_target route added")
else:
    print("ⓘ check_engine already updated")

# Patch 2d: Engine routing in /api/separate — add bs_roformer_target
if "elif engine == 'bs_roformer_target':" not in cell11:
    cell11 = cell11.replace(
        "        elif engine == 'openunmix':\n            stem_files = run_openunmix(file_path, model_info, out_dir)\n",
        "        elif engine == 'openunmix':\n            stem_files = run_openunmix(file_path, model_info, out_dir)\n        elif engine == 'bs_roformer_target':\n            stem_files = run_bs_roformer_target(file_path, model_info, out_dir)\n",
    )
    print("✓ Engine routing: bs_roformer_target case added")
else:
    print("ⓘ Engine routing already has bs_roformer_target")

# Patch 2e: Update normalize_stem_key to recognize morin_khuur + accompaniment
if "'morin_khuur', 'accompaniment'" not in cell11:
    cell11 = cell11.replace(
        "    for key in ['vocals', 'drums', 'bass', 'guitar', 'piano', 'other', 'instrumental']:",
        "    for key in ['morin_khuur', 'accompaniment', 'vocals', 'drums', 'bass', 'guitar', 'piano', 'other', 'instrumental']:",
    )
    print("✓ normalize_stem_key updated")

# Patch 2f: Add run_bs_roformer_target function (after run_openunmix)
if "def run_bs_roformer_target(" not in cell11:
    # Find marker — end of run_openunmix function
    func_to_add = '''


# ─── Engine: BS-RoFormer Target Extraction (V4 Diploma — морин хуур) ───
_BSROFORMER_TARGET_CACHE = {}


def _safe_yaml_load(config_path: Path) -> dict:
    """!!python/tuple tag-ийг хасч safe_load."""
    import yaml
    text = config_path.read_text(encoding='utf-8').replace('!!python/tuple', '')
    return yaml.safe_load(text)


def _load_bs_roformer_target_model(model_info: dict):
    """Module-level cache-аас model load (нэг л удаа CUDA-руу)."""
    cache_key = model_info['folder']
    if cache_key in _BSROFORMER_TARGET_CACHE:
        return _BSROFORMER_TARGET_CACHE[cache_key]

    import torch
    # ZFTurbo path-уудыг хайна (Drive-аас clone хийсэн нь сонгуултын дэргэд байх ёстой)
    zfturbo_candidates = [
        MODELS_DIR.parent / 'zfturbo',
        Path('/content/work/zfturbo'),
        Path('/content/zfturbo'),
    ]
    zfturbo_dir = None
    for p in zfturbo_candidates:
        if (p / 'models' / 'bs_roformer' / 'bs_roformer.py').exists():
            zfturbo_dir = p
            break
    if zfturbo_dir is None:
        raise RuntimeError(f'ZFTurbo олдсонгүй. Хайсан: {zfturbo_candidates}')
    if str(zfturbo_dir) not in sys.path:
        sys.path.insert(0, str(zfturbo_dir))
    from models.bs_roformer.bs_roformer import BSRoformer

    model_dir = get_model_dir(model_info)
    config_path = model_dir / model_info.get('config_file', 'config.yaml')
    ckpt_path = model_dir / model_info['model_id']
    if not ckpt_path.exists():
        raise RuntimeError(f'Checkpoint олдсонгүй: {ckpt_path}')
    if not config_path.exists():
        raise RuntimeError(f'Config олдсонгүй: {config_path}')

    cfg = _safe_yaml_load(config_path)
    model_cfg = dict(cfg['model'])
    for key in ('freqs_per_bands', 'multi_stft_resolutions_window_sizes'):
        if key in model_cfg and isinstance(model_cfg[key], list):
            model_cfg[key] = tuple(model_cfg[key])

    logger.info(f'Loading BSRoformer V4: {ckpt_path.name} ({ckpt_path.stat().st_size/1024**2:.1f} MB)')
    model = BSRoformer(**model_cfg)

    ckpt = torch.load(str(ckpt_path), map_location='cpu', weights_only=False)
    if isinstance(ckpt, dict):
        state = ckpt.get('model_state_dict') or ckpt.get('state_dict') or ckpt.get('state') or ckpt
    else:
        state = ckpt
    state = {k.replace('module.', ''): v for k, v in state.items()}
    model.load_state_dict(state, strict=False)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device).eval()

    bundle = {
        'model': model,
        'device': device,
        'chunk_size': int(cfg['audio']['chunk_size']),
        'sample_rate': int(cfg['audio']['sample_rate']),
        'target_name': cfg['training'].get('target_instrument', 'morin_khuur'),
    }
    _BSROFORMER_TARGET_CACHE[cache_key] = bundle
    logger.info(f'BSRoformer V4 cached on {device}, chunk={bundle["chunk_size"]}, target={bundle["target_name"]}')
    return bundle


def run_bs_roformer_target(file_path: Path, model_info: dict, out_dir: Path) -> list:
    """BS-RoFormer 2-stem target extraction — морин хуур / accompaniment."""
    import torch
    import torch.nn.functional as F
    import torchaudio
    import soundfile as sf
    import numpy as np

    stems_dir = out_dir / 'stems'
    stems_dir.mkdir(parents=True, exist_ok=True)

    bundle = _load_bs_roformer_target_model(model_info)
    model = bundle['model']
    device = bundle['device']
    chunk_size = bundle['chunk_size']
    sr = bundle['sample_rate']
    target_name = bundle['target_name']

    # Load + resample + stereo
    audio_np, src_sr = sf.read(str(file_path), dtype='float32', always_2d=True)
    audio = torch.from_numpy(audio_np.T)
    if src_sr != sr:
        audio = torchaudio.functional.resample(audio, src_sr, sr)
    if audio.shape[0] == 1:
        audio = audio.repeat(2, 1)
    elif audio.shape[0] > 2:
        audio = audio[:2]

    audio = audio.to(device)
    T = audio.shape[-1]
    overlap = 0.5
    hop = max(1, int(chunk_size * (1 - overlap)))
    pad = (chunk_size - (T % hop)) % hop if T % hop != 0 else 0
    audio_padded = F.pad(audio, (0, pad)) if pad > 0 else audio
    n_chunks = (audio_padded.shape[-1] - chunk_size) // hop + 1

    output = torch.zeros_like(audio_padded)
    weights = torch.zeros(audio_padded.shape[-1], device=device)
    window = torch.hann_window(chunk_size, device=device)

    with torch.no_grad():
        for i in range(n_chunks):
            s = i * hop
            chunk = audio_padded[:, s:s + chunk_size].unsqueeze(0)
            pred = model(chunk)
            if pred.dim() == 4:
                pred = pred[:, 0]
            output[:, s:s + chunk_size] += pred[0] * window
            weights[s:s + chunk_size] += window

    weights = weights.clamp(min=1e-8)
    target = (output / weights)[:, :T].cpu()
    accompaniment = audio[:, :T].cpu() - target

    target_out = stems_dir / f'{target_name}.wav'
    accomp_out = stems_dir / 'accompaniment.wav'
    sf.write(str(target_out), target.T.numpy(), sr, subtype='PCM_16')
    sf.write(str(accomp_out), accompaniment.T.numpy(), sr, subtype='PCM_16')
    return [target_out, accomp_out]'''

    # Append at the end of cell 11 (after run_openunmix function)
    cell11 = cell11.rstrip() + func_to_add + "\n"
    print("✓ run_bs_roformer_target function added")
else:
    print("ⓘ run_bs_roformer_target already exists")

set_cell_source(11, cell11)


# ─────────────────────────────────────────────────
# Save
# ─────────────────────────────────────────────────
with open(NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print(f"\n✓ {NB_PATH} patched ({sum(len(''.join(c.get('source', []))) for c in nb['cells'])} chars total)")
