"""
unified_pipeline_v4.ipynb-ийг үүсгэнэ.

PLAN_V4-ийн бүх phase нэг notebook доор:
  Phase 1' — QC v2.1 BSR-only strict, full dataset (HTDemucs хассан)
  Phase 2' — Manifest v3 with negative examples
  Phase 3' — Augmentation (heavy, ±5 semitones, mixture-level reverb)
  Phase 4' — Sanity checks (overfit-5, DataLoader, etc)
  Phase 4.5' — Baseline v2 re-do on V3 test set
  Phase 5' — BS-RoFormer 2-stem target training

Per-instrument QC → immediate HF upload (crash-resilient).
"""

import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

OUT = Path(__file__).parent / "unified_pipeline_v4.ipynb"


def md(text):
    return {"cell_type": "markdown", "id": f"md-{abs(hash(text)) % 10**9}", "metadata": {}, "source": text.splitlines(keepends=True) or [text]}

def code(text):
    return {"cell_type": "code", "id": f"code-{abs(hash(text)) % 10**9}", "metadata": {}, "execution_count": None, "outputs": [], "source": text.splitlines(keepends=True) or [text]}


cells = []

# ─────────────────────────────────────────────────
# Intro
# ─────────────────────────────────────────────────

cells.append(md("""\
# Unified Pipeline v4 — Morin Khuur Target Extraction

**PLAN_V4** дагуу бүх phase нэг notebook-д:

| Section | Phase | Үндсэн ажил | Хугацаа |
|---|---|---|---|
| 1 | Setup | Drive mount + HF auth + deps install | ~5 min |
| 2 | Phase 1' | QC v2.1 BSR-only, бүх 3 instrument + per-instr HF upload | ~1-1.5h |
| 3 | Phase 2' | Manifest v3 (Mongolian context + negative examples) | ~1 min |
| 4 | Phase 3' | Render test+val+train (~3500 recipe × 8s) | ~30-60 min |
| 5 | Phase 4' | Sanity checks (overfit-5, DataLoader test) | ~5 min |
| 6 | Phase 4.5' | Baseline v2 re-do (7 моделыг V3 test дээр) | ~30 min |
| 7 | Phase 5' | BS-RoFormer 2-stem training (морин хуур target) | ~6-12h |
| 8 | Eval | Test SDR + SI-SDR + subjective | ~10 min |

**Gov шинж тэмдэг:**
- Хөөмий ОРОХГҮЙ (vocals_ratio < 0.05 хатуу)
- Бүх raw файл дээр QC (V2 нь 206-д л ажилласан)
- Heavy augmentation (PitchShift ±5 semitones, mixture reverb, mastering)
- Negative examples (10% recipes target=silent)
- BS-RoFormer 2-stem PRIMARY (HTDemucs 5-stem CUT)
"""))

# ─────────────────────────────────────────────────
# 1. Setup
# ─────────────────────────────────────────────────

cells.append(md("## 1. Setup"))

cells.append(code("""\
%pip install -q huggingface_hub hf_transfer pyloudnorm librosa torchaudio soundfile \\
    audio-separator demucs \\
    torch-audiomentations pedalboard \\
    pandas tqdm tensorboard fast-bss-eval museval
"""))

cells.append(code("""\
%pip install -q ml_collections omegaconf==2.2.3 einops==0.8.1 timm==0.9.2 \\
    segmentation_models_pytorch==0.3.3 audiomentations==0.24.0 \\
    beartype==0.14.1 rotary_embedding_torch==0.3.5 \\
    transformers~=4.35.0 torchmetrics==0.11.4 \\
    auraloss torchseg accelerate prodigyopt \\
    torch_log_wmse torch_l1_snr loralib \\
    hyper_connections==0.1.11 spafe==0.3.2 \\
    bitsandbytes

# wandb сүүлд (protobuf conflict-аас сэргийлэх)
%pip install -q --upgrade wandb
"""))

cells.append(code("""\
import os
os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'
os.environ['WANDB_MODE'] = 'disabled'  # No tracking, fine-tune-д шаардлагагүй

from getpass import getpass
from pathlib import Path
import shutil, sys, time, json, subprocess

HF_TOKEN = getpass('HF token: ')
HF_USER = input('HF username: ').strip()
REPO_ID = f'{HF_USER}/mongolian_instruments_dataset'

from huggingface_hub import login, snapshot_download, HfApi
login(token=HF_TOKEN)
api = HfApi(token=HF_TOKEN)
print(f'Repo: {REPO_ID}')

WORK = Path('/content/work')
WORK.mkdir(exist_ok=True)
DATA = WORK / 'data'
DATA.mkdir(exist_ok=True)
SCRIPTS = WORK / 'scripts'
SCRIPTS.mkdir(exist_ok=True)
"""))

cells.append(code("""\
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA   : {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU    : {torch.cuda.get_device_name(0)}')
    vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f'VRAM   : {vram:.1f} GB')
"""))

cells.append(md("""\
### 1.2 Local Python script-уудыг upload

`audio_qc_v2.py`, `build_manifest_v2.py`, `render_synth_v2.py`, `augmentations.py`, `sanity_check.py`,
`config_bs_roformer_morin_khuur.yaml`-г Colab Files panel-руу `/content/` доор drag-drop.
Дараа дараах cell-ийг ажиллуулна."""))

cells.append(code("""\
# Local-аас Colab-руу зөөсөн файлуудыг SCRIPTS-руу зөөнө
to_copy = [
    'audio_qc_v2.py',
    'build_manifest_v2.py',
    'render_synth_v2.py',
    'augmentations.py',
    'sanity_check.py',
    'config_bs_roformer_morin_khuur.yaml',
]
for fn in to_copy:
    src = Path('/content') / fn
    if src.exists():
        shutil.copy(src, SCRIPTS / fn)
        print(f'  ✓ {fn}')
    else:
        print(f'  ✗ {fn} — Files panel-аас upload хий!')
"""))

# ─────────────────────────────────────────────────
# 2. Phase 1' — QC strict, full dataset
# ─────────────────────────────────────────────────

cells.append(md("""\
## 2. Phase 1' — QC v2.1 BSR-only, Full Dataset (~1-1.5h)

Бүх 3 зэмсгийн raw audio-г HF-аас татаад audio_qc_v2.py-аар strict QC ажиллуулна.
- **HTDemucs хассан** — зөвхөн BS-RoFormer (vocals ratio + pitch coverage)
- Vocals threshold: 0.05 (хатуу — хөөмий + дуу хоолой бүгд reject)
- Бүх raw файл дамжина (V2 нь 206/719 л боловсруулсан)
- **Per-instrument QC → шууд HF upload** (crash-resilient)
"""))

cells.append(code("""\
# Раw audio HF-аас татах. mgl-music-instruments-main-data folder format-аар хадгална
# (audio_qc_v2.py-н INPUT_ROOT тогтсон бүтэц)

RAW_DIR = DATA / 'mgl-music-instruments-main-data'
RAW_DIR.mkdir(exist_ok=True)

def download_raw(instrument: str):
    target = RAW_DIR / instrument
    if target.exists() and len(list(target.glob('*.wav'))) > 100:
        print(f'  [skip] {instrument} ({len(list(target.glob(\"*.wav\")))} files)')
        return
    print(f'  Downloading raw/{instrument}/ ...')
    tmp = WORK / '_hf_tmp' / instrument
    snapshot_download(
        repo_id=REPO_ID, repo_type='dataset',
        allow_patterns=[f'raw/{instrument}/*.wav'],
        local_dir=str(WORK / '_hf_tmp_root'),
    )
    src = WORK / '_hf_tmp_root' / 'raw' / instrument
    if src.exists():
        target.mkdir(exist_ok=True)
        for f in src.glob('*.wav'):
            f.rename(target / f.name)
        n = len(list(target.glob('*.wav')))
        print(f'  ✓ {instrument}: {n} files')

for instr in ['morin_khuur', 'yatga', 'limbe']:
    download_raw(instr)
"""))

cells.append(code("""\
# BS-RoFormer model татах (HTDemucs хассан — шаардлагагүй)
MODELS_DIR = WORK / 'models'
(MODELS_DIR / 'bs_roformer').mkdir(parents=True, exist_ok=True)

from audio_separator.separator import Separator
sep = Separator(output_dir='/tmp/_test', model_file_dir=str(MODELS_DIR / 'bs_roformer'), log_level=40)
sep.load_model(model_filename='model_bs_roformer_ep_317_sdr_12.9755.ckpt')
del sep
print('✓ BS-RoFormer татагдсан')
"""))

cells.append(code("""\
# Per-instrument QC → шууд HF upload (crash-resilient)
# Инструмент бүрийг QC хийсний ДАРАА шууд HF-руу upload → disconnect болсон ч
# өмнөх инструментийн үр дүн аль хэдийн HF-д хадгалагдсан байна.

shutil.copy(SCRIPTS / 'audio_qc_v2.py', DATA / 'audio_qc_v2.py')

def run_qc_and_upload(instr: str):
    print(f'\\n{\"=\"*60}\\n  QC + Upload: {instr}\\n{\"=\"*60}')

    # 1. QC ажиллуулах (--skip-existing: resume боломжтой)
    t0 = time.time()
    result = subprocess.run(
        [sys.executable, str(DATA / 'audio_qc_v2.py'), instr,
         '--device', 'cuda', '--skip-existing'],
        cwd=str(DATA), capture_output=False,
    )
    print(f'  QC elapsed: {(time.time()-t0)/60:.1f} min, exit={result.returncode}')

    clean_dir = DATA / f'clean_{instr}_v2'
    if clean_dir.exists():
        n = len(list(clean_dir.glob('*.wav')))
        total_mb = sum(f.stat().st_size for f in clean_dir.glob('*.wav')) / 1024**2
        print(f'  Clean: {n} segments, {total_mb:.1f} MB')

    # 2. Шууд HF-руу upload (энэ инструмент дууссан тул)
    if clean_dir.exists() and list(clean_dir.glob('*.wav')):
        print(f'  Uploading clean_{instr}_v2 to HF...')
        api.upload_folder(
            folder_path=str(clean_dir),
            path_in_repo=f'clean_{instr}_v2',
            repo_id=REPO_ID, repo_type='dataset',
            commit_message=f'Phase 1 V4: strict QC for {instr} (BSR-only, full dataset)',
        )
        print(f'  ✓ clean_{instr}_v2 uploaded')

    # 3. QC report upload
    rpt = DATA / f'qc_report_{instr}_v2.json'
    if rpt.exists():
        api.upload_file(
            path_or_fileobj=str(rpt),
            path_in_repo=f'reports/qc_report_{instr}_v2.json',
            repo_id=REPO_ID, repo_type='dataset',
            commit_message=f'QC report {instr} (v2.1 BSR-only)',
        )
        print(f'  ✓ QC report uploaded')

for instr in ['morin_khuur', 'yatga', 'limbe']:
    run_qc_and_upload(instr)

print('\\n✅ Phase 1\' бүрэн дуусав. Бүх clean audio + report HF-д хадгалагдсан.')
"""))

# ─────────────────────────────────────────────────
# 3. Phase 2' — Manifest v3
# ─────────────────────────────────────────────────

cells.append(md("""\
## 3. Phase 2' — Manifest v3 (Mongolian Context + Negative Examples)

`build_manifest_v2.py`-г ажиллуулж 3,500 recipe үүсгэнэ. Хөөмий ОРОХГҮЙ.
Negative examples 10% — model "silence output" сурна."""))

cells.append(code("""\
# MUSDB18-HQ-г Zenodo-аас татах (Phase 2 + Phase 5 шаардана)
MUSDB_DIR = DATA / 'musdb18hq'
if not MUSDB_DIR.exists() or not (MUSDB_DIR / 'train').exists():
    print('Downloading MUSDB18-HQ from Zenodo (~30 min, 5.9 GB)...')
    !cd /content/work/data && wget -q -O musdb18hq.zip 'https://zenodo.org/record/3338373/files/musdb18hq.zip'
    !cd /content/work/data && unzip -q musdb18hq.zip -d musdb18hq && rm musdb18hq.zip
    print('Done')
else:
    print('MUSDB18-HQ already downloaded')
n_train = len(list((MUSDB_DIR / 'train').iterdir())) if (MUSDB_DIR / 'train').exists() else 0
n_test = len(list((MUSDB_DIR / 'test').iterdir())) if (MUSDB_DIR / 'test').exists() else 0
print(f'MUSDB: train={n_train}, test={n_test}')
"""))

cells.append(code("""\
# Run manifest builder
shutil.copy(SCRIPTS / 'build_manifest_v2.py', DATA / 'build_manifest_v2.py')

result = subprocess.run(
    [sys.executable, str(DATA / 'build_manifest_v2.py'),
     '--base-dir', str(DATA),
     '--total', '3500',
     '--seed', '42'],
    capture_output=False,
)
print(f'Exit: {result.returncode}')

manifest_path = DATA / 'synth_dataset_v2' / 'manifest_morin_khuur_v2.json'
print(f'Manifest: {manifest_path} ({manifest_path.stat().st_size/1024**2:.2f} MB)')
"""))

# ─────────────────────────────────────────────────
# 4. Phase 3' — Render
# ─────────────────────────────────────────────────

cells.append(md("""\
## 4. Phase 3' — Render test + val + train (~30-60 min)

Synth mixture-уудыг disk-руу render. Train хэсгийг ч pre-render — augmentation нь
training-ийн үед on-the-fly хэрэглэгдэнэ."""))

cells.append(code("""\
shutil.copy(SCRIPTS / 'render_synth_v2.py', DATA / 'render_synth_v2.py')

result = subprocess.run(
    [sys.executable, str(DATA / 'render_synth_v2.py'),
     '--base-dir', str(DATA),
     '--splits', 'test', 'val', 'train'],
    capture_output=False,
)
print(f'Exit: {result.returncode}')

# Validate counts
for split in ['test', 'val', 'train']:
    folder = DATA / 'synth_dataset_v2' / split
    if folder.exists():
        n = sum(1 for _ in folder.iterdir() if _.is_dir())
        print(f'  {split}: {n} recipes rendered')
"""))

cells.append(code("""\
# Test + val-ыг HF-руу upload (train нь том, optional)
for split in ['test', 'val']:
    folder = DATA / 'synth_dataset_v2' / split
    if folder.exists():
        api.upload_folder(
            folder_path=str(folder),
            path_in_repo=f'synth_dataset_v2/{split}',
            repo_id=REPO_ID, repo_type='dataset',
            commit_message=f'V3 {split} (Mongolian context + negative)',
        )
        print(f'  ✓ {split} uploaded')

# Manifest ч upload
api.upload_file(
    path_or_fileobj=str(DATA / 'synth_dataset_v2' / 'manifest_morin_khuur_v2.json'),
    path_in_repo='synth_dataset_v2/manifest_morin_khuur_v2.json',
    repo_id=REPO_ID, repo_type='dataset',
    commit_message='V3 manifest',
)
"""))

# ─────────────────────────────────────────────────
# 5. Phase 4' — Sanity Checks
# ─────────────────────────────────────────────────

cells.append(md("""\
## 5. Phase 4' — Sanity Checks (training-ээс өмнө)

Overfit-5 test, DataLoader test, Forward pass test. Бүгд PASS гарвал training-руу шилжих аюулгүй."""))

cells.append(code("""\
shutil.copy(SCRIPTS / 'sanity_check.py', DATA / 'sanity_check.py')
shutil.copy(SCRIPTS / 'config_bs_roformer_morin_khuur.yaml', DATA / 'config.yaml')

result = subprocess.run(
    [sys.executable, str(DATA / 'sanity_check.py'),
     '--manifest', str(DATA / 'synth_dataset_v2' / 'manifest_morin_khuur_v2.json'),
     '--base-dir', str(DATA),
     '--config', str(DATA / 'config.yaml'),
     '--overfit-steps', '50',
     '--report', str(WORK / 'sanity_check_report.md')],
    capture_output=False,
)
print(f'\\nExit code: {result.returncode}  (0 = ALL PASS)')
print(f'Report: {WORK / \"sanity_check_report.md\"}')
"""))

# ─────────────────────────────────────────────────
# 6. Phase 5' — BS-RoFormer Training
# ─────────────────────────────────────────────────

cells.append(md("""\
## 6. Phase 5' — BS-RoFormer 2-stem Training

Үндсэн model fine-tune. `target_instrument: morin_khuur` (single-target), 2000 train recipe,
100 epoch, heavy augmentation. RTX PRO 6000-д ~6-10 цаг."""))

cells.append(code("""\
# ZFTurbo репог clone (хэрвээ үгүй бол)
ZFTURBO = WORK / 'zfturbo'
if not ZFTURBO.exists():
    !cd /content/work && git clone --depth 1 https://github.com/ZFTurbo/Music-Source-Separation-Training.git zfturbo
print(f'ZFTurbo: {ZFTURBO.exists()}')

# train.py-г wandb-optional болгож patch
train_py = ZFTURBO / 'train.py'
content = train_py.read_text(encoding='utf-8')
if 'import wandb' in content and 'try:\\n    import wandb' not in content:
    content = content.replace(
        'import wandb',
        'try:\\n    import wandb\\nexcept (ImportError, Exception) as _e:\\n    print(f\"wandb skipped: {_e}\")\\n    wandb = None',
        1
    )
    train_py.write_text(content, encoding='utf-8')
    print('✓ train.py wandb-optional')

# ============================================================
# КРИТИК FIX: EMA-ийг train.py-руу хатуу force-disable
# ============================================================
# BS-RoFormer-ийн RoPE positional encoding buffer-ууд warm start checkpoint-аас
# late-init болдог тул EMA AveragedModel-ийн initial buffer (scalar) ≠
# post-load buffer (shape [517, 64]) → update_parameters crash.
# Config-аас ema_momentum=0 байх ёстой ч failsafe-аар train.py-руу ч hardcode.
content = train_py.read_text(encoding='utf-8')
if 'if hasattr(config.training, \\'ema_momentum\\') and config.training.ema_momentum > 0:' in content \\
   and '_EMA_FORCE_DISABLED' not in content:
    content = content.replace(
        'if hasattr(config.training, \\'ema_momentum\\') and config.training.ema_momentum > 0:',
        '_EMA_FORCE_DISABLED = True  # diploma fix: BS-RoFormer + warm start buffer mismatch\\n'
        '    if (not _EMA_FORCE_DISABLED) and hasattr(config.training, \\'ema_momentum\\') and config.training.ema_momentum > 0:',
    )
    train_py.write_text(content, encoding='utf-8')
    print('✓ train.py EMA force-disabled (failsafe)')
else:
    print('ⓘ train.py EMA patch already applied or pattern not found')

# ZFTurbo BS-RoFormer uses beartype and requires tuple fields. Keep config.yaml
# as safe plain YAML, then convert only at model construction time.
settings_py = ZFTURBO / 'utils' / 'settings.py'
settings_content = settings_py.read_text(encoding='utf-8')
settings_original = settings_content
helper = (
    "\\n"
    "def _roformer_model_kwargs(model_cfg):\\n"
    "    kwargs = dict(model_cfg)\\n"
    "    for key in ('freqs_per_bands', 'multi_stft_resolutions_window_sizes'):\\n"
    "        if key in kwargs and isinstance(kwargs[key], list):\\n"
    "            kwargs[key] = tuple(kwargs[key])\\n"
    "    return kwargs\\n"
)
if '_roformer_model_kwargs' not in settings_content:
    settings_content = settings_content.replace(
        "\\ndef get_model_from_config(model_type: str, config_path: str)",
        helper + "\\ndef get_model_from_config(model_type: str, config_path: str)",
        1,
    )

for cls_name in ('MelBandRoformer', 'MelBandConformer', 'BSRoformer', 'BSConformer'):
    settings_content = settings_content.replace(
        f"model = {cls_name}(**dict(config.model))",
        f"model = {cls_name}(**_roformer_model_kwargs(config.model))",
    )

if settings_content != settings_original:
    settings_py.write_text(settings_content, encoding='utf-8')
    print('✓ settings.py RoFormer tuple patch')

# Pretrained checkpoint татах (BS-RoFormer vocals, SDR 12.98 dB)
PRETRAINED = WORK / 'pretrained'
PRETRAINED.mkdir(exist_ok=True)
ckpt = PRETRAINED / 'bs_roformer_vocals.ckpt'
if not ckpt.exists():
    print('Downloading pretrained BS-RoFormer (vocals)...')
    import urllib.request
    # Viperx-ийн опен checkpoint (UVR community-аар суурилсан)
    url = 'https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/model_bs_roformer_ep_317_sdr_12.9755.ckpt'
    urllib.request.urlretrieve(url, str(ckpt))
print(f'Pretrained: {ckpt} ({ckpt.stat().st_size/1024**2:.1f} MB)')
"""))

cells.append(code("""\
# Config-ыг ШИНЭЭР SCRIPTS-аас copy + sanitize + EMA force-disable + auto-tune
import yaml
import torch
import gc

# Clear GPU memory from previous runs
gc.collect()
torch.cuda.empty_cache()

config_file = DATA / 'config.yaml'
# ВАЖНО: Шинэчилсэн config-ыг ВСЕГДА re-copy (cached old version байх магадлалтай)
shutil.copy(SCRIPTS / 'config_bs_roformer_morin_khuur.yaml', config_file)

# !!python/tuple-ыг хасах (yaml.safe_load дэмждэггүй)
cfg_text = config_file.read_text(encoding='utf-8').replace('!!python/tuple', '')
cfg = yaml.safe_load(cfg_text)

# ============================================================
# КРИТИК: EMA force-disable
# ============================================================
# ZFTurbo нь use_ema flag-ыг тоохгүй. Зөвхөн ema_momentum > 0 шалгуурыг ашигладаг.
# BS-RoFormer + warm start checkpoint хослолд EMA buffer mismatch crash гарна.
cfg['training']['ema_momentum'] = 0.0
cfg['training']['use_ema'] = False

# VRAM-аас хамаарч batch_size auto-tune
vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
if vram >= 70:
    bs, ga = 16, 1
elif vram >= 35:
    bs, ga = 10, 1
elif vram >= 22:
    bs, ga = 6, 2
elif vram >= 14:
    bs, ga = 4, 4
else:
    bs, ga = 2, 8

cfg['training']['batch_size'] = bs
cfg['training']['gradient_accumulation_steps'] = ga

with open(config_file, 'w', encoding='utf-8') as f:
    yaml.safe_dump(cfg, f, default_flow_style=False, sort_keys=False)

print(f'VRAM {vram:.1f} GB → batch_size={bs}, grad_accum={ga} (effective {bs*ga})')
print(f'  ema_momentum     : {cfg[\"training\"][\"ema_momentum\"]}  (EMA disabled)')
print(f'  multi_stft_weight: {cfg[\"model\"].get(\"multi_stft_resolution_loss_weight\")}')
print(f'  mixup            : {cfg[\"augmentations\"].get(\"mixup\")}')
print(f'  target_instrument: {cfg[\"training\"][\"target_instrument\"]}')
"""))

cells.append(code("""\
# Training command — Local /content/work/results/ дотор хадгална
# Drive-руу background thread-ээр sync хийнэ (session disconnect-аас сэргийлнэ)
RESULTS = WORK / 'results' / 'bs_roformer_morin_khuur'
RESULTS.mkdir(parents=True, exist_ok=True)

# Resume logic
existing = sorted(RESULTS.glob('*.ckpt'))
start_ckpt = str(existing[-1]) if existing else str(ckpt)
print(f'Start checkpoint: {start_ckpt}')

cmd = [
    sys.executable, str(ZFTURBO / 'train.py'),
    '--model_type', 'bs_roformer',
    '--config_path', str(DATA / 'config.yaml'),
    '--start_check_point', start_ckpt,
    '--results_path', str(RESULTS),
    '--data_path', str(DATA / 'synth_dataset_v2' / 'train'),
    '--valid_path', str(DATA / 'synth_dataset_v2' / 'val'),
    '--num_workers', '4',
    '--device_ids', '0',
    '--dataset_type', '1',
    '--metrics', 'sdr', 'si_sdr',
]
print('Train command:')
print(' '.join(cmd))
"""))

cells.append(md("""\
### 6.1 Drive sync background thread (crash-resilience)

Training дунд **5 минут тутамд** checkpoint-уудыг Drive-руу sync хийнэ. Session disconnect / quota дуусахад өмнөх checkpoint-ууд Drive-д хадгалагдсан байна → дараагийн session-д шууд resume хийх боломжтой."""))

cells.append(code("""\
# Optional: Drive mount + background sync (crash-resilience)
ENABLE_DRIVE_SYNC = True   # False болгож idle Drive-гүй ажиллах боломжтой

if ENABLE_DRIVE_SYNC:
    try:
        from google.colab import drive
        drive.mount('/content/drive', force_remount=False)
        DRIVE_RESULTS = Path('/content/drive/MyDrive/StemSplit/training_v4/bs_roformer_morin_khuur')
        DRIVE_RESULTS.mkdir(parents=True, exist_ok=True)

        import threading, subprocess as sp, time as _time

        def _drive_sync_loop():
            while True:
                try:
                    sp.run([
                        'rsync', '-a', '--delete',
                        str(RESULTS) + '/',
                        str(DRIVE_RESULTS) + '/',
                    ], check=False, timeout=180)
                except Exception:
                    pass
                _time.sleep(300)  # 5 min

        _sync_thread = threading.Thread(target=_drive_sync_loop, daemon=True)
        _sync_thread.start()
        print(f'✓ Drive sync started: {RESULTS} → {DRIVE_RESULTS} (every 5 min)')
        # Resume — Drive-аас байгаа checkpoint-ыг local-руу буцаах
        existing_drive = sorted(DRIVE_RESULTS.glob('*.ckpt'))
        existing_local = sorted(RESULTS.glob('*.ckpt'))
        if existing_drive and not existing_local:
            print(f'⚡ Drive-аас {len(existing_drive)} checkpoint-уудыг resume...')
            sp.run(['rsync', '-a', str(DRIVE_RESULTS) + '/', str(RESULTS) + '/'])
            existing = sorted(RESULTS.glob('*.ckpt'))
            if existing:
                cmd[cmd.index('--start_check_point') + 1] = str(existing[-1])
                print(f'  ✓ Resume from: {existing[-1].name}')
    except Exception as e:
        print(f'⚠ Drive sync skipped: {e}')
"""))

cells.append(code("""\
# ============================================================
# ТРАЙНИНГ ЭХЛҮҮЛЭХ (long-running)
# ============================================================
# Subprocess.Popen ашиглаж log-ыг real-time stream хийнэ
import subprocess
import sys

print('=' * 60)
print('  Training start...')
print('=' * 60)
try:
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    for line in process.stdout:
        print(line, end='')
    process.wait()
    if process.returncode != 0:
        print(f'\\n[!] Training failed with exit code {process.returncode}')
    else:
        print('\\n✓ Training completed')
except KeyboardInterrupt:
    print('\\n⚠ Interrupted by user. Checkpoint-ууд хадгалагдсан байна.')
    process.terminate()
except Exception as e:
    print(f'An error occurred: {e}')
"""))

cells.append(code("""\
# Сүүлийн checkpoint-ыг HF-руу upload (manual)
latest = sorted(RESULTS.glob('*.ckpt'))
if latest:
    final_ckpt = latest[-1]
    print(f'Uploading final checkpoint to HF: {final_ckpt.name} ({final_ckpt.stat().st_size/1024**2:.1f} MB)')
    api.upload_file(
        path_or_fileobj=str(final_ckpt),
        path_in_repo=f'checkpoints/bs_roformer_morin_khuur/{final_ckpt.name}',
        repo_id=REPO_ID, repo_type='dataset',
        commit_message=f'BS-RoFormer trained checkpoint ({final_ckpt.name})',
    )
    print(f'  ✓ Uploaded: https://huggingface.co/datasets/{REPO_ID}/blob/main/checkpoints/bs_roformer_morin_khuur/{final_ckpt.name}')
else:
    print('No checkpoint yet')
"""))

# ─────────────────────────────────────────────────
# 7. Evaluation
# ─────────────────────────────────────────────────

cells.append(md("""\
## 7. Final Evaluation — Test SDR + SI-SDR

ZFTurbo's `valid.py`-аар test 350 recipe дээр SDR + SI-SDR хэмжинэ."""))

cells.append(code("""\
# Latest checkpoint-аар test 350-д eval
latest_ckpts = sorted(RESULTS.glob('*.ckpt'))
if latest_ckpts:
    final_ckpt = str(latest_ckpts[-1])
    print(f'Eval with: {final_ckpt}')

    eval_cmd = [
        sys.executable, str(ZFTURBO / 'valid.py'),
        '--model_type', 'bs_roformer',
        '--config_path', str(DATA / 'config.yaml'),
        '--start_check_point', final_ckpt,
        '--valid_path', str(DATA / 'synth_dataset_v2' / 'test'),
        '--store_dir', str(RESULTS / 'test_eval'),
        '--device_ids', '0',
        '--metrics', 'sdr', 'si_sdr',
    ]
    subprocess.run(eval_cmd, capture_output=False)
else:
    print('No checkpoint yet — train first')
"""))

cells.append(md("""\
## 8. Wrap-up

Үр дүн `/content/drive/MyDrive/StemSplit/training_v4/bs_roformer_morin_khuur/` дотор:
- `*.ckpt` — checkpoint
- `test_eval/` — final SDR per-recipe

Дараагийн алхам:
- Real-world inference pipeline (Phase 7')
- Subjective MOS evaluation (3 evaluator × 5 clip)
- Master comparison table + Latex
"""))

# ─────────────────────────────────────────────────
# Build
# ─────────────────────────────────────────────────

nb = {
    "cells": cells,
    "metadata": {
        "colab": {"provenance": [], "gpuType": "A100"},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print(f"✓ Notebook үүсгэлээ: {OUT}")
print(f"  cells: {len(cells)}")
print(f"  size: {OUT.stat().st_size/1024:.1f} KB")
