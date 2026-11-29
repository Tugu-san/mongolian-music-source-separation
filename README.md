# Морин хуурын дууг ялгах систем

> Хольсон хөгжмийн бичлэгээс **морин хуурын** дууг гүн сургалтын аргаар салгаж авах систем.
> **BS-RoFormer** архитектурт fine-tune хийж, **SDR +8.58 dB** үр дүнд хүрсэн.

ШУТИС-ийн Өгөгдлийн Ухааны бакалаврын дипломын ажил · 2026

![SDR](https://img.shields.io/badge/SDR-+8.58_dB-2ea44f?style=flat-square)
![Baseline](https://img.shields.io/badge/Суурь_үзүүлэлтээс-+4.83_dB-1f6feb?style=flat-square)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/🤗_HuggingFace-Dataset-FFD21E?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)

---

## Асуудал

Хөгжмийн эх үүсвэр ялгах (*Music Source Separation*) загварууд бүгд барууны хөгжмийн
өгөгдөл дээр сургагдсан байдаг. Тэдгээрийн ялгаж чаддаг 4 хэсэг нь `vocals / drums / bass / other`
— монголын уламжлалт хөгжмийн зэмсэг **энэ ангилалд огт багтдаггүй**.

Тиймээс бэлэн загварыг морин хуур дээр шууд ажиллуулахад:

- морин хуурын дуу `other` хэсэгт хаягдаж, бусад зэмсэгтэй хольцолдоно;
- зарим загвар бүр **сөрөг үр дүн** үзүүлдэг (HTDemucs 6S → **−5.64 dB**).

Энэ ажил морин хуурыг **тусдаа target** болгон таних загварыг бүтээхэд зориулагдсан.

---

## Гол үр дүн

| Үзүүлэлт | Суурь загвар (zero-shot) | **Fine-tune хийсэн (энэ ажил)** | Ялгаа |
|---|---|---|---|
| **SDR** | +3.75 dB *(Open-Unmix UMXL)* | **+8.58 dB** | **+4.83 dB** |
| **SI-SDR** | — | **+7.19 dB** | — |

> Хэмжилтийн эх файл → [`training/training_result/results.txt`](training/training_result/results.txt)
> (`museval`, `num_overlap=4`; SDR-ийн стандарт хазайлт 6.26 — хольцын төрлөөс ихээхэн хамаарна)

### Бэлэн 7 загварын zero-shot харьцуулалт

250 хольц дээр морин хуурын дууг гаргаж авах чадварыг хэмжсэн
(бүрэн хүснэгт → [`baselines/summary.csv`](baselines/summary.csv)):

| Загвар | Архитектур | Морин хуурын SDR |
|---|---|---|
| **Open-Unmix UMXL** | LSTM | **+3.75 dB** ← хамгийн сайн |
| Mel-RoFormer | Mel + RoPE | +2.30 dB |
| BS-RoFormer | Band-Split + RoPE | +2.06 dB |
| MDX-Net Inst HQ 3 | TFC-TDF | +1.84 dB |
| HTDemucs | Hybrid Transformer | +0.88 dB |
| HTDemucs FT | + per-source fine-tune | +0.78 dB |
| **HTDemucs 6S** | + guitar/piano | **−5.64 dB** ⚠️ |

![Суурь загваруудын харьцуулалт](docs/baseline_summary.png)

**HTDemucs 6S-ийн сөрөг үр дүн** нь энэ ажлын нэг сонирхолтой олдвор. Уг загварт нэмэгдсэн
`guitar` болон `piano` толгойнууд морин хуурын overtone-оор баялаг тембрийг өөр рүүгээ татаж
авдаг — өөрөөр хэлбэл **сургалтын сөрөг шилжилт** (*negative transfer*) үүсдэг.
Морин хуурын дуу `guitar` хэсэгт −6.93 dB, `piano` хэсэгт −10.07 dB-ээр «алдагддаг».

---

## Дамжлага

```
1. Өгөгдөл цуглуулах        yt-dlp → YouTube-аас 2,353 бичлэг (4 зэмсэг, 168.6 цаг)
          ↓                  download_mongolian_instruments.py
2. Давхардал арилгах        SHA-256 + video ID
          ↓                  deduplicate_audio.py
3. Чанарын шүүлт (QC)       гулсах цонх 10 сек / 5 сек давхцалтай
          ↓                  audio_qc_v2.py
                             ├─ дуучны дуу байгаа эсэх (BS-RoFormer, RMS < 0.05)
                             ├─ бөмбөр / басс байгаа эсэх (HTDemucs)
                             └─ өндрийн бүрхэлт (librosa.pyin, 80–1500 Hz, > 60%)
                             ҮР ДҮН: 205 бичлэгээс 122 цэвэр → 260 сегмент = 3.39 цаг
          ↓
4. Синтетик хольц үүсгэх    3,500 жор — монголын хөгжмийн контекстийг тусгасан
          ↓                  render_synth_v2.py + build_manifest_v2.py
5. Fine-tune                BS-RoFormer 2-stem, warm start = vocals checkpoint
          ↓                  training/config_bs_roformer_morin_khuur.yaml
6. Үнэлгээ                  museval + fast-bss-eval → SDR / SI-SDR
```

### 1-р алхам — цуглуулсан түүхий өгөгдөл

Морин хуур ганцаараа биш — **4 уламжлалт зэмсгийг** цуглуулсан. Ятга, лимбэ, товшуурын
бичлэг нь синтетик хольцын «бусад» хэсгийг бүрдүүлэхэд хэрэгтэй: барууны хөгжимтэй
хольсон загвар монгол зэмсгүүдийг хооронд нь ялгаж сурахгүй.

| Зэмсэг | Бичлэг | Үргэлжлэх хугацаа |
|---|---|---|
| Морин хуур *(target)* | 718 | 50.1 цаг |
| Лимбэ | 642 | 49.0 цаг |
| Ятга | 510 | 34.8 цаг |
| Товшуур | 483 | 34.7 цаг |
| **Нийт** | **2,353** | **168.6 цаг** |

Бүрэн жагсаалт → [`analytics/raw_audio_inventory.csv`](analytics/raw_audio_inventory.csv)

### 3-р алхам — чанарын шүүлт яагаад чухал вэ

YouTube-аас татсан «морин хуур» гэсэн бичлэгийн ихэнх нь **цэвэр биш** — ард нь дуучин,
бөмбөр, синтезатор дуугарч байдаг. Тийм бичлэгийг target болгож сургавал загвар морин хуурыг
биш, «бүх зүйлийг» ялгаж сурна.

`audio_qc_v2.py` нь бичлэг бүрийг **бүтнээр нь биш, 10 секундын гулсах цонхоор** шалгадаг —
ингэснээр 5 минутын бичлэгийн эхний 1 минут дуутай ч, дараагийн 2 минут нь цэвэр бол
**тэр хэсгийг л авч үлдэнэ**. 205 бичлэгээс:

| Ангилал | Тоо |
|---|---|
| Бүрэн цэвэр | 122 |
| Хэсэгчлэн цэвэр (сегмент л авсан) | 31 |
| Татгалзсан | 52 |
| **Нийт цэвэр сегмент** | **260 (3.39 цаг)** |

### 4-р алхам — синтетик хольцын жор

Дасгалын өгөгдөл 3.39 цаг л байсан тул хольцыг **зохиомлоор** үүсгэсэн. Жорын тархалт нь
бодит амьдрал дээр морин хуур ямар нөхцөлд сонсогддогийг дуурайдаг:

| Төрөл | Хувь | Юуг сургадаг вэ |
|---|---|---|
| `mongolian_traditional` | 25% | ятга, лимбэ, цуурын хамт |
| `mongolian_fusion` | 25% | орчин үеийн хамтлагийн бүтэц (The HU маягийн) |
| `western_only` | 25% | барууны хөгжимтэй хольсон |
| `duo_traditional` | 10% | хоёр зэмсгийн дуэт |
| `acoustic_solo` | 5% | бараг цэвэр соло |
| `negative_no_morin` | 10% | **морин хуургүй** — хий үзэгдэл эсэргүүцэх |

Сүүлийн мөр нь чухал: 10% хольцод морин хуур **огт байхгүй**, target нь чимээгүй байдаг.
Үүнгүйгээр загвар «ямар нэг зүйл гаргах» гэж оролдож, ятгын дууг морин хуур гэж андуурдаг.

![Синтетик хольцын долгион](docs/Synthetic_dataset_waveform.png)

---

## Загварын тохиргоо

| Параметр | Утга |
|---|---|
| Архитектур | BS-RoFormer (Band-Split RoPE Transformer) |
| Гүн / хэмжээс | `depth=6`, `dim=192`, `heads=8` |
| Target | `morin_khuur` (`num_stems=1`) |
| Warm start | MUSDB vocals checkpoint (SDR 12.98 dB) |
| Loss | L1-SNR + Multi-STFT (жин **2.0**, 6 resolution: 4096…128) |
| Optimizer | AdamW, `lr=3e-4`, `patience=4`, `reduce_factor=0.7` |
| Batch | 8 × `gradient_accumulation=2` |
| Epoch | 100 × 500 алхам, AMP асаалттай |
| Аудио | 44.1 kHz stereo, chunk 264,600 sample (≈6 сек) |
| Augmentation | loudness 0.3–1.7, mixup, channel shuffle, polarity flip |
| Compute | Google Colab Pro · NVIDIA RTX PRO 6000 |

<details>
<summary><b>Замдаа тааралдсан техникийн асуудал — EMA-ийн crash</b></summary>

Warm start хийсэн checkpoint дээр PyTorch-ийн `AveragedModel` (EMA)-г асаахад
buffer-ийн shape зөрж training унадаг. Шалтгаан нь RoPE-д суурилсан загварын
rotary buffer нь EMA-ийн хуулбарлалттай нийцдэггүй.

ZFTurbo-гийн framework нь `use_ema` флагийг биш, **`ema_momentum > 0`** нөхцлийг
шалгадаг тул `use_ema: false` бичихэд хангалтгүй. Хоёуланг нь тэглэх шаардлагатай:

```yaml
use_ema: false
ema_momentum: 0.0
```
</details>

---

## Өгөгдлийн шинжилгээ

`analytics/` фолдерт дипломын ажилд орсон бүх тоон хүснэгт CSV хэлбэрээр байна.

**Морин хуурын акустик шинж чанар** (цэвэр сегментүүд дээр хэмжсэн):

| Шинж чанар | Дундаж | Хазайлт |
|---|---|---|
| Spectral centroid | 2,560.7 Hz | 441.3 |
| Spectral bandwidth | 2,467.3 Hz | 183.0 |
| Spectral rolloff (85%) | 5,409.9 Hz | 818.5 |
| RMS энерги | 0.124 | 0.060 |

**Давтамжийн мужаар хэр их «дарагддаг» вэ** (IRM = ideal ratio mask, 1.0 → огт дарагдаагүй):

| Муж | IRM | Давхцал |
|---|---|---|
| 0–250 Hz | 0.702 | 0.289 |
| 250–500 Hz | 0.615 | 0.328 |
| 500 Hz–1 kHz | 0.576 | 0.358 |
| 1–2 kHz | 0.564 | **0.408** |
| 2–4 kHz | 0.617 | 0.385 |
| 4–8 kHz | 0.563 | **0.418** |

Морин хуур **1–2 kHz болон 4–8 kHz** мужид бусад зэмсэгтэй хамгийн ихээр давхцаж байна —
яг тэр мужид хүний сонсгол хамгийн мэдрэмтгий байдаг тул ялгах ажил хүндэрдэг.

---

## Фолдерын бүтэц

```
.
├── data/                      Өгөгдөл цуглуулах + боловсруулах скриптүүд
│   ├── download_mongolian_instruments.py   yt-dlp-ээр YouTube-аас татах
│   ├── deduplicate_audio.py                SHA-256 давхардал арилгах
│   ├── audio_qc_v2.py                      гулсах цонхны чанарын шүүлт
│   ├── render_synth_v2.py                  3,500 синтетик хольц үүсгэх
│   ├── build_manifest_v2.py                train/val/test хуваалт (video ID-аар)
│   ├── augmentations.py                    pitch shift, reverb, mastering, mixup
│   ├── inference_morin_khuur.py            бэлэн загвараар ялгах
│   ├── sanity_check.py                     overfit-5, DataLoader, forward тест
│   └── upload_to_hf.py                     HuggingFace-д нийтлэх
│
├── training/                  Сургалтын тохиргоо + үр дүн
│   ├── config_bs_roformer_morin_khuur.yaml
│   ├── config_bs_roformer_morin_khuur_INFER.yaml
│   └── training_result/       results.txt · best_test_results.txt
│
├── baselines/                 7 бэлэн загварын zero-shot хэмжилт (CSV)
├── analytics/                 Дипломын ажлын тоон хүснэгтүүд (CSV)
├── notebooks/                 Шинжилгээний notebook-ууд (baseline_zero_shot — 7 загварын zero-shot туршилт)
├── colab/                     Colab дээр ажиллуулах бүрэн дамжлага (former_gpu_server — өмнөх GPU сервер)
└── docs/                      График, зураглал
```

---

## Ажиллуулах

### Бэлэн загвараар ялгах

```bash
pip install -r requirements.txt
python data/inference_morin_khuur.py --input mixture.wav --output out/ --ckpt <checkpoint>
```

### Эхнээс нь сургах

```bash
# 1. Өгөгдөл татах
python data/download_mongolian_instruments.py

# 2. Чанарын шүүлт
python data/audio_qc_v2.py

# 3. Синтетик хольц + манифест
python data/render_synth_v2.py
python data/build_manifest_v2.py

# 4. Сургалт (ZFTurbo-гийн MSS-Training framework дээр)
git clone https://github.com/ZFTurbo/Music-Source-Separation-Training
python Music-Source-Separation-Training/train.py \
    --config training/config_bs_roformer_morin_khuur.yaml
```

> Сургалтын framework (`ZFTurbo/Music-Source-Separation-Training`) энэ repo-д
> **оруулаагүй** — тэр бол гуравдагч этгээдийн бие даасан төсөл. Зөвхөн бидний
> тохиргооны файл болон өгөгдлийн дамжлага энд байна.

---

## Холбоотой эх сурвалж

| Юу | Хаана |
|---|---|
| 🤗 Өгөгдлийн сан (3.39 цаг цэвэр морин хуур) | [Tuugu/mongolian_instruments_dataset](https://huggingface.co/datasets/Tuugu/mongolian_instruments_dataset) |
| 🧠 Fine-tune хийсэн загвар (`model_bs_roformer_ep_76_sdr_7.0372.ckpt`, 341 MB) | [Releases → model-v1](https://github.com/Tugu-san/mongolian-music-source-separation/releases/tag/model-v1) |
| 🌐 Веб систем (StemSplit) | [Tugu-san/stemsplit-web](https://github.com/Tugu-san/stemsplit-web) |

---

## Хязгаарлалт

- Дасгалын өгөгдөл **3.39 цаг** — гүн сургалтын хэмжүүрээр маш бага. Үр дүн синтетик
  хольц дээр хэмжигдсэн бөгөөд бодит студийн бичлэг дээр доогуур гарах магадлалтай.
- Субьектив үнэлгээ **урьдчилсан шинжтэй** (3 сонсогч). ITU-T P.808 стандарт n ≥ 24
  зөвлөдөг тул энэ нь статистик дүгнэлт биш, зөвхөн чиг хандлагын шалгуур.
- Өгөгдөл YouTube-аас цуглуулагдсан тул зөвхөн **судалгааны зориулалттай**.

---

## Ашигласан судалгаа

- Lu & Wang (2023). *Music Source Separation with Band-Split RoPE Transformer.* arXiv:2309.02612
- Rouard et al. (2023). *Hybrid Transformers for Music Source Separation.* ICASSP 2023
- Su et al. (2024). *RoFormer: Enhanced Transformer with Rotary Position Embedding.* Neurocomputing
- Wang et al. (2019). *Characterizing and Avoiding Negative Transfer.* CVPR 2019

---

## Ишлэл

```bibtex
@thesis{govikhuu2026mongolian,
  title  = {Music Source Separation Using Deep Learning:
            A Study on Modern and Mongolian Traditional Instruments},
  author = {Govikhuu, Tuguldur},
  school = {Mongolian University of Science and Technology},
  year   = {2026}
}
```

---

## Лиценз

MIT — [LICENSE](LICENSE). Өгөгдлийн сангийн YouTube гаралтай хэсэг нь
судалгааны зориулалтаар HuggingFace дээр тархаагдана.

<p align="center">
<i>«Адууны сүлээр хийсэн чавхдас — хиймэл оюуны математикаар тусгаарлагдав.»</i>
</p>
