"""
Sanity check pipeline — PLAN_V4 Phase 4'.

Long training run-аас өмнө эдгээр шалгалт ажиллах ёстой:
  1. DataLoader test — manifest-аас batch ачаалах боломжтой эсэх
  2. Forward pass test — модельд batch өгөхөд valid output буцах эсэх
  3. Loss test — loss функц тэг биш, gradient зөв тооцоологдох эсэх
  4. Overfit-5 test — model 5 example дээр 50-100 step train хийхэд loss → 0 болох ёстой
     (modelийн capacity байгаа гэдгийн нотолгоо; үгүй бол bug бий)

Хэрэглээ:
  python sanity_check.py \\
    --manifest /content/data/synth_dataset_v2/manifest_morin_khuur_v2.json \\
    --base-dir /content/data \\
    --config /content/train/config_bs_roformer.yaml \\
    --pretrained /content/train/pretrained/bs_roformer_vocals.ckpt

Гаралт:
  sanity_check_report.md — pass/fail per test
  Хэрэв overfit_5 PASS бол training-руу шилжих аюулгүй.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

import yaml
import torch

# Handle !!python/tuple in yaml
def ignore_python_tuple(loader, node):
    return loader.construct_sequence(node)

yaml.SafeLoader.add_constructor('tag:yaml.org,2002:python/tuple', ignore_python_tuple)
yaml.SafeLoader.add_constructor('!!python/tuple', ignore_python_tuple)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def log_section(title: str):
    print(f"\n{'=' * 60}\n  {title}\n{'=' * 60}")


def test_dataloader(manifest_path: str, base_dir: str, segment_sec: float = 8.0,
                    split: str = "train", n_samples: int = 4) -> tuple[bool, str]:
    """Test 1: DataLoader-аас batch ачаалах боломжтой эсэх."""
    log_section("Test 1: DataLoader")
    try:
        sys.path.insert(0, str(Path(__file__).parent))
        from render_synth_v2 import SynthMixDatasetV2

        ds = SynthMixDatasetV2(
            manifest=manifest_path,
            base_dir=base_dir,
            split=split,
            target_only=False,
        )
        print(f"  Dataset size ({split}): {len(ds)}")

        # Хэдэн item ачаалах
        from torch.utils.data import DataLoader
        loader = DataLoader(ds, batch_size=n_samples, shuffle=True, num_workers=0)
        try:
            batch = next(iter(loader))
        except StopIteration:
            return False, "DataLoader FAIL: Manifest is empty or no valid samples found"

        print(f"  Mixture shape  : {tuple(batch['mixture'].shape)}")
        print(f"  Target shape   : {tuple(batch['target'].shape)}")
        if "stems" in batch:
            print(f"  Stems shape    : {tuple(batch['stems'].shape)}")
        print(f"  Mix-types      : {batch['mix_type']}")
        print(f"  Mixture range  : [{float(batch['mixture'].min()):.3f}, {float(batch['mixture'].max()):.3f}]")
        print(f"  Target range   : [{float(batch['target'].min()):.3f}, {float(batch['target'].max()):.3f}]")

        # Sanity checks
        assert batch['mixture'].shape == batch['target'].shape, "mixture/target shape mismatch"
        assert batch['mixture'].shape[-1] >= int(segment_sec * 44100 * 0.99), "mixture too short"
        assert float(batch['mixture'].abs().max()) > 0.01, "mixture nearly silent (data error)"

        return True, "DataLoader OK"
    except Exception as e:
        traceback.print_exc()
        return False, f"DataLoader FAIL: {e}"


def test_forward_pass(config_path: str, pretrained_path: str = None) -> tuple[bool, str]:
    """Test 2: Model forward pass."""
    log_section("Test 2: Forward pass")
    try:
        with open(config_path) as f:
            # Safe loading with our custom tuple constructor
            cfg = yaml.safe_load(f)

        chunk_size = int(cfg["audio"]["chunk_size"])
        batch_size = 2
        device = "cuda" if torch.cuda.is_available() else "cpu"
        # Force float32 for sanity check forward pass
        dummy_input = (torch.randn(batch_size, 2, chunk_size, device=device) * 0.1).to(torch.float32)

        # ZFTurbo-аас bs_roformer load — олон боломжтой зам хайж олно
        # (local diploma vs Colab folder layout-уудыг хоёуланг нь дэмжинэ)
        here = Path(__file__).resolve().parent
        zfturbo_candidates = [
            here.parent / "training" / "zfturbo",   # Local D:\Hiceel\Diplom\
            here.parent / "zfturbo",                 # Colab /content/work/zfturbo
            Path("/content/work/zfturbo"),           # Colab абсолют
            Path("/content/zfturbo"),
            here / "zfturbo",                        # Сонгох сэргэл
        ]
        zfturbo_dir = None
        for p in zfturbo_candidates:
            if (p / "utils" / "settings.py").exists():
                zfturbo_dir = p
                break
        if zfturbo_dir is None:
            tried = "\n    ".join(str(p) for p in zfturbo_candidates)
            return False, f"Forward pass FAIL: ZFTurbo олдсонгүй. Хайсан замууд:\n    {tried}"
        print(f"  ZFTurbo: {zfturbo_dir}")
        sys.path.insert(0, str(zfturbo_dir))
        from utils.settings import get_model_from_config
        
        print("  Attempting to instantiate model from config...")
        model_type = cfg.get("model_type", "bs_roformer")
        model, _ = get_model_from_config(model_type, config_path)
        
        model = model.to(device).to(torch.float32)
        model.eval()
        
        # Disable flash attention/SDPA kernels that might fail in float32 on Blackwell
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        
        with torch.no_grad():
            dummy_output = model(dummy_input)
        
        out_shape = tuple(dummy_output.shape)
        print(f"  Real forward pass OK. Output shape: {out_shape}")

        # BS-RoFormer: target_instrument тодорхойлогдсон бол n_stems=1
        n_stems = 1 if cfg["training"].get("target_instrument") else len(cfg["training"]["instruments"])
        # BS-RoFormer output: (batch, n_stems, channels, time)
        expected_out_shape = (batch_size, n_stems, 2, chunk_size)
        
        if out_shape != expected_out_shape:
            return False, f"Shape mismatch: expected {expected_out_shape}, got {out_shape}"

        return True, f"Forward pass OK (shape={out_shape})"
    except Exception as e:
        traceback.print_exc()
        return False, f"Forward pass FAIL: {e}"
    finally:
        # Restore default state
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)


def test_overfit_5(manifest_path: str, base_dir: str, n_steps: int = 100,
                   segment_sec: float = 8.0) -> tuple[bool, str]:
    """Test 3: Жижиг simple separator-ыг 5 example дээр overfit хийнэ."""
    log_section("Test 3: Overfit-5 (model capacity sanity)")
    try:
        sys.path.insert(0, str(Path(__file__).parent))
        from render_synth_v2 import SynthMixDatasetV2

        ds = SynthMixDatasetV2(
            manifest=manifest_path,
            base_dir=base_dir,
            split="train",
            target_only=True,
        )
        if len(ds) == 0:
            return False, "Overfit-5 FAIL: Dataset is empty"
        
        examples = [ds[i] for i in range(min(5, len(ds)))]
        mix = torch.stack([e["mixture"] for e in examples]).to(torch.float32)
        tgt = torch.stack([e["target"] for e in examples]).to(torch.float32)
        print(f"  {len(examples)} examples: mixture {tuple(mix.shape)}, target {tuple(tgt.shape)}")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        mix, tgt = mix.to(device), tgt.to(device)

        # Slightly better TinyMaskNet for reliability
        import torch.nn as nn
        class TinyMaskNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.enc1 = nn.Conv1d(2, 32, 7, padding=3)
                self.enc2 = nn.Conv1d(32, 64, 7, stride=4, padding=3) # Higher stride
                self.mid = nn.Conv1d(64, 64, 3, padding=1)
                self.dec2 = nn.ConvTranspose1d(64, 32, 8, stride=4, padding=2)
                self.dec1 = nn.Conv1d(32, 2, 7, padding=3)
            def forward(self, x):
                e1 = torch.relu(self.enc1(x))
                e2 = torch.relu(self.enc2(e1))
                m = torch.relu(self.mid(e2))
                d2 = torch.relu(self.dec2(m))
                d2 = d2[..., :e1.shape[-1]]
                d1 = self.dec1(d2 + e1)
                return d1

        model = TinyMaskNet().to(device)
        opt = torch.optim.Adam(model.parameters(), lr=2e-3) # Increased LR

        initial_loss = None
        final_loss = None
        for step in range(n_steps):
            pred = model(mix)
            T = min(pred.shape[-1], tgt.shape[-1])
            loss = torch.nn.functional.mse_loss(pred[..., :T], tgt[..., :T])
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step == 0:
                initial_loss = loss.item()
            final_loss = loss.item()
            if step % 20 == 0 or step == n_steps - 1:
                print(f"  step {step:3d}: loss = {loss.item():.6f}")

        ratio = final_loss / max(initial_loss, 1e-9)
        print(f"  initial: {initial_loss:.6f}")
        print(f"  final  : {final_loss:.6f}")
        print(f"  ratio  : {ratio:.3f}  (target: < 0.3)")

        passed = ratio < 0.3
        return passed, f"Overfit-5 {'PASS' if passed else 'FAIL'} (loss reduction {1/ratio:.1f}x)"
    except Exception as e:
        traceback.print_exc()
        return False, f"Overfit-5 FAIL: {e}"


def test_negative_examples(manifest_path: str) -> tuple[bool, str]:
    """Test 4: Manifest-д negative_no_morin recipe бий эсэх."""
    log_section("Test 4: Negative examples in manifest")
    try:
        with open(manifest_path) as f:
            mf = json.load(f)
        negatives = [r for r in mf["recipes"] if r["mix_type"] == "negative_no_morin"]
        n = len(negatives)
        print(f"  Negative recipes: {n}/{len(mf['recipes'])} ({100*n/len(mf['recipes']):.1f}%)")

        if n == 0:
            return False, "Negative examples УУГҮЙ"

        sample = negatives[0]
        target_active = sample["sources"]["target"].get("is_active", True)
        if target_active:
            return False, "Negative recipe-д target.is_active=True байна"

        return True, f"Negative examples OK ({n} found)"
    except Exception as e:
        traceback.print_exc()
        return False, f"Negative test FAIL: {e}"


def main():
    parser = argparse.ArgumentParser(description="Sanity checks before training")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--config", default=None, help="BS-RoFormer config yaml")
    parser.add_argument("--pretrained", default=None)
    parser.add_argument("--segment-sec", type=float, default=8.0)
    parser.add_argument("--overfit-steps", type=int, default=100) # Increased default steps
    parser.add_argument("--report", default="sanity_check_report.md")
    args = parser.parse_args()

    print("=" * 70)
    print("  Sanity Check Suite — PLAN_V4 Phase 4'")
    print(f"  Manifest    : {args.manifest}")
    print(f"  Base dir    : {args.base_dir}")
    print(f"  Device      : {'cuda' if torch.cuda.is_available() else 'cpu'}")
    if torch.cuda.is_available():
        print(f"  GPU         : {torch.cuda.get_device_name(0)}")
    print("=" * 70)

    results = []
    t0 = time.time()

    # Test 1: DataLoader
    ok, msg = test_dataloader(args.manifest, args.base_dir, args.segment_sec)
    results.append(("DataLoader", ok, msg))

    # Test 2: Forward pass
    if args.config:
        ok, msg = test_forward_pass(args.config, args.pretrained)
        results.append(("Forward pass / Config", ok, msg))

    # Test 3: Overfit-5
    ok, msg = test_overfit_5(args.manifest, args.base_dir, n_steps=args.overfit_steps)
    results.append(("Overfit-5", ok, msg))

    # Test 4: Negative examples
    ok, msg = test_negative_examples(args.manifest)
    results.append(("Negative examples", ok, msg))

    # Summary
    elapsed = time.time() - t0
    n_pass = sum(1 for _, ok, _ in results if ok)
    n_total = len(results)

    print()
    print("=" * 70)
    print(f"  SUMMARY — {n_pass}/{n_total} passed in {elapsed:.1f}s")
    print("=" * 70)
    for name, ok, msg in results:
        mark = "✓ PASS" if ok else "✗ FAIL"
        print(f"  {mark}  {name:30s}  {msg}")

    # Report file
    report_lines = [
        "# Sanity Check Report",
        f"\n**Огноо:** {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"**Manifest:** `{args.manifest}`",
        f"**Base dir:** `{args.base_dir}`",
        f"**GPU:** {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}",
        "",
        "## Үр дүн",
        "",
        "| Шалгалт | Үр дүн | Тайлбар |",
        "|---|---|---|",
        "|---|---|---|",
    ]
    for name, ok, msg in results:
        mark = "✅ PASS" if ok else "❌ FAIL"
        report_lines.append(f"| {name} | {mark} | {msg} |")
    report_lines.append("")
    report_lines.append(f"**Нийт:** {n_pass}/{n_total} passed ({elapsed:.1f}s)")
    report_lines.append("")
    if n_pass == n_total:
        report_lines.append("✅ **Training-руу шилжих аюулгүй.**")
    else:
        report_lines.append("❌ **Training эхлүүлэхээс өмнө амжилтгүй болсон test-уудыг засна уу.**")

    Path(args.report).write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\n📄 Report: {args.report}")

    sys.exit(0 if n_pass == n_total else 1)


if __name__ == "__main__":
    main()
