import requests
import json
import pathlib

print("=" * 55)
print("  CLINICAL MEDICAL IMAGING DIAGNOSTICS STUDIO")
print("  Live App Status Report")
print("=" * 55)

# Health check
try:
    h = requests.get("http://localhost:8501/_stcore/health", timeout=5)
    print(f"\n[SERVER]  Status: RUNNING  (HTTP {h.status_code})")
    print(f"[SERVER]  URL:    http://localhost:8501")
except Exception as e:
    print(f"[SERVER]  OFFLINE: {e}")

# Metrics from each modality
print("\n[METRICS] Precomputed Test Set Benchmarks:")
print("-" * 55)
for mod in ["ct", "mri", "xray"]:
    p = pathlib.Path(f"checkpoints/{mod}/metrics.json")
    if p.exists():
        m = json.loads(p.read_text())
        rep = m.get("classification_report", {})
        macro = rep.get("macro avg", {})
        prec = macro.get("precision", 0) * 100
        rec  = macro.get("recall", 0) * 100
        f1   = macro.get("f1-score", 0) * 100
        f2   = (5 * prec * rec) / (4 * prec + rec) if (prec + rec) > 0 else 0
        acc  = m.get("test_acc", 0) * 100
        print(f"  [{mod.upper()}] Model   : {m['model']}")
        print(f"  [{mod.upper()}] Accuracy: {acc:.2f}%")
        print(f"  [{mod.upper()}] Macro F1: {f1:.2f}%   F2: {f2:.2f}%")
        print(f"  [{mod.upper()}] Prec: {prec:.2f}%   Recall: {rec:.2f}%")
        print()
    else:
        print(f"  [{mod.upper()}] No metrics.json found")

# Checkpoint status
print("[MODELS]  Checkpoint Status:")
print("-" * 55)
for mod in ["ct", "mri", "xray"]:
    p = pathlib.Path(f"checkpoints/{mod}/best_model.pth")
    status = "READY" if p.exists() else "MISSING - run python train.py"
    print(f"  [{mod.upper()}] {status}")

# Dataset status
print("\n[DATASET] Preprocessed Data Splits:")
print("-" * 55)
base = pathlib.Path("dataset/PREPROCESSED")
for mod in ["ct", "mri", "xray"]:
    mod_dir = base / mod
    if mod_dir.exists():
        for split in ["train", "val", "test"]:
            split_dir = mod_dir / split
            if split_dir.exists():
                count = sum(1 for f in split_dir.rglob("*") if f.is_file())
                print(f"  [{mod.upper()}] {split:5s}: {count} images")
    print()

print("=" * 55)
print("  Open http://localhost:8501 in your browser!")
print("=" * 55)
