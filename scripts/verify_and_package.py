"""Verify retrieved Kaggle outputs locally and assemble final_submission/ + the convenience archive.

Usage: python scripts/verify_and_package.py --run-dir kaggle_output/full --test-ids <path to test_case_ids.csv>
"""
import argparse, csv, gzip, hashlib, io, json, shutil, struct, zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--run-dir", required=True)
ap.add_argument("--test-ids", required=True)
ap.add_argument("--out", default=str(ROOT / "final_submission"))
a = ap.parse_args()
run, out = Path(a.run_dir), Path(a.out)
out.mkdir(parents=True, exist_ok=True)


def nifti_header(raw: bytes):
    """Parse the NIfTI-1 fields we verify (dims, datatype, sform) without nibabel."""
    dim = struct.unpack("<8h", raw[40:56])
    datatype = struct.unpack("<h", raw[70:72])[0]
    vox_offset = struct.unpack("<f", raw[108:112])[0]
    srow = np.array(struct.unpack("<12f", raw[280:328])).reshape(3, 4)
    return dim, datatype, int(vox_offset), srow


DT = {2: np.uint8, 4: np.int16, 8: np.int32, 16: np.float32, 256: np.int8, 512: np.uint16}
ids = [r[0].strip() for r in list(csv.reader(open(a.test_ids)))[1:] if r and r[0].strip()]
report = {"expected_cases": len(ids), "errors": []}
zpath = run / "submission.zip"
with zipfile.ZipFile(zpath) as z:
    names = z.namelist()
    report["zip_entries"] = len(names)
    report["nested_dirs"] = [n for n in names if "/" in n]
    want = {f"{c}.nii.gz" for c in ids}
    report["missing"] = sorted(want - set(names))
    report["unexpected"] = sorted(set(names) - want)
    report["duplicates"] = len(names) - len(set(names))
    labels_seen, shapes = set(), set()
    for n in sorted(set(names) & want):
        raw = gzip.decompress(z.read(n))
        dim, dt, off, srow = nifti_header(raw)
        shape = tuple(dim[1:1 + dim[0]])
        shapes.add(shape)
        arr = np.frombuffer(raw[off:], dtype=DT[dt], count=int(np.prod(shape)))
        u = set(np.unique(arr).tolist())
        labels_seen |= u
        if shape != (240, 240, 155):
            report["errors"].append(f"{n}: shape {shape}")
        if not u <= {0, 1, 2, 3}:
            report["errors"].append(f"{n}: labels {sorted(u)}")
        if not np.isfinite(srow).all():
            report["errors"].append(f"{n}: non-finite affine")
    report["shapes"] = [list(s) for s in shapes]
    report["labels_seen"] = sorted(labels_seen)
    report["empty_predictions"] = None
report["valid"] = not (report["errors"] or report["missing"] or report["unexpected"]
                       or report["nested_dirs"] or report["duplicates"] or len(names) != len(ids))

copies = {
    "best_model.pth": "best_model.pth", "submission.zip": "submission.zip", "training_log.csv": "training_log.csv",
    "validation_results.csv": "validation_results.csv", "validation_scorecard.json": "validation_scorecard.json",
    "validation_report.md": "validation_report.md", "compute_ledger.csv": "compute_ledger.csv",
    "dataset_audit.json": "dataset_audit.json", "dataset_integrity_report.md": "dataset_integrity_report.md",
    "patient_statistics.csv": "patient_statistics.csv", "class_distribution.csv": "class_distribution.csv",
    "hardware_report.json": "hardware_report.json", "run_log.txt": "kaggle_run_log.txt",
}
for src, dst in copies.items():
    if (run / src).exists():
        shutil.copy(run / src, out / dst)
    else:
        report["errors"].append(f"missing artifact {src}")
json.dump(report, open(out / "prediction_verification.json", "w"), indent=2)
print(json.dumps({k: v for k, v in report.items() if k not in ("missing", "unexpected")}, indent=2))
