import argparse
import os
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from detect_darkface_dsfd import build_dsfd_detector, detect_faces_dsfd, natural_key


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DARKFACE_ROOT = PROJECT_ROOT / "DarkFace"
OUTPUT_ROOT = DARKFACE_ROOT / "detection_compare" / "dsfd_resumable"

FOLDERS = {
    "Original": DARKFACE_ROOT / "image",
    "Zero-DCE": DARKFACE_ROOT / "result_darkface_DCE",
    "Zero-DCE++": DARKFACE_ROOT / "result_darkface_DCE2plus",
    "SCI": DARKFACE_ROOT / "result_darkface_SCI",
    "DSC-DCE+ (Ours)": (
        DARKFACE_ROOT / "result_darkface_ablation_20260602_210231_E_HE" / "Epoch105"
    ),
}

SUMMARY_META = {
    "Original": {"train": "-", "params": "-"},
    "Zero-DCE": {"train": "SICE P1", "params": "79,416"},
    "Zero-DCE++": {"train": "SICE P1", "params": "10,561"},
    "SCI": {"train": "unsupervised", "params": "258"},
    "DSC-DCE+ (Ours)": {"train": "LOL-V1", "params": "24,312"},
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Resumable DSFD evaluation for DarkFace enhanced results."
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["Original", "Zero-DCE", "Zero-DCE++", "SCI"],
        choices=list(FOLDERS.keys()),
        help="Methods to evaluate.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only evaluate the first N images for a quick smoke test.",
    )
    parser.add_argument(
        "--flush-every",
        type=int,
        default=50,
        help="Write partial CSV after every N new images.",
    )
    return parser.parse_args()


def list_images(folder):
    exts = {".jpg", ".jpeg", ".png"}
    return sorted(
        [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts],
        key=lambda p: natural_key(p.name),
    )


def safe_name(method):
    return (
        method.replace(" ", "_")
        .replace("+", "plus")
        .replace("(", "")
        .replace(")", "")
    )


def load_existing(csv_path):
    if not csv_path.exists():
        return pd.DataFrame(columns=["filename", "faces", "avg_confidence"])
    return pd.read_csv(csv_path)


def write_rows(csv_path, rows):
    df = pd.DataFrame(rows)
    df = df.sort_values("filename", key=lambda s: s.map(natural_key))
    df.to_csv(csv_path, index=False)


def evaluate_method(detector, method, folder, limit=None, flush_every=50):
    if not folder.exists():
        print(f"[{method}] skip, folder not found: {folder}")
        return None

    files = list_images(folder)
    if limit is not None:
        files = files[:limit]
    if not files:
        print(f"[{method}] skip, no images: {folder}")
        return None

    csv_path = OUTPUT_ROOT / f"per_image_{safe_name(method)}.csv"
    existing = load_existing(csv_path)
    done = set(existing["filename"].astype(str)) if not existing.empty else set()
    rows = existing.to_dict("records")

    pending = [p for p in files if p.name not in done]
    print(
        f"[{method}] total={len(files)} done={len(done)} pending={len(pending)} "
        f"folder={folder}"
    )

    start = time.time()
    last_flush = 0
    for idx, path in enumerate(pending, 1):
        img = cv2.imread(str(path))
        if img is None:
            rows.append({"filename": path.name, "faces": 0, "avg_confidence": 0.0})
            continue

        faces = detect_faces_dsfd(detector, img)
        confidences = [float(face[4]) for face in faces]
        rows.append(
            {
                "filename": path.name,
                "faces": len(faces),
                "avg_confidence": float(np.mean(confidences)) if confidences else 0.0,
            }
        )

        if idx % flush_every == 0 or idx == len(pending):
            write_rows(csv_path, rows)
            elapsed = max(time.time() - start, 1e-6)
            rate = idx / elapsed
            print(
                f"[{method}] saved {idx}/{len(pending)} new images "
                f"({rate:.2f} img/s) -> {csv_path}"
            )
            last_flush = idx

    if pending and last_flush != len(pending):
        write_rows(csv_path, rows)

    return csv_path


def build_summary(methods):
    rows = []
    original_total = None
    for method in methods:
        csv_path = OUTPUT_ROOT / f"per_image_{safe_name(method)}.csv"
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        total_faces = int(df["faces"].sum())
        if method == "Original":
            original_total = total_faces
        gain = "-"
        if original_total and method != "Original":
            gain = f"{total_faces / original_total:.3f}x"
        meta = SUMMARY_META[method]
        rows.append(
            {
                "Method": method,
                "Train": meta["train"],
                "Params": meta["params"],
                "Images": len(df),
                "Total_Faces": total_faces,
                "Avg_Faces": round(total_faces / len(df), 4) if len(df) else 0,
                "Avg_Confidence": round(float(df["avg_confidence"].mean()), 4),
                "Gain_vs_Orig": gain,
            }
        )

    summary = pd.DataFrame(rows)
    summary_path = OUTPUT_ROOT / "DETECTION_COMPARE_DSFD_RESUMABLE.csv"
    summary.to_csv(summary_path, index=False)
    return summary_path, summary


def main():
    args = parse_args()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    detector = build_dsfd_detector(device)

    for method in args.methods:
        evaluate_method(
            detector,
            method,
            FOLDERS[method],
            limit=args.limit,
            flush_every=args.flush_every,
        )

    summary_path, summary = build_summary(args.methods)
    print(f"\nSummary -> {summary_path}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
