#!/usr/bin/env python3
"""Compare 5-6 image variants, pick best color model per variant, and summarize."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


MODEL_NAMES = ["rgb", "cmy", "hsv", "hls", "ycrcb", "lab", "xyz"]


@dataclass
class CandidateScore:
    variation_path: Path
    model: str
    total: float
    structure: float
    style_fit: float
    subtlety: float
    light_delta: float
    chroma_delta: float
    contrast_delta: float
    ssim: float
    edge_f1: float


@dataclass
class ModelReference:
    luma: np.ndarray
    chroma: np.ndarray
    luma_u8: np.ndarray
    edges: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Use 5-6 input variation images, evaluate each in RGB/CMY/HSV/HLS/YCrCb/Lab/XYZ, "
            "select best model per image, and save one global best image."
        )
    )
    parser.add_argument("original", help="Path to the original reference image")
    parser.add_argument(
        "--variants",
        nargs="*",
        default=[],
        help="Explicit list of variation image paths (use 5 or 6 total images)",
    )
    parser.add_argument(
        "--variants-dir",
        help="Directory containing variation images (use with --variants or alone)",
    )
    parser.add_argument(
        "--labels",
        nargs="*",
        default=[],
        help="Optional labels for variant images (same count/order as --variants)",
    )
    parser.add_argument(
        "-o",
        "--out-dir",
        default="output/variations",
        help="Directory where only the selected image will be saved",
    )
    parser.add_argument(
        "--output-name",
        default="current_variation.png",
        help="Filename for the globally selected best image",
    )
    parser.add_argument(
        "--report-name",
        default="model_comparison_report.txt",
        help="Text report filename for per-variant best model results",
    )
    parser.add_argument(
        "--report-image-name",
        default="model_comparison_page.png",
        help="One-page visual report image filename",
    )
    parser.add_argument(
        "--popup",
        action="store_true",
        help="Show the one-page report in an OpenCV popup window",
    )
    return parser.parse_args()


def collect_variant_paths(args: argparse.Namespace) -> List[Path]:
    paths: List[Path] = [Path(p) for p in args.variants]

    if args.variants_dir:
        variants_dir = Path(args.variants_dir)
        if not variants_dir.is_dir():
            raise ValueError(f"variants directory does not exist: {variants_dir}")

        allowed = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
        discovered = [
            p
            for p in sorted(variants_dir.iterdir())
            if p.is_file() and p.suffix.lower() in allowed
        ]
        paths.extend(discovered)

    unique: List[Path] = []
    seen: set[str] = set()
    for path in paths:
        key = str(path.resolve())
        if key not in seen:
            seen.add(key)
            unique.append(path)

    if len(unique) < 5 or len(unique) > 6:
        raise ValueError(
            f"5 or 6 variation images are required, but found {len(unique)}"
        )

    for path in unique:
        if not path.is_file():
            raise ValueError(f"variation image not found: {path}")

    return unique


def collect_variant_labels(args: argparse.Namespace, variant_paths: List[Path]) -> List[str]:
    if not args.labels:
        return [path.stem for path in variant_paths]

    if len(args.labels) != len(variant_paths):
        raise ValueError(
            f"labels count ({len(args.labels)}) must match variant count ({len(variant_paths)})"
        )

    return args.labels


def to_model(bgr: np.ndarray, model: str) -> np.ndarray:
    if model == "rgb":
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if model == "cmy":
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return 255 - rgb
    if model == "hsv":
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    if model == "hls":
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2HLS)
    if model == "ycrcb":
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    if model == "lab":
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    if model == "xyz":
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2XYZ)
    raise ValueError(f"unsupported model: {model}")


def extract_luma_chroma(model_img: np.ndarray, model: str) -> Tuple[np.ndarray, np.ndarray]:
    arr = model_img.astype(np.float32)

    if model == "rgb":
        luma = arr.mean(axis=2)
        chroma = arr.std(axis=2)
    elif model == "cmy":
        luma = 255.0 - arr.mean(axis=2)
        chroma = arr.std(axis=2)
    elif model == "hsv":
        luma = arr[:, :, 2]
        chroma = arr[:, :, 1]
    elif model == "hls":
        luma = arr[:, :, 1]
        chroma = arr[:, :, 2]
    elif model == "ycrcb":
        luma = arr[:, :, 0]
        cr = arr[:, :, 1] - 128.0
        cb = arr[:, :, 2] - 128.0
        chroma = np.sqrt(cr * cr + cb * cb)
    elif model == "lab":
        luma = arr[:, :, 0]
        a = arr[:, :, 1] - 128.0
        b = arr[:, :, 2] - 128.0
        chroma = np.sqrt(a * a + b * b)
    elif model == "xyz":
        luma = arr[:, :, 1]
        chroma = arr.std(axis=2)
    else:
        raise ValueError(f"unsupported model: {model}")

    return luma, chroma


def global_luma_similarity(ref_luma: np.ndarray, test_luma: np.ndarray) -> float:
    """Fast SSIM-like global similarity score in [0, 1]."""
    x = ref_luma.astype(np.float32)
    y = test_luma.astype(np.float32)

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu_x = float(x.mean())
    mu_y = float(y.mean())
    sigma_x2 = float(((x - mu_x) ** 2).mean())
    sigma_y2 = float(((y - mu_y) ** 2).mean())
    sigma_xy = float(((x - mu_x) * (y - mu_y)).mean())

    num = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x2 + sigma_y2 + c2) + 1e-8
    return float(np.clip(num / den, 0.0, 1.0))


def edge_f1_score(ref_edges: np.ndarray, test_gray: np.ndarray) -> float:
    test_edges = cv2.Canny(test_gray, 80, 160) > 0

    tp = float(np.logical_and(ref_edges, test_edges).sum())
    fp = float(np.logical_and(~ref_edges, test_edges).sum())
    fn = float(np.logical_and(ref_edges, ~test_edges).sum())

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = (2.0 * precision * recall) / (precision + recall + 1e-8)
    return float(np.clip(f1, 0.0, 1.0))


def closeness(value: float, target: float, tolerance: float) -> float:
    return float(np.clip(1.0 - abs(value - target) / tolerance, 0.0, 1.0))


def to_u8(gray_like: np.ndarray) -> np.ndarray:
    return np.clip(gray_like, 0.0, 255.0).astype(np.uint8)


def build_references(original_bgr: np.ndarray) -> Dict[str, ModelReference]:
    refs: Dict[str, ModelReference] = {}
    for model in MODEL_NAMES:
        orig_model = to_model(original_bgr, model)
        luma, chroma = extract_luma_chroma(orig_model, model)
        luma_u8 = to_u8(luma)
        refs[model] = ModelReference(
            luma=luma,
            chroma=chroma,
            luma_u8=luma_u8,
            edges=(cv2.Canny(luma_u8, 80, 160) > 0),
        )
    return refs


def score_candidate(ref: ModelReference, original_bgr: np.ndarray, variant_bgr: np.ndarray, model: str, variation_path: Path) -> CandidateScore:
    var_model = to_model(variant_bgr, model)
    var_luma, var_chroma = extract_luma_chroma(var_model, model)

    light_delta = float(var_luma.mean() - ref.luma.mean())
    chroma_delta = float(var_chroma.mean() - ref.chroma.mean())
    contrast_delta = float(var_luma.std() - ref.luma.std())

    var_luma_u8 = to_u8(var_luma)
    ssim = global_luma_similarity(ref.luma, var_luma)
    edge_f1 = edge_f1_score(ref.edges, var_luma_u8)

    light_score = closeness(light_delta, 18.0, 14.0)
    chroma_score = closeness(chroma_delta, -12.0, 12.0)
    contrast_score = closeness(contrast_delta, -6.0, 10.0)
    style_fit = (light_score + chroma_score + contrast_score) / 3.0

    mean_abs_diff = float(np.mean(np.abs(variant_bgr.astype(np.float32) - original_bgr.astype(np.float32))))
    subtlety = closeness(mean_abs_diff, 14.0, 12.0)

    structure = 0.65 * ssim + 0.35 * edge_f1
    total = 0.55 * structure + 0.30 * style_fit + 0.15 * subtlety

    return CandidateScore(
        variation_path=variation_path,
        model=model,
        total=float(total),
        structure=float(structure),
        style_fit=float(style_fit),
        subtlety=float(subtlety),
        light_delta=light_delta,
        chroma_delta=chroma_delta,
        contrast_delta=contrast_delta,
        ssim=float(ssim),
        edge_f1=float(edge_f1),
    )


def evaluate_all(original_bgr: np.ndarray, variant_paths: List[Path]) -> Dict[Path, List[CandidateScore]]:
    scores_by_variant: Dict[Path, List[CandidateScore]] = {}
    h, w = original_bgr.shape[:2]
    refs = build_references(original_bgr)

    for variation_path in variant_paths:
        variant = cv2.imread(str(variation_path), cv2.IMREAD_COLOR)
        if variant is None:
            raise ValueError(f"could not read variation image: {variation_path}")

        if variant.shape[:2] != (h, w):
            variant = cv2.resize(variant, (w, h), interpolation=cv2.INTER_AREA)

        per_variant: List[CandidateScore] = []
        for model in MODEL_NAMES:
            per_variant.append(score_candidate(refs[model], original_bgr, variant, model, variation_path))

        scores_by_variant[variation_path] = per_variant

    return scores_by_variant


def model_rank(entries: List[CandidateScore]) -> List[CandidateScore]:
    return sorted(entries, key=lambda item: item.total, reverse=True)


def build_justification(best: CandidateScore) -> str:
    reasons: List[str] = []

    if best.structure >= 0.75:
        reasons.append("strong composition preservation")
    elif best.structure >= 0.60:
        reasons.append("good structure retention")
    else:
        reasons.append("acceptable structure match")

    if best.light_delta > 0 and best.chroma_delta < 0:
        reasons.append("matches lighter and softer style targets")
    elif best.light_delta > 0:
        reasons.append("improves image brightness")
    elif best.chroma_delta < 0:
        reasons.append("reduces chroma for a softer look")
    else:
        reasons.append("keeps tone changes controlled")

    if abs(best.contrast_delta) <= 8.0:
        reasons.append("keeps contrast balanced")
    else:
        reasons.append("applies stronger contrast shift")

    return ", ".join(reasons) + "."


def write_report(
    report_path: Path,
    variant_paths: List[Path],
    labels: List[str],
    scores_by_variant: Dict[Path, List[CandidateScore]],
    global_best: CandidateScore,
) -> None:
    lines: List[str] = []
    lines.append("Per-Variant Best Model Report")
    lines.append("=" * 29)
    lines.append("")

    for idx, path in enumerate(variant_paths):
        label = labels[idx]
        ranked = model_rank(scores_by_variant[path])
        best = ranked[0]
        lines.append(
            f"{idx + 1}. {label} ({path}) -> best model: {best.model.upper()} | score={best.total:.4f}"
        )
        lines.append(f"   why: {build_justification(best)}")

    lines.append("")
    lines.append(
        f"Global best pair: {global_best.variation_path} with {global_best.model.upper()} (score={global_best.total:.4f})"
    )

    report_path.write_text("\n".join(lines), encoding="utf-8")


def wrap_text(text: str, max_chars: int) -> List[str]:
    words = text.split()
    if not words:
        return [""]

    lines: List[str] = []
    current = words[0]
    for word in words[1:]:
        if len(current) + 1 + len(word) <= max_chars:
            current += " " + word
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def make_report_page(
    variant_paths: List[Path],
    labels: List[str],
    scores_by_variant: Dict[Path, List[CandidateScore]],
    model_ranking: List[Tuple[str, float]],
    global_best: CandidateScore,
) -> np.ndarray:
    cols = 3
    rows = 2
    tile_w = 330
    tile_h = 200
    tile_text_h = 86
    margin = 20
    gap_x = 18
    gap_y = 16
    header_h = 120

    page_w = margin * 2 + cols * tile_w + (cols - 1) * gap_x
    page_h = header_h + margin * 2 + rows * (tile_h + tile_text_h) + (rows - 1) * gap_y

    canvas = np.full((page_h, page_w, 3), 245, dtype=np.uint8)

    cv2.putText(canvas, "Model Comparison Report", (margin, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (25, 25, 25), 2, cv2.LINE_AA)
    cv2.putText(
        canvas,
        "Best model per variant (RGB, CMY, HSV, HLS, YCrCb, Lab, XYZ)",
        (margin, 64),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (45, 45, 45),
        1,
        cv2.LINE_AA,
    )

    ranking_text = " | ".join([f"{m.upper()}:{s:.3f}" for m, s in model_ranking])
    rank_lines = wrap_text(f"Model ranking: {ranking_text}", 115)
    y_text = 88
    for line in rank_lines[:2]:
        cv2.putText(canvas, line, (margin, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (55, 55, 55), 1, cv2.LINE_AA)
        y_text += 18

    cv2.putText(
        canvas,
        f"Global best: {global_best.variation_path.name} in {global_best.model.upper()} (score={global_best.total:.4f})",
        (margin, 114),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (20, 70, 20),
        1,
        cv2.LINE_AA,
    )

    slots = rows * cols
    for idx in range(slots):
        row = idx // cols
        col = idx % cols
        x0 = margin + col * (tile_w + gap_x)
        y0 = header_h + margin + row * (tile_h + tile_text_h + gap_y)

        cv2.rectangle(canvas, (x0, y0), (x0 + tile_w, y0 + tile_h + tile_text_h), (210, 210, 210), 1)

        if idx >= len(variant_paths):
            cv2.putText(canvas, "N/A", (x0 + 10, y0 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 120, 120), 1, cv2.LINE_AA)
            continue

        path = variant_paths[idx]
        label = labels[idx]
        ranked = model_rank(scores_by_variant[path])
        best = ranked[0]

        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            img = np.full((tile_h, tile_w, 3), 200, dtype=np.uint8)
            cv2.putText(img, "Image read failed", (20, tile_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 180), 2, cv2.LINE_AA)
        else:
            img = cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA)

        canvas[y0 : y0 + tile_h, x0 : x0 + tile_w] = img

        cv2.putText(canvas, f"{idx + 1}. {label}", (x0 + 8, y0 + tile_h + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (20, 20, 20), 1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"Best: {best.model.upper()}  Score: {best.total:.4f}",
            (x0 + 8, y0 + tile_h + 43),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            (35, 35, 35),
            1,
            cv2.LINE_AA,
        )

        why_short = build_justification(best)
        why_lines = wrap_text(f"Why: {why_short}", 48)
        text_y = y0 + tile_h + 62
        for line in why_lines[:2]:
            cv2.putText(canvas, line, (x0 + 8, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 60, 60), 1, cv2.LINE_AA)
            text_y += 16

    return canvas


def select_best(scores: List[CandidateScore]) -> Tuple[str, CandidateScore, List[Tuple[str, float]]]:
    per_model: Dict[str, List[CandidateScore]] = {name: [] for name in MODEL_NAMES}
    for score in scores:
        per_model[score.model].append(score)

    model_ranking = sorted(
        (
            (model, float(np.mean([s.total for s in entries])))
            for model, entries in per_model.items()
        ),
        key=lambda item: item[1],
        reverse=True,
    )

    best_model = model_ranking[0][0]
    best_candidate = max(per_model[best_model], key=lambda s: s.total)
    return best_model, best_candidate, model_ranking


def main() -> int:
    args = parse_args()

    original_path = Path(args.original)
    if not original_path.is_file():
        print(f"original image not found: {original_path}")
        return 1

    try:
        variant_paths = collect_variant_paths(args)
    except ValueError as exc:
        print(str(exc))
        return 2

    try:
        labels = collect_variant_labels(args, variant_paths)
    except ValueError as exc:
        print(str(exc))
        return 2

    original = cv2.imread(str(original_path), cv2.IMREAD_COLOR)
    if original is None:
        print(f"could not read original image: {original_path}")
        return 1

    try:
        scores_by_variant = evaluate_all(original, variant_paths)
    except ValueError as exc:
        print(str(exc))
        return 3

    all_scores: List[CandidateScore] = []
    for path in variant_paths:
        all_scores.extend(scores_by_variant[path])

    best_model, best_candidate, model_ranking = select_best(all_scores)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Keep only final artifacts in output directory.
    for path in out_dir.glob("*"):
        if path.is_file():
            path.unlink()

    selected = cv2.imread(str(best_candidate.variation_path), cv2.IMREAD_COLOR)
    if selected is None:
        print(f"could not read selected best image: {best_candidate.variation_path}")
        return 4

    output_path = out_dir / args.output_name
    cv2.imwrite(str(output_path), selected)

    report_path = out_dir / args.report_name
    write_report(report_path, variant_paths, labels, scores_by_variant, best_candidate)

    page = make_report_page(variant_paths, labels, scores_by_variant, model_ranking, best_candidate)
    report_image_path = out_dir / args.report_image_name
    cv2.imwrite(str(report_image_path), page)

    if args.popup:
        try:
            cv2.imshow("Model Comparison Report", page)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except cv2.error:
            print("Popup display is not available in this environment. Report image was saved instead.")

    print("Per-variant best model:")
    for idx, path in enumerate(variant_paths, start=1):
        ranked = model_rank(scores_by_variant[path])
        best = ranked[0]
        print(
            f"{idx}. {labels[idx - 1]} ({path.name}) -> {best.model.upper()} | "
            f"score={best.total:.4f} | {build_justification(best)}"
        )
    print("")

    print("Model ranking (higher is better):")
    for idx, (model, score) in enumerate(model_ranking, start=1):
        print(f"{idx}. {model.upper()} -> {score:.4f}")

    print(f"Best model: {best_model.upper()}")
    print(f"Best image variation: {best_candidate.variation_path}")
    print(f"Best combined score: {best_candidate.total:.4f}")
    print(f"Saved selected image: {output_path.resolve()}")
    print(f"Saved report: {report_path.resolve()}")
    print(f"Saved one-page report image: {report_image_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
