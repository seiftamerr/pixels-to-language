"""Task 1.1: Data understanding and EDA.

Produces (under eda.output_dir, default outputs/eda):
  figures: class_distribution, samples, image_stats, caption_stats, augmentation_examples
  stats.json              every number quoted in the report
  findings.md             human-readable summary of problems found + decisions taken
  typo_map.json           probable misspellings -> suggested fix (review before trusting!)
  captions_clean_{train,test}.jsonl   cleaned captions aligned with the dataset row index
  noisy_caption_examples.json
The validation split itself is created by `src.data.cub.get_or_create_split` and saved to outputs/splits.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from src.data import captions as C
from src.data.cub import build_label_space, labels_as_indices, load_raw_splits
from src.data.transforms import AUGMENTATION_LEVELS, build_train_transform
from src.utils import ensure_dir, get_by_path, save_json
from src.visualization import plots


def _dhash(img: Image.Image, size: int = 8) -> int:
    g = img.convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def scan_images(ds, max_images: int | None = None, desc: str = "scan") -> dict:
    """One pass over a split: sizes, colour mode, pixel statistics, hashes, corrupt files."""
    ds = ds.select_columns(["image"])
    n = len(ds) if not max_images else min(len(ds), max_images)
    widths, heights, modes, hashes, corrupt = [], [], Counter(), [], []
    s1 = np.zeros(3)
    s2 = np.zeros(3)
    npix = 0
    for i in tqdm(range(n), desc=desc, leave=False):
        try:
            img = ds[i]["image"]
            img.load()
        except Exception as e:  # truncated / corrupt file
            corrupt.append({"index": i, "error": repr(e)})
            widths.append(0)
            heights.append(0)
            hashes.append(None)
            continue
        widths.append(img.width)
        heights.append(img.height)
        modes[img.mode] += 1
        thumb = img.convert("RGB").resize((64, 64), Image.BILINEAR)
        arr = np.asarray(thumb, dtype=np.float64) / 255.0
        s1 += arr.sum((0, 1))
        s2 += (arr ** 2).sum((0, 1))
        npix += arr.shape[0] * arr.shape[1]
        hashes.append(_dhash(img))
    mean = s1 / max(npix, 1)
    std = np.sqrt(np.maximum(s2 / max(npix, 1) - mean ** 2, 0))
    return {"widths": widths, "heights": heights, "modes": dict(modes), "hashes": hashes,
            "corrupt": corrupt, "mean": mean.tolist(), "std": std.tolist(), "n": n}


def _duplicate_stats(train_hashes, test_hashes) -> dict:
    def groups(hs):
        d: dict[int, list[int]] = {}
        for i, h in enumerate(hs):
            if h is not None:
                d.setdefault(h, []).append(i)
        return {h: ix for h, ix in d.items() if len(ix) > 1}

    tr_dups = groups(train_hashes)
    te_dups = groups(test_hashes)
    tr_set = {h for h in train_hashes if h is not None}
    overlap = [i for i, h in enumerate(test_hashes) if h is not None and h in tr_set]
    return {
        "train_duplicate_groups": len(tr_dups),
        "train_images_in_duplicate_groups": sum(len(v) for v in tr_dups.values()),
        "test_duplicate_groups": len(te_dups),
        "train_test_overlap_images": len(overlap),
        "example_train_duplicate_indices": list(tr_dups.values())[:5],
        "example_train_test_overlap_test_indices": overlap[:10],
    }


def analyse_captions(ds, name: str, typo_map: dict | None = None) -> dict:
    """Raw statistics + cleaned captions for one split."""
    desc = ds["description"]
    per_image_raw = [C.split_description(d) for d in desc]
    n_caps = Counter(len(c) for c in per_image_raw)
    raw_flat = [c for caps in per_image_raw for c in caps]
    normalised_flat = [C.normalize_caption(c) for c in raw_flat]
    cleaned = [C.clean_captions(caps, typo_map) for caps in per_image_raw]
    clean_flat = [c for caps in cleaned for c in caps]
    return {
        "name": name,
        "n_images": len(desc),
        "captions_per_image_counter": dict(n_caps),
        "n_raw_captions": len(raw_flat),
        "n_clean_captions": len(clean_flat),
        "raw_lengths": [len(c.split()) for c in raw_flat],
        "clean_lengths": [len(c.split()) for c in clean_flat],
        "raw_counter": C.word_counter(normalised_flat),
        "clean_counter": C.word_counter(clean_flat),
        "per_image_raw": per_image_raw,
        "cleaned": cleaned,
        "images_with_few_captions": int(sum(1 for c in cleaned if len(c) < 5)),
        "images_without_captions": int(sum(1 for c in cleaned if len(c) == 0)),
        "exact_duplicate_captions_removed": int(sum(len(c) for c in per_image_raw) - sum(len(c) for c in cleaned)),
    }


def run_eda(cfg: dict) -> dict:
    out = ensure_dir(get_by_path(cfg, "eda.output_dir", "outputs/eda"))
    max_images = get_by_path(cfg, "eda.max_images", None)
    seed = cfg.get("seed", 42)
    rng = random.Random(seed)

    print("[eda] loading dataset ...")
    train_raw, test_raw = load_raw_splits(cfg["data"])
    class_names = build_label_space(train_raw, test_raw)
    ytr = np.array(labels_as_indices(train_raw, class_names))
    yte = np.array(labels_as_indices(test_raw, class_names))
    nc = len(class_names)

    # ----- 1. class distribution -------------------------------------------------------
    tr_counts = np.bincount(ytr, minlength=nc)
    te_counts = np.bincount(yte, minlength=nc)
    plots.plot_class_distribution(tr_counts, te_counts, out / "class_distribution.png")

    # ----- 2. images: sizes / modes / pixel stats / duplicates / corrupt ---------------
    scan_tr = scan_images(train_raw, max_images, "scan train")
    scan_te = scan_images(test_raw, max_images, "scan test")
    w = np.array(scan_tr["widths"] + scan_te["widths"])
    h = np.array(scan_tr["heights"] + scan_te["heights"])
    ok = (w > 0) & (h > 0)
    modes = Counter(scan_tr["modes"]) + Counter(scan_te["modes"])
    plots.plot_image_stats(w[ok], h[ok], dict(modes), scan_tr["mean"], scan_tr["std"], out / "image_stats.png")
    dup = _duplicate_stats(scan_tr["hashes"], scan_te["hashes"])

    # ----- 3. captions ---------------------------------------------------------------
    cap_tr = analyse_captions(train_raw, "train")
    dictionary = C.load_english_dictionary() if get_by_path(cfg, "eda.typo_dictionary", True) else None
    typo_map = C.find_probable_typos(cap_tr["raw_counter"], dictionary=dictionary)
    save_json(typo_map, out / "typo_map.json")
    use_typo_map = bool(get_by_path(cfg, "eda.fix_typos", True))
    cap_tr = analyse_captions(train_raw, "train", typo_map if use_typo_map else None)
    cap_te = analyse_captions(test_raw, "test", typo_map if use_typo_map else None)
    plots.plot_caption_stats(cap_tr["raw_lengths"], cap_tr["raw_counter"], out / "caption_stats.png")

    noisy = C.find_noisy_captions([c for caps in cap_tr["per_image_raw"] for c in caps])
    save_json({k: {"count": len(v), "examples": v[:10]} for k, v in noisy.items()}, out / "noisy_caption_examples.json")

    for cap, split_name, labels in [(cap_tr, "train", ytr), (cap_te, "test", yte)]:
        ds_ = train_raw if split_name == "train" else test_raw
        files = ds_["file_name"] if "file_name" in ds_.column_names else [None] * len(labels)
        with open(out / f"captions_clean_{split_name}.jsonl", "w", encoding="utf-8") as f:
            for i, caps in enumerate(cap["cleaned"]):
                f.write(json.dumps({"idx": i, "file_name": files[i], "label": int(labels[i]),
                                    "captions": caps}, ensure_ascii=False) + "\n")

    # ----- 4. samples + augmentation figures --------------------------------------------
    pick = rng.sample(range(len(train_raw)), k=min(12, len(train_raw)))
    imgs = [train_raw[i]["image"].convert("RGB") for i in pick]
    titles = [f"{class_names[ytr[i]]}\n\"{(cap_tr['per_image_raw'][i] or [''])[0]}\"" for i in pick]
    plots.plot_sample_grid(imgs, titles, out / "samples.png", suptitle="Random training samples (label + one caption)")

    size = cfg["data"].get("image_size", 224)
    tfs = {lv: build_train_transform(size, lv) for lv in AUGMENTATION_LEVELS if lv != "none"}
    plots.plot_augmentation_examples(imgs[:3], tfs, out / "augmentation_examples.png")

    # ----- 5. numbers for the report -------------------------------------------------------
    stats = {
        "n_classes": nc,
        "train_images": len(train_raw), "test_images": len(test_raw),
        "images_per_class_train": {"min": int(tr_counts.min()), "max": int(tr_counts.max()),
                                   "mean": float(tr_counts.mean()), "std": float(tr_counts.std()),
                                   "imbalance_ratio_max_over_min": float(tr_counts.max() / max(tr_counts.min(), 1))},
        "images_per_class_test": {"min": int(te_counts.min()), "max": int(te_counts.max())},
        "image_size_px": {"width_min": int(w[ok].min()), "width_max": int(w[ok].max()),
                          "height_min": int(h[ok].min()), "height_max": int(h[ok].max()),
                          "width_median": float(np.median(w[ok])), "height_median": float(np.median(h[ok]))},
        "colour_modes": dict(modes),
        "pixel_mean_rgb": scan_tr["mean"], "pixel_std_rgb": scan_tr["std"],
        "corrupt_files": scan_tr["corrupt"] + scan_te["corrupt"],
        "duplicates": dup,
        "captions": {
            "captions_per_image_train": cap_tr["captions_per_image_counter"],
            "raw_captions_train": cap_tr["n_raw_captions"], "clean_captions_train": cap_tr["n_clean_captions"],
            "raw_length": C.caption_length_stats(cap_tr["raw_lengths"]),
            "clean_length": C.caption_length_stats(cap_tr["clean_lengths"]),
            "vocab_raw_train": len(cap_tr["raw_counter"]), "vocab_clean_train": len(cap_tr["clean_counter"]),
            "words_seen_once_raw": int(sum(1 for f in cap_tr["raw_counter"].values() if f == 1)),
            "words_seen_once_clean": int(sum(1 for f in cap_tr["clean_counter"].values() if f == 1)),
            "probable_typos_found": len(typo_map), "typo_fix_applied": use_typo_map,
            "exact_duplicate_or_short_captions_removed": cap_tr["exact_duplicate_captions_removed"],
            "images_without_captions_after_cleaning": cap_tr["images_without_captions"] + cap_te["images_without_captions"],
            "noisy_counts": {k: len(v) for k, v in noisy.items()},
            "top_words": cap_tr["clean_counter"].most_common(30),
        },
        "image_size_for_models": size,
    }
    save_json(stats, out / "stats.json")
    _write_findings(stats, typo_map, out / "findings.md")
    print(f"[eda] done -> {out}")
    return stats


def _write_findings(s: dict, typo_map: dict, path: Path) -> None:
    ic = s["images_per_class_train"]
    cap = s["captions"]
    gray = sum(v for k, v in s["colour_modes"].items() if k != "RGB")
    lines = [
        "# EDA findings (auto-generated; copy the interpretation into the report)",
        "",
        "## Images",
        f"- {s['train_images']} train / {s['test_images']} test images, {s['n_classes']} classes.",
        f"- Images per train class: min {ic['min']}, max {ic['max']}, mean {ic['mean']:.1f} "
        f"(max/min = {ic['imbalance_ratio_max_over_min']:.2f}) -> {'nearly balanced' if ic['imbalance_ratio_max_over_min'] < 1.5 else 'imbalanced'};"
        " only ~30 images per class, so over-fitting is the main risk (strong augmentation + transfer learning).",
        f"- Image sizes vary: width {s['image_size_px']['width_min']}-{s['image_size_px']['width_max']} px, "
        f"height {s['image_size_px']['height_min']}-{s['image_size_px']['height_max']} px -> must resize/crop to a fixed size.",
        f"- Colour modes: {s['colour_modes']}; non-RGB (e.g. grayscale) images: {gray} -> converted to RGB when loading.",
        f"- Corrupt files: {len(s['corrupt_files'])}.",
        f"- Duplicates (dHash): {s['duplicates']['train_duplicate_groups']} duplicate groups in train, "
        f"{s['duplicates']['train_test_overlap_images']} test images also appear in train (possible leakage).",
        f"- Pixel mean RGB {[round(x, 3) for x in s['pixel_mean_rgb']]}, std {[round(x, 3) for x in s['pixel_std_rgb']]} "
        "(close to ImageNet statistics, so ImageNet normalisation is used for all models).",
        "",
        "## Captions",
        f"- Captions per image (train): {cap['captions_per_image_train']} (expected 10).",
        f"- Raw caption length (words): mean {cap['raw_length'].get('mean', 0):.1f}, "
        f"p5 {cap['raw_length'].get('p5', 0)}, p95 {cap['raw_length'].get('p95', 0)}, max {cap['raw_length'].get('max', 0)}.",
        f"- Vocabulary (train): {cap['vocab_raw_train']} raw -> {cap['vocab_clean_train']} after cleaning; "
        f"{cap['words_seen_once_raw']} words appear only once (typos + rare words).",
        f"- Probable typos found: {cap['probable_typos_found']} (typo fix applied: {cap['typo_fix_applied']}); review typo_map.json.",
        f"- Noisy captions (counts): {cap['noisy_counts']}.",
        f"- Cleaning removed {cap['exact_duplicate_or_short_captions_removed']} captions "
        f"(too short/long or exact duplicates within an image).",
        "",
        "## Decisions",
        "- Cleaning: split on newline, lowercase, strip accents/non-ASCII, drop punctuation, collapse spaces, "
        "fix conservative typos, drop captions with <3 or >50 words, de-duplicate per image.",
        "- Split: stratified 85/15 train/validation from the official train split (seeded, saved to outputs/splits); "
        "the official test split is used only for the final evaluation.",
        "- Captions are split by IMAGE (never by caption) so the 10 captions of one image never straddle train/val.",
        "- Augmentation: horizontal flip, mild random-resized-crop (scale>=0.6), small rotation, mild colour jitter "
        "(hue almost untouched because colour identifies species), random erasing. No vertical flip.",
    ]
    if typo_map:
        sample = list(typo_map.items())[:10]
        lines += ["", "## Sample of detected typos", *[f"- `{a}` -> `{b}`" for a, b in sample]]
    path.write_text("\n".join(lines), encoding="utf-8")
