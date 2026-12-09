import json
import os
import re
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import cv2
import huggingface_hub
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_INDEX_PATH = os.path.join(_BASE_DIR, "models", "fontdna_index.npz")
_META_PATH = os.path.join(_BASE_DIR, "models", "fontdna_meta.json")

_CATEGORIES = ("serif", "sans-serif", "display", "handwriting", "monospace")

_SESSION: ort.InferenceSession | None = None
_EMB_MATRIX: np.ndarray | None = None
_META_ENTRIES: list[dict[str, Any]] = []


def _load_resources() -> None:
    global _SESSION, _EMB_MATRIX, _META_ENTRIES
    if _SESSION is not None and _EMB_MATRIX is not None:
        return

    mdl_path = huggingface_hub.hf_hub_download(
        repo_id="ClosedBrain/FontDNA-V2",
        filename="glyphdna.onnx",
    )
    _SESSION = ort.InferenceSession(mdl_path, providers=["CPUExecutionProvider"])

    if os.path.exists(_INDEX_PATH) and os.path.exists(_META_PATH):
        data = np.load(_INDEX_PATH)
        _EMB_MATRIX = data["embeddings"].astype(np.float32)
        with open(_META_PATH, "r", encoding="utf-8") as f:
            _META_ENTRIES = json.load(f)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def _prepare_dna_batch(crops: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """
    Prepares FontDNA-V2 inputs cleanly:
      img: (B, 1, 40, W_max) float32 normalized per-crop
      cols: (B,) int64 where cols[i] = real_aligned_width // 8
    """
    prepared = []
    cols_list = []
    max_w = 8
    for c in crops:
        h, w = c.shape[:2]
        if h < 2 or w < 2:
            c = np.full((20, 20), 255, dtype=np.uint8)
            h, w = 20, 20
        new_w = max(8, min(320, int(round(w * (40.0 / h)))))
        interp = cv2.INTER_CUBIC if h < 40 else cv2.INTER_AREA
        resized = cv2.resize(c, (new_w, 40), interpolation=interp)
        aligned_w = min(320, ((new_w + 7) // 8) * 8)
        if aligned_w > new_w:
            resized = cv2.copyMakeBorder(
                resized,
                0,
                0,
                0,
                aligned_w - new_w,
                cv2.BORDER_CONSTANT,
                value=int(np.median(resized)),
            )
        norm = resized.astype(np.float32) / 255.0
        norm = (norm - float(norm.mean())) / (float(norm.std()) + 1e-4)
        prepared.append(norm)
        cols_list.append(max(1, aligned_w // 8))
        if aligned_w > max_w:
            max_w = aligned_w

    batch = np.zeros((len(prepared), 1, 40, max_w), dtype=np.float32)
    for idx, norm in enumerate(prepared):
        cur_w = norm.shape[1]
        batch[idx, 0, :, :cur_w] = norm
    return batch, np.array(cols_list, dtype=np.int64)


def _extract_word_crops(
    roi_bgr: np.ndarray,
    ink_mask_crop: np.ndarray | None,
    ink_is_light: bool,
) -> list[np.ndarray]:
    """
    Normalizes polarity (dark ink on light bg matching reference font renders)
    and splits multi-word text blocks into up to 4 cleanly padded word crops for FontDNA-V2.
    """
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    if ink_is_light:
        gray = 255 - gray

    h, w = gray.shape[:2]
    if h < 4 or w < 4:
        return [gray]

    if ink_mask_crop is None or ink_mask_crop.shape[:2] != (h, w):
        return [gray]

    col_ink = np.sum(ink_mask_crop > 0, axis=0)
    blank = col_ink <= max(0, int(h * 0.03))
    min_gap = max(3, int(h * 0.22))

    # Find contiguous word spans separated by blank runs >= min_gap
    spans: list[tuple[int, int]] = []
    in_word = False
    w_start = 0
    gap_run = 0
    for x in range(w):
        if not blank[x]:
            if not in_word:
                in_word = True
                w_start = x
            gap_run = 0
        elif in_word:
            gap_run += 1
            if gap_run >= min_gap:
                w_end = x - gap_run + 1
                if w_end - w_start >= 6:
                    spans.append((w_start, w_end))
                in_word = False
    if in_word:
        w_end = w - gap_run
        if w_end - w_start >= 6:
            spans.append((w_start, w_end))

    if len(spans) <= 1:
        return [gray]

    # Select up to 4 longest words (more font-discriminative glyphs than short 1-2 char words)
    spans_sorted = sorted(spans, key=lambda s: s[1] - s[0], reverse=True)[:4]
    crops = []
    for sx, ex in spans_sorted:
        pad_x = 3
        crops.append(gray[:, max(0, sx - pad_x):min(w, ex + pad_x)])
    return crops or [gray]


def _render_probe_word(ttf_path: str, word: str) -> np.ndarray | None:
    try:
        font = ImageFont.truetype(ttf_path, 48)
        tmp = Image.new("L", (4, 4), 255)
        d_tmp = ImageDraw.Draw(tmp)
        bbox = d_tmp.textbbox((0, 0), word, font=font)
        tw = max(4, bbox[2] - bbox[0])
        th = max(4, bbox[3] - bbox[1])
        pad = 10
        canvas = Image.new("L", (tw + pad * 2, th + pad * 2), 255)
        d = ImageDraw.Draw(canvas)
        d.text((pad - bbox[0], pad - bbox[1]), word, font=font, fill=20)
        arr = np.array(canvas)
        ys, xs = np.where(arr < 235)
        if len(ys) < 6 or len(xs) < 6:
            return None
        y1, y2 = max(0, int(np.min(ys)) - 2), min(arr.shape[0], int(np.max(ys)) + 3)
        x1, x2 = max(0, int(np.min(xs)) - 2), min(arr.shape[1], int(np.max(xs)) + 3)
        return arr[y1:y2, x1:x2]
    except Exception:
        return None


def _pick_best_probe_word(text: str) -> str:
    tokens = [t for t in re.split(r"\s+", text.strip()) if len(t) >= 2]
    if not tokens:
        return "Typography"
    # Prefer longest alpha-rich word for sharp serif/sans DNA comparison
    tokens.sort(key=lambda t: (sum(ch.isalpha() for ch in t), len(t)), reverse=True)
    return tokens[0][:16]


def classify_font_dna(
    roi_bgr: np.ndarray,
    ink_mask_crop: np.ndarray | None,
    ink_is_light: bool,
    text: str,
    top_k: int = 5,
) -> dict[str, Any]:
    """
    Runs ClosedBrain/FontDNA-V2 on word crops from the text region:
      1) Predicts style (bold, italic, underline) and category (serif, sans-serif, display, handwriting, monospace).
      2) Filters indexed Google + OS fonts strictly by category & style, selects top-24 via precomputed DNA.
      3) Re-ranks top-24 via batched exact-word cosine similarity rendered from candidate TTFs.
    """
    fallback = {
        "candidates": [],
        "category": "sans-serif",
        "isBold": False,
        "isItalic": False,
        "isUnderline": False,
        "boldProb": 0.0,
        "italicProb": 0.0,
    }
    try:
        _load_resources()
        if _SESSION is None or _EMB_MATRIX is None or not _META_ENTRIES or roi_bgr.size == 0:
            return fallback

        word_crops = _extract_word_crops(roi_bgr, ink_mask_crop, ink_is_light)
        img_t, cols_t = _prepare_dna_batch(word_crops)
        embs, style_logits, cat_logits, _conf_logits, _script_logits = _SESSION.run(
            None, {"img": img_t, "cols": cols_t}
        )

        embs = embs / np.maximum(np.linalg.norm(embs, axis=1, keepdims=True), 1e-8)
        query_emb = np.mean(embs, axis=0)
        query_emb = query_emb / max(float(np.linalg.norm(query_emb)), 1e-8)

        styles_prob = _sigmoid(style_logits)
        bold_prob = float(np.mean(styles_prob[:, 0]))
        italic_prob = float(np.mean(styles_prob[:, 1]))
        underline_prob = float(np.mean(styles_prob[:, 2]))

        cat_probs = np.mean(_softmax(cat_logits), axis=0)
        cat_idx = int(np.argmax(cat_probs))
        pred_cat = _CATEGORIES[cat_idx] if 0 <= cat_idx < len(_CATEGORIES) else "sans-serif"

        want_bold = bold_prob >= 0.55
        want_italic = italic_prob >= 0.55

        # Stage 1: strict category + style filter on pre-indexed FontDNA embeddings
        cat_indices = [
            i for i, m in enumerate(_META_ENTRIES)
            if m["category"] == pred_cat
        ]
        # Display fonts sometimes overlap sans-serif when confidence margin is tight
        if pred_cat == "display" and float(cat_probs[cat_idx]) < 0.65:
            second_idx = int(np.argsort(cat_probs)[::-1][1])
            second_cat = _CATEGORIES[second_idx]
            cat_indices = [
                i for i, m in enumerate(_META_ENTRIES)
                if m["category"] in (pred_cat, second_cat)
            ]

        if not cat_indices:
            cat_indices = list(range(len(_META_ENTRIES)))

        styled_indices = [
            i for i in cat_indices
            if (int(_META_ENTRIES[i]["weight"]) >= 600) == want_bold
            and (_META_ENTRIES[i]["style"] == "italic") == want_italic
        ]
        # If rare combination (e.g. italic + bold) has < 6 candidates in this category, relax weight first
        if len(styled_indices) < 6:
            styled_indices = [
                i for i in cat_indices
                if (_META_ENTRIES[i]["style"] == "italic") == want_italic
            ]
        if len(styled_indices) < 6:
            styled_indices = cat_indices

        sub_embs = _EMB_MATRIX[styled_indices]
        stage1_sims = sub_embs @ query_emb
        top_local = np.argsort(stage1_sims)[::-1][:24]
        top_global = [styled_indices[int(j)] for j in top_local]
        stage1_scores = {styled_indices[int(j)]: float(stage1_sims[int(j)]) for j in top_local}

        # Stage 2: batched exact-word cosine re-ranking across top-24 candidates
        probe_word = _pick_best_probe_word(text)
        live_entries = []
        live_crops = []
        for gi in top_global:
            meta = _META_ENTRIES[gi]
            ttf_path = meta.get("path", "")
            if ttf_path and os.path.exists(ttf_path):
                crop = _render_probe_word(ttf_path, probe_word)
                if crop is not None:
                    live_entries.append((gi, meta))
                    live_crops.append(crop)

        scored: list[tuple[float, dict[str, Any]]] = []
        if live_crops:
            b_img, b_cols = _prepare_dna_batch(live_crops)
            b_embs = _SESSION.run(None, {"img": b_img, "cols": b_cols})[0]
            b_embs = b_embs / np.maximum(np.linalg.norm(b_embs, axis=1, keepdims=True), 1e-8)
            word_sims = b_embs @ query_emb

            for k, (gi, meta) in enumerate(live_entries):
                # Blend exact-word match strongly with general typography index DNA
                sim = 0.72 * float(word_sims[k]) + 0.28 * stage1_scores[gi]
                scored.append((sim, meta))
        else:
            for gi in top_global:
                scored.append((stage1_scores[gi], _META_ENTRIES[gi]))

        scored.sort(key=lambda item: item[0], reverse=True)

        candidates: list[dict[str, Any]] = []
        seen_families: set[str] = set()
        for sim, meta in scored:
            fam = meta["family"]
            if fam.lower() in seen_families:
                continue
            seen_families.add(fam.lower())
            candidates.append({
                "fontFamily": fam,
                "fontWeight": str(meta["weight"]),
                "fontStyle": "italic" if meta["style"] == "italic" else "normal",
                "confidence": round(max(0.0, min(1.0, sim)), 4),
            })
            if len(candidates) >= top_k:
                break

        return {
            "candidates": candidates,
            "category": pred_cat,
            "isBold": want_bold,
            "isItalic": want_italic,
            "isUnderline": underline_prob >= 0.55,
            "boldProb": round(bold_prob, 3),
            "italicProb": round(italic_prob, 3),
        }
    except Exception:
        return fallback
