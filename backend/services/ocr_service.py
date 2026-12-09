import base64
import math
import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

try:
    from .font_classifier import classify_font_dna
except ImportError:
    from services.font_classifier import classify_font_dna

# Lazy singleton OCR engine instance
_engine = None


def get_ocr_engine():
    global _engine
    if _engine is None:
        _engine = RapidOCR(
            max_side_len=4096,
            det_limit_side_len=1600,
            det_limit_type="max",
            det_unclip_ratio=1.35,
        )
    return _engine


def _char_width_weight(ch: str) -> float:
    if ch in "Iijl1.,:;!|'`":
        return 0.45
    if ch in "MWmw@%":
        return 1.35
    if ch in "frt()[]/-":
        return 0.65
    if ch.islower():
        return 0.82
    return 1.0


def _restore_spaces_from_crop(
    full_img: np.ndarray,
    ink_mask: np.ndarray,
    bbox: list[int] | tuple[int, int, int, int],
    text: str,
    angle_deg: float = 0.0,
) -> str:
    """
    RapidOCR / PP-OCR frequently drops spaces between uppercase English words
    (e.g. 'ARTEMISLABS' or 'CERTIFICATEOFSECONDARYEDUCATION').
    This isolates true inter-word projection gaps, slices zero-overlap word images,
    runs batched RapidOCR word recognition, and falls back to proportional gap mapping.
    """
    if len(text.strip()) < 5:
        return text

    bx, by, bw, bh = [int(v) for v in bbox]
    full_h, full_w = full_img.shape[:2]
    iy, ix = np.where(ink_mask > 0)
    if len(iy) < 6 or bw < 20 or bh < 8:
        return text

    glyph_mask = ink_mask[int(np.min(iy)):int(np.max(iy)) + 1, int(np.min(ix)):int(np.max(ix)) + 1]
    y1 = max(0, by - 4)
    y2 = min(full_h, by + bh + 4)
    x1 = max(0, bx)
    x2 = min(full_w, bx + bw)
    line_bgr = full_img[y1:y2, x1:x2]
    if line_bgr.size == 0 or glyph_mask.size == 0:
        return text

    # Deskew tilted scans before projecting vertical word gaps
    if abs(angle_deg) >= 0.8:
        mh, mw = glyph_mask.shape[:2]
        m_mask = cv2.getRotationMatrix2D((mw / 2.0, mh / 2.0), -angle_deg, 1.0)
        glyph_mask = cv2.warpAffine(glyph_mask, m_mask, (mw, mh), flags=cv2.INTER_NEAREST, borderValue=0)

        lh, lw = line_bgr.shape[:2]
        bg_border = tuple(int(v) for v in np.median(line_bgr[[0, -1], :], axis=(0, 1)))
        m_bgr = cv2.getRotationMatrix2D((lw / 2.0, lh / 2.0), -angle_deg, 1.0)
        line_bgr = cv2.warpAffine(line_bgr, m_bgr, (lw, lh), flags=cv2.INTER_LINEAR, borderValue=bg_border)

        iy2, ix2 = np.where(glyph_mask > 0)
        if len(iy2) < 6:
            return text
        glyph_mask = glyph_mask[int(np.min(iy2)):int(np.max(iy2)) + 1, int(np.min(ix2)):int(np.max(ix2)) + 1]

    th, tw = glyph_mask.shape[:2]
    if tw < 20 or th < 8:
        return text

    col_ink = np.sum(glyph_mask > 0, axis=0)
    blank = col_ink <= max(0, int(th * 0.04))
    ink_cols = np.where(~blank)[0]
    if len(ink_cols) < 2:
        return text
    left_c, right_c = int(ink_cols[0]), int(ink_cols[-1])

    gaps = []
    in_gap = False
    gap_start = 0
    for x in range(left_c, right_c + 1):
        if blank[x] and not in_gap:
            in_gap = True
            gap_start = x
        elif not blank[x] and in_gap:
            in_gap = False
            gaps.append((gap_start, x - 1, x - gap_start))

    if not gaps:
        return text

    gap_widths = sorted(g[2] for g in gaps)
    p35 = float(np.percentile(gap_widths, 35))
    median_gap = float(gap_widths[len(gap_widths) // 2])
    min_word_gap = max(th * 0.29, p35 * 2.4, median_gap * 2.0)
    word_gaps = [g for g in gaps if g[2] >= min_word_gap]
    if not word_gaps:
        return text

    # If RapidOCR already matched all word breaks cleanly without long fused tokens, keep it
    if " " in text and text.count(" ") >= len(word_gaps) and max(len(tok) for tok in text.split(" ")) <= 12:
        return text

    # Slice strictly inside empty word gaps (zero glyph overlap) and run batched word recognition
    lw = line_bgr.shape[1]
    spans: list[tuple[int, int]] = []
    prev_x = left_c
    for g0, g1, _gw in word_gaps:
        spans.append((prev_x, g0))
        prev_x = g1 + 1
    spans.append((prev_x, right_c + 1))

    top_bot = np.concatenate([line_bgr[0, :], line_bgr[-1, :]], axis=0)
    bg_tuple = tuple(int(v) for v in np.median(top_bot, axis=0))

    word_imgs = []
    scale_x = lw / max(1.0, float(tw))
    for sx, ex in spans:
        rx_start = max(0, min(lw - 1, int(round(sx * scale_x))))
        rx_end = max(rx_start + 1, min(lw, int(round(ex * scale_x))))
        if rx_end - rx_start < 2:
            continue
        crop = line_bgr[:, rx_start:rx_end]
        pad_c = cv2.copyMakeBorder(crop, 4, 4, 8, 8, cv2.BORDER_CONSTANT, value=bg_tuple)
        word_imgs.append(pad_c)

    raw_ns = text.replace(" ", "")
    if len(word_imgs) >= 2:
        try:
            engine = get_ocr_engine()
            rec_out, _ = engine.text_rec(word_imgs)
            words = [w[0].strip() for w in rec_out if w[0].strip()]
            joined = " ".join(words)
            rec_ns = joined.replace(" ", "")
            if rec_ns.upper() == raw_ns.upper() or (
                len(rec_ns) >= max(4, len(raw_ns) - 1) and abs(len(rec_ns) - len(raw_ns)) <= 1
            ):
                return joined
        except Exception:
            pass

    # Deterministic fallback: place spaces at proportional character-width breaks matching ink spans
    if len(raw_ns) >= 4 and len(spans) >= 2:
        weights = [_char_width_weight(ch) for ch in raw_ns]
        total_wt = sum(weights)
        cum_fracs = []
        acc = 0.0
        for wt in weights[:-1]:
            acc += wt
            cum_fracs.append(acc / max(1e-6, total_wt))

        span_inks = [max(1, ex - sx) for sx, ex in spans]
        total_span_ink = sum(span_inks)
        split_indices = set()
        acc_ink = 0
        for s_ink in span_inks[:-1]:
            acc_ink += s_ink
            target_frac = acc_ink / max(1, total_span_ink)
            best_i = min(range(len(cum_fracs)), key=lambda idx: abs(cum_fracs[idx] - target_frac))
            split_indices.add(best_i + 1)

        out_chars = []
        for idx, ch in enumerate(raw_ns):
            if idx in split_indices:
                out_chars.append(" ")
            out_chars.append(ch)
        res_str = "".join(out_chars).strip()
        if " " in res_str:
            return res_str

    return text


def _measure_stem_weight_and_slant(
    tight_ink: np.ndarray,
    text: str,
    box_w: int,
    ink_h: int
) -> tuple[str, str, str]:
    """
    Measures physical median stem thickness (using centerline radius instead of junction p85)
    so normal-weight text is never inflated to 800/900 super-bold, plus baseline serif/aspect fallback.
    """
    ih, iw = tight_ink.shape[:2]
    if ih < 6 or iw < 6 or np.sum(tight_ink > 0) < 12:
        return "Inter", "400", "normal"

    dist_tf = cv2.distanceTransform(tight_ink, cv2.DIST_L2, 3)
    radii = dist_tf[tight_ink > 0]
    if len(radii) == 0:
        return "Inter", "400", "normal"

    # Use true median radius across all stroke pixels so discrete 1px jumps on small text
    # don't inflate regular/thin strokes into bold at p65+ corners
    stem_radius = float(np.median(radii))
    mean_radius = float(np.mean(radii))
    cv_stroke = float(np.std(radii)) / max(0.3, mean_radius)
    stem_ratio = (stem_radius * 2.0) / max(12.0, float(ink_h))

    if stem_ratio >= 0.24:
        font_weight = "900"
    elif stem_ratio >= 0.20:
        font_weight = "800"
    elif stem_ratio >= 0.165:
        font_weight = "700"
    elif stem_ratio >= 0.142:
        font_weight = "600"
    elif stem_ratio >= 0.122:
        font_weight = "500"
    elif stem_ratio <= 0.082:
        font_weight = "300"
    else:
        font_weight = "400"

    font_style = "normal"
    if ih >= 14 and len(text) >= 2:
        num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(tight_ink, connectivity=8)
        slants = []
        for cid in range(1, num_cc):
            cw, ch, area = stats[cid, cv2.CC_STAT_WIDTH], stats[cid, cv2.CC_STAT_HEIGHT], stats[cid, cv2.CC_STAT_AREA]
            if ch >= ih * 0.55 and area >= 15 and cw <= ih * 1.3:
                cy_min = stats[cid, cv2.CC_STAT_TOP]
                comp_mask = (labels[cy_min:cy_min + ch, :] == cid)
                top_xs = np.where(comp_mask[:ch // 3, :])[1]
                bot_xs = np.where(comp_mask[(2 * ch) // 3:, :])[1]
                if len(top_xs) > 0 and len(bot_xs) > 0:
                    dx = float(np.mean(top_xs) - np.mean(bot_xs))
                    slants.append(dx / max(1.0, float(ch)))
        if slants and float(np.median(slants)) > 0.12:
            font_style = "italic"

    avg_char_aspect = (float(box_w) / max(1.0, float(len(text)))) / max(10.0, float(ink_h))
    row_ink = np.sum(tight_ink > 0, axis=1) / max(1.0, float(iw))
    top_band = float(np.mean(row_ink[:max(1, ih // 6)]))
    mid_band = float(np.mean(row_ink[ih // 3:(2 * ih) // 3]))
    bot_band = float(np.mean(row_ink[max(0, ih - max(1, ih // 6)):]))
    edge_flare = ((top_band + bot_band) * 0.5) / max(0.05, mid_band)

    if avg_char_aspect < 0.49:
        font_family = "Oswald"
    elif cv_stroke >= 0.48 and edge_flare >= 1.15:
        font_family = "Playfair Display" if text.isupper() or ink_h >= 24 else "Merriweather"
    elif cv_stroke < 0.42 and edge_flare >= 1.28:
        font_family = "Roboto Slab"
    elif edge_flare >= 1.22 and cv_stroke >= 0.40:
        font_family = "Merriweather"
    elif text.isupper() and avg_char_aspect >= 0.63:
        font_family = "Montserrat"
    elif avg_char_aspect >= 0.58:
        font_family = "Inter"
    else:
        font_family = "Roboto"

    return font_family, font_weight, font_style


def _rgb_to_hex(rgb_vals) -> str:
    r = max(0, min(255, int(round(rgb_vals[0]))))
    g = max(0, min(255, int(round(rgb_vals[1]))))
    b = max(0, min(255, int(round(rgb_vals[2]))))
    return f"#{r:02x}{g:02x}{b:02x}"


def _extract_ink_color_variations(
    ink_rgb: np.ndarray,
    core_rgb: np.ndarray,
    primary_rgb: np.ndarray,
    alt_cluster_rgb: np.ndarray | None,
) -> list[str]:
    """
    Extracts 6 real, perceptually ordered ink shades sampled straight from the
    original text strokes (primary mode, secondary cluster, highlight peak,
    deep shadow tone, full median, plus subtle +/- lightness micro-nudges).
    """
    candidates_rgb: list[tuple[int, int, int]] = [
        (int(primary_rgb[0]), int(primary_rgb[1]), int(primary_rgb[2]))
    ]

    def _add_candidate(rgb_arr) -> None:
        cand = (
            max(0, min(255, int(round(rgb_arr[0])))),
            max(0, min(255, int(round(rgb_arr[1])))),
            max(0, min(255, int(round(rgb_arr[2])))),
        )
        # Keep colors at least ~5 Euclidean RGB steps apart so swatches feel distinct
        for existing in candidates_rgb:
            dist = ((cand[0] - existing[0]) ** 2 + (cand[1] - existing[1]) ** 2 + (cand[2] - existing[2]) ** 2) ** 0.5
            if dist < 5.0:
                return
        candidates_rgb.append(cand)

    if alt_cluster_rgb is not None and len(alt_cluster_rgb) >= 4:
        _add_candidate(np.median(alt_cluster_rgb, axis=0))

    if len(core_rgb) >= 6:
        lumas = core_rgb[:, 0] * 0.299 + core_rgb[:, 1] * 0.587 + core_rgb[:, 2] * 0.114
        hi_cut = float(np.percentile(lumas, 78))
        lo_cut = float(np.percentile(lumas, 25))
        hi_px = core_rgb[lumas >= hi_cut]
        lo_px = core_rgb[lumas <= lo_cut]
        if len(hi_px) > 0:
            _add_candidate(np.median(hi_px, axis=0))
        if len(lo_px) > 0:
            _add_candidate(np.median(lo_px, axis=0))

    if len(ink_rgb) > 0:
        _add_candidate(np.median(ink_rgb, axis=0))

    # Fill up to 6 usable micro-shades with subtle perceptual lightness nudges around primary ink
    p_r, p_g, p_b = float(primary_rgb[0]), float(primary_rgb[1]), float(primary_rgb[2])
    for delta in (10, -10, 20, -20, 32, -32):
        if len(candidates_rgb) >= 6:
            break
        _add_candidate((p_r + delta, p_g + delta, p_b + delta))

    return [_rgb_to_hex(c) for c in candidates_rgb[:6]]


def analyze_text_style(img: np.ndarray, polygon: np.ndarray, text: str):
    """
    Samples exact core-spine ink color (eliminating edge/background bleed),
    measures true ink glyph bounds, classifies font features, and encodes a
    binary glyph crop mask for client-side pixel-IoU font matching.
    """
    h, w = img.shape[:2]
    poly = polygon.astype(np.int32)
    xs = poly[:, 0]
    ys = poly[:, 1]
    min_x = max(0, int(np.min(xs)))
    min_y = max(0, int(np.min(ys)))
    max_x = min(w, int(np.max(xs)))
    max_y = min(h, int(np.max(ys)))
    box_w = max(1, max_x - min_x)
    box_h = max(1, max_y - min_y)

    fallback_size = max(10, int(box_h * 0.85))
    fallback_colors = ["#111827", "#1f2937", "#374151", "#000000", "#4b5563", "#6b7280"]

    try:
        pad = 6
        rx1 = max(0, min_x - pad)
        ry1 = max(0, min_y - pad)
        rx2 = min(w, max_x + pad)
        ry2 = min(h, max_y + pad)

        roi = img[ry1:ry2, rx1:rx2]
        rh, rw = roi.shape[:2]

        local_poly = poly.copy()
        local_poly[:, 0] -= rx1
        local_poly[:, 1] -= ry1

        poly_mask = np.zeros((rh, rw), dtype=np.uint8)
        cv2.fillPoly(poly_mask, [local_poly], 255)

        k_outer = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
        ring_mask = cv2.subtract(cv2.dilate(poly_mask, k_outer, iterations=1), poly_mask)
        ring_pixels = roi[ring_mask == 255]

        if len(ring_pixels) == 0:
            ring_pixels = roi[poly_mask == 255]
        if len(ring_pixels) == 0:
            return "#111827", fallback_colors, "400", "normal", "Inter", fallback_size, None, None, None, [], False, "sans-serif"

        bg_bgr = np.median(ring_pixels, axis=0).astype(np.float32)

        # Build column-wise adaptive local background so uneven lighting / paper shadows
        # do not corrupt the ink mask, while keeping raw original RGB intact for sampling
        local_bg = np.broadcast_to(bg_bgr, (rh, rw, 3)).astype(np.float32).copy()
        col_bg_vals = np.zeros((rw, 3), dtype=np.float32)
        col_has_bg = np.zeros(rw, dtype=bool)
        for col_x in range(rw):
            ys_ring = np.where(ring_mask[:, col_x] == 255)[0]
            if len(ys_ring) > 0:
                col_bg_vals[col_x] = np.median(roi[ys_ring, col_x], axis=0)
                col_has_bg[col_x] = True
        if np.any(col_has_bg):
            valid_xs = np.where(col_has_bg)[0]
            for ch_i in range(3):
                interp_col = np.interp(np.arange(rw), valid_xs, col_bg_vals[valid_xs, ch_i])
                # Smooth smoothly across neighboring columns
                interp_col = cv2.GaussianBlur(interp_col.reshape(1, -1), (1, 15), 0).ravel()
                local_bg[:, :, ch_i] = interp_col[None, :]

        dist = np.linalg.norm(roi.astype(np.float32) - local_bg, axis=2)

        inside_dist = dist[poly_mask == 255]
        if len(inside_dist) == 0:
            return "#111827", fallback_colors, "400", "normal", "Inter", fallback_size, None, None, None, [], False, "sans-serif"

        scaled = np.clip(inside_dist, 0, 255).astype(np.uint8)
        otsu_thresh, _ = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thresh = max(18.0, float(otsu_thresh))

        ink_mask = np.where((poly_mask == 255) & (dist >= thresh), 255, 0).astype(np.uint8)
        if np.sum(ink_mask > 0) < 6:
            return "#111827", fallback_colors, "400", "normal", "Inter", fallback_size, None, None, None, [], False, "sans-serif"

        # True Core-Skeleton + 2-Mode K-Means Color Sampling (Canva photo-color accuracy):
        # isolates interior stroke center pixels and takes median RGB of the dominant ink cluster
        # so warm lighting tones like #f2efe9 or #4f312e are preserved without snapping to pure white/black.
        dist_tf_full = cv2.distanceTransform(ink_mask, cv2.DIST_L2, 3)
        ink_radii = dist_tf_full[ink_mask == 255]
        ink_rgb = roi[ink_mask == 255][:, [2, 1, 0]]

        eroded = cv2.erode(ink_mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
        if np.sum(eroded > 0) >= 8:
            core_rgb = roi[eroded == 255][:, [2, 1, 0]]
            eroded_radii = dist_tf_full[eroded == 255]
            if len(eroded_radii) >= 8:
                peak_mask = eroded_radii >= np.percentile(eroded_radii, 60)
                if np.sum(peak_mask) >= 4:
                    core_rgb = core_rgb[peak_mask]
        else:
            radius_cut = float(np.percentile(ink_radii, 75))
            core_rgb = ink_rgb[ink_radii >= radius_cut]

        if len(core_rgb) == 0:
            core_rgb = ink_rgb

        alt_cluster_rgb = None
        if len(core_rgb) >= 16:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 0.5)
            _, k_labels, _ = cv2.kmeans(
                core_rgb.astype(np.float32),
                2,
                None,
                criteria,
                3,
                cv2.KMEANS_PP_CENTERS,
            )
            counts = np.bincount(k_labels.ravel(), minlength=2)
            dom_idx = int(np.argmax(counts))
            alt_idx = 1 - dom_idx
            dom_rgb = core_rgb[k_labels.ravel() == dom_idx]
            alt_cluster_rgb = core_rgb[k_labels.ravel() == alt_idx]
            median_rgb = np.median(dom_rgb, axis=0).astype(int)
        else:
            median_rgb = np.median(core_rgb, axis=0).astype(int)

        r = max(0, min(255, int(median_rgb[0])))
        g = max(0, min(255, int(median_rgb[1])))
        b = max(0, min(255, int(median_rgb[2])))
        hex_color = f"#{r:02x}{g:02x}{b:02x}"
        color_candidates = _extract_ink_color_variations(ink_rgb, core_rgb, median_rgb, alt_cluster_rgb)

        crop_y1 = min_y - ry1
        crop_y2 = max_y - ry1
        crop_x1 = min_x - rx1
        crop_x2 = max_x - rx1
        tight_ink = ink_mask[crop_y1:crop_y2, crop_x1:crop_x2]

        # Filter stray isolated 1-2px noise specks so tight_bbox matches real letter ink bounds
        clean_tight = tight_ink
        total_ink_px = int(np.sum(tight_ink > 0))
        if total_ink_px >= 20:
            n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(tight_ink, connectivity=8)
            min_cc_area = max(3, int(total_ink_px * 0.004))
            filtered_mask = np.zeros_like(tight_ink)
            kept_any = False
            for cid in range(1, n_cc):
                c_area = int(cc_stats[cid, cv2.CC_STAT_AREA])
                c_h = int(cc_stats[cid, cv2.CC_STAT_HEIGHT])
                c_w = int(cc_stats[cid, cv2.CC_STAT_WIDTH])
                if c_area >= min_cc_area and (c_h >= 2 or c_w >= 2):
                    filtered_mask[cc_labels == cid] = 255
                    kept_any = True
            if kept_any:
                clean_tight = filtered_mask
                tight_ink = clean_tight

        iy, ix = np.where(clean_tight > 0)
        if len(iy) > 0:
            ink_y1, ink_y2 = int(np.min(iy)), int(np.max(iy)) + 1
            ink_x1, ink_x2 = int(np.min(ix)), int(np.max(ix)) + 1
            ink_h = ink_y2 - ink_y1
            ink_w = ink_x2 - ink_x1
            has_descenders = any(c in "gjpqy" for c in text)
            ratio = 0.88 if has_descenders else 0.72
            estimated_font_size = max(10, int(round(ink_h / ratio)))
            tight_bbox = (min_x + ink_x1, min_y + ink_y1, ink_w, ink_h)
            glyph_ink = tight_ink[ink_y1:ink_y2, ink_x1:ink_x2]
            ctx_pad = max(4, min(10, int(round(ink_h * 0.16))))
            gy1 = max(0, crop_y1 + ink_y1 - ctx_pad)
            gy2 = min(rh, crop_y1 + ink_y2 + ctx_pad)
            gx1 = max(0, crop_x1 + ink_x1 - ctx_pad)
            gx2 = min(rw, crop_x1 + ink_x2 + ctx_pad)
            ctx_roi_bgr = roi[gy1:gy2, gx1:gx2]
            ctx_ink_mask = ink_mask[gy1:gy2, gx1:gx2]
        else:
            estimated_font_size = fallback_size
            tight_bbox = (min_x, min_y, box_w, box_h)
            glyph_ink = tight_ink
            ctx_roi_bgr = roi[crop_y1:crop_y2, crop_x1:crop_x2]
            ctx_ink_mask = tight_ink

        fb_family, stem_weight, stem_style = _measure_stem_weight_and_slant(
            glyph_ink, text, tight_bbox[2], tight_bbox[3]
        )

        # Neural typography classification via ClosedBrain/FontDNA-V2 (batched exact-word cosine matching)
        ink_luma = 0.299 * r + 0.587 * g + 0.114 * b
        bg_luma = 0.299 * float(bg_bgr[2]) + 0.587 * float(bg_bgr[1]) + 0.114 * float(bg_bgr[0])
        ink_is_light = ink_luma > bg_luma
        dna = classify_font_dna(ctx_roi_bgr, ctx_ink_mask, ink_is_light, text, top_k=8)
        candidates = dna["candidates"]
        is_underline = bool(dna["isUnderline"])
        font_category = str(dna["category"])

        if candidates:
            top = candidates[0]
            font_family = top["fontFamily"]
            # Trust FontDNA's neural bold/regular classifier directly (only protect regular when !isBold)
            stem_w_int = int(stem_weight)
            dna_w_int = int(top["fontWeight"])
            if dna["isBold"]:
                font_weight = str(max(600, dna_w_int)) if dna["boldProb"] >= 0.72 else str(dna_w_int)
            elif not dna["isBold"] and stem_w_int <= 500:
                font_weight = str(min(400, dna_w_int))
            else:
                font_weight = str(dna_w_int)
            font_style = "italic" if (dna["isItalic"] or top["fontStyle"] == "italic" or stem_style == "italic") else "normal"
            for cand in candidates:
                cw_int = int(cand["fontWeight"])
                if not dna["isBold"] and cw_int > 400:
                    cand["fontWeight"] = "400"
        else:
            font_family, font_weight, font_style = fb_family, stem_weight, stem_style

        # Encode binary glyph mask for browser pixel-IoU font twin matching
        ink_crop_data_url = None
        if glyph_ink.size > 0 and glyph_ink.shape[0] >= 4 and glyph_ink.shape[1] >= 4:
            _, crop_buf = cv2.imencode(".png", glyph_ink, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            crop_b64 = base64.b64encode(crop_buf).decode("utf-8")
            ink_crop_data_url = f"data:image/png;base64,{crop_b64}"

        return hex_color, color_candidates, font_weight, font_style, font_family, estimated_font_size, tight_ink, tight_bbox, ink_crop_data_url, candidates, is_underline, font_category
    except Exception:
        return "#111827", fallback_colors, "400", "normal", "Inter", fallback_size, None, None, None, [], False, "sans-serif"


def detect_text_with_coordinates(image_bytes: bytes, roi_polygon: list | None = None) -> dict:
    """
    Scans either the user's Lasso-drawn region (100% native resolution, ~100ms) or the full image,
    extracting text segments with exact coordinates, core-spine hex color, weight, slant, and ink glyph mask.
    """
    try:
        nparr = np.frombuffer(image_bytes, np.uint8)
        full_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if full_img is None:
            return {"success": False, "error": "Could not decode image"}

        full_h, full_w, _ = full_img.shape
        offset_x, offset_y = 0, 0
        work_img = full_img
        roi_poly_np = None

        # If user drew a Lasso/Box around specific text, crop strictly to padded native ROI
        if roi_polygon and len(roi_polygon) >= 3:
            pts = np.array(roi_polygon, dtype=np.int32)
            pts[:, 0] = np.clip(pts[:, 0], 0, full_w - 1)
            pts[:, 1] = np.clip(pts[:, 1], 0, full_h - 1)
            px1, py1 = int(np.min(pts[:, 0])), int(np.min(pts[:, 1]))
            px2, py2 = int(np.max(pts[:, 0])), int(np.max(pts[:, 1]))
            pw, ph = max(1, px2 - px1), max(1, py2 - py1)

            pad = max(16, min(48, int(max(pw, ph) * 0.12)))
            offset_x = max(0, px1 - pad)
            offset_y = max(0, py1 - pad)
            rx2 = min(full_w, px2 + pad)
            ry2 = min(full_h, py2 + pad)

            work_img = full_img[offset_y:ry2, offset_x:rx2]
            roi_poly_np = pts

        engine = get_ocr_engine()
        ocr_result, elapse = engine(work_img)

        blocks = []
        if ocr_result:
            for idx, item in enumerate(ocr_result):
                polygon_raw, raw_text, conf = item
                local_poly = np.array(polygon_raw, dtype=np.float32)

                # Map detected coordinates back to full native image coordinates
                global_poly = local_poly.copy()
                global_poly[:, 0] += offset_x
                global_poly[:, 1] += offset_y

                # If user circled a region, filter out stray lines whose centers fall outside the drawn loop
                if roi_poly_np is not None:
                    cx = float(np.mean(global_poly[:, 0]))
                    cy = float(np.mean(global_poly[:, 1]))
                    inside = cv2.pointPolygonTest(roi_poly_np, (cx, cy), False) >= 0
                    if not inside:
                        # Also allow if any corner lies inside (for slightly tight loops)
                        if not any(cv2.pointPolygonTest(roi_poly_np, (float(px), float(py)), False) >= 0 for px, py in global_poly):
                            continue

                xs = global_poly[:, 0]
                ys = global_poly[:, 1]
                min_x = max(0, int(np.min(xs)))
                min_y = max(0, int(np.min(ys)))
                max_x = min(full_w, int(np.max(xs)))
                max_y = min(full_h, int(np.max(ys)))
                box_w = max_x - min_x
                box_h = max_y - min_y

                text_str = str(raw_text).strip()
                (
                    hex_color,
                    color_candidates,
                    font_weight,
                    font_style,
                    font_family,
                    est_size,
                    tight_ink,
                    tight_bbox,
                    ink_crop_data_url,
                    font_candidates,
                    is_underline,
                    font_category,
                ) = analyze_text_style(full_img, global_poly, text_str)

                final_bbox = list(tight_bbox) if tight_bbox is not None else [min_x, min_y, box_w, box_h]

                # Extract baseline tilt angle from RapidOCR top edge (snap tiny jitter < 0.6 deg to 0)
                angle_deg = 0.0
                if len(global_poly) >= 2:
                    dx_edge = float(global_poly[1][0] - global_poly[0][0])
                    dy_edge = float(global_poly[1][1] - global_poly[0][1])
                    if dx_edge >= 20.0:
                        raw_deg = math.degrees(math.atan2(dy_edge, dx_edge))
                        if -25.0 <= raw_deg <= 25.0 and abs(raw_deg) >= 0.6:
                            angle_deg = round(raw_deg, 2)

                if tight_ink is not None:
                    text_str = _restore_spaces_from_crop(full_img, tight_ink, final_bbox, text_str, angle_deg)

                blocks.append({
                    "id": f"text-{offset_x}-{offset_y}-{idx}",
                    "text": text_str,
                    "confidence": round(float(conf), 3),
                    "polygon": global_poly.tolist(),
                    "bbox": final_bbox,
                    "inkHeight": final_bbox[3],
                    "angle": angle_deg,
                    "fontSize": est_size,
                    "color": hex_color,
                    "colorCandidates": color_candidates,
                    "fontWeight": font_weight,
                    "fontStyle": font_style,
                    "fontFamily": font_family,
                    "fontCategory": font_category,
                    "underline": is_underline,
                    "fontCandidates": font_candidates,
                    "inkCropDataUrl": ink_crop_data_url,
                })

        return {
            "success": True,
            "image_width": full_w,
            "image_height": full_h,
            "text_count": len(blocks),
            "blocks": blocks,
            "inference_time_ms": round(float(sum(elapse) if isinstance(elapse, list) else 0) * 1000, 1)
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }
