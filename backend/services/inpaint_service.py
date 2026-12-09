import base64
import cv2
import numpy as np


def _extract_text_ink_mask(img: np.ndarray, poly: np.ndarray, stroke_pad: int = 2) -> np.ndarray | None:
    """
    Isolates ONLY the foreground text ink pixels inside a polygon by comparing against
    the immediate outer perimeter ring. Leaves background texture around/between letters untouched.
    """
    h, w = img.shape[:2]
    poly_int = poly.astype(np.int32)
    xs = poly_int[:, 0]
    ys = poly_int[:, 1]
    min_x = max(0, int(np.min(xs)))
    min_y = max(0, int(np.min(ys)))
    max_x = min(w, int(np.max(xs)))
    max_y = min(h, int(np.max(ys)))

    if max_x <= min_x or max_y <= min_y:
        return None

    pad = 8
    rx1, ry1 = max(0, min_x - pad), max(0, min_y - pad)
    rx2, ry2 = min(w, max_x + pad), min(h, max_y + pad)

    roi = img[ry1:ry2, rx1:rx2]
    rh, rw = roi.shape[:2]
    local_poly = poly_int.copy()
    local_poly[:, 0] -= rx1
    local_poly[:, 1] -= ry1

    poly_mask = np.zeros((rh, rw), dtype=np.uint8)
    cv2.fillPoly(poly_mask, [local_poly], 255)

    # Measure perimeter background color outside the polygon
    k_outer = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    ring_mask = cv2.subtract(cv2.dilate(poly_mask, k_outer, iterations=1), poly_mask)
    ring_pixels = roi[ring_mask == 255]
    if len(ring_pixels) == 0:
        return None

    bg_bgr = np.median(ring_pixels, axis=0).astype(np.float32)
    dist = np.linalg.norm(roi.astype(np.float32) - bg_bgr, axis=2)

    inside_dist = dist[poly_mask == 255]
    if len(inside_dist) == 0:
        return None

    # Use Otsu threshold with a safe floor above background noise so texture isn't flagged as ink
    bg_noise = float(np.std(np.linalg.norm(ring_pixels.astype(np.float32) - bg_bgr, axis=1)))
    scaled = np.clip(inside_dist, 0, 255).astype(np.uint8)
    otsu_val, _ = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = max(18.0, bg_noise * 2.4, float(otsu_val) * 0.72)

    ink_roi = np.where((poly_mask == 255) & (dist >= thresh), 255, 0).astype(np.uint8)

    # Dilate slightly (2px) to remove anti-aliasing halos cleanly without touching outer background
    if stroke_pad > 0:
        k_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (stroke_pad * 2 + 1, stroke_pad * 2 + 1))
        ink_roi = cv2.dilate(ink_roi, k_dilate, iterations=1)
        # Keep strictly inside slightly expanded polygon
        k_bound = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        poly_bound = cv2.dilate(poly_mask, k_bound, iterations=1)
        ink_roi = cv2.bitwise_and(ink_roi, poly_bound)

    if np.sum(ink_roi > 0) < 8:
        return None

    return ink_roi, (rx1, ry1, rx2, ry2)


def _dominant_background(roi_img: np.ndarray, hole: np.ndarray, tol: float = 38.0, iters: int = 3) -> np.ndarray | None:
    """
    Estimates the background colour as the dominant (most common) colour outside the hole,
    refined over a few passes. Lets the fill ignore neighbouring foreground (other glyphs,
    a nearby object) instead of averaging its colour into the reconstruction.
    """
    ys, xs = np.where(hole == 0)
    if len(xs) < 32:
        return None
    if len(xs) > 40000:  # ample samples; keeps large ROIs fast
        sel = np.linspace(0, len(xs) - 1, 40000).astype(np.int64)
        ys, xs = ys[sel], xs[sel]
    px = roi_img[ys, xs].astype(np.float32)

    q = np.clip(px // 24, 0, 10).astype(np.int32)
    keys = q[:, 0] * 121 + q[:, 1] * 11 + q[:, 2]
    vals, counts = np.unique(keys, return_counts=True)
    center = px[keys == vals[int(np.argmax(counts))]].mean(axis=0)

    for _ in range(iters):
        d = np.linalg.norm(px - center, axis=1)
        sel = d <= tol
        if int(np.sum(sel)) < 32:
            break
        new_center = px[sel].mean(axis=0)
        if float(np.max(np.abs(new_center - center))) < 0.5:
            center = new_center
            break
        center = new_center

    return center


def _ring_mask_for_hole(hole: np.ndarray, ring_width: int = 7) -> np.ndarray:
    """Clean background band immediately surrounding the hole."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ring_width * 2 + 1, ring_width * 2 + 1))
    return cv2.subtract(cv2.dilate(hole, k, iterations=1), hole)


def _diffusion_fill(roi_img: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """
    Reconstructs the missing area as a smooth diffusion from the surrounding pixels
    (normalized convolution at increasing radii). Never pulls foreground colour sideways
    the way a short-radius inpaint does, so no object streaks survive in the fill.
    """
    rh, rw = hole.shape[:2]
    scale = min(1.0, 96.0 / max(rh, rw))
    if scale < 1.0:
        sw, sh = max(4, int(round(rw * scale))), max(4, int(round(rh * scale)))
        small_img = cv2.resize(roi_img, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
        small_hole = cv2.resize(hole, (sw, sh), interpolation=cv2.INTER_NEAREST)
    else:
        small_img = roi_img.astype(np.float32)
        small_hole = hole

    known = (small_hole == 0).astype(np.float32)
    if float(np.sum(known)) < 4.0:
        base_color = np.median(roi_img.reshape(-1, 3), axis=0).astype(np.float32)
        return np.broadcast_to(base_color, (rh, rw, 3)).astype(np.float32).copy()

    base = small_img * known[..., None]
    estimate = None
    sigma = 1.5
    limit = max(small_hole.shape[:2])
    while sigma <= limit:
        num = cv2.GaussianBlur(base, (0, 0), sigma)
        den = cv2.GaussianBlur(known, (0, 0), sigma)
        cur = num / np.maximum(den, 1e-6)[..., None]
        usable = (den > 1e-3)[..., None]
        estimate = np.where(usable, cur, estimate) if estimate is not None else cur
        sigma *= 2.0

    estimate = estimate.astype(np.float32)
    return cv2.resize(estimate, (rw, rh), interpolation=cv2.INTER_CUBIC)


def _masked_blur(roi_img: np.ndarray, known: np.ndarray, sigma: float) -> np.ndarray:
    """Normalized convolution: blurs using known pixels only, so hole content can never
    tint the low-frequency background estimate near the hole boundary."""
    weight = known.astype(np.float32)
    num = cv2.GaussianBlur(roi_img.astype(np.float32) * weight[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(weight, (0, 0), sigma)
    out = num / np.maximum(den, 1e-6)[..., None]
    fallback = np.median(roi_img[known].reshape(-1, 3), axis=0) if np.any(known) else np.zeros(3, np.float32)
    return np.where((den > 1e-3)[..., None], out, fallback)


def _surface_basis(xs: np.ndarray, ys: np.ndarray, order: int, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Polynomial background basis (planar or quadratic) evaluated at samples and over the ROI.
    Coordinates are normalized to [0, 1] so the least-squares fit stays well conditioned."""
    hgt, wid = int(shape[0]), int(shape[1])

    def one(x, y):
        x = x.astype(np.float32) / max(1.0, float(wid))
        y = y.astype(np.float32) / max(1.0, float(hgt))
        cols = [x, y, np.ones_like(x)]
        if order >= 2:
            cols = [x * x, y * y, x * y] + cols
        return np.stack(cols, axis=1)

    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    return one(xs, ys), one(xx.ravel(), yy.ravel())


def _fit_plane_background(
    roi_img: np.ndarray,
    hole: np.ndarray,
    ring_mask: np.ndarray,
    known: np.ndarray | None = None,
) -> np.ndarray | None:
    """
    Robust smooth background model (planar or quadratic, chosen by cross-validation) fitted on
    the clean ring around the hole from known pixels only. On plain / gradient / vignetted
    backgrounds this reproduces the surrounding lighting with no object tint.
    """
    rh, rw = hole.shape[:2]
    scale = min(1.0, 480.0 / max(rh, rw))
    if scale < 1.0:
        sw = max(24, int(round(rw * scale)))
        sh = max(24, int(round(rh * scale)))
        work_img = cv2.resize(roi_img, (sw, sh), interpolation=cv2.INTER_AREA)
        work_hole = cv2.resize(hole, (sw, sh), interpolation=cv2.INTER_NEAREST)
        work_ring = cv2.resize(ring_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
    else:
        work_img, work_hole, work_ring = roi_img, hole, ring_mask

    ys, xs = np.where(work_ring == 255)
    if len(xs) < 24:
        return None

    if known is None:
        known = work_hole == 0
    elif scale < 1.0:
        known = cv2.resize(known.astype(np.uint8) * 255, (sw, sh), interpolation=cv2.INTER_NEAREST) > 127
    blurred = _masked_blur(work_img, known, 9.0)
    samples = blurred[ys, xs]

    # Robust trim: discard ring pixels that are not background (stray texture, neighbouring art)
    med = np.median(samples, axis=0)
    dev = np.linalg.norm(samples - med, axis=1)
    thr = max(6.0, float(np.median(dev)) * 2.5)
    keep = dev <= thr
    if int(np.sum(keep)) < 24:
        keep = np.ones(len(xs), dtype=bool)

    kx, ky = xs[keep], ys[keep]
    sample_vals = samples[keep]
    if len(kx) < 24:
        return None

    # Cross-validate planar vs quadratic on a held-out slice of the ring and keep the better fit.
    rng = np.random.default_rng(1234)
    perm = rng.permutation(len(kx))
    hold_n = max(6, len(kx) // 4)
    hold_idx, fit_idx = perm[:hold_n], perm[hold_n:]

    best = None
    for order in (1, 2):
        A_fit, A_full = _surface_basis(kx, ky, order, work_img.shape[:2])
        if len(fit_idx) < A_fit.shape[1] + 2:
            continue
        coefs = []
        for c in range(3):
            coef, *_ = np.linalg.lstsq(A_fit[fit_idx], sample_vals[fit_idx, c], rcond=None)
            coefs.append(coef)
        coefs = np.stack(coefs, axis=1)
        pred_hold = A_fit[hold_idx] @ coefs
        err = float(np.mean(np.abs(pred_hold - sample_vals[hold_idx])))
        if best is None or err < best[0]:
            best = (err, A_full, coefs)

    if best is None:
        return None

    _, A_full, coefs = best
    surface = (A_full @ coefs).reshape(work_img.shape[0], work_img.shape[1], 3).astype(np.float32)

    # Never extrapolate beyond the local background range
    lo = np.percentile(sample_vals, 1, axis=0).astype(np.float32) - 12.0
    hi = np.percentile(sample_vals, 99, axis=0).astype(np.float32) + 12.0
    surface = np.clip(surface, lo, hi)

    if scale < 1.0:
        surface = cv2.resize(surface, (rw, rh), interpolation=cv2.INTER_CUBIC)

    return np.clip(surface, 0, 255)


def _synthesize_border_texture_hf(
    roi_img: np.ndarray,
    roi_mask: np.ndarray,
    valid_bg: np.ndarray | None = None,
) -> np.ndarray:
    """
    Synthesizes real high-frequency grain/linen weave from clean unmasked border strips
    around the masked hole so filled regions never look blurry or plastic.
    """
    rh, rw = roi_img.shape[:2]
    valid = (roi_mask == 0) if valid_bg is None else valid_bg

    # Extract zero-mean high-frequency detail from original ROI
    blur_k = 13 if min(rh, rw) >= 32 else 7
    low_freq = cv2.GaussianBlur(roi_img.astype(np.float32), (blur_k, blur_k), 0)
    hf = roi_img.astype(np.float32) - low_freq

    mask_u8 = (roi_mask > 0).astype(np.uint8)
    if np.sum(valid) < 16:
        return np.zeros_like(hf)

    # Find the largest fully clean border strip (top, bottom, left, or right) to tile seamlessly
    ys_m, xs_m = np.where(mask_u8 > 0)
    my1, my2 = int(np.min(ys_m)), int(np.max(ys_m)) + 1
    mx1, mx2 = int(np.min(xs_m)), int(np.max(xs_m)) + 1

    candidates = []
    # Strips must be essentially free of masked pixels, otherwise the tile would repeat
    # fragments of the erased object back into the fill.
    if my1 >= 8 and np.mean(valid[0:my1, :]) > 0.99:
        candidates.append(hf[0:my1, :])
    if rh - my2 >= 8 and np.mean(valid[my2:rh, :]) > 0.99:
        candidates.append(hf[my2:rh, :])
    if mx1 >= 8 and np.mean(valid[:, 0:mx1]) > 0.99:
        candidates.append(hf[:, 0:mx1])
    if rw - mx2 >= 8 and np.mean(valid[:, mx2:rw]) > 0.99:
        candidates.append(hf[:, mx2:rw])

    if candidates:
        # Pick the largest clean strip and mirror-tile it cleanly across the ROI
        best_strip = max(candidates, key=lambda s: s.shape[0] * s.shape[1])
        # Mirror vertically and horizontally for seamless zero-edge tiling (2x2 period)
        tile_h = np.concatenate([best_strip, np.flip(best_strip, axis=0)], axis=0)
        tile_2x2 = np.concatenate([tile_h, np.flip(tile_h, axis=1)], axis=1)
        th, tw = tile_2x2.shape[:2]
        if th > 0 and tw > 0:
            rep_y = (rh // th) + 1
            rep_x = (rw // tw) + 1
            tiled = np.tile(tile_2x2, (rep_y, rep_x, 1))[:rh, :rw]
            return tiled

    # Fallback: add matched per-channel subtle surface noise from valid pixels
    valid_hf = hf[valid]
    std_c = np.std(valid_hf, axis=0)
    noise = np.random.normal(0.0, std_c, size=(rh, rw, 3)).astype(np.float32)
    return noise


def _inpaint_roi_patch(img: np.ndarray, mask: np.ndarray, base_radius: int) -> np.ndarray:
    """
    Erases each connected masked region within a tight padded ROI crop.

    The hole is grown past the object's soft anti-aliased/shadow fringe, then completely
    replaced by a background model reconstructed from the clean surrounding ring
    (smooth light/colour gradient + matched grain), so no trace of the object survives.
    """
    result = img.copy()
    h, w = img.shape[:2]

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return result

    # Grow the hole beyond the supplied mask so the object fringe, halo and soft shadow
    # are covered instead of being blended back in.
    grow = int(max(2, base_radius) + 2)
    grow_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow * 2 + 1, grow * 2 + 1))

    for label_id in range(1, num_labels):
        bx, by, bw, bh, area = stats[label_id]
        if bw <= 0 or bh <= 0 or area < 4:
            continue

        pad = max(32, min(200, int(max(bw, bh) * 0.35) + grow * 3))
        x1 = max(0, bx - pad)
        y1 = max(0, by - pad)
        x2 = min(w, bx + bw + pad)
        y2 = min(h, by + bh + pad)

        roi_img = img[y1:y2, x1:x2]
        comp = np.where(labels[y1:y2, x1:x2] == label_id, 255, 0).astype(np.uint8)
        hole = cv2.dilate(comp, grow_k, iterations=1)
        rh, rw = roi_img.shape[:2]

        # Clean surrounding band used to measure / reconstruct the background
        ring_mask = _ring_mask_for_hole(hole, ring_width=7)
        ring_pixels = roi_img[ring_mask == 255]
        if ring_pixels.shape[0] < 16:
            ring_mask = np.where(hole == 0, 255, 0).astype(np.uint8)
            ring_pixels = roi_img[ring_mask == 255]

        # Keep only true background pixels (not the object, not neighbouring glyphs) so the
        # reconstruction can never inherit foreground colour from around the hole.
        bg_like = ring_mask > 0
        bg_color = _dominant_background(roi_img, hole)
        if bg_color is not None:
            dev_all = np.linalg.norm(roi_img.astype(np.float32) - bg_color, axis=2)
            outside = dev_all[hole == 0]
            if outside.size > 0:
                tol = float(min(90.0, max(22.0, 2.0 * np.percentile(outside, 55))))
                candidate = (hole == 0) & (dev_all <= tol)
                if int(np.sum(candidate)) >= 32:
                    bg_like = candidate
        bg_like &= hole == 0
        bg_like_u8 = np.where(bg_like, 255, 0).astype(np.uint8)

        clean_pixels = roi_img[bg_like]
        if clean_pixels.shape[0] >= 16:
            ring_std = float(np.mean(np.std(clean_pixels.astype(np.float32), axis=0)))
            # Mask-aware high-pass so object pixels can't leak into the grain measurement
            ring_blur = _masked_blur(roi_img, bg_like, 2.0)
            ring_hf = (roi_img.astype(np.float32) - ring_blur)[bg_like]
            ring_hf_std = np.std(ring_hf, axis=0)
        else:
            ring_std = 60.0
            ring_hf_std = np.zeros(3, dtype=np.float32)

        # 1. Smooth lighting / colour reconstruction (low-frequency base). Diffusion and the
        #    surface fit are fed clean background pixels only.
        blocked = np.where(bg_like, 0, 255).astype(np.uint8)
        smooth_fill = _diffusion_fill(roi_img, blocked)
        plane = _fit_plane_background(roi_img, hole, bg_like_u8, known=bg_like)
        flatness = float(np.clip(1.0 - ring_std / 26.0, 0.0, 1.0))
        if plane is not None:
            # On a smooth background the fitted surface is exact, so mixing in a globally
            # averaged estimate would only add a soft blob. Only textured backgrounds blend.
            if flatness >= 0.6:
                low_fill = plane
            else:
                low_fill = flatness * plane + (1.0 - flatness) * smooth_fill
        else:
            low_fill = smooth_fill

        # 2. Inject real surrounding high-frequency surface texture (fabric/grain/noise).
        #    Smooth backgrounds get matched grain only, so no repeated object fragments appear.
        if flatness >= 0.6:
            hf_tex = np.random.normal(0.0, ring_hf_std, size=(rh, rw, 3)).astype(np.float32)
        else:
            hf_tex = _synthesize_border_texture_hf(roi_img, hole, valid_bg=bg_like)
        textured_fill = np.clip(low_fill + hf_tex, 0, 255)

        # 3. Replace the whole hole (hard alpha inside) and feather only outward into clean
        #    background, so original object pixels never leak back into the result.
        alpha = cv2.GaussianBlur(hole.astype(np.float32) / 255.0, (5, 5), 0)
        alpha = np.maximum(alpha, (hole > 127).astype(np.float32))
        alpha = np.clip(alpha, 0.0, 1.0)[..., None]
        # Compose against the already-updated result so a later component can never write
        # original (still dirty) pixels back over an area that was filled earlier.
        current = result[y1:y2, x1:x2].astype(np.float32)
        roi_out = (textured_fill * alpha + current * (1.0 - alpha)).astype(np.uint8)
        result[y1:y2, x1:x2] = roi_out

    return result


def inpaint_image_regions(
    image_bytes: bytes,
    regions: list = None,
    mask_bytes: bytes = None,
    dilation_radius: int = 2
) -> dict:
    """
    Cleans and in-paints text strokes or object regions cleanly while preserving native resolution
    and surrounding background texture (zero blurry box halo around text).
    """
    try:
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return {"success": False, "error": "Invalid base image data"}

        h, w, _ = img.shape
        mask = np.zeros((h, w), dtype=np.uint8)
        used_ink_extraction = False

        # 1. Explicit pixel mask provided (Lasso / SAM segmentation)
        if mask_bytes:
            mask_arr = np.frombuffer(mask_bytes, np.uint8)
            decoded_mask = cv2.imdecode(mask_arr, cv2.IMREAD_GRAYSCALE)
            if decoded_mask is not None:
                if decoded_mask.shape[:2] != (h, w):
                    decoded_mask = cv2.resize(decoded_mask, (w, h), interpolation=cv2.INTER_NEAREST)
                # Keep the soft/anti-aliased object edge instead of cutting it at 50%,
                # otherwise a faint ghost outline of the object remains behind.
                mask = np.where(decoded_mask > 16, 255, 0).astype(np.uint8)
                if dilation_radius > 0:
                    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation_radius * 2 + 1, dilation_radius * 2 + 1))
                    mask = cv2.dilate(mask, k, iterations=1)

        # 2. Region polygons / bboxes
        if regions:
            for item in regions:
                if isinstance(item, dict):
                    is_box_mode = item.get("mode") == "box"
                    poly_pts = item.get("polygon")
                    bbox = item.get("bbox")

                    if poly_pts and not is_box_mode:
                        # OCR text erasure: extract ONLY the text ink strokes inside the polygon!
                        poly = np.array(poly_pts, dtype=np.int32)
                        extracted = _extract_text_ink_mask(img, poly, stroke_pad=1)
                        if extracted is not None:
                            ink_roi, (rx1, ry1, rx2, ry2) = extracted
                            mask[ry1:ry2, rx1:rx2] = cv2.bitwise_or(mask[ry1:ry2, rx1:rx2], ink_roi)
                            used_ink_extraction = True
                        else:
                            cv2.fillPoly(mask, [poly], 255)
                    elif poly_pts:
                        poly = np.array(poly_pts, dtype=np.int32)
                        cv2.fillPoly(mask, [poly], 255)
                    elif bbox:
                        bx, by, bw, bh = bbox
                        if not is_box_mode:
                            poly = np.array([[bx, by], [bx + bw, by], [bx + bw, by + bh], [bx, by + bh]], dtype=np.int32)
                            extracted = _extract_text_ink_mask(img, poly, stroke_pad=1)
                            if extracted is not None:
                                ink_roi, (rx1, ry1, rx2, ry2) = extracted
                                mask[ry1:ry2, rx1:rx2] = cv2.bitwise_or(mask[ry1:ry2, rx1:rx2], ink_roi)
                                used_ink_extraction = True
                            else:
                                cv2.rectangle(mask, (int(bx), int(by)), (int(bx + bw), int(by + bh)), 255, -1)
                        else:
                            cv2.rectangle(mask, (int(bx), int(by)), (int(bx + bw), int(by + bh)), 255, -1)
                elif isinstance(item, list) and len(item) == 4:
                    bx, by, bw, bh = item
                    cv2.rectangle(mask, (int(bx), int(by)), (int(bx + bw), int(by + bh)), 255, -1)

            # Only dilate manually-drawn boxes if we didn't already stroke-pad the ink mask
            if not used_ink_extraction and dilation_radius > 0:
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation_radius * 2 + 1, dilation_radius * 2 + 1))
                mask = cv2.dilate(mask, k, iterations=1)

        # 3. Run ROI-scoped texture-preserving inpainting
        result = _inpaint_roi_patch(img, mask, dilation_radius)

        _, buffer = cv2.imencode(".png", result, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        img_b64 = base64.b64encode(buffer).decode("utf-8")

        return {
            "success": True,
            "width": w,
            "height": h,
            "image_data_url": f"data:image/png;base64,{img_b64}",
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }
