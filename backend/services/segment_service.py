import io
import base64
import cv2
import numpy as np
from PIL import Image

_u2net_session = None


def get_u2net_session():
    global _u2net_session
    if _u2net_session is None:
        from rembg import new_session
        _u2net_session = new_session("u2net")
    return _u2net_session


def _build_segmentation_response(
    img: np.ndarray,
    final_mask: np.ndarray,
    mode: str,
    anchor: list[int],
    fallback_bbox: tuple[int, int, int, int]
) -> dict:
    h, w = img.shape[:2]
    ys, xs = np.where(final_mask > 127)
    if len(xs) > 0 and len(ys) > 0:
        min_x = int(np.min(xs))
        min_y = int(np.min(ys))
        max_x = int(np.max(xs))
        max_y = int(np.max(ys))
        obj_w = max(1, max_x - min_x + 1)
        obj_h = max(1, max_y - min_y + 1)
    else:
        min_x, min_y, obj_w, obj_h = fallback_bbox

    # Smooth cutout alpha edge slightly (1px feather) for natural compositing
    soft_alpha = cv2.GaussianBlur(final_mask, (3, 3), 0)
    b, g, r = cv2.split(img)
    rgba = cv2.merge([b, g, r, soft_alpha])
    crop_cutout = rgba[min_y:min_y + obj_h, min_x:min_x + obj_w]

    _, cutout_buf = cv2.imencode(".png", crop_cutout, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    cutout_b64 = base64.b64encode(cutout_buf).decode("utf-8")

    # Binary mask (0/255) for clean Inpaint / Object Eraser
    bin_mask = np.where(final_mask > 127, 255, 0).astype(np.uint8)
    _, mask_buf = cv2.imencode(".png", bin_mask, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    mask_b64 = base64.b64encode(mask_buf).decode("utf-8")

    return {
        "success": True,
        "mode": mode,
        "clicked": anchor,
        "bbox": [min_x, min_y, obj_w, obj_h],
        "mask_data_url": f"data:image/png;base64,{mask_b64}",
        "cutout_data_url": f"data:image/png;base64,{cutout_b64}",
    }


def _run_u2net_on_roi(roi_bgr: np.ndarray) -> np.ndarray | None:
    """Runs rembg U2Net strictly on a tight ROI crop for sub-second portrait/object cutouts."""
    try:
        from rembg import remove
        rh, rw = roi_bgr.shape[:2]
        max_dim = 640
        scale = min(1.0, max_dim / max(rh, rw))
        work_bgr = cv2.resize(roi_bgr, (max(1, int(rw * scale)), max(1, int(rh * scale)))) if scale < 1.0 else roi_bgr
        pil_roi = Image.fromarray(cv2.cvtColor(work_bgr, cv2.COLOR_BGR2RGB))
        mask_pil = remove(pil_roi, session=get_u2net_session(), only_mask=True)
        mask_np = np.array(mask_pil)
        if mask_np.ndim == 3:
            mask_np = mask_np[:, :, 0]
        if scale < 1.0:
            mask_np = cv2.resize(mask_np, (rw, rh), interpolation=cv2.INTER_LINEAR)
        return np.where(mask_np > 127, 255, 0).astype(np.uint8)
    except Exception:
        return None


def _run_grabcut_lasso_roi(roi_bgr: np.ndarray, lasso_roi_mask: np.ndarray) -> np.ndarray:
    """
    Samsung Gallery Smart Lasso:
    Initializes GrabCut strictly inside the user's drawn loop on a fast downscaled ROI
    and snaps to the object's true boundary in <100ms.
    """
    rh, rw = roi_bgr.shape[:2]
    max_dim = 520
    scale = min(1.0, max_dim / max(rh, rw))
    if scale < 1.0:
        sw, sh = max(16, int(rw * scale)), max(16, int(rh * scale))
        work_img = cv2.resize(roi_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        work_lasso = cv2.resize(lasso_roi_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
    else:
        sw, sh = rw, rh
        work_img = roi_bgr
        work_lasso = lasso_roi_mask

    gc_mask = np.full((sh, sw), cv2.GC_BGD, dtype=np.uint8)
    inside = work_lasso > 127

    if np.sum(inside) < 20:
        return lasso_roi_mask

    # Definite foreground in the eroded inner core of the user's loop
    ys, xs = np.where(inside)
    inner_size = max(5, int(min(np.ptp(xs), np.ptp(ys)) * 0.25))
    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (inner_size | 1, inner_size | 1))
    core = cv2.erode(inside.astype(np.uint8) * 255, erode_k, iterations=1) > 127

    gc_mask[inside] = cv2.GC_PR_FGD
    if np.sum(core) >= 10:
        gc_mask[core] = cv2.GC_FGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    try:
        cv2.grabCut(work_img, gc_mask, None, bgd_model, fgd_model, 4, cv2.GC_INIT_WITH_MASK)
        snapped = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        # Never leak outside user's drawn loop
        snapped = cv2.bitwise_and(snapped, np.where(inside, 255, 0).astype(np.uint8))

        # Keep largest connected component to avoid stray dots
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(snapped, connectivity=8)
        if num_labels > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            best_label = int(np.argmax(areas)) + 1
            snapped = np.where(labels == best_label, 255, 0).astype(np.uint8)

        # Fallback if GrabCut collapsed below 12% of the drawn loop (e.g., flat solid logo)
        if np.sum(snapped > 0) < 0.12 * np.sum(inside):
            return lasso_roi_mask

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        snapped = cv2.morphologyEx(snapped, cv2.MORPH_CLOSE, kernel)

        if scale < 1.0:
            snapped = cv2.resize(snapped, (rw, rh), interpolation=cv2.INTER_LINEAR)
            snapped = np.where(snapped > 127, 255, 0).astype(np.uint8)

        return snapped
    except Exception:
        return lasso_roi_mask


def segment_object_from_lasso(
    image_bytes: bytes,
    polygon: list,
    mode: str = "smart"
) -> dict:
    """
    Lasso-based segmentation (Samsung Gallery Lasso & Object Eraser style):
    Receives a freehand polygon drawn around an object and computes its clean
    pixel boundary inside that region in <150ms (smart) or ~400ms (ai).
    """
    try:
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return {"success": False, "error": "Invalid image data"}

        h, w = img.shape[:2]
        if not polygon or len(polygon) < 3:
            return {"success": False, "error": "Draw a loop around an object (at least 3 points)"}

        pts = np.array(polygon, dtype=np.int32)
        pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)

        px1, py1 = int(np.min(pts[:, 0])), int(np.min(pts[:, 1]))
        px2, py2 = int(np.max(pts[:, 0])), int(np.max(pts[:, 1]))
        pw, ph = max(1, px2 - px1 + 1), max(1, py2 - py1 + 1)

        pad = max(20, min(120, int(max(pw, ph) * 0.15)))
        rx1, ry1 = max(0, px1 - pad), max(0, py1 - pad)
        rx2, ry2 = min(w, px2 + pad), min(h, py2 + pad)

        roi_bgr = img[ry1:ry2, rx1:rx2]
        rh, rw = roi_bgr.shape[:2]

        local_pts = pts.copy()
        local_pts[:, 0] -= rx1
        local_pts[:, 1] -= ry1

        lasso_roi_mask = np.zeros((rh, rw), dtype=np.uint8)
        cv2.fillPoly(lasso_roi_mask, [local_pts], 255)

        if mode == "exact":
            roi_mask = lasso_roi_mask
        elif mode == "ai":
            u2_mask = _run_u2net_on_roi(roi_bgr)
            if u2_mask is not None:
                clipped = cv2.bitwise_and(u2_mask, lasso_roi_mask)
                if np.sum(clipped > 0) >= 0.12 * np.sum(lasso_roi_mask > 0):
                    roi_mask = clipped
                else:
                    roi_mask = _run_grabcut_lasso_roi(roi_bgr, lasso_roi_mask)
            else:
                roi_mask = _run_grabcut_lasso_roi(roi_bgr, lasso_roi_mask)
        else:
            roi_mask = _run_grabcut_lasso_roi(roi_bgr, lasso_roi_mask)

        final_mask = np.zeros((h, w), dtype=np.uint8)
        final_mask[ry1:ry2, rx1:rx2] = roi_mask

        center = [px1 + pw // 2, py1 + ph // 2]
        return _build_segmentation_response(img, final_mask, mode, center, (px1, py1, pw, ph))
    except Exception as e:
        return {"success": False, "error": str(e)}


def segment_object_at_point(
    image_bytes: bytes,
    click_x: int,
    click_y: int,
    box_padding: int = 160,
    mode: str = "fast"
) -> dict:
    """
    Fast ROI-scoped point-and-click object segmentation fallback:
    Works inside a local window around the click instead of running slow full-image ViT encoding.
    """
    try:
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return {"success": False, "error": "Invalid image data"}

        h, w = img.shape[:2]
        click_x = max(0, min(w - 1, int(click_x)))
        click_y = max(0, min(h - 1, int(click_y)))

        radius = max(box_padding, min(w, h) // 6)
        rx1 = max(0, click_x - radius)
        ry1 = max(0, click_y - radius)
        rx2 = min(w, click_x + radius)
        ry2 = min(h, click_y + radius)
        roi_bgr = img[ry1:ry2, rx1:rx2]
        rh, rw = roi_bgr.shape[:2]

        local_x = click_x - rx1
        local_y = click_y - ry1
        roi_mask = None

        if mode in ("ai", "sam"):
            u2_mask = _run_u2net_on_roi(roi_bgr)
            if u2_mask is not None:
                num_labels, labels, _, _ = cv2.connectedComponentsWithStats(u2_mask, connectivity=8)
                lbl = labels[local_y, local_x]
                if lbl > 0:
                    roi_mask = np.where(labels == lbl, 255, 0).astype(np.uint8)
                elif np.sum(u2_mask > 0) > 25:
                    roi_mask = u2_mask

        if roi_mask is None:
            max_dim = 480
            scale = min(1.0, max_dim / max(rh, rw))
            if scale < 1.0:
                sw, sh = max(16, int(rw * scale)), max(16, int(rh * scale))
                work_img = cv2.resize(roi_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
                sx, sy = min(sw - 2, max(1, int(local_x * scale))), min(sh - 2, max(1, int(local_y * scale)))
            else:
                sw, sh = rw, rh
                work_img = roi_bgr
                sx, sy = local_x, local_y

            gc_mask = np.zeros((sh, sw), dtype=np.uint8)
            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)
            margin_x = max(4, sw // 10)
            margin_y = max(4, sh // 10)
            rect = (margin_x, margin_y, max(8, sw - 2 * margin_x), max(8, sh - 2 * margin_y))

            try:
                cv2.grabCut(work_img, gc_mask, rect, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_RECT)
                bin_mask = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
            except Exception:
                clicked_color = work_img[sy, sx].astype(np.float32)
                color_diff = np.linalg.norm(work_img.astype(np.float32) - clicked_color, axis=2)
                bin_mask = np.where(color_diff < 40, 255, 0).astype(np.uint8)

            num_labels, labels, _, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
            clicked_label = labels[sy, sx]
            if clicked_label > 0:
                snapped = np.where(labels == clicked_label, 255, 0).astype(np.uint8)
            else:
                snapped = bin_mask

            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            snapped = cv2.morphologyEx(snapped, cv2.MORPH_CLOSE, kernel)

            if scale < 1.0:
                snapped = cv2.resize(snapped, (rw, rh), interpolation=cv2.INTER_LINEAR)
                roi_mask = np.where(snapped > 127, 255, 0).astype(np.uint8)
            else:
                roi_mask = snapped

        final_mask = np.zeros((h, w), dtype=np.uint8)
        final_mask[ry1:ry2, rx1:rx2] = roi_mask

        return _build_segmentation_response(img, final_mask, mode, [click_x, click_y], (rx1, ry1, rw, rh))
    except Exception as e:
        return {"success": False, "error": str(e)}
