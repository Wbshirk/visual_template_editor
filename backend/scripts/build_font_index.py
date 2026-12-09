"""
Builds the FontDNA-V2 typography embedding index covering installed Windows OS fonts
and ~155 curated design Google Fonts (Sans-Serif, Serif, Slab, Display, Monospace, Handwriting).
"""

import concurrent.futures
import json
import os
import re
import sys

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import cv2
import huggingface_hub
import numpy as np
import onnxruntime as ort
import requests
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FONTS_DIR = os.path.join(BASE_DIR, "fonts", "google")
MODELS_DIR = os.path.join(BASE_DIR, "models")
INDEX_PATH = os.path.join(MODELS_DIR, "fontdna_index.npz")
META_PATH = os.path.join(MODELS_DIR, "fontdna_meta.json")

# FontDNA category indices: 0 serif, 1 sans-serif, 2 display, 3 handwriting, 4 monospace
CURATED_GOOGLE_FONTS: dict[str, str] = {
    # Sans-Serif (Neo-Grotesque, Geometric, Humanist, Grotesk)
    "Inter": "sans-serif",
    "Roboto": "sans-serif",
    "Open Sans": "sans-serif",
    "Montserrat": "sans-serif",
    "Poppins": "sans-serif",
    "Lato": "sans-serif",
    "Plus Jakarta Sans": "sans-serif",
    "DM Sans": "sans-serif",
    "Work Sans": "sans-serif",
    "Nunito": "sans-serif",
    "Nunito Sans": "sans-serif",
    "Rubik": "sans-serif",
    "Raleway": "sans-serif",
    "Ubuntu": "sans-serif",
    "Outfit": "sans-serif",
    "Manrope": "sans-serif",
    "Figtree": "sans-serif",
    "Barlow": "sans-serif",
    "Barlow Condensed": "sans-serif",
    "Barlow Semi Condensed": "sans-serif",
    "Jost": "sans-serif",
    "Source Sans 3": "sans-serif",
    "Mulish": "sans-serif",
    "Quicksand": "sans-serif",
    "Karla": "sans-serif",
    "Fira Sans": "sans-serif",
    "PT Sans": "sans-serif",
    "Noto Sans": "sans-serif",
    "IBM Plex Sans": "sans-serif",
    "Space Grotesk": "sans-serif",
    "Urbanist": "sans-serif",
    "Lexend": "sans-serif",
    "Cabin": "sans-serif",
    "Exo 2": "sans-serif",
    "Titillium Web": "sans-serif",
    "Oswald": "sans-serif",
    "Anton": "display",
    "Bebas Neue": "display",
    "Archivo": "sans-serif",
    "Archivo Narrow": "sans-serif",
    "Archivo Black": "display",
    "Red Hat Display": "sans-serif",
    "Sora": "sans-serif",
    "Be Vietnam Pro": "sans-serif",
    "Hind": "sans-serif",
    "Heebo": "sans-serif",
    "Kanit": "sans-serif",
    "Prompt": "sans-serif",
    "Public Sans": "sans-serif",
    "Atkinson Hyperlegible": "sans-serif",
    "Signika": "sans-serif",
    "Asap": "sans-serif",
    "Maven Pro": "sans-serif",
    "Varela Round": "sans-serif",
    "Dosis": "sans-serif",
    "Catamaran": "sans-serif",
    "Chakra Petch": "sans-serif",
    "Rajdhani": "sans-serif",
    "Teko": "sans-serif",
    "Yanone Kaffeesatz": "sans-serif",
    "Oxygen": "sans-serif",
    "Questrial": "sans-serif",
    "Didact Gothic": "sans-serif",
    "Albert Sans": "sans-serif",
    "Gidole": "sans-serif",
    "Abel": "sans-serif",
    "Overpass": "sans-serif",
    "Commissioner": "sans-serif",
    "Syne": "display",
    # Serif & Slab Serif
    "Playfair Display": "serif",
    "Merriweather": "serif",
    "Lora": "serif",
    "PT Serif": "serif",
    "EB Garamond": "serif",
    "Libre Baskerville": "serif",
    "Crimson Text": "serif",
    "Crimson Pro": "serif",
    "Cormorant Garamond": "serif",
    "Cormorant": "serif",
    "Cinzel": "serif",
    "Bodoni Moda": "serif",
    "DM Serif Display": "serif",
    "DM Serif Text": "serif",
    "Bitter": "serif",
    "Arvo": "serif",
    "Roboto Slab": "serif",
    "Zilla Slab": "serif",
    "Spectral": "serif",
    "Source Serif 4": "serif",
    "Noto Serif": "serif",
    "Domine": "serif",
    "Vollkorn": "serif",
    "Cardo": "serif",
    "Alegreya": "serif",
    "Frank Ruhl Libre": "serif",
    "Bree Serif": "serif",
    "Patua One": "serif",
    "Alfa Slab One": "serif",
    "Rokkitt": "serif",
    "Josefin Slab": "serif",
    "Abril Fatface": "display",
    "Prata": "serif",
    "Yeseva One": "serif",
    "STIX Two Text": "serif",
    "Newsreader": "serif",
    "Fraunces": "serif",
    "Instrument Serif": "serif",
    "Gelasio": "serif",
    "Lusitana": "serif",
    "Alice": "serif",
    "Castoro": "serif",
    # Display & Stylized
    "Lobster": "display",
    "Pacifico": "handwriting",
    "Righteous": "display",
    "Fredoka": "display",
    "Bangers": "display",
    "Russo One": "display",
    "Black Ops One": "display",
    "Permanent Marker": "handwriting",
    "Comfortaa": "display",
    "Audiowide": "display",
    "Orbitron": "display",
    "Press Start 2P": "display",
    "Bungee": "display",
    "Passion One": "display",
    "Titan One": "display",
    "Luckiest Guy": "display",
    "Lilita One": "display",
    "Syncopate": "display",
    "Cinzel Decorative": "display",
    "Graduate": "display",
    "Special Elite": "display",
    "Fugaz One": "display",
    "Michroma": "display",
    "Staatliches": "display",
    "Josefin Sans": "sans-serif",
    # Monospace
    "JetBrains Mono": "monospace",
    "Fira Code": "monospace",
    "IBM Plex Mono": "monospace",
    "Roboto Mono": "monospace",
    "Source Code Pro": "monospace",
    "Space Mono": "monospace",
    "Inconsolata": "monospace",
    "Ubuntu Mono": "monospace",
    "Cousine": "monospace",
    "Share Tech Mono": "monospace",
    "Overpass Mono": "monospace",
    "Anonymous Pro": "monospace",
    "VT323": "monospace",
    # Handwriting & Script
    "Dancing Script": "handwriting",
    "Great Vibes": "handwriting",
    "Satisfy": "handwriting",
    "Caveat": "handwriting",
    "Kalam": "handwriting",
    "Sacramento": "handwriting",
    "Alex Brush": "handwriting",
    "Allura": "handwriting",
    "Courgette": "handwriting",
    "Cookie": "handwriting",
    "Yellowtail": "handwriting",
    "Kaushan Script": "handwriting",
    "Patrick Hand": "handwriting",
    "Indie Flower": "handwriting",
    "Shadows Into Light": "handwriting",
    "Amatic SC": "handwriting",
    "Architects Daughter": "handwriting",
    "Tangerine": "handwriting",
    "Parisienne": "handwriting",
    "Marck Script": "handwriting",
}

# Standard Windows system fonts mapped to clean CSS font-family names, weights, styles, and categories
WINDOWS_OS_FONTS: list[tuple[str, str, str, str, str]] = [
    # (filename, fontFamily, weight, style, category)
    ("arial.ttf", "Arial", "400", "normal", "sans-serif"),
    ("arialbd.ttf", "Arial", "700", "normal", "sans-serif"),
    ("ariali.ttf", "Arial", "400", "italic", "sans-serif"),
    ("arialbi.ttf", "Arial", "700", "italic", "sans-serif"),
    ("ariblk.ttf", "Arial Black", "900", "normal", "sans-serif"),
    ("calibri.ttf", "Calibri", "400", "normal", "sans-serif"),
    ("calibrib.ttf", "Calibri", "700", "normal", "sans-serif"),
    ("calibrii.ttf", "Calibri", "400", "italic", "sans-serif"),
    ("calibril.ttf", "Calibri", "300", "normal", "sans-serif"),
    ("cambria.ttc", "Cambria", "400", "normal", "serif"),
    ("cambriab.ttf", "Cambria", "700", "normal", "serif"),
    ("cambriai.ttf", "Cambria", "400", "italic", "serif"),
    ("candara.ttf", "Candara", "400", "normal", "sans-serif"),
    ("candarab.ttf", "Candara", "700", "normal", "sans-serif"),
    ("candarai.ttf", "Candara", "400", "italic", "sans-serif"),
    ("comic.ttf", "Comic Sans MS", "400", "normal", "handwriting"),
    ("comicbd.ttf", "Comic Sans MS", "700", "normal", "handwriting"),
    ("consola.ttf", "Consolas", "400", "normal", "monospace"),
    ("consolab.ttf", "Consolas", "700", "normal", "monospace"),
    ("consolai.ttf", "Consolas", "400", "italic", "monospace"),
    ("constan.ttf", "Constantia", "400", "normal", "serif"),
    ("constanb.ttf", "Constantia", "700", "normal", "serif"),
    ("constani.ttf", "Constantia", "400", "italic", "serif"),
    ("corbel.ttf", "Corbel", "400", "normal", "sans-serif"),
    ("corbelb.ttf", "Corbel", "700", "normal", "sans-serif"),
    ("cour.ttf", "Courier New", "400", "normal", "monospace"),
    ("courbd.ttf", "Courier New", "700", "normal", "monospace"),
    ("couri.ttf", "Courier New", "400", "italic", "monospace"),
    ("ebrima.ttf", "Ebrima", "400", "normal", "sans-serif"),
    ("ebrimabd.ttf", "Ebrima", "700", "normal", "sans-serif"),
    ("framd.ttf", "Franklin Gothic Medium", "500", "normal", "sans-serif"),
    ("framdit.ttf", "Franklin Gothic Medium", "500", "italic", "sans-serif"),
    ("gabriola.ttf", "Gabriola", "400", "normal", "handwriting"),
    ("georgia.ttf", "Georgia", "400", "normal", "serif"),
    ("georgiab.ttf", "Georgia", "700", "normal", "serif"),
    ("georgiai.ttf", "Georgia", "400", "italic", "serif"),
    ("georgiaz.ttf", "Georgia", "700", "italic", "serif"),
    ("impact.ttf", "Impact", "700", "normal", "display"),
    ("lucon.ttf", "Lucida Console", "400", "normal", "monospace"),
    ("l_10646.ttf", "Lucida Sans Unicode", "400", "normal", "sans-serif"),
    ("pala.ttf", "Palatino Linotype", "400", "normal", "serif"),
    ("palab.ttf", "Palatino Linotype", "700", "normal", "serif"),
    ("palai.ttf", "Palatino Linotype", "400", "italic", "serif"),
    ("segoeui.ttf", "Segoe UI", "400", "normal", "sans-serif"),
    ("segoeuib.ttf", "Segoe UI", "700", "normal", "sans-serif"),
    ("segoeuii.ttf", "Segoe UI", "400", "italic", "sans-serif"),
    ("segoeuil.ttf", "Segoe UI", "300", "normal", "sans-serif"),
    ("seguisb.ttf", "Segoe UI", "600", "normal", "sans-serif"),
    ("sylfaen.ttf", "Sylfaen", "400", "normal", "serif"),
    ("tahoma.ttf", "Tahoma", "400", "normal", "sans-serif"),
    ("tahomabd.ttf", "Tahoma", "700", "normal", "sans-serif"),
    ("times.ttf", "Times New Roman", "400", "normal", "serif"),
    ("timesbd.ttf", "Times New Roman", "700", "normal", "serif"),
    ("timesi.ttf", "Times New Roman", "400", "italic", "serif"),
    ("timesbi.ttf", "Times New Roman", "700", "italic", "serif"),
    ("trebuc.ttf", "Trebuchet MS", "400", "normal", "sans-serif"),
    ("trebucbd.ttf", "Trebuchet MS", "700", "normal", "sans-serif"),
    ("trebucit.ttf", "Trebuchet MS", "400", "italic", "sans-serif"),
    ("verdana.ttf", "Verdana", "400", "normal", "sans-serif"),
    ("verdanab.ttf", "Verdana", "700", "normal", "sans-serif"),
    ("verdanai.ttf", "Verdana", "400", "italic", "sans-serif"),
]

_SESSION = requests.Session()
_SESSION.trust_env = False


def _safe_slug(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_")


def _download_family_ttfs(item: tuple[str, str]) -> list[dict]:
    family, category = item
    os.makedirs(FONTS_DIR, exist_ok=True)
    slug = _safe_slug(family)

    # Probe full normal/italic static weight cuts first, then regular fallback
    urls_to_try = [
        f"https://fonts.googleapis.com/css2?family={requests.utils.quote(family)}:ital,wght@0,300;0,400;0,500;0,600;0,700;1,400;1,700&display=swap",
        f"https://fonts.googleapis.com/css2?family={requests.utils.quote(family)}:wght@400;700&display=swap",
        f"https://fonts.googleapis.com/css2?family={requests.utils.quote(family)}&display=swap",
    ]
    css_text = ""
    for url in urls_to_try:
        try:
            r = _SESSION.get(url, headers={"User-Agent": "Python/3.10"}, timeout=12)
            if r.status_code == 200 and "@font-face" in r.text:
                css_text = r.text
                break
        except Exception:
            continue

    if not css_text:
        return []

    blocks = re.findall(r"@font-face\s*\{([^}]+)\}", css_text, re.DOTALL)
    entries = []
    seen_variant = set()
    for blk in blocks:
        st_m = re.search(r"font-style:\s*(\w+)", blk)
        wt_m = re.search(r"font-weight:\s*(\d+)", blk)
        src_m = re.search(r"url\((https://[^)]+\.(?:ttf|otf))\)", blk)
        if not src_m:
            continue
        style = st_m.group(1).lower() if st_m else "normal"
        weight = wt_m.group(1) if wt_m else "400"
        vkey = f"{weight}-{style}"
        if vkey in seen_variant:
            continue
        seen_variant.add(vkey)

        ext = ".otf" if src_m.group(1).endswith(".otf") else ".ttf"
        local_name = f"{slug}__{weight}_{style}{ext}"
        local_path = os.path.join(FONTS_DIR, local_name)
        if not os.path.exists(local_path) or os.path.getsize(local_path) < 1024:
            try:
                fr = _SESSION.get(src_m.group(1), timeout=15)
                if fr.status_code == 200 and len(fr.content) > 1024:
                    with open(local_path, "wb") as f:
                        f.write(fr.content)
                else:
                    continue
            except Exception:
                continue

        entries.append({
            "family": family,
            "weight": weight,
            "style": "italic" if style == "italic" else "normal",
            "category": category,
            "source": "google",
            "path": local_path,
        })
    return entries


def _render_word_crop_for_dna(ttf_path: str, word: str) -> np.ndarray | None:
    try:
        font = ImageFont.truetype(ttf_path, 48)
        tmp = Image.new("L", (4, 4), 255)
        draw = ImageDraw.Draw(tmp)
        bbox = draw.textbbox((0, 0), word, font=font)
        tw = max(4, bbox[2] - bbox[0])
        th = max(4, bbox[3] - bbox[1])
        pad = 10
        canvas = Image.new("L", (tw + pad * 2, th + pad * 2), 255)
        d = ImageDraw.Draw(canvas)
        d.text((pad - bbox[0], pad - bbox[1]), word, font=font, fill=20)
        arr = np.array(canvas)
        # Tight crop around dark ink pixels
        ys, xs = np.where(arr < 235)
        if len(ys) < 6 or len(xs) < 6:
            return None
        y1, y2 = max(0, int(np.min(ys)) - 2), min(arr.shape[0], int(np.max(ys)) + 3)
        x1, x2 = max(0, int(np.min(xs)) - 2), min(arr.shape[1], int(np.max(xs)) + 3)
        return arr[y1:y2, x1:x2]
    except Exception:
        return None


def _prepare_dna_batch(crops: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """
    Prepares FontDNA-V2 inputs:
      img: (B, 1, 40, W_max) normalized grayscale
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
                resized, 0, 0, 0, aligned_w - new_w, cv2.BORDER_CONSTANT, value=int(np.median(resized))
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


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(FONTS_DIR, exist_ok=True)

    print(f"Downloading curated {len(CURATED_GOOGLE_FONTS)} Google Font families...")
    entries: list[dict] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        for res in pool.map(_download_family_ttfs, CURATED_GOOGLE_FONTS.items()):
            entries.extend(res)

    print(f"Google Font variants gathered: {len(entries)}")

    # Add installed Windows OS fonts
    win_fonts_dir = r"C:\Windows\Fonts"
    os_count = 0
    if os.path.isdir(win_fonts_dir):
        for fname, fam, wt, st, cat in WINDOWS_OS_FONTS:
            p = os.path.join(win_fonts_dir, fname)
            if os.path.exists(p):
                entries.append({
                    "family": fam,
                    "weight": wt,
                    "style": st,
                    "category": cat,
                    "source": "system",
                    "path": p,
                })
                os_count += 1
    print(f"Windows OS font variants gathered: {os_count}")

    mdl_path = huggingface_hub.hf_hub_download("ClosedBrain/FontDNA-V2", "glyphdna.onnx")
    sess = ort.InferenceSession(mdl_path, providers=["CPUExecutionProvider"])

    probe_words = ["Hamburgefonts", "Typography", "ARTEMIS", "Certificate"]
    valid_meta: list[dict] = []
    all_embs: list[np.ndarray] = []

    batch_size = 32
    for start in range(0, len(entries), batch_size):
        chunk = entries[start:start + batch_size]
        word_crops = []
        ok_chunk = []
        for entry in chunk:
            rendered = [_render_word_crop_for_dna(entry["path"], w) for w in probe_words]
            if all(r is not None for r in rendered):
                ok_chunk.append(entry)
                word_crops.extend(rendered)

        if not ok_chunk:
            continue

        img_t, cols_t = _prepare_dna_batch(word_crops)
        embs = sess.run(None, {"img": img_t, "cols": cols_t})[0]
        embs = embs / np.maximum(np.linalg.norm(embs, axis=1, keepdims=True), 1e-8)

        n_words = len(probe_words)
        for idx, entry in enumerate(ok_chunk):
            mean_emb = np.mean(embs[idx * n_words:(idx + 1) * n_words], axis=0)
            mean_emb = mean_emb / max(float(np.linalg.norm(mean_emb)), 1e-8)
            valid_meta.append(entry)
            all_embs.append(mean_emb.astype(np.float32))

    if not valid_meta:
        print("No valid font entries indexed!", file=sys.stderr)
        sys.exit(1)

    emb_matrix = np.vstack(all_embs).astype(np.float32)
    np.savez_compressed(INDEX_PATH, embeddings=emb_matrix)
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(valid_meta, f, indent=2)

    print(f"Successfully saved {len(valid_meta)} font embeddings -> {INDEX_PATH}")


if __name__ == "__main__":
    main()
