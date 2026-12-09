# VisualStudio AI — Graphic Design, OCR & Barcode Template Editor

An all-in-one visual template and document editor powered by FastAPI + ONNX Computer Vision + React + Fabric.js.

## Features

- **Text Detection & Coordinate Extraction (`RapidOCR`)**: Automatically locates every text line in an uploaded card, certificate, or image with exact pixel bounding boxes, estimated font size, color, and weight.
- **Clean Text Erasure (`OpenCV Telea + Navier-Stokes Inpainting`)**: Removes baked-in text or objects cleanly while preserving background textures and gradients.
- **Editable Typography Layer (`Fabric.js`)**: Converts detected text regions into pin-sharp vector `IText` layers at exact coordinates, preserving color/size/weight with full font, alignment, spacing, and layer controls.
- **Two-Way Object & Portrait Swapping**:
  - **Point-and-Click Selection (`Instant GrabCut` + `SAM AI ONNX`)**: Click any existing portrait, logo, or badge on a card to isolate its exact mask, erase it, or detach it.
  - **Auto Background Removal (`rembg`)**: Automatically strips the background from newly uploaded replacement photos or logos and drops them cleanly into the target frame.
- **Scannable Barcode & QR Engine (`python-barcode` + `qrcode` + `OpenCV`)**:
  - Scan/read existing barcodes and QR codes from uploaded cards.
  - Generate crisp 1D (`Code 128`, `Code 39`) or 2D (`QR`) codes, including one-click **Sync from Card Text** so scanned codes match the updated text on your template.
- **Export**: Full-resolution PNG, layered SVG, and print-ready PDF (`jsPDF`).

---

## Running Locally (Windows)

### 1. Start the Backend API (Port `8000`)
```powershell
cd c:\Users\braiz\Music\visual-template-editor\backend
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

### 2. Start the Frontend Studio (Port `5173`)
```powershell
cd c:\Users\braiz\Music\visual-template-editor\frontend
npm run dev
```

Or run `.\start-dev.ps1` from `c:\Users\braiz\Music\visual-template-editor`.

---

## Deploying to Oracle Cloud (ARM64 `aarch64`, 24GB RAM)

1. **Copy project** to `/home/ubuntu/visual-template-editor`.
2. **Create Python venv on Oracle**:
   ```bash
   cd /home/ubuntu/visual-template-editor/backend
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. **Build Frontend**:
   ```bash
   cd /home/ubuntu/visual-template-editor/frontend
   VITE_API_URL="" npm install && VITE_API_URL="" npm run build
   ```
   *(Leaving `VITE_API_URL=""` routes `/api/*` directly through Nginx on the same domain.)*
4. **Run Backend with PM2**:
   ```bash
   pm2 start "/home/ubuntu/visual-template-editor/backend/.venv/bin/uvicorn main:app --host 127.0.0.1 --port 8000" --name visual-editor-api
   pm2 save
   ```
5. **Nginx Reverse Proxy**: Serve `/home/ubuntu/visual-template-editor/frontend/dist` at `/` and proxy `/api/` to `http://127.0.0.1:8000`.
