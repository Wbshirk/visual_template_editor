import json
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

from services.ocr_service import detect_text_with_coordinates
from services.inpaint_service import inpaint_image_regions
from services.segment_service import segment_object_at_point, segment_object_from_lasso
from services.rembg_service import remove_background_asset
from services.barcode_service import generate_barcode, generate_qr_code, decode_barcode_from_image

app = FastAPI(
    title="Visual Design & Document Template Engine API",
    description="Backend API for text detection, inpainting, object swapping, background removal, and barcode/QR generation.",
    version="1.1.0"
)

# Enable CORS for local Vite dev and remote Oracle production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "service": "visual-template-editor-api",
        "features": ["ocr", "inpaint", "lasso", "segment", "rembg", "barcode", "qr"]
    }


@app.post("/api/ocr/detect")
def ocr_detect(
    file: UploadFile = File(...),
    polygon: Optional[str] = Form(None)
):
    """
    Detects text blocks either inside a user-drawn Lasso/box region (preferred, instant)
    or across the entire uploaded image.
    """
    try:
        content = file.file.read()
        roi_poly = None
        if polygon:
            try:
                roi_poly = json.loads(polygon)
            except Exception:
                roi_poly = None
        return detect_text_with_coordinates(content, roi_polygon=roi_poly)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/inpaint/erase")
def inpaint_erase(
    file: UploadFile = File(...),
    regions: Optional[str] = Form(None),
    mask: Optional[UploadFile] = File(None),
    dilation: int = Form(4)
):
    """
    Inpaints/erases specified text boxes or object regions, reconstructing clean background.
    """
    try:
        image_bytes = file.file.read()
        mask_bytes = mask.file.read() if mask else None

        parsed_regions = []
        if regions:
            try:
                parsed_regions = json.loads(regions)
            except Exception:
                pass

        return inpaint_image_regions(
            image_bytes=image_bytes,
            regions=parsed_regions,
            mask_bytes=mask_bytes,
            dilation_radius=dilation
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/segment/lasso")
def segment_lasso(
    file: UploadFile = File(...),
    polygon: str = Form(...),
    mode: str = Form("smart")
):
    """
    Samsung Gallery-style Smart Lasso segmentation:
    Receives a freehand loop drawn around an object and computes its tight pixel boundary.
    """
    try:
        image_bytes = file.file.read()
        parsed_poly = json.loads(polygon)
        return segment_object_from_lasso(
            image_bytes=image_bytes,
            polygon=parsed_poly,
            mode=mode
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/segment/click")
def segment_click(
    file: UploadFile = File(...),
    x: int = Form(...),
    y: int = Form(...),
    padding: int = Form(160),
    mode: str = Form("fast")
):
    """
    Point-and-click object segmentation fallback.
    """
    try:
        image_bytes = file.file.read()
        return segment_object_at_point(
            image_bytes=image_bytes,
            click_x=x,
            click_y=y,
            box_padding=padding,
            mode=mode
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/rembg/remove")
def rembg_remove(file: UploadFile = File(...)):
    """
    Strips background from newly uploaded replacement photos, logos, or emblems.
    """
    try:
        image_bytes = file.file.read()
        return remove_background_asset(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


class BarcodeRequest(BaseModel):
    text: str
    type: Optional[str] = "code128"


class QRRequest(BaseModel):
    data: str
    box_size: Optional[int] = 10
    border: Optional[int] = 2


@app.post("/api/barcode/generate")
def create_barcode(req: BarcodeRequest):
    return generate_barcode(req.text, req.type)


@app.post("/api/barcode/qr")
def create_qr(req: QRRequest):
    return generate_qr_code(req.data, req.box_size, req.border)


@app.post("/api/barcode/scan")
def scan_barcode(file: UploadFile = File(...)):
    try:
        image_bytes = file.file.read()
        return decode_barcode_from_image(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
