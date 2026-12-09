import io
import base64
import barcode
from barcode.writer import ImageWriter
import qrcode
from PIL import Image
import numpy as np
import cv2


def generate_barcode(text: str, barcode_type: str = "code128") -> dict:
    """
    Generates a 1D scannable barcode (Code 128, Code 39, EAN13, etc.)
    and returns a base64 encoded PNG image.
    """
    try:
        clean_type = barcode_type.lower().replace("-", "").replace(" ", "")
        
        # Supported 1D barcode types in python-barcode
        supported_types = {
            "code128": "code128",
            "code39": "code39",
            "ean13": "ean13",
            "ean8": "ean8",
            "upca": "upca",
            "isbn13": "isbn13",
        }
        
        btype = supported_types.get(clean_type, "code128")
        bc_class = barcode.get_barcode_class(btype)
        
        # Generate with custom formatting
        writer = ImageWriter()
        writer.format = "PNG"
        
        bc = bc_class(text, writer=writer)
        buffer = io.BytesIO()
        bc.write(buffer, options={
            "module_width": 0.35,
            "module_height": 14.0,
            "quiet_zone": 2.5,
            "font_size": 10,
            "text_distance": 4.0,
            "write_text": True,
        })
        buffer.seek(0)
        
        img = Image.open(buffer)
        width, height = img.size
        
        img_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
        return {
            "success": True,
            "type": btype,
            "text": text,
            "width": width,
            "height": height,
            "data_url": f"data:image/png;base64,{img_b64}"
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }


def generate_qr_code(data: str, box_size: int = 10, border: int = 2) -> dict:
    """
    Generates a high-resolution 2D QR Code matching exact document data.
    """
    try:
        qr = qrcode.QRCode(
            version=None,
            error_correction=qrcode.constants.ERROR_CORRECT_M,
            box_size=box_size,
            border=border,
        )
        qr.add_data(data)
        qr.make(fit=True)
        
        img = qr.make_image(fill_color="black", back_color="white")
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
        buffer.seek(0)
        
        width, height = img.size
        img_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
        
        return {
            "success": True,
            "type": "qr",
            "data": data,
            "width": width,
            "height": height,
            "data_url": f"data:image/png;base64,{img_b64}"
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }


def decode_barcode_from_image(image_bytes: bytes) -> dict:
    """
    Scans an uploaded image/card for existing barcodes or QR codes
    using OpenCV's built-in multi-format barcode & QR detectors.
    """
    try:
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return {"success": False, "error": "Invalid image data"}
        
        results = []
        
        # 1. Try OpenCV QRCodeDetector
        qr_detector = cv2.QRCodeDetector()
        retval, decoded_info, points, _ = qr_detector.detectAndDecodeMulti(img)
        if retval:
            for i, info in enumerate(decoded_info):
                if info:
                    pts = points[i].tolist() if points is not None else []
                    results.append({
                        "type": "QR_CODE",
                        "data": info,
                        "points": pts
                    })
        
        # 2. Try OpenCV BarcodeDetector (for 1D codes like Code 128, EAN)
        try:
            barcode_detector = cv2.barcode.BarcodeDetector()
            ok, decoded_info, decoded_type, points = barcode_detector.detectAndDecode(img)
            if ok:
                for info, b_type, pts in zip(decoded_info, decoded_type, points):
                    if info:
                        results.append({
                            "type": str(b_type),
                            "data": info,
                            "points": pts.tolist()
                        })
        except Exception:
            pass
            
        return {
            "success": True,
            "found_count": len(results),
            "codes": results
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }
