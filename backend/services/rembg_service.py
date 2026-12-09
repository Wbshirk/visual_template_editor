import io
import base64
from PIL import Image

_rembg_session = None


def get_rembg_session():
    global _rembg_session
    if _rembg_session is None:
        from rembg import new_session
        _rembg_session = new_session("u2net")
    return _rembg_session


def remove_background_asset(image_bytes: bytes) -> dict:
    """
    Automatically strips backgrounds from newly uploaded portraits,
    headshots, emblems, or objects to create transparent PNG layers.
    """
    try:
        from rembg import remove
        input_image = Image.open(io.BytesIO(image_bytes)).convert("RGBA")

        # Run rembg background removal with cached U2Net ONNX session
        session = get_rembg_session()
        output_image = remove(input_image, session=session)

        buffer = io.BytesIO()
        output_image.save(buffer, format="PNG")
        buffer.seek(0)

        width, height = output_image.size
        img_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

        return {
            "success": True,
            "width": width,
            "height": height,
            "data_url": f"data:image/png;base64,{img_b64}"
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }
