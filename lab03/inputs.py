from io import BytesIO

from PIL import Image, ImageOps, UnidentifiedImageError

from .config import MAX_PIXELS


class InvalidImage(ValueError):
    pass


def read_image(payload):
    try:
        with Image.open(BytesIO(payload), formats=("JPEG", "PNG")) as source:
            if source.format not in ("JPEG", "PNG") or source.n_frames != 1:
                raise InvalidImage("Expected one JPEG or PNG image.")
            if source.width * source.height > MAX_PIXELS:
                raise InvalidImage("Image exceeds the pixel limit.")
            return ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise InvalidImage("Invalid or unreadable image.") from exc
