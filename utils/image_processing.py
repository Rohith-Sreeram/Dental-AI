from pathlib import Path
from werkzeug.utils import secure_filename
from PIL import Image


def validate_image(file, allowed_extensions, max_bytes):
    if not file or not file.filename:
        raise ValueError("No image file was provided.")
    filename = secure_filename(file.filename)
    extension = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if extension not in allowed_extensions:
        raise ValueError("Unsupported image format. Use PNG, JPG, JPEG, or WEBP.")
    file.stream.seek(0, 2)
    size = file.stream.tell()
    file.stream.seek(0)
    if size <= 0:
        raise ValueError("The uploaded image is empty.")
    if size > max_bytes:
        raise ValueError("The uploaded image exceeds the allowed size.")
    try:
        with Image.open(file.stream) as image:
            image.verify()
        file.stream.seek(0)
        return filename
    except Exception as exc:
        raise ValueError("The uploaded file is not a valid image.") from exc
