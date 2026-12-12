
'''Private employee photo storage.'''

import io
import os
import tempfile
import warnings
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

MAX_UPLOAD = 8 * 1024 * 1024
MAX_PIXELS = 20_000_000
PHOTO_SIZE = 512
ALLOWED_FORMATS = frozenset(("JPEG", "PNG", "WEBP"))


class PhotoRejected(ValueError):
    pass


def normalize_photo(raw):
    if not isinstance(raw, bytes):
        raise PhotoRejected("Invalid image data")

    if not raw or len(raw) > MAX_UPLOAD:
        raise PhotoRejected("Invalid image size")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter(
                "error", Image.DecompressionBombWarning
            )

            with Image.open(io.BytesIO(raw)) as image:
                if image.format not in ALLOWED_FORMATS:
                    raise PhotoRejected("Unsupported image format")

                if getattr(image, "n_frames", 1) != 1:
                    raise PhotoRejected("Animated images are not allowed")

                width, height = image.size

                if (
                    width < 32 or height < 32
                    or width * height > MAX_PIXELS
                ):
                    raise PhotoRejected("Invalid image dimensions")

                image.verify()

            with Image.open(io.BytesIO(raw)) as image:
                image.load()
                corrected = ImageOps.exif_transpose(image)

                rgba = corrected.convert("RGBA")
                clean = Image.new("RGB", rgba.size, "white")
                clean.paste(rgba, mask=rgba.getchannel("A"))

                clean.thumbnail(
                    (PHOTO_SIZE, PHOTO_SIZE),
                    Image.Resampling.LANCZOS
                )

                output = io.BytesIO()

                clean.save(
                    output,
                    format="JPEG",
                    quality=85,
                    optimize=True
                )

                return output.getvalue()

    except PhotoRejected:
        raise
    except (
        OSError,
        ValueError,
        SyntaxError,
        UnidentifiedImageError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning
    ) as exc:
        raise PhotoRejected("Invalid image") from exc


class EmployeePhotoStore:
    def __init__(self, instance_path):
        self.directory = (
            Path(instance_path).resolve()
            / "private_employee_photos_v1"
        )

    def _path(self, employee_id):
        if (
            type(employee_id) is not int
            or employee_id <= 0
            or employee_id > 9223372036854775807
        ):
            raise PhotoRejected("Invalid employee ID")

        if self.directory.is_symlink():
            raise PhotoRejected("Invalid storage directory")

        path = self.directory / ("%d.jpg" % employee_id)

        if path.is_symlink():
            raise PhotoRejected("Invalid photo path")

        return path

    def read(self, employee_id):
        path = self._path(employee_id)

        try:
            with path.open("rb") as stream:
                data = stream.read(MAX_UPLOAD + 1)
        except FileNotFoundError:
            return None

        if len(data) > MAX_UPLOAD:
            raise PhotoRejected("Invalid stored photo")

        return data

    def exists(self, employee_id):
        return self._path(employee_id).is_file()

    def save(self, employee_id, raw):
        path = self._path(employee_id)
        data = normalize_photo(raw)

        self.directory.mkdir(
            parents=True,
            exist_ok=True,
            mode=0o700
        )

        path = self._path(employee_id)

        fd, temporary = tempfile.mkstemp(
            prefix=".photo-",
            suffix=".tmp",
            dir=str(self.directory)
        )

        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())

            os.replace(temporary, path)

        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

        return data

    def delete(self, employee_id):
        path = self._path(employee_id)

        try:
            path.unlink()
            return True
        except FileNotFoundError:
            return False
