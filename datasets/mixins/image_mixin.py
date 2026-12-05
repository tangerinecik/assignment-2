from pathlib import Path

import cv2

from datasets.data_types import ImageData
from datasets.exceptions import ImageNotFoundError


class ImageMixin:
    """Gives a dataset the ability to open images with cv2."""

    def _load_single_data(self, path: Path) -> ImageData:
        """Open an image, cv2 gives None instead of an error if it fails."""
        image = cv2.imread(str(path))
        if image is None:
            raise ImageNotFoundError(path)
        return image
