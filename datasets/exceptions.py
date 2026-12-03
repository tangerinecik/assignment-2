"""Custom exceptions raised when a data file cannot be opened."""


class ImageNotFoundError(FileNotFoundError):
    """Raised when an image file cannot be opened by OpenCV."""


class AudioNotFoundError(FileNotFoundError):
    """Raised when an audio file cannot be opened by librosa."""
