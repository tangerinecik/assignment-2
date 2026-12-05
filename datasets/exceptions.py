"""errors for files that can't be opened."""


class ImageNotFoundError(FileNotFoundError):
    """ it can't open an image."""


class AudioNotFoundError(FileNotFoundError):
    """librosa can't open an audio file."""
