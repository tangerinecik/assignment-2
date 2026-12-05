from datasets.eager.eager_dataset import EagerDataset
from datasets.mixins.image_mixin import ImageMixin


class EagerImageDataset(ImageMixin, EagerDataset):
    """Eager dataset for images."""
