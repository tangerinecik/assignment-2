from datasets.lazy.lazy_dataset import LazyDataset
from datasets.mixins.image_mixin import ImageMixin


class LazyImageDataset(ImageMixin, LazyDataset):
    """Lazy dataset """
