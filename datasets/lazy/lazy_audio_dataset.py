from datasets.lazy.lazy_dataset import LazyDataset
from datasets.mixins.audio_mixin import AudioMixin


class LazyAudioDataset(AudioMixin, LazyDataset):
    """Lazy dataset for audio."""
