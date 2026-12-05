from datasets.eager.eager_dataset import EagerDataset
from datasets.mixins.audio_mixin import AudioMixin


class EagerAudioDataset(AudioMixin, EagerDataset):
    """Eager dataset for audio."""
