import numpy as np

ImageData = np.ndarray
AudioData = tuple[np.ndarray, float]  # waveform + sampling rate
DataPoint = ImageData | AudioData
