# 

import numpy as np
import torchvision.transforms as tf

def adjust_resolution(images: np.ndarray, resolution: int = 128) -> tf.Compose:
    original_resolution = images.shape[1]

    return tf.Compose([
        tf.ToTensor,
        tf.Resize((resolution, resolution))
    ])