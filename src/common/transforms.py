# Image transforms

from torchvision import transforms as tf
from torchvision.transforms.functional import center_crop

def center_square(image):
    side = min(image.size)  # PIL size is (width, height)
    return center_crop(image, [side, side])

def adjust_resolution(resolution: int = 128) -> tf.Compose:
    return tf.Compose([
        center_square,
        tf.Resize((resolution, resolution), antialias=True),
        tf.ToTensor(),
    ])

def clamp_unit(image):
    return image.clamp(0, 1)

def downsample(resolution: int = 32) -> tf.Compose:
    # Low resolution from the high resolution tensor. Bicubic + antialias is the
    # degradation EDSR was trained with (DIV2K bicubic), so its pretrained weights
    # work best on it. Bicubic can overshoot [0, 1], hence the clamp.
    return tf.Compose([
        tf.Resize((resolution, resolution), interpolation=tf.InterpolationMode.BICUBIC, antialias=True),
        clamp_unit,
    ])