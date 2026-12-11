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
