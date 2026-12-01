import numpy as np
from PIL import Image, features

if __package__:
    from .project_config import IMAGE_SIZE
else:
    from project_config import IMAGE_SIZE


def input_pixels(source):
    """Use the same RGB conversion and nearest-neighbour resize for training and inference."""
    with Image.open(source) as original:
        resized = original.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.NEAREST)
        return np.asarray(resized, dtype=np.uint8)


def model_input(source):
    return input_pixels(source)[None].astype(np.float32) / 255.0


def decoder_details():
    return {"pillow": Image.__version__, "jpeg": features.version("jpg"),
            "libjpeg_turbo": features.version("libjpeg_turbo"), "resize": "RGB nearest neighbor"}
