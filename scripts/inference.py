import hashlib
import json
from dataclasses import dataclass

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image

if __package__:
    from .image_input import model_input
    from .project_config import IMAGE_SIZE, LABEL_PATH, MODEL_PATH, TISSUE_CLASSES
else:
    from image_input import model_input
    from project_config import IMAGE_SIZE, LABEL_PATH, MODEL_PATH, TISSUE_CLASSES


@dataclass(frozen=True)
class Prediction:
    index: int
    code: str
    label: str
    score: float


class PathoVisionClassifier:
    def __init__(self, model_path=MODEL_PATH, label_path=LABEL_PATH):
        metadata = json.loads(label_path.read_text(encoding="utf-8"))
        with model_path.open("rb") as stream:
            actual_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual_hash != metadata["model_sha256"]:
            raise ValueError("The saved model and its class map are from different runs.")
        self.model_sha256 = actual_hash
        self.codes = metadata["class_codes"]
        self.labels = metadata["display_labels"]
        if self.codes != list(TISSUE_CLASSES) or self.labels != [TISSUE_CLASSES[c] for c in self.codes]:
            raise ValueError("Unexpected class mapping in the model metadata.")
        self.model = tf.keras.models.load_model(model_path, compile=False)
        if tuple(metadata["image_size"]) != IMAGE_SIZE or self.model.input_shape[1:] != (*IMAGE_SIZE, 3):
            raise ValueError("Saved model input shape disagrees with the image preprocessor.")
        if self.model.output_shape[-1] != len(self.labels):
            raise ValueError("Saved model output count disagrees with its labels.")
        last_conv = next(layer for layer in reversed(self.model.layers) if isinstance(layer, tf.keras.layers.Conv2D))
        self.classifier_head = self.model.layers[-1]
        self.gradient_model = tf.keras.Model(
            self.model.inputs[0], [last_conv.output, self.classifier_head.input, self.model.output]
        )

    def prediction(self, scores):
        i = int(np.argmax(scores))
        return Prediction(i, self.codes[i], self.labels[i], float(scores[i]))

    def classify(self, source):
        scores = self.model(model_input(source), training=False).numpy()[0]
        return self.prediction(scores)

    def explain(self, source):
        prediction, heatmap, overlay, _ = self.analyze(source)
        return prediction, heatmap, overlay

    def analyze(self, source):
        with Image.open(source) as original:
            rgb = np.array(original.convert("RGB"))
        x = model_input(source)
        with tf.GradientTape() as tape:
            maps, features, scores = self.gradient_model(x, training=False)
            index = tf.argmax(scores[0], output_type=tf.int32)
            # Differentiate the pre-softmax score for the same winning class to avoid saturation.
            head = self.classifier_head
            logit = tf.reduce_sum(features[0] * tf.gather(head.kernel, index, axis=1)) + tf.gather(head.bias, index)
        gradients = tape.gradient(logit, maps)
        weights = tf.reduce_mean(gradients, axis=(0, 1, 2))
        heatmap = tf.nn.relu(tf.reduce_sum(maps[0] * weights, axis=-1)).numpy()
        if not np.isfinite(heatmap).all():
            raise ValueError("Grad-CAM produced non-finite values for this image.")
        peak = float(np.max(heatmap))
        if peak > 0:
            heatmap /= peak
            large = cv2.resize(heatmap, (rgb.shape[1], rgb.shape[0]))
            color = cv2.applyColorMap(np.uint8(np.clip(large, 0, 1) * 255), cv2.COLORMAP_TURBO)
            overlay = cv2.addWeighted(rgb, 0.5, cv2.cvtColor(color, cv2.COLOR_BGR2RGB), 0.5, 0)
        else:
            overlay = rgb
        probabilities = scores.numpy()[0]
        return self.prediction(probabilities), heatmap, Image.fromarray(overlay), probabilities
