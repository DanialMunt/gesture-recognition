import numpy as np
import tensorflow as tf
from typing import List, Tuple, Optional, Deque
from collections import deque
from features import extract_features, FeatureResult
from user_gestures import UserGestureStore

def _softmax(x: np.ndarray) -> np.ndarray:
    # x: [1, C] or [C]
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    m = np.max(x)
    e = np.exp(x - m)
    s = np.sum(e)
    if s == 0:
        return np.ones_like(x) / len(x)
    return e / s


class LandmarkClassifier(object):
    """
    Tiny wrapper around your TFLite classifier that returns BOTH:
      - argmax class index
      - top1 confidence (softmax)
      - full probability vector (if you ever need it)
    """

    def __init__(
        self,
        model_path='model/landmark_classifier/landmark-matome-case10.tflite',
        num_threads=10
    ):
        self.interpreter = tf.lite.Interpreter(model_path=model_path,
                                               num_threads=num_threads)
        self.interpreter.allocate_tensors()

        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

    def predict(self, landmark_list):
        """
        landmark_list: list[list[float]] of shape [21*3] AFTER your pre-processing.
        Returns: (result_index:int, top1_conf:float, probs:np.ndarray[C])
        """
        input_idx = self.input_details[0]['index']
        self.interpreter.set_tensor(input_idx, np.array([landmark_list], dtype=np.float32))
        self.interpreter.invoke()

        output_idx = self.output_details[0]['index']
        out = self.interpreter.get_tensor(output_idx)  # shape [1, C] or [C]
        out = np.asarray(out, dtype=np.float32).reshape(-1)

        # Heuristic: if values are in [0,1] and sum≈1, treat as probabilities.
        s = float(out.sum())
        if np.all(out >= 0.0) and np.all(out <= 1.0) and 0.98 <= s <= 1.02:
            probs = out
        else:
            # Treat as logits -> apply softmax once
            m = float(out.max())
            e = np.exp(out - m)
            probs = e / float(e.sum())

        idx = int(np.argmax(probs))
        conf = float(probs[idx])
        return idx, conf, probs

    # Backwards-compatible call (if you ever need just the index)
    def __call__(self, landmark_list):
        idx, _, _ = self.predict(landmark_list)
        return idx

class HybridClassifier:
    """
    Prefers per-user templates; falls back to base TFLite model.
    """
    def __init__(self, user_id: str, base_model: LandmarkClassifier, labels: List[str]):
        self.store = UserGestureStore(user_id)
        self.base = base_model
        self.labels = labels
        self._history: Deque[Optional[str]] = deque(maxlen=20)

    def predict(self, raw_lm21: List[List[float]], pre_processed_flat: List[float]) -> Tuple[str, float, FeatureResult, dict]:
        feat = extract_features(raw_lm21)

        # 1) user templates
        u_label, u_conf, extra = self.store.predict(feat.vec)
        self._history.append(u_label)
        accepted = False
        if u_label is not None:
            accepted = self.store.should_accept(u_label, extra.get("distance", float("inf")), self._history)
        if accepted:
            return u_label, float(u_conf), feat, {"src": "user", **extra}

        # 2) base model
        idx, conf, _ = self.base.predict(pre_processed_flat)
        base_label = self.labels[idx] if 0 <= idx < len(self.labels) else str(idx)
        return base_label, float(conf), feat, {"src": "base"}