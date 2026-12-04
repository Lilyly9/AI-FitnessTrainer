"""Batch and bounded-buffer streaming inference for trained IMU models."""

from collections import Counter, deque
from pathlib import Path

import numpy as np
import torch

try:
    from .data_utils import NUM_CLASSES, CLASS_NAMES, MODEL_DIR
    from .demo import load_model, _find_model_files
except ImportError:
    from data_utils import NUM_CLASSES, CLASS_NAMES, MODEL_DIR
    from demo import load_model, _find_model_files

WINDOW_SIZE = 200
STRIDE = 100


class ExerciseClassifier:
    def __init__(self, model_dir=MODEL_DIR, num_classes=NUM_CLASSES,
                 class_names=None, device=None, use_ensemble=True):
        self.model_dir = model_dir
        self.num_classes = num_classes
        self._explicit_class_names = class_names is not None
        self.class_names = list(class_names if class_names is not None else CLASS_NAMES)
        self.use_ensemble = use_ensemble
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.models = []
        self._stream_buffer = None
        self._stream_preds = deque(maxlen=5)
        self._current_exercise = None

    def load_models(self):
        """Load legacy weights or the current trainer's complete checkpoint."""
        paths = _find_model_files(self.model_dir)
        if not paths:
            raise FileNotFoundError(
                f'No model files found in {self.model_dir}; run src/trainer_v3.py first')
        if not self.use_ensemble:
            best = Path(self.model_dir) / 'best_model.pth'
            paths = [str(best)] if best.exists() else paths[:1]
        loaded = [load_model(path, self.device)[0] for path in paths]
        n_classes = loaded[0].num_classes
        if any(model.num_classes != n_classes for model in loaded):
            raise ValueError('Ensemble models must share the same number of classes')
        names = loaded[0].class_names
        if any(model.class_names != names for model in loaded):
            raise ValueError('Ensemble models must share the same class names and order')
        if self._explicit_class_names:
            if len(self.class_names) != n_classes or (names and self.class_names != names):
                raise ValueError('Provided class names do not match the checkpoint')
        else:
            self.class_names = list(names or (
                CLASS_NAMES if len(CLASS_NAMES) == n_classes
                else [f'Class_{i}' for i in range(n_classes)]))
        self.num_classes = n_classes
        self.models = loaded
        return self

    @staticmethod
    def _sensor_array(data):
        data = np.asarray(data, dtype=np.float32)
        if data.ndim != 2 or data.shape[1] != 6:
            raise ValueError('Expected sensor data with shape (T, 6)')
        if not np.isfinite(data).all():
            raise ValueError('Sensor data must contain only finite values')
        return data

    @torch.inference_mode()
    def _predict_batch(self, windows):
        if not self.models:
            raise RuntimeError('Models are not loaded; call load_models() first')
        windows = np.asarray(windows, dtype=np.float32)
        if windows.ndim != 3 or windows.shape[1:] != (6, WINDOW_SIZE):
            raise ValueError(f'Expected windows with shape (N, 6, {WINDOW_SIZE})')
        if not np.isfinite(windows).all():
            raise ValueError('Windows must contain only finite values')
        x = torch.from_numpy(np.ascontiguousarray(windows)).to(self.device)
        logits = self.models[0](x)
        for model in self.models[1:]:
            logits = logits + model(x)
        logits = logits / len(self.models)
        return logits.argmax(1).cpu().numpy(), logits.softmax(1).cpu().numpy()

    def classify_window(self, window):
        """Classify a normalized (6, 200) window."""
        ids, probs = self._predict_batch(np.asarray(window)[None])
        class_id = int(ids[0])
        return self.class_names[class_id], class_id, probs[0]

    def classify_segment(self, sensor_data, batch_size=64):
        """Classify a segment with bounded-size batches and majority voting."""
        data = self._sensor_array(sensor_data)
        if len(data) < WINDOW_SIZE:
            raise ValueError(f'Segment too short ({len(data)} samples), need >= {WINDOW_SIZE}')
        if batch_size < 1:
            raise ValueError('batch_size must be positive')
        starts = range(0, len(data) - WINDOW_SIZE + 1, STRIDE)
        all_preds = []
        for offset in range(0, len(starts), batch_size):
            windows = np.stack([data[start:start + WINDOW_SIZE].T
                                for start in starts[offset:offset + batch_size]])
            ids, _ = self._predict_batch(windows)
            all_preds.extend(self.class_names[int(i)] for i in ids)
        counter = Counter(all_preds)
        name, count = counter.most_common(1)[0]
        return {
            'class_name': name, 'class_id': self.class_names.index(name),
            'confidence': count / len(all_preds),
            'vote_distribution': dict(counter), 'window_predictions': all_preds,
            'num_windows': len(all_preds),
        }

    def classify_stream(self, data_generator):
        """Process each sliding window once, retaining only its unconsumed tail."""
        self._stream_buffer = np.empty((0, 6), dtype=np.float32)
        self._stream_preds.clear()
        self._current_exercise = None
        ema_votes = np.zeros(self.num_classes)

        def result():
            class_id = (self.class_names.index(self._current_exercise)
                        if self._current_exercise is not None else -1)
            return {
                'class_name': self._current_exercise or 'unknown', 'class_id': class_id,
                'confidence': float(ema_votes[class_id]) if class_id >= 0 else 0.0,
            }

        try:
            for chunk, is_end in data_generator:
                if is_end:
                    yield {**result(), 'final': True}
                    return
                chunk = self._sensor_array(chunk)
                data = np.concatenate((self._stream_buffer, chunk), axis=0)
                n_windows = max(0, (len(data) - WINDOW_SIZE) // STRIDE + 1)
                for start in range(0, n_windows * STRIDE, STRIDE):
                    _, class_id, _ = self.classify_window(data[start:start + WINDOW_SIZE].T)
                    self._stream_preds.append(class_id)
                    ema_votes *= 0.7
                    ema_votes[class_id] += 0.3
                    current_id = int(ema_votes.argmax())
                    recent = list(self._stream_preds)[-3:]
                    if self._current_exercise is None or (
                            len(recent) == 3 and all(i == current_id for i in recent)):
                        self._current_exercise = self.class_names[current_id]
                # Copy to release the large concatenated array's backing storage.
                self._stream_buffer = data[n_windows * STRIDE:].copy()
                yield {**result(), 'num_windows': n_windows}
        finally:
            self._stream_buffer = None
            self._stream_preds.clear()


def normalize_sensor_data(sensor_data, min_vals=None, max_vals=None):
    """Apply per-channel Min-Max normalization without modifying supplied stats."""
    data = ExerciseClassifier._sensor_array(sensor_data)
    if not len(data):
        raise ValueError('Cannot normalize empty sensor data')
    minimum = data.min(axis=0) if min_vals is None else np.asarray(min_vals, dtype=np.float32)
    maximum = data.max(axis=0) if max_vals is None else np.asarray(max_vals, dtype=np.float32)
    if (minimum.shape != (6,) or maximum.shape != (6,)
            or not np.isfinite(minimum).all() or not np.isfinite(maximum).all()
            or np.any(maximum < minimum)):
        raise ValueError('Min/Max statistics must be finite (6,) arrays with max >= min')
    denominator = np.where(maximum - minimum < 1e-8, 1.0, maximum - minimum)
    return (data - minimum) / denominator, minimum, maximum
