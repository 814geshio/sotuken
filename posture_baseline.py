import numpy as np


class PostureBaseline:
    """最初の数フレームから基準姿勢を作り、姿勢の崩れ量を算出する。"""

    def __init__(self, calibration_frames=90):
        self.calibration_frames = max(1, int(calibration_frames))
        self.reset()

    def reset(self):
        self._samples = []
        self.baseline = None

    @property
    def is_calibrated(self):
        return self.baseline is not None

    def update(self, shoulder_tilt, shoulder_y, head_tilt):
        values = np.asarray(
            [shoulder_tilt, shoulder_y, head_tilt],
            dtype=np.float32,
        )

        if not np.all(np.isfinite(values)):
            return 0.0

        if self.baseline is None:
            self._samples.append(values)
            if len(self._samples) >= self.calibration_frames:
                self.baseline = np.mean(self._samples, axis=0)
            return 0.0

        differences = np.abs(values - self.baseline)
        shoulder_tilt_delta = values[0] - self.baseline[0]
        differences[0] = abs(
            np.arctan2(np.sin(shoulder_tilt_delta), np.cos(shoulder_tilt_delta))
        )
        normalized = differences / np.asarray([0.15, 0.08, 0.08], dtype=np.float32)
        return float(np.linalg.norm(normalized))
