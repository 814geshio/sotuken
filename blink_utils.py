import numpy as np
from collections import deque
from datetime import datetime

BLINK_RATE_WINDOW_SECONDS = 60.0
BLINK_RATE_MINIMUM_SECONDS = 10.0


def calculate_ear(landmarks, eye_indices):
    """Eye Aspect Ratio を計算"""
    try:
        ps = [np.array([landmarks[i].x, landmarks[i].y]) for i in eye_indices]
        return (
            np.linalg.norm(ps[1] - ps[5]) + np.linalg.norm(ps[2] - ps[4])
        ) / (2.0 * np.linalg.norm(ps[0] - ps[3]) + 1e-6)
    except Exception:
        return 0.3


class BlinkMonitor:
    def __init__(self, blink_threshold=0.18, open_threshold=None, min_closed_frames=1):
        self.close_threshold = float(blink_threshold)
        self.open_threshold = (
            float(open_threshold)
            if open_threshold is not None
            else self.close_threshold + 0.04
        )
        if self.open_threshold <= self.close_threshold:
            raise ValueError("open_threshold must be greater than blink_threshold")
        self.min_closed_frames = min_closed_frames
        self.eyes_closed_frames = 0
        self.is_closed = False
        self.blink_timestamps = deque()
        self.blink_measurement_start = datetime.now()
        self.total_blink_count = 0
        self.blink_detected = False

    def detect(self, ear):
        self.blink_detected = False
        if not self.is_closed and ear < self.close_threshold:
            self.eyes_closed_frames += 1
            if self.eyes_closed_frames >= self.min_closed_frames:
                self.is_closed = True
        elif self.is_closed and ear > self.open_threshold:
            now = datetime.now()
            self.blink_timestamps.append(now)
            self.total_blink_count += 1
            self.blink_detected = True
            self.is_closed = False
            self.eyes_closed_frames = 0
        elif not self.is_closed:
            self.eyes_closed_frames = 0
        else:
            # 閉眼中は開眼側の閾値を超えるまで状態を維持する。
            self.eyes_closed_frames += 1

        if self.blink_detected:
            # 既存の表示用状態を次のフレームまで保持しない。
            self.eyes_closed_frames = 0

    def reset_blink_rate(self):
        """瞬き率の集計だけをリセットし、累積瞬き回数は保持する。"""
        self.blink_timestamps.clear()
        self.blink_measurement_start = datetime.now()

    def get_average_blink_rate(self):
        now = datetime.now()
        while self.blink_timestamps:
            elapsed = (now - self.blink_timestamps[0]).total_seconds()
            if elapsed > BLINK_RATE_WINDOW_SECONDS:
                self.blink_timestamps.popleft()
            else:
                break

        measurement_seconds = (now - self.blink_measurement_start).total_seconds()
        if measurement_seconds < BLINK_RATE_MINIMUM_SECONDS:
            return 0.0

        observation_seconds = min(
            measurement_seconds,
            BLINK_RATE_WINDOW_SECONDS,
        )
        blink_count = len(self.blink_timestamps)
        return float(blink_count * 60.0 / observation_seconds)
