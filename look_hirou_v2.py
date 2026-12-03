"""
リアルタイム疲労検出システム
初期約1分間の動画像を基準に、その後の状態との差分から疲労度を推定します。
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import time
import tkinter as tk
from collections import deque
from datetime import datetime

# from landmark_viz import draw_feature_landmarks
from posture_baseline import PostureBaseline
from bpm_graph import save_bpm_graph
from fatigue_history_csv import save_fatigue_history
from fatigue_config import (
    FPS,
    WINDOW_SIZE,
    PROCESS_INTERVAL,
    ensure_model_files,
)
from bpm_utils import (
    BPM_LOW_HZ,
    BPM_HIGH_HZ,
    estimate_bpm_fft,
    estimate_multi_roi_bpm,
    format_bpm_for_display,
)
from blink_utils import BlinkMonitor, calculate_ear

ensure_model_files()

# ==========================================
# 3. MediaPipe検出器の初期化
# ==========================================
base_options_face = python.BaseOptions(model_asset_path='face_landmarker.task')
options_face = vision.FaceLandmarkerOptions(base_options=base_options_face, num_faces=1)
face_detector = vision.FaceLandmarker.create_from_options(options_face)

base_options_pose = python.BaseOptions(model_asset_path='pose_landmarker.task')
options_pose = vision.PoseLandmarkerOptions(base_options=base_options_pose)
pose_detector = vision.PoseLandmarker.create_from_options(options_pose)

base_options_hand = python.BaseOptions(model_asset_path='hand_landmarker.task')
options_hand = vision.HandLandmarkerOptions(base_options=base_options_hand, num_hands=2)
hand_detector = vision.HandLandmarker.create_from_options(options_hand)

print("✓ MediaPipe検出器初期化完了")

# ==========================================
# 4. 定数と状態管理
# ==========================================
DEFAULT_FPS = float(FPS)
WINDOW_SIZE = int(DEFAULT_FPS * 30)
RGB_HISTORY_SECONDS = 30.0
PREDICTION_INTERVAL_SECONDS = 1.0
POSE_DETECTION_INTERVAL_SECONDS = 0.15
HAND_DETECTION_INTERVAL_SECONDS = 0.15
POSTURE_CALIBRATION_SECONDS = 3.0
POSE_WRIST_FACE_DISTANCE_THRESHOLD = 0.18
HAND_CONTACT_DISTANCE_THRESHOLD = 0.10
HAND_SHOULDER_CONTACT_DISTANCE_THRESHOLD = 0.12
POSE_HAND_HEAD_DISTANCE_THRESHOLD = 0.24
BASELINE_SECONDS = 60
TOUCH_RATE_WINDOW_SECONDS = 30.0
POSTURE_DEVIATION_WINDOW_SECONDS = 60.0
BODY_MOTION_WINDOW_SECONDS = 12.0
PERCLOS_WINDOW_SECONDS = 30.0
FEATURE_SMOOTHING_ALPHA = 0.2
FATIGUE_MEMORY_ALPHA = 0.03
FATIGUE_ATTENTION_THRESHOLD = 40.0
FATIGUE_WARNING_THRESHOLD = 60.0
FATIGUE_REST_THRESHOLD = 70.0
BPM_BASELINE_DEADBAND = 5.0
BPM_MONITOR_DIFF_ALERT = 12.0
ROI_EXPANSION_SCALES = {
    "nose": 1.1,
    "left_cheek": 1.2,
    "right_cheek": 1.2,
}


class MotionBaseline:
    """初期状態を蓄積し、基準との差分を疲労度へ変換する。"""

    FEATURE_NAMES = (
        "perclos", "self_touch_rate", "body_motion_std", "head_motion_std",
        "bpm_delta", "posture_deviation", "posture_deviation_std", "blink_rate",
    )
    # 各特徴量の自然な変動幅。これを超える差分は疲労への寄与を最大とする。
    FEATURE_SCALES = np.array(
        [0.2, 30.0, 0.03, 0.02, 10.0, 1.0, 0.15, 10.0],
        dtype=np.float32,
    )
    # 接触率の影響を抑え、姿勢の変化と変動性を重視する。
    FEATURE_WEIGHTS = np.array(
        [1.8, 0.3, 0.4, 0.6, 0.5, 1.2, 1.2, 1.5],
        dtype=np.float32,
    )
    BLINK_RATE_INCREASE_WEIGHT = 0.7
    BLINK_RATE_DECREASE_WEIGHT = 1.5

    def __init__(self):
        # update() is called once per prediction interval (normally once per second).
        self.required_samples = BASELINE_SECONDS
        self.samples = []
        self.baseline = None
        self.last_detail = None
        self.smoothed_features = None

    @property
    def is_ready(self):
        return self.baseline is not None

    @property
    def progress(self):
        return min(100.0, len(self.samples) / self.required_samples * 100.0)

    def update(self, features):
        values = np.asarray(features, dtype=np.float32)
        if values.shape != self.FEATURE_SCALES.shape or not np.all(np.isfinite(values)):
            return None

        if self.smoothed_features is None:
            self.smoothed_features = values.copy()
        else:
            self.smoothed_features = (
                FEATURE_SMOOTHING_ALPHA * values
                + (1.0 - FEATURE_SMOOTHING_ALPHA) * self.smoothed_features
            )
        values = self.smoothed_features

        if self.baseline is None:
            self.samples.append(values)
            if len(self.samples) < self.required_samples:
                return None
            self.baseline = np.median(np.asarray(self.samples), axis=0)
            self.samples = []
            return 0.0

        differences = np.abs(values - self.baseline)
        # PERCLOSは増加（閉眼時間が長くなる）方向だけを疲労への寄与とする。
        differences[0] = max(float(values[0] - self.baseline[0]), 0.0)
        normalized = np.clip(differences / self.FEATURE_SCALES, 0.0, 1.0)
        weights = self.FEATURE_WEIGHTS.copy()
        # 瞬目率の増加は疲労への寄与を小さくし、低下は大きく評価する。
        weights[7] = (
            self.BLINK_RATE_DECREASE_WEIGHT
            if values[7] < self.baseline[7]
            else self.BLINK_RATE_INCREASE_WEIGHT
        )
        weighted_normalized = normalized * weights
        weight_total = float(np.sum(weights))
        raw_score = float(np.sum(weighted_normalized) / weight_total * 100.0)
        self.last_detail = {
            "type": "baseline",
            "raw_score": raw_score,
            "score": raw_score,
            "baseline": self.baseline.copy(),
            "contributions": [
                {
                    "name": name,
                    "value": float(value),
                    "baseline": float(reference),
                    "difference": float(difference),
                    "weight": float(weight),
                    "contribution": float(component * weight * 100.0 / weight_total),
                }
                for name, value, reference, difference, component, weight in zip(
                    self.FEATURE_NAMES,
                    values,
                    self.baseline,
                    differences,
                    normalized,
                    weights,
                )
            ],
        }
        return raw_score

class FatigueDetector:

    ROI_BPM_MIN_QUALITY = 0.15
    ROI_BPM_MAX_DEVIATION_FROM_LAST = 15.0

    def _update_runtime_intervals(self):
        """実FPSに合わせてフレーム間隔を秒ベースで再計算する。"""
        self.bpm_update_interval_frames = max(1, int(round(self.sample_fps * 0.5)))
        self.prediction_interval_frames = max(
            1,
            int(round(self.sample_fps * PREDICTION_INTERVAL_SECONDS)),
        )
        self.pose_detection_interval = max(
            1,
            int(round(self.sample_fps * POSE_DETECTION_INTERVAL_SECONDS)),
        )
        self.hand_detection_interval = max(
            1,
            int(round(self.sample_fps * HAND_DETECTION_INTERVAL_SECONDS)),
        )

        if (
            not self.posture_baseline.is_calibrated
            and not getattr(self.posture_baseline, "_samples", [])
        ):
            self.posture_baseline.calibration_frames = max(
                1,
                int(round(self.sample_fps * POSTURE_CALIBRATION_SECONDS)),
            )

    def maybe_update_sample_fps(self, measured_fps, tolerance_ratio=0.1):
        """推定FPSとの差が十分大きいときだけ更新して再設定頻度を抑える。"""
        fps_value = float(measured_fps)
        if not np.isfinite(fps_value) or fps_value < 10.0:
            return False
        if self.sample_fps <= 0.0:
            self.set_sample_fps(fps_value)
            return True

        relative_diff = abs(fps_value - self.sample_fps) / self.sample_fps
        if relative_diff < tolerance_ratio:
            return False

        self.set_sample_fps(fps_value)
        return True

    def estimate_multi_roi_bpm(self):
        """複数 ROI のBPMを統合して最終BPMを返す。"""
        _, results = estimate_multi_roi_bpm(
            self.rgb_histories,
            self.sample_fps,
            low_hz=BPM_LOW_HZ,
            high_hz=BPM_HIGH_HZ,
        )
        final_bpm = None
        if results:
            valid_results = [
                result
                for result in results.values()
                if (
                    result["bpm"] is not None
                    and result.get("quality", 0.0) >= self.ROI_BPM_MIN_QUALITY
                )
            ]
            if self.last_valid_bpm is not None and valid_results:
                anchored_results = [
                    result
                    for result in valid_results
                    if abs(float(result["bpm"]) - float(self.last_valid_bpm))
                    <= self.ROI_BPM_MAX_DEVIATION_FROM_LAST
                ]
                if anchored_results:
                    valid_results = anchored_results

            if valid_results:
                final_bpm = float(np.median([
                    float(result["bpm"]) for result in valid_results
                ]))

            self.skin_signal_source = "roi_median"
            if valid_results:
                self.skin_signal_quality = float(np.median([
                    result["quality"] for result in valid_results
                ]))
        return final_bpm, results

    def update_bpm_candidate(self, new_bpm):
        """単発的なFFTピークジャンプを除外し、候補を段階的に更新する。"""
        if new_bpm is None:
            return None

        candidate = float(new_bpm)
        if not np.isfinite(candidate):
            return None

        if self.last_valid_bpm is not None:
            # 連続する推定値との差が大きすぎるピークはノイズ候補として除外する。
            if abs(candidate - self.last_valid_bpm) > 20.0:
                self.pending_bpm = None
                self.pending_bpm_count = 0
                return None

        if (
            self.pending_bpm is not None
            and abs(candidate - self.pending_bpm) <= 8.0
        ):
            self.pending_bpm = 0.7 * self.pending_bpm + 0.3 * candidate
            self.pending_bpm_count += 1
        else:
            self.pending_bpm = candidate
            self.pending_bpm_count = 1
        return self.pending_bpm

    def apply_smoothed_bpm(self):
        """1回の更新で許容する最大変化量を制限してBPMを採用する。"""
        if self.pending_bpm is None:
            return None

        if self.last_valid_bpm is None:
            self.last_valid_bpm = float(self.pending_bpm)
        else:
            alpha = 0.15
            max_step = 3.0
            target = (
                (1.0 - alpha) * self.last_valid_bpm
                + alpha * self.pending_bpm
            )
            step = float(np.clip(
                target - self.last_valid_bpm,
                -max_step,
                max_step,
            ))
            self.last_valid_bpm += step

        self.has_valid_bpm = True
        self.last_bpm_update_frame = self.frame_count
        self.pending_bpm = None
        self.pending_bpm_count = 0
        self.bpm_delta = self.get_bpm_delta_from_baseline(self.last_valid_bpm)
        return float(self.last_valid_bpm)

    def record_bpm_for_reference(self, value):
        """最初の60秒に有効なBPMを蓄積し、中央値を基準値として確定する。"""
        if self.bpm_reference is not None:
            return
        if value is None:
            return

        elapsed_seconds = self.frame_count / self.sample_fps
        if elapsed_seconds < BASELINE_SECONDS:
            bpm_value = float(value)
            if np.isfinite(bpm_value):
                self.bpm_reference_samples.append(bpm_value)
        elif elapsed_seconds >= BASELINE_SECONDS and self.bpm_reference_samples:
            median_bpm = float(np.median(np.asarray(
                self.bpm_reference_samples,
                dtype=np.float32,
            )))
            self.set_bpm_reference(median_bpm)
            self.bpm_reference_samples.clear()

    def finalize_bpm_reference(self):
        """サンプリング不足時は蓄積中の中央値で基準を確定する。"""
        if self.bpm_reference is not None:
            return
        if not self.bpm_reference_samples:
            return
        median_bpm = float(np.median(np.asarray(
            self.bpm_reference_samples,
            dtype=np.float32,
        )))
        self.set_bpm_reference(median_bpm)
        self.bpm_reference_samples.clear()

    def set_sample_fps(self, sample_fps):
        """カメラの実FPSに合わせて心拍履歴の長さを調整する。"""
        self.sample_fps = float(sample_fps)
        if not self.motion_baseline.is_ready and not self.motion_baseline.samples:
            self.motion_baseline = MotionBaseline()
        self._update_runtime_intervals()
        self.last_bpm_observation_frame = -self.bpm_update_interval_frames
        history_size = max(1, int(round(self.sample_fps * RGB_HISTORY_SECONDS)))
        self.rgb_histories = {
            name: deque(history, maxlen=history_size)
            for name, history in self.rgb_histories.items()
        }
        touch_history_size = max(1, int(round(self.sample_fps * TOUCH_RATE_WINDOW_SECONDS)))
        self.touch_history = deque(self.touch_history, maxlen=touch_history_size)
        posture_history_size = max(
            1, int(round(self.sample_fps * POSTURE_DEVIATION_WINDOW_SECONDS))
        )
        self.posture_deviation_history = deque(
            self.posture_deviation_history,
            maxlen=posture_history_size,
        )
        head_motion_history_size = max(
            1, int(round(self.sample_fps * BODY_MOTION_WINDOW_SECONDS))
        )
        self.head_motion_history = deque(
            self.head_motion_history,
            maxlen=head_motion_history_size,
        )
        motion_history_size = max(
            1, int(round(self.sample_fps * BODY_MOTION_WINDOW_SECONDS))
        )
        self.body_motion_history = deque(
            self.body_motion_history,
            maxlen=motion_history_size,
        )
        perclos_history_size = max(
            1, int(round(self.sample_fps * PERCLOS_WINDOW_SECONDS))
        )
        self.perclos_history = deque(
            self.perclos_history,
            maxlen=perclos_history_size,
        )

    def __init__(self):
        self.sample_fps = float(DEFAULT_FPS)
        self.posture_baseline = PostureBaseline(
            calibration_frames=max(
                1,
                int(round(self.sample_fps * POSTURE_CALIBRATION_SECONDS)),
            )
        )
        self._update_runtime_intervals()
        self.last_bpm_update_frame = -self.bpm_update_interval_frames
        self.last_bpm_observation_frame = -self.bpm_update_interval_frames
        self.pending_bpm = None
        self.pending_bpm_count = 0
        self.rppg_cooldown_until_frame = 0
        self.rppg_was_moving = False
        self.last_roi_results = {}
        self.has_valid_bpm = False
        self.last_valid_bpm = None
        self.bpm_reference = None
        self.bpm_reference_samples = []
        self.bpm_reference_logged = False
        self.bpm_delta = 0.0
        # MediaPipeのランドマークは微小な揺れを含むため、過敏に履歴を
        # 全消去すると測定可能な6秒窓をほとんど作れなくなる。
        self.motion_threshold = 0.05
        self.rppg_history_reset_seconds = 3.0
        self.rgb_histories = {
            "nose": deque(maxlen=WINDOW_SIZE),
            "left_cheek": deque(maxlen=WINDOW_SIZE),
            "right_cheek": deque(maxlen=WINDOW_SIZE),
        }
        self.prev_shoulder_x = None
        self.prev_shoulder_y = None
        self.prev_nose_x = None
        self.prev_nose_y = None
        self.face_motion = 0.0
        self.head_motion_history = deque(maxlen=WINDOW_SIZE)
        self.frame_count = 0
        self.motion_baseline = MotionBaseline()
        self.last_prediction = None
        self.fatigue_score = None
        self.last_features = None
        self.last_prediction_detail = None
        self.last_face_landmarks_for_viz = None
        self.last_pose_landmarks_for_viz = None
        self.last_hand_landmarks_for_viz = None
        self.skin_signal_source = "none"
        self.skin_signal_quality = 0.0
        touch_history_size = max(1, int(round(self.sample_fps * TOUCH_RATE_WINDOW_SECONDS)))
        self.touch_history = deque(maxlen=touch_history_size)
        posture_history_size = max(
            1, int(round(self.sample_fps * POSTURE_DEVIATION_WINDOW_SECONDS))
        )
        self.posture_deviation_history = deque(maxlen=posture_history_size)

        # 重い姿勢・手の検出は、実FPSが変わっても秒あたりの回数をほぼ一定に保つ。
        self.last_pose_result = None
        self.last_hand_result = None

        self.blink_monitor = BlinkMonitor(
            blink_threshold=0.18,
            open_threshold=0.22,
            min_closed_frames=2,
        )
        self.blink_detected = False
        self.total_blink_count = 0
        self.eyes_closed_frames = 0
        self.ear_history = deque(maxlen=WINDOW_SIZE)
        self.body_motion_history = deque(maxlen=WINDOW_SIZE)
        self.perclos_history = deque(
            maxlen=max(1, int(round(self.sample_fps * PERCLOS_WINDOW_SECONDS)))
        )
        self.blink_rate_history = deque(maxlen=60)
        self.smoothed_blink_rate = None
        self.blink_second_index = 0
        self.blink_count_at_last_second = 0

        
    def calculate_ear(self, landmarks, eye_indices):
        return calculate_ear(landmarks, eye_indices)

    def detect_blink(self, ear):
        self.blink_monitor.detect(ear)
        self.blink_detected = self.blink_monitor.blink_detected
        self.total_blink_count = self.blink_monitor.total_blink_count
        self.eyes_closed_frames = self.blink_monitor.eyes_closed_frames
        current_second = int(self.frame_count / self.sample_fps)
        while current_second > self.blink_second_index:
            self.blink_rate_history.append(
                self.total_blink_count - self.blink_count_at_last_second
            )
            self.blink_count_at_last_second = self.total_blink_count
            self.blink_second_index += 1

    def get_average_blink_rate(self):
        raw_rate = self.blink_monitor.get_average_blink_rate()
        if self.smoothed_blink_rate is None:
            self.smoothed_blink_rate = float(raw_rate)
        else:
            alpha = 0.2
            self.smoothed_blink_rate = (
                alpha * float(raw_rate)
                + (1.0 - alpha) * self.smoothed_blink_rate
            )
        return float(self.smoothed_blink_rate)

    def get_perclos(self):
        """直近一定時間における閉眼フレームの割合を返す。"""
        if not self.perclos_history:
            return 0.0
        return float(np.mean(self.perclos_history))

    def set_bpm_reference(self, value):
        """最初に採用した心拍数を基準値として保存し、以後は増減のみを扱う。"""
        if value is None:
            return
        bpm_value = float(value)
        if not np.isfinite(bpm_value):
            return
        self.bpm_reference = bpm_value
        if self.last_valid_bpm is None:
            self.last_valid_bpm = bpm_value
        if not self.bpm_reference_logged:
            print(
                f"Initial BPM baseline (first 60 seconds median): "
                f"{bpm_value:.1f} BPM"
            )
            self.bpm_reference_logged = True

    def get_bpm_delta_from_baseline(self, value):
        """初期状態からの心拍変動を返す。絶対値の推定は行わず、増減の有無を確認する。"""
        if value is None or self.bpm_reference is None:
            return 0.0
        bpm_value = float(value)
        if not np.isfinite(bpm_value):
            return 0.0
        delta = bpm_value - float(self.bpm_reference)
        if abs(delta) < BPM_BASELINE_DEADBAND:
            return 0.0
        return float(delta)

    def pos_bpm(self, rgb_buffer, fps):
        return estimate_bpm_fft(rgb_buffer, fps), 0.0
    def _sample_skin_signal(self, frame, landmarks, width, height):
        """鼻・左右頬のRGBをそれぞれ取得する。"""
        regions = {
            # 鼻筋・鼻先の周辺。目や口、鼻孔そのものを広く含めない。
            "nose": [1, 2, 4, 5, 6, 168, 197],
            "left_cheek": [36, 50, 101, 118, 117, 123, 147, 187, 205, 142],
            "right_cheek": [266, 280, 330, 347, 346, 352, 376, 411, 425, 371],
        }
        signals = {}
        for name, indices in regions.items():
            points = []
            for index in indices:
                if index >= len(landmarks):
                    continue
                landmark = landmarks[index]
                x = int(np.clip(landmark.x * width, 0, width - 1))
                y = int(np.clip(landmark.y * height, 0, height - 1))
                points.append([x, y])

            if len(points) < 3:
                continue
            polygon = cv2.convexHull(np.array(points, dtype=np.int32))
            center = np.mean(polygon, axis=0, keepdims=True)
            polygon = np.rint(
                center + (polygon - center) * ROI_EXPANSION_SCALES[name]
            ).astype(np.int32)
            polygon = cv2.convexHull(polygon)
            mask = np.zeros((height, width), dtype=np.uint8)
            cv2.fillConvexPoly(mask, polygon, 255)
            pixels = frame[mask > 0]
            if len(pixels) < 20:
                continue

            mean_bgr = np.mean(pixels.astype(np.float32), axis=0)
            signals[name] = [
                float(mean_bgr[2]),
                float(mean_bgr[1]),
                float(mean_bgr[0]),
            ]

        return signals

    def process_frame(self, frame):
        """フレームを処理して特徴量を抽出"""
        self.face_motion = 0.0
        skin_signals = {}
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # 特徴量の初期値
        ear, head_tilt = 0.3, 0.0
        touch_flag = 0
        touch_rate = 0.0
        shoulder_tilt, shoulder_y, body_motion = 0.0, 0.5, 0.0
        shoulder_tilt_offset, head_tilt_offset = 0.0, 0.0
        posture_deviation = 0.0
        current_bpm = 0.0
        
        # 重い姿勢・手の検出は一部のフレームだけ実行し、前回結果を再利用する
        should_run_pose = (self.frame_count % self.pose_detection_interval == 0)
        should_run_hand = (self.frame_count % self.hand_detection_interval == 0)

        res_face = face_detector.detect(mp_image)
        res_hands = hand_detector.detect(mp_image) if should_run_hand else self.last_hand_result
        res_pose = pose_detector.detect(mp_image) if should_run_pose else self.last_pose_result

        if should_run_hand:
            self.last_hand_result = res_hands
        if should_run_pose:
            self.last_pose_result = res_pose

        hand_landmarks = (
            res_hands.hand_landmarks
            if res_hands and res_hands.hand_landmarks
            else None
        )

        face_landmarks_for_viz = None
        pose_landmarks_for_viz = None
        hand_landmarks_for_viz = None
        
        def _get_landmark(landmarks_list, idx):
            if landmarks_list is None or idx >= len(landmarks_list):
                return None
            return landmarks_list[idx]

        # 顔の処理
        if res_face.face_landmarks:
            landmarks = res_face.face_landmarks[0]
            face_landmarks_for_viz = landmarks
            
            # Eye Aspect Ratio（両目の平均で片目の検出ノイズを抑える）
            left_ear = self.calculate_ear(
                landmarks, [33, 160, 158, 133, 153, 144]
            )
            right_ear = self.calculate_ear(
                landmarks, [362, 385, 387, 263, 373, 380]
            )
            ear = float((left_ear + right_ear) / 2.0)
            
            # 瞬きの検知
            self.detect_blink(ear)
            # PERCLOSは生のEARではなく、ヒステリシス後の閉眼状態で集計する
            self.perclos_history.append(
                float(self.blink_monitor.is_closed)
            )
            
            # 頭の傾き
            nose_lm = _get_landmark(landmarks, 1)
            if nose_lm is not None:
                head_tilt = abs( nose_lm.y - 0.5)
                if (self.prev_nose_x is not None and self.prev_nose_y is not None):
                    self.face_motion = np.sqrt((nose_lm.x - self.prev_nose_x) ** 2+(nose_lm.y - self.prev_nose_y) ** 2)
                self.prev_nose_x = nose_lm.x
                self.prev_nose_y = nose_lm.y
            
            
            # 手が検出できている場合は、手のいずれかのランドマークと
            # 顔または肩のいずれかが近づいた時点で接触と判定する。
            touch_flag = 0
            face_points = [
                np.array([lm.x, lm.y])
                for lm in landmarks
                if lm is not None
            ]
            shoulder_points = []
            if res_pose.pose_landmarks:
                pose_lms = res_pose.pose_landmarks[0]
                shoulder_points = [
                    np.array([pose_lms[idx].x, pose_lms[idx].y])
                    for idx in [11, 12]
                    if idx < len(pose_lms)
                ]
            hand_points = [
                np.array([lm.x, lm.y])
                for hand_lms in (hand_landmarks or [])
                for lm in hand_lms
            ]
            if hand_points:
                touch_flag = int(
                    any(
                        np.linalg.norm(hand_point - target) < threshold
                        for hand_point in hand_points
                        for target, threshold in [
                            *[(point, HAND_CONTACT_DISTANCE_THRESHOLD) for point in face_points],
                            *[(point, HAND_SHOULDER_CONTACT_DISTANCE_THRESHOLD) for point in shoulder_points],
                        ]
                    )
                )
            else:
                pose_wrist_points = []
                if res_pose.pose_landmarks:
                    pose_wrist_points = [
                        np.array([pose_lms[idx].x, pose_lms[idx].y])
                        for idx in [15, 16]
                        if idx < len(pose_lms)
                    ]
                touch_flag = int(
                    any(
                        np.linalg.norm(wrist_point - target)
                        < POSE_WRIST_FACE_DISTANCE_THRESHOLD
                        for wrist_point in pose_wrist_points
                        for target in face_points + shoulder_points
                    )
                )
            self.touch_history.append(int(touch_flag))
            touch_rate = float(np.mean(self.touch_history) * 100.0) if self.touch_history else 0.0
            
            skin_signals = self._sample_skin_signal(
                frame,
                landmarks,
                w,
                h
            )
        elif res_pose.pose_landmarks:
            # 顔が検出できない場合は、Pose Landmarkerの頭部と手首を使う。
            pose_lms = res_pose.pose_landmarks[0]
            head_points = [
                np.array([pose_lms[idx].x, pose_lms[idx].y])
                for idx in [0, 7, 8]
                if idx < len(pose_lms)
            ]
            hand_points = [
                np.array([lm.x, lm.y])
                for hand_lms in (hand_landmarks or [])
                for lm in hand_lms
            ]
            if hand_points:
                touch_flag = int(
                    any(
                        np.linalg.norm(hand_point - head_point)
                        < HAND_CONTACT_DISTANCE_THRESHOLD
                        for hand_point in hand_points
                        for head_point in head_points
                    )
                )
            else:
                pose_wrist_points = [
                    np.array([pose_lms[idx].x, pose_lms[idx].y])
                    for idx in [15, 16]
                    if idx < len(pose_lms)
                ]
                touch_flag = int(
                    any(
                        np.linalg.norm(wrist_point - head_point)
                        < POSE_HAND_HEAD_DISTANCE_THRESHOLD
                        for wrist_point in pose_wrist_points
                        for head_point in head_points
                    )
                )
            self.touch_history.append(touch_flag)
            touch_rate = float(np.mean(self.touch_history)) * 100.0
        
        # 上半身の処理
        if res_pose.pose_landmarks:
            pose_lms = res_pose.pose_landmarks[0]
            pose_landmarks_for_viz = pose_lms
            # shoulder(11/12)
            l_sh, r_sh = pose_lms[11], pose_lms[12]

            shoulder_tilt = np.arctan2(l_sh.y - r_sh.y, l_sh.x - r_sh.x)
            current_shoulder_y = (l_sh.y + r_sh.y) / 2.0
            shoulder_y = current_shoulder_y

            current_center_x = (l_sh.x + r_sh.x) / 2.0
            if self.prev_shoulder_x is not None and self.prev_shoulder_y is not None:
                body_motion = np.sqrt((current_center_x - self.prev_shoulder_x)**2 + 
                                    (current_shoulder_y - self.prev_shoulder_y)**2)

            self.prev_shoulder_x = current_center_x
            self.prev_shoulder_y = current_shoulder_y

            posture_deviation = self.posture_baseline.update(
                shoulder_tilt,
                shoulder_y,
                head_tilt,
            )
            if self.posture_baseline.baseline is not None:
                baseline_shoulder_tilt = float(self.posture_baseline.baseline[0])
                baseline_head_tilt = float(self.posture_baseline.baseline[2])
                shoulder_tilt_delta = shoulder_tilt - baseline_shoulder_tilt
                shoulder_tilt_offset = abs(
                    np.arctan2(
                        np.sin(shoulder_tilt_delta),
                        np.cos(shoulder_tilt_delta),
                    )
                )
                head_tilt_offset = abs(head_tilt - baseline_head_tilt)
        self.posture_deviation_history.append(posture_deviation)
        posture_deviation_std = float(np.std(self.posture_deviation_history))
        self.body_motion_history.append(body_motion)
        body_motion_std = float(np.std(self.body_motion_history))
        self.head_motion_history.append(self.face_motion)
        head_motion_std = float(np.std(self.head_motion_history))

        # ==========================================
        # rPPG用の動き量
        # 顔または身体の大きい方を採用
        # ==========================================
        rppg_motion = max(
        body_motion,
        self.face_motion
        )

        # ==========================================
        # rPPG RGB履歴更新
        # 大きく動いているフレームは使用しない
        # ==========================================

        new_bpm = None
        roi_results = {}
        is_rppg_moving = rppg_motion >= self.motion_threshold
        if is_rppg_moving and not self.rppg_was_moving:
            # ROIの位置・面積が変化した直後は、移動前後の色を同じ周期信号
            # として扱わない。一定時間静止してから新しい履歴を再収集する。
            self.rppg_cooldown_until_frame = (
                self.frame_count + int(round(self.sample_fps * 2.0))
            )
            self.pending_bpm = None
            self.pending_bpm_count = 0
            self.last_bpm_observation_frame = self.frame_count
            discard_frames = max(
                1,
                int(round(self.sample_fps * self.rppg_history_reset_seconds)),
            )
            for history in self.rgb_histories.values():
                for _ in range(min(discard_frames, len(history))):
                    history.pop()
        self.rppg_was_moving = is_rppg_moving

        is_rppg_stable = (
            not is_rppg_moving
            and self.frame_count >= self.rppg_cooldown_until_frame
        )
        if is_rppg_stable:
            for region_name, rgb in skin_signals.items():
                if region_name in self.rgb_histories:
                    self.rgb_histories[region_name].append(rgb)

        if hand_landmarks:
            hand_landmarks_for_viz = [hand_lms for hand_lms in hand_landmarks]

        self.last_face_landmarks_for_viz = face_landmarks_for_viz
        self.last_pose_landmarks_for_viz = pose_landmarks_for_viz
        self.last_hand_landmarks_for_viz = hand_landmarks_for_viz

        # 心拍数の計算
        if is_rppg_stable:
            new_bpm, roi_results = (
                self.estimate_multi_roi_bpm()
            )
            self.last_roi_results = roi_results

        can_update_bpm = (
            new_bpm is not None
            and self.frame_count - self.last_bpm_observation_frame
            >= self.bpm_update_interval_frames
        )
        if can_update_bpm:
            self.last_bpm_observation_frame = self.frame_count
            self.update_bpm_candidate(new_bpm)

        if can_update_bpm and self.pending_bpm_count >= 3:
            # 初回の有効BPMを基準値として保持し、以降は段階的に追従する。
            self.apply_smoothed_bpm()
            current_bpm = self.last_valid_bpm
            self.record_bpm_for_reference(current_bpm)
            self.bpm_delta = self.get_bpm_delta_from_baseline(current_bpm)

        else:
            if new_bpm is None:
                self.pending_bpm = None
                self.pending_bpm_count = 0
            # 大きく動いているときは前回値保持
            current_bpm = self.last_valid_bpm if self.last_valid_bpm is not None else 0.0
            self.bpm_delta = self.get_bpm_delta_from_baseline(current_bpm)

        blink_rate = self.get_average_blink_rate()
        perclos = self.get_perclos()

        # 特徴量をリスト化 (自己接触と身体動作は一定時間の変動性を使う)
        features = [
            round(perclos, 4), round(touch_rate, 2),
            round(body_motion_std, 4), round(head_motion_std, 4),
            round(self.bpm_delta, 1),
            round(posture_deviation, 4), round(posture_deviation_std, 4),
            round(blink_rate, 2),
        ]

        self.frame_count += 1

        return features, (ear, head_tilt, touch_rate, shoulder_tilt, shoulder_y, body_motion_std, current_bpm, posture_deviation, posture_deviation_std, perclos)

    def predict_fatigue(self, features):
        """初期基準との差分から疲労状態を連続値 (0-100%) で推定する。"""
        instant_score = self.motion_baseline.update(features)
        if instant_score is not None:
            if self.fatigue_score is None:
                self.fatigue_score = instant_score
            else:
                self.fatigue_score = (
                    (1.0 - FATIGUE_MEMORY_ALPHA) * self.fatigue_score
                    + FATIGUE_MEMORY_ALPHA * instant_score
                )
            prediction = float(self.fatigue_score)
            if self.motion_baseline.last_detail is not None:
                self.motion_baseline.last_detail["score"] = prediction
                self.motion_baseline.last_detail["raw_score"] = instant_score
                self.last_prediction_detail = self.motion_baseline.last_detail
            return prediction
        return None


REST_RECOMMENDATIONS = {
    "blink_rate": ("瞬目数が少ない", "目を閉じて30秒〜1分静かにしてください。"),
    "blink_ear": ("目の開きが小さい", "顔を洗ってリフレッシュしてください。"),
    "perclos": (
        "閉眼時間の割合が高い",
        "目を閉じて30秒〜1分静かにしてください。",
    ),
    "self_touch_rate": (
        "自己接触動作が多い",
        "立ち上がって1分程度歩いてください。",
    ),
    "body_motion_std": (
        "身体の動きの変動が大きい",
        "姿勢を整え、1〜2分休憩してください。",
    ),
    "posture_deviation": (
        "姿勢の崩れが大きい",
        "首・肩・背中を軽くストレッチし、立ち上がって1分程度歩いてください。",
    ),
    "posture_deviation_std": (
        "姿勢の揺れが大きい",
        "首・肩・背中を軽くストレッチし、立ち上がって1分程度歩いてください。",
    ),
    "shoulder_tilt_offset": (
        "肩の傾きが変化している",
        "首・肩・背中を軽くストレッチしてください。",
    ),
    "head_tilt_offset": (
        "頭の傾きが変化している",
        "首をゆっくり左右に動かし、深呼吸してください。",
    ),
    "bpm_delta": (
        "心拍数の変化",
        "4秒吸って6秒吐く深呼吸をゆっくり行ってください。",
    ),
}


class FatigueWarningPopup:
    """疲労度が高いときに休憩方法を表示する非ブロッキング警告。"""

    def __init__(self):
        self.root = None
        self.window = None
        self.title_label = None
        self.message_label = None

    def update(self, score, detail):
        if score < FATIGUE_ATTENTION_THRESHOLD:
            self.close()
            return

        if self.root is None:
            self.root = tk.Tk()
            self.root.withdraw()
        if self.window is None or not self.window.winfo_exists():
            self.window = tk.Toplevel(self.root)
            self.window.title("疲労警告")
            self.window.attributes("-topmost", True)
            self.window.geometry("430x270")
            self.window.protocol("WM_DELETE_WINDOW", self.close)
            self.title_label = tk.Label(
                self.window,
                font=("Yu Gothic UI", 16, "bold"),
            )
            self.title_label.pack(pady=(18, 8))
            self.message_label = tk.Label(
                self.window,
                justify="left",
                font=("Yu Gothic UI", 11),
                wraplength=390,
            )
            self.message_label.pack(padx=18)

        contributions = detail.get("contributions", []) if detail else []
        top_items = [
            item
            for item in sorted(
                contributions,
                key=lambda item: item.get("contribution", 0.0),
                reverse=True,
            )
            if item.get("contribution", 0.0) > 0.0
        ][:2]
        recommendations = []
        for item in top_items:
            recommendation_title, recommendation = REST_RECOMMENDATIONS.get(
                item.get("name"),
                (
                    "複数の疲労兆候",
                    "1〜2分休憩し、水分補給と軽いストレッチを行ってください。",
                ),
            )
            recommendations.append(
                f"・{recommendation_title}\n  {recommendation}"
            )
        if not recommendations:
            recommendations.append(
                "・複数の疲労兆候\n  1〜2分休憩し、水分補給と軽いストレッチを行ってください。"
            )
        recommendation_text = "\n".join(recommendations)

        if score >= FATIGUE_REST_THRESHOLD:
            title = "休憩をおすすめします"
            message = (
                f"疲労度: {score:.1f}%\n休憩をおすすめします\n"
                f"主な兆候と休憩方法:\n{recommendation_text}"
            )
        elif score >= FATIGUE_WARNING_THRESHOLD:
            title = "警告: 疲労度が高くなっています"
            message = (
                f"疲労度: {score:.1f}%\n警告: 疲労度が高くなっています。\n"
                "無理をせず、疲労の状態に注意してください。\n"
                f"休憩方法の推奨:\n{recommendation_text}"
            )
        else:
            title = "注意: 疲労が蓄積し始めています"
            message = (
                f"疲労度: {score:.1f}%\n注意: 疲労が蓄積し始めています。\n"
                "姿勢や目の疲れに気をつけてください。\n"
                f"休憩方法の推奨:\n{recommendation_text}"
            )
        self.title_label.config(text=title)
        self.message_label.config(
            text=message
        )
        self.window.deiconify()
        self.window.lift()
        self.root.update_idletasks()
        self.root.update()

    def close(self):
        if self.window is not None and self.window.winfo_exists():
            self.window.destroy()
        self.window = None
        self.title_label = None
        self.message_label = None

    def destroy(self):
        self.close()
        if self.root is not None:
            self.root.destroy()
            self.root = None


# ==========================================
# 5. メイン処理
# ==========================================
def main():
    print("" + "="*50)
    print("リアルタイム疲労検出システム (初期基準との差分方式)")
    print("="*50)
    
    detector = FatigueDetector()
    warning_popup = FatigueWarningPopup()

    # カメラの初期化
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ カメラが見つかりません")
        return
    
    # 解像度とフレームレートの設定
    cap.set(cv2.CAP_PROP_FPS, DEFAULT_FPS)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    reported_fps = cap.get(cv2.CAP_PROP_FPS)
    if reported_fps >= 10.0:
        detector.set_sample_fps(reported_fps)
        print(f"心拍サンプリングFPS: {detector.sample_fps:.1f}")
    else:
        print(f"心拍サンプリングFPS: {detector.sample_fps:.1f} (既定値)")
    
    print("✓ カメラ起動成功")
    print("'q' キーで終了、's' キーでスクリーンショット保存...")

    frame_skip = 0
    bpm_history = []
    fatigue_history = []
    last_bpm_graph_second = -1.0
    last_fps_adjust_second = -5.0
    last_fps_tick = time.perf_counter()
    fps_value = 0.0
    fps_window_sum = 0.0
    fps_window_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("フレーム取得失敗")
            break

        current_tick = time.perf_counter()
        dt = current_tick - last_fps_tick
        last_fps_tick = current_tick
        if dt > 0:
            instant_fps = 1.0 / dt
            fps_value = 0.9 * fps_value + 0.1 * instant_fps
            fps_window_sum += instant_fps
            fps_window_count += 1
        
        # 鏡像対応のため左右反転
        frame = cv2.flip(frame, 1)
        
        # 特徴量抽出
        features, feature_values = detector.process_frame(frame)
        detector.last_features = feature_values

        # 有効な心拍数を1秒ごとに記録し、終了時に時間グラフへ渡す
        elapsed_seconds = detector.frame_count / detector.sample_fps

        # 実測FPSが変動した場合は、処理のフレーム間隔を追従させる。
        if elapsed_seconds >= last_fps_adjust_second + 5.0:
            averaged_fps = (
                fps_window_sum / fps_window_count
                if fps_window_count > 0
                else fps_value
            )
            if detector.maybe_update_sample_fps(averaged_fps):
                print(
                    f"\n心拍サンプリングFPSを更新: {detector.sample_fps:.1f} "
                    f"(5秒平均: {averaged_fps:.1f})"
                )
            last_fps_adjust_second = elapsed_seconds
            fps_window_sum = 0.0
            fps_window_count = 0

        if detector.has_valid_bpm and elapsed_seconds >= last_bpm_graph_second + 1.0:
            bpm_history.append((elapsed_seconds, float(feature_values[6])))
            last_bpm_graph_second = elapsed_seconds

        # 検出中の情報をターミナルに表示
        touch_rate = feature_values[2]
        touch_detected = bool(detector.touch_history and detector.touch_history[-1])
        touch_status = "接触中" if touch_detected else "非接触"
        avg_blink_rate = detector.get_average_blink_rate()
        bpm_text = format_bpm_for_display(feature_values[6], detector.has_valid_bpm)
        print(
            f"\rFPS: {fps_value:.1f} | 自己接触: {touch_status} | "
            f"接触率(直近30秒): {touch_rate:5.1f}% | "
            f"瞬き回数: {detector.total_blink_count:3d}回 | "
            f"瞬き率: {avg_blink_rate:5.1f}回/分 | BPM: {bpm_text}",
            end="",
            flush=True,
        )

        # 指定インターバルごとに推論
        frame_skip += 1
        if frame_skip >= detector.prediction_interval_frames:
            roi_results = detector.last_roi_results
            for name in ["nose", "left_cheek", "right_cheek"]:
                result = roi_results.get(
                    name,
                    {
                        "bpm": None,
                        "quality": 0.0,
                        "green_bpm": None,
                    },
                )
                pos_bpm = result.get("bpm")
                green_bpm = result.get("green_bpm")
                monitor_note = ""
                if (
                    pos_bpm is not None
                    and green_bpm is not None
                    and abs(float(pos_bpm) - float(green_bpm)) >= BPM_MONITOR_DIFF_ALERT
                ):
                    monitor_note = " [POS-G差大]"
                print(
                    f"{name}: "
                    f"POS-BPM={pos_bpm}, "
                    f"G-BPM={green_bpm}, "
                    f"Q={result['quality']:.2f}"
                    f"{monitor_note}"
                )

            prediction = detector.predict_fatigue(features)
            if prediction is not None:
                detector.last_prediction = prediction
                warning_popup.update(prediction, detector.last_prediction_detail)
                if detector.last_prediction_detail:
                    instant_score = detector.last_prediction_detail["raw_score"]
                    print(
                        f"raw={instant_score:.1f} "
                        f"fatigue={prediction:.1f}"
                    )
                    print("\n---- contributors ----")

                    for c in sorted(
                        detector.last_prediction_detail["contributions"],
                        key=lambda x: x["contribution"],
                        reverse=True
                    ):
                        print(
                            f"{c['name']:20s}",
                            f"{c['contribution']:6.2f}",
                            f"diff={c['difference']:.4f}"
                        )

            if prediction is not None:
                fatigue_history.append(
                    {
                        "elapsed_seconds": round(elapsed_seconds, 2),
                        "recorded_at": datetime.now().isoformat(timespec="seconds"),
                        "ear": feature_values[0],
                        "head_tilt": feature_values[1],
                        "touch_rate": feature_values[2],
                        "shoulder_tilt": feature_values[3],
                        "shoulder_y": feature_values[4],
                        "body_motion_std": feature_values[5],
                        "bpm": feature_values[6] if detector.has_valid_bpm else None,
                        "posture_deviation": feature_values[7],
                        "posture_deviation_std": feature_values[8],
                        "perclos": feature_values[9],
                        "blink_rate_per_min": detector.get_average_blink_rate(),
                        "fatigue_score": detector.last_prediction,
                    }
                )
            frame_skip = 0

        # --- 疲労度のみ表示 ---
        if detector.last_prediction is not None:
            score = detector.last_prediction
            r = int((score / 100.0) * 255)
            g = int(((100.0 - score) / 100.0) * 255)
            color = (0, g, r)
            cv2.putText(
                frame,
                f"Fatigue: {score:.1f}%",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2,
            )

        # ランドマーク表示は一時停止中。
        # frame = draw_feature_landmarks(
        #     frame,
        #     face_landmarks=detector.last_face_landmarks_for_viz,
        #     pose_landmarks=detector.last_pose_landmarks_for_viz,
        #     hand_landmarks=detector.last_hand_landmarks_for_viz,
        # )
        # ウィンドウに表示
        cv2.imshow("Fatigue Detection System", frame)

        # キー判定
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("システムを終了します...")
            break
        elif key == ord('s'):
            filename = f"fatigue_capture_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            cv2.imwrite(filename, frame)
            print(f"✓ スクリーンショットを保存しました: {filename}")

    cap.release()
    warning_popup.destroy()
    cv2.destroyAllWindows()
    detector.finalize_bpm_reference()
    history_path = save_fatigue_history(fatigue_history)
    print(f"✓ 検出値・疲労度のCSVを保存しました: {history_path}")
    graph_path = save_bpm_graph(bpm_history)
    if graph_path:
        print(f"✓ 心拍数グラフを保存しました: {graph_path}")
    else:
        print(
            "ℹ 有効な心拍数データがありませんでした。"
            "顔を正面に向け、6秒以上できるだけ静止して撮影してください。"
        )
        print(
            "BPM診断: "
            f"有効化={detector.has_valid_bpm}, "
            f"ROI結果数={len(detector.last_roi_results)}, "
            f"履歴長={max((len(history) for history in detector.rgb_histories.values()), default=0)}, "
            f"候補ROI={detector.skin_signal_source}"
        )
    print(
        f"心拍計測状況: 記録点数={len(bpm_history)}, "
        f"最終品質={detector.skin_signal_quality:.3f}, "
        f"使用ROI={detector.skin_signal_source}"
    )
    print("✓ 終了処理が完了しました")

if __name__ == "__main__":
    main()