import os
import urllib.request

FPS = 22
WINDOW_SIZE = FPS * 12
PROCESS_INTERVAL = int(FPS * 1)

MODELS = {
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "pose_landmarker.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task",
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
}


def ensure_model_files():
    for filename, url in MODELS.items():
        if not os.path.exists(filename):
            print(f"モデルファイルをダウンロード中: {filename}...")
            urllib.request.urlretrieve(url, filename)
            print(f"✓ {filename} ダウンロード完了")


def get_fatigue_level(score):
    """疲労度スコアを5段階評価に変換"""
    if score < 20:
        return "[*****]  normal (0-20%)"
    elif score < 40:
        return "[****.]  small (20-40%)"
    elif score < 60:
        return "[***..]  medium (40-60%)"
    elif score < 80:
        return "[**...]  high (60-80%)"
    return "[*....]  very_high (80-100%)"
