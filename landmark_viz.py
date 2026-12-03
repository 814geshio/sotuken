import cv2
import numpy as np


def _to_pixel_point(landmark, width, height):
    """Normalized landmark を画像座標へ変換する。"""
    if landmark is None:
        return None

    try:
        x = getattr(landmark, "x", 0.0)
        y = getattr(landmark, "y", 0.0)
    except Exception:
        return None

    return (int(x * width), int(y * height))


def draw_feature_landmarks(frame, face_landmarks=None, pose_landmarks=None, hand_landmarks=None):
    """実際の疲労・rPPG計算に使うランドマークだけを可視化する。"""
    frame_draw = frame.copy()
    if frame_draw.ndim != 3:
        raise ValueError("frame must be a BGR image array")

    height, width = frame_draw.shape[:2]

    def draw_point(pt, color, radius=5):
        if pt is None:
            return
        cv2.circle(frame_draw, pt, radius, color, -1)
        cv2.circle(frame_draw, pt, radius + 1, (0, 0, 0), 1)

    # 顔のランドマーク描画
    if face_landmarks is not None and hasattr(face_landmarks, "__len__") and len(face_landmarks) > 0:
        try:
            # 接触判定では顔ランドマーク全点を対象にしているため、薄く全点を表示する。
            for landmark in face_landmarks:
                pt = _to_pixel_point(landmark, width, height)
                if pt is not None:
                    draw_point(pt, (80, 80, 80), radius=2)

            # EARの目インデックス
            ear_indices = [33, 160, 158, 133, 153, 144]
            for idx in ear_indices:
                if idx < len(face_landmarks):
                    pt = _to_pixel_point(face_landmarks[idx], width, height)
                    if pt is not None:
                        draw_point(pt, (0, 255, 255), radius=5)

            # 実際にrPPGへ渡している鼻・左右頬ROI。
            skin_rois = {
                "nose": ([1, 2, 4, 5, 6, 168, 197], (255, 0, 255)),
                "left_cheek": (
                    [36, 50, 101, 118, 117, 123, 147, 187, 205, 142],
                    (0, 255, 0),
                ),
                "right_cheek": (
                    [266, 280, 330, 347, 346, 352, 376, 411, 425, 371],
                    (0, 255, 0),
                ),
            }
            for indices, color in skin_rois.values():
                points = [
                    _to_pixel_point(face_landmarks[idx], width, height)
                    for idx in indices
                    if idx < len(face_landmarks)
                ]
                points = [point for point in points if point is not None]
                if len(points) >= 3:
                    polygon = np.array(points, dtype=np.int32).reshape((-1, 1, 2))
                    cv2.polylines(
                        frame_draw,
                        [polygon],
                        isClosed=True,
                        color=color,
                        thickness=2,
                    )
                    for point in points:
                        draw_point(point, color, radius=5)
        except Exception as e:
            print(f"[DEBUG] 顔ランドマーク描画エラー: {e}")

    # 姿勢のランドマーク描画
    if pose_landmarks is not None and hasattr(pose_landmarks, "__len__") and len(pose_landmarks) > 12:
        try:
            # 姿勢では肩（姿勢・接触）と手首（接触）だけを使う。
            indices = {
                'l_sh': 11, 'r_sh': 12,
                'l_wr': 15, 'r_wr': 16,
                'nose': 0, 'l_ear': 7, 'r_ear': 8,
            }
            pts = {}
            for name, idx in indices.items():
                if idx < len(pose_landmarks):
                    p = _to_pixel_point(pose_landmarks[idx], width, height)
                    pts[name] = p
                    if p is not None:
                        color = (
                            (0, 200, 0) if 'sh' in name
                            else (255, 200, 0) if 'wr' in name
                            else (180, 0, 180)
                        )
                        draw_point(p, color, radius=6)

            # connect shoulders
            if pts.get('l_sh') and pts.get('r_sh'):
                cv2.line(frame_draw, pts['l_sh'], pts['r_sh'], (0, 255, 0), 3)
        except Exception as e:
            print(f"[DEBUG] 姿勢ランドマーク描画エラー: {e}")

    # 手のランドマーク描画
    if hand_landmarks is not None:
        try:
            if isinstance(hand_landmarks, (list, tuple)):
                for hand in hand_landmarks:
                    if hand is not None and hasattr(hand, "__len__") and len(hand) > 0:
                        hand_points = [
                            _to_pixel_point(landmark, width, height)
                            for landmark in hand
                        ]

                        connections = (
                            (0, 1), (1, 2), (2, 3), (3, 4),
                            (0, 5), (5, 6), (6, 7), (7, 8),
                            (0, 9), (9, 10), (10, 11), (11, 12),
                            (0, 13), (13, 14), (14, 15), (15, 16),
                            (0, 17), (17, 18), (18, 19), (19, 20),
                        )
                        for start, end in connections:
                            if start < len(hand_points) and end < len(hand_points):
                                start_point = hand_points[start]
                                end_point = hand_points[end]
                                if start_point is not None and end_point is not None:
                                    cv2.line(frame_draw, start_point, end_point, (255, 180, 0), 2)

                        for point in hand_points:
                            draw_point(point, (255, 255, 0), radius=4)
        except Exception as e:
            print(f"[DEBUG] 手ランドマーク描画エラー: {e}")

    return frame_draw
