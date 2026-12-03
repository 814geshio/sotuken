"""Analyze a recorded video with the existing fatigue detector."""

import argparse
import csv
import math
import os
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog

import cv2
import numpy as np

from fatigue_config import FPS
from fatigue_history_csv import FIELDNAMES


def choose_video_file():
    root = tk.Tk()
    root.withdraw()
    try:
        return filedialog.askopenfilename(
            title="疲労度を解析する動画を選択",
            filetypes=[
                ("1202.mp4"),
                ("すべてのファイル", "*.*"),
            ],
        )
    finally:
        root.destroy()


def analyze_video(video_path, output_path, show_preview=False):
    video_path = Path(video_path).expanduser().resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"動画ファイルが見つかりません: {video_path}")

    output_path = Path(output_path).expanduser().resolve()
    if output_path == video_path:
        raise ValueError("CSV出力先に動画ファイル自体は指定できません")

    # The existing detector loads MediaPipe model assets by relative path.
    project_dir = Path(__file__).resolve().parent
    os.chdir(project_dir)

    from look_hirou_v2 import (
        FatigueDetector,
        face_detector,
        hand_detector,
        pose_detector,
    )

    class RecordedVideoFatigueDetector(FatigueDetector):
        def get_average_blink_rate(self):
            if not self.blink_rate_history:
                return 0.0
            return float(np.mean(self.blink_rate_history) * 60.0)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"動画を開けませんでした: {video_path}")

    detector = RecordedVideoFatigueDetector()
    source_fps = capture.get(cv2.CAP_PROP_FPS)
    sample_fps = (
        float(source_fps)
        if math.isfinite(source_fps) and source_fps >= 10.0
        else float(FPS)
    )
    detector.set_sample_fps(sample_fps)
    prediction_interval = detector.prediction_interval_frames
    frame_skip = 0
    analyzed_frames = 0
    elapsed_seconds = 0.0
    analysis_rows = []
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        while True:
            success, frame = capture.read()
            if not success:
                break

            frame = cv2.flip(frame, 1)
            features, values = detector.process_frame(frame)
            analyzed_frames += 1
            frame_skip += 1
            elapsed_seconds = analyzed_frames / sample_fps
            prediction = None

            if frame_skip >= prediction_interval:
                prediction = detector.predict_fatigue(features)
                frame_skip = 0
                bpm_text = (
                    f"{values[6]:5.1f}"
                    if detector.has_valid_bpm
                    else "   --"
                )
                fatigue_text = (
                    f"{prediction:.1f}"
                    if prediction is not None
                    else "基準測定中"
                )
                analysis_rows.append({
                    "elapsed_seconds": round(elapsed_seconds, 2),
                    "recorded_at": datetime.now().isoformat(timespec="seconds"),
                    "ear": values[0],
                    "head_tilt": values[1],
                    "touch_rate": values[2],
                    "shoulder_tilt": values[3],
                    "shoulder_y": values[4],
                    "body_motion_std": values[5],
                    "bpm": values[6] if detector.has_valid_bpm else None,
                    "posture_deviation": values[7],
                    "posture_deviation_std": values[8],
                    "perclos": values[9],
                    "blink_rate_per_min": detector.get_average_blink_rate(),
                    "fatigue_score": prediction,
                })
                print(
                    f"\r経過: {elapsed_seconds:6.1f}秒 | "
                    f"BPM: {bpm_text} | 疲労度: {fatigue_text}",
                    end="",
                    flush=True,
                )

            if show_preview:
                preview = frame.copy()
                bpm_label = (
                    f"BPM: {values[6]:.1f}"
                    if detector.has_valid_bpm
                    else "BPM: --"
                )
                fatigue_label = (
                    f"Fatigue: {prediction:.1f}"
                    if prediction is not None
                    else "Fatigue: calibrating"
                )
                cv2.putText(
                    preview,
                    f"{elapsed_seconds:.1f}s  {bpm_label}  {fatigue_label}",
                    (16, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
                cv2.imshow("Recorded video fatigue analysis", preview)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        with output_path.open("w", newline="", encoding="utf-8-sig") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=FIELDNAMES)
            writer.writeheader()
            writer.writerows(analysis_rows)

        print()
        if not detector.motion_baseline.is_ready:
            print("基準データが完成していません。約60秒以上の動画が必要です。")
        print(f"解析フレーム数: {analyzed_frames}")
        print(f"動画FPSとして使用: {sample_fps:.2f}")
        print(f"CSV出力: {output_path}")
    finally:
        capture.release()
        if show_preview:
            cv2.destroyAllWindows()
        face_detector.close()
        pose_detector.close()
        hand_detector.close()


def main():
    parser = argparse.ArgumentParser(
        description="録画済み動画からBPM・疲労度を解析してCSVに保存します。"
    )
    parser.add_argument(
        "video",
        nargs="?",
        help="入力動画のパス（省略すると選択ダイアログを表示）",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="出力CSVのパス（省略時は動画と同じフォルダに作成）",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="解析中の動画プレビューを表示（qで終了）",
    )
    args = parser.parse_args()

    video_path = args.video or choose_video_file()
    if not video_path:
        print("動画が選択されませんでした。")
        return

    resolved_video_path = Path(video_path).expanduser().resolve()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    default_output = resolved_video_path.with_name(
        f"{resolved_video_path.stem}_fatigue_{timestamp}.csv"
    )
    analyze_video(
        resolved_video_path,
        args.output or default_output,
        show_preview=args.show,
    )


if __name__ == "__main__":
    main()
