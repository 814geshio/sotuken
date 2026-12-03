import numpy as np
from scipy.signal import butter, find_peaks, filtfilt, welch


BPM_LOW_HZ = 0.7
BPM_HIGH_HZ = 3.0


def bandpass_bpm_signal(signal, fps, low_hz=BPM_LOW_HZ, high_hz=BPM_HIGH_HZ):
    """POS信号から心拍帯域以外の成分を除去する。"""
    signal = np.asarray(signal, dtype=np.float32).reshape(-1)
    fps = float(fps)
    if signal.size < 6 or not np.all(np.isfinite(signal)) or not np.isfinite(fps) or fps <= 0.0:
        return None

    nyquist = fps / 2.0
    if low_hz <= 0.0 or high_hz >= nyquist or low_hz >= high_hz:
        return None

    b, a = butter(
        3,
        [low_hz / nyquist, high_hz / nyquist],
        btype="bandpass",
    )
    try:
        return filtfilt(b, a, signal)
    except ValueError:
        return None


def _bandpass_signal(signal, fps, low_hz=BPM_LOW_HZ, high_hz=BPM_HIGH_HZ):
    return bandpass_bpm_signal(signal, fps, low_hz, high_hz)


def _normalize_roi_rgb(rgb_array):
    if (
        rgb_array.ndim != 2
        or rgb_array.shape[1] != 3
        or not np.all(np.isfinite(rgb_array))
    ):
        return None
    rgb_sum = np.sum(rgb_array, axis=1, keepdims=True)
    if np.any(rgb_sum < 1e-6):
        return None
    return rgb_array / rgb_sum


def _prepare_pos_signal(rgb_buffer):
    """RGB履歴からPOS法の正規化信号を作成する。"""
    rgb_array = np.asarray(list(rgb_buffer), dtype=np.float32)
    mean_rgb = np.mean(rgb_array, axis=0)
    if np.any(mean_rgb < 1e-6):
        return None

    # 各ROIの色をRGB合計で正規化し、明るさ変化の影響を抑える。
    normalized_frame_rgb = _normalize_roi_rgb(rgb_array)
    if normalized_frame_rgb is None:
        return None

    # 接近時の急な色比変化は、心拍ではなくROIの見え方の変化である。
    # これを含む窓は誤った周期を作るため、候補として使わない。
    chunk_size = max(1, int(round(len(rgb_array) / 12.0)))
    chunk_means = np.array([
        np.mean(normalized_frame_rgb[start:start + chunk_size], axis=0)
        for start in range(0, len(rgb_array), chunk_size)
    ])
    if len(chunk_means) >= 2:
        # RGB合計正規化は従来の平均値正規化より値が1/3になるため補正する。
        chunk_changes = 3.0 * np.linalg.norm(
            np.diff(chunk_means, axis=0),
            axis=1,
        )
        if float(np.max(chunk_changes)) > 0.35:
            return None

    norm_rgb = normalized_frame_rgb / np.mean(normalized_frame_rgb, axis=0)
    x = norm_rgb[:, 1] - norm_rgb[:, 2]
    y = norm_rgb[:, 1] + norm_rgb[:, 2] - 2.0 * norm_rgb[:, 0]
    alpha = np.std(x) / (np.std(y) + 1e-6)
    signal = x + alpha * y
    signal -= np.mean(signal)
    signal_std = np.std(signal)
    if signal_std < 1e-6:
        return None

    signal /= signal_std
    time_axis = np.arange(len(signal), dtype=np.float32)
    signal -= np.polyval(np.polyfit(time_axis, signal, 1), time_axis)
    return signal


def _estimate_autocorrelation_bpm(signal, fps, min_bpm, max_bpm):
    """自己相関から周期を推定する。"""
    centered = signal - np.mean(signal)
    correlation = np.correlate(centered, centered, mode="full")
    correlation = correlation[len(centered) - 1:]
    min_lag = max(1, int(np.floor(fps * 60.0 / max_bpm)))
    max_lag = min(len(correlation) - 1, int(np.ceil(fps * 60.0 / min_bpm)))
    if max_lag <= min_lag:
        return None, 0.0

    search = correlation[min_lag:max_lag + 1]
    lag = min_lag + int(np.argmax(search))
    if correlation[0] <= 1e-6:
        return None, 0.0
    confidence = float(correlation[lag] / correlation[0])
    return float(fps * 60.0 / lag), confidence


def estimate_green_bpm_from_rgb_history(
    rgb_history,
    fps,
    min_bpm=50.0,
    max_bpm=150.0,
):
    """ROIのRGB履歴からGチャンネル単独のBPMを推定する（監視用）。"""
    rgb_array = np.asarray(list(rgb_history), dtype=np.float32)
    if rgb_array.size == 0 or rgb_array.shape[0] < int(fps * 6):
        return None
    green_signal = rgb_array[:, 1]
    return estimate_bpm_fft(
        green_signal,
        fps,
        min_bpm=min_bpm,
        max_bpm=max_bpm,
    )


def estimate_bpm_fft(signal_values, fps, min_bpm=45.0, max_bpm=180.0):
    signal_values = np.asarray(signal_values, dtype=np.float32)
    if signal_values.size < fps * 3:
        return None

    signal_values = _bandpass_signal(signal_values, fps)
    if signal_values is None:
        return None

    signal_values = signal_values - np.mean(signal_values)
    std = np.std(signal_values)
    if std < 1e-6:
        return None
    signal_values = signal_values / (std + 1e-6)

    freqs = np.fft.rfftfreq(len(signal_values), d=1.0 / fps)
    fft_mag = np.abs(np.fft.rfft(signal_values))
    valid_idx = np.where((freqs >= min_bpm / 60.0) & (freqs <= max_bpm / 60.0))[0]
    if len(valid_idx) == 0:
        return None

    peak_idx = valid_idx[np.argmax(fft_mag[valid_idx])]
    return float(np.clip(freqs[peak_idx] * 60.0, min_bpm, max_bpm))


def pos_bpm(
    rgb_buffer,
    fps,
    min_bpm=50.0,
    max_bpm=150.0,
    low_hz=BPM_LOW_HZ,
    high_hz=BPM_HIGH_HZ,
):
    """FFTと自己相関が合意したPOS信号のBPMを返す。"""
    try:
        if len(rgb_buffer) < int(fps * 10):
            return None, 0.0

        signal = _prepare_pos_signal(rgb_buffer)
        if signal is None:
            return None, 0.0

        signal = _bandpass_signal(signal, fps, low_hz, high_hz)
        if signal is None:
            return None, 0.0

        # 複数区間のスペクトルを平均し、一時的な色変化やノイズの
        # 単発ピークを抑える。nfftは表示上のBPM刻みを細かくするために使う。
        nperseg = min(len(signal), max(1, int(round(fps * 8.0))))
        noverlap = nperseg // 2
        nfft = max(nperseg * 4, 1)
        freqs, spectrum = welch(
            signal,
            fs=fps,
            window="hann",
            nperseg=nperseg,
            noverlap=noverlap,
            nfft=nfft,
            detrend="linear",
            scaling="density",
        )
        valid = (freqs >= min_bpm / 60.0) & (freqs <= max_bpm / 60.0)
        if not np.any(valid):
            return None, 0.0

        valid_freqs = freqs[valid]
        valid_power = spectrum[valid]
        peak_index = int(np.argmax(valid_power))
        peak_power = float(valid_power[peak_index])
        fft_bpm = float(valid_freqs[peak_index] * 60.0)

        # rPPGでは2倍高調波が主ピークになることがあり、
        # そのまま採用すると心拍を過大推定しやすい。
        harmonic_corrected_bpm = fft_bpm
        half_freq = valid_freqs[peak_index] * 0.5
        if half_freq >= (min_bpm / 60.0):
            half_index = int(np.argmin(np.abs(valid_freqs - half_freq)))
            half_power = float(valid_power[half_index])
            # 半分周波数帯のパワーが十分にある場合は基音を優先する。
            if half_power >= peak_power * 0.70:
                harmonic_corrected_bpm = float(valid_freqs[half_index] * 60.0)

        total_power = float(np.sum(valid_power))
        left = max(0, peak_index - 2)
        right = min(len(valid_power), peak_index + 3)
        peak_band_power = float(np.sum(valid_power[left:right]))
        background = np.delete(valid_power, np.arange(left, right))
        background_level = float(np.median(background)) if background.size else 0.0
        prominence = peak_power / (background_level + 1e-6)
        concentration = peak_band_power / (total_power + 1e-6)
        autocorr_bpm, autocorr_quality = _estimate_autocorrelation_bpm(
            signal, fps, min_bpm, max_bpm
        )
        if autocorr_bpm is not None:
            bpm = (harmonic_corrected_bpm + autocorr_bpm) / 2.0
            quality = 1.0
            quality *= min(1.0, prominence / 5.0)
            quality *= min(1.0, concentration / 0.12)
            quality *= min(1.0, max(autocorr_quality, 0.0) / 0.25)
            agreement = max(
                0.0,
                1.0 - abs(harmonic_corrected_bpm - autocorr_bpm) / 30.0,
            )
            quality *= agreement
        else:
            # Welchのピークは測定可能な候補であるため、自己相関だけが
            # 取得できない場合も低品質でPOS-BPMを返す。
            bpm = harmonic_corrected_bpm
            quality = 0.15
            quality *= min(1.0, prominence / 5.0)
            quality *= min(1.0, concentration / 0.12)
        quality = float(np.clip(quality, 0.0, 1.0))
        return float(bpm), quality
    except Exception as e:
        print(f"rPPG error: {e}")
        return None, 0.0


def estimate_multi_roi_bpm(
    rgb_histories,
    fps,
    low_hz=BPM_LOW_HZ,
    high_hz=BPM_HIGH_HZ,
):
    """有効な複数ROIのBPMを品質重みなしで中央値統合する。"""
    results = {}
    for region_name, history in rgb_histories.items():
        bpm, quality = pos_bpm(history, fps, low_hz=low_hz, high_hz=high_hz)
        green_bpm = estimate_green_bpm_from_rgb_history(history, fps)
        result = {
            "bpm": bpm,
            "quality": quality,
            "green_bpm": green_bpm,
        }
        if bpm is not None or green_bpm is not None:
            results[region_name] = result

    if not results:
        return None, {}

    valid_results = {
        name: result
        for name, result in results.items()
        if result["bpm"] is not None
    }
    if not valid_results:
        return None, results

    bpms = np.array([result["bpm"] for result in valid_results.values()], dtype=float)
    # 品質は有効性判定にのみ使い、品質値で重み付けしない。
    final_bpm = float(np.median(bpms))
    return float(final_bpm), results


def format_bpm_for_display(bpm, has_valid_bpm=True):
    """有効なBPMを画面表示用文字列に変換する。未取得時はNoneを返す。"""
    if not has_valid_bpm or bpm is None:
        return "None"
    try:
        bpm_value = float(bpm)
    except (TypeError, ValueError):
        return "None"
    if not np.isfinite(bpm_value) or bpm_value <= 0.0:
        return "None"
    return f"{bpm_value:.0f}"
