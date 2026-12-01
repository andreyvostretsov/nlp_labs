# -*- coding: utf-8 -*-
"""Синтетическая сейсмическая модель и демонстрационные алгоритмы.

Модуль даёт ассистенту «руки»: он строит двумерный разрез с гиперболическими
отражениями, добавляет случайный шум, прореживает трассы и применяет простые
классические методы — медианную фильтрацию, линейную интерполяцию и f-x
предсказание. Это не производственный обрабатывающий комплекс, а
детерминированная демонстрация, на которой видно, как меняются SNR и RMSE.

Все функции чистые и воспроизводимые: при одном и том же ``seed`` результат
совпадает до последнего знака.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from scipy.ndimage import median_filter

__all__ = [
    "ricker_wavelet",
    "synthetic_section",
    "add_noise",
    "decimate_traces",
    "median_denoise",
    "linear_interpolate",
    "fx_interpolate",
    "snr_db",
    "rmse",
    "run_demo",
    "DemoResult",
]


def ricker_wavelet(length: int = 41, frequency: float = 25.0, dt: float = 0.002) -> np.ndarray:
    """Вейвлет Рикера с нормировкой на единичную амплитуду."""
    length = int(length) | 1
    half = length // 2
    times = (np.arange(-half, half + 1) * dt).astype(np.float64)
    argument = (np.pi * frequency * times) ** 2
    wavelet = (1.0 - 2.0 * argument) * np.exp(-argument)
    peak = np.max(np.abs(wavelet))
    return wavelet / peak if peak > 0 else wavelet


def synthetic_section(
    n_traces: int = 64,
    n_samples: int = 256,
    n_events: int = 5,
    dt: float = 0.002,
    seed: int = 42,
) -> np.ndarray:
    """Построить разрез ``(n_samples, n_traces)`` с гиперболическими отражениями.

    Каждое событие задаётся временем на нулевом удалении и скоростью; годограф
    гиперболический, амплитуда плавно меняется вдоль профиля. События
    сворачиваются с вейвлетом Рикера, затем весь разрез нормируется по
    максимуму.
    """
    n_traces = int(n_traces)
    n_samples = int(n_samples)
    if n_traces <= 0 or n_samples <= 0:
        raise ValueError("размеры разреза должны быть положительными")
    rng = np.random.default_rng(int(seed))
    section = np.zeros((n_samples, n_traces), dtype=np.float64)
    offsets = np.linspace(0.0, 1.0, n_traces)
    wavelet = ricker_wavelet(length=41, frequency=24.0, dt=dt)
    half = len(wavelet) // 2

    for event in range(max(1, int(n_events))):
        base_time = 0.08 + 0.12 * event + 0.02 * rng.random()
        velocity = 1400.0 + 700.0 * event + 150.0 * rng.random()
        amplitude = (1.0 - 0.08 * event) * (0.8 + 0.4 * rng.random())
        for trace in range(n_traces):
            offset = offsets[trace] * 900.0
            arrival = base_time + (offset**2) / (velocity**2) * 0.02
            center = int(round(arrival / dt))
            if center - half < 0 or center + half + 1 > n_samples:
                continue
            gain = amplitude * (0.85 + 0.3 * np.sin(np.pi * offsets[trace]))
            section[center - half : center + half + 1, trace] += gain * wavelet

    current_peak = float(np.max(np.abs(section)))
    section += 0.02 * rng.standard_normal(section.shape) * (current_peak or 1.0)
    peak = float(np.max(np.abs(section)))
    return section / peak if peak > 0 else section


def add_noise(clean: np.ndarray, snr_db: float = 6.0, seed: int = 42) -> np.ndarray:
    """Добавить гауссов шум заданного отношения сигнал-шум."""
    clean = np.asarray(clean, dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    signal_power = float(np.mean(clean**2))
    noise_power = signal_power / (10.0 ** (float(snr_db) / 10.0))
    noise = rng.standard_normal(clean.shape) * np.sqrt(max(noise_power, 1e-12))
    return clean + noise


def decimate_traces(data: np.ndarray, every: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    """Убрать каждую ``every``-ю трассу; вернуть ``(разрез с пропусками, маска)``."""
    data = np.asarray(data, dtype=np.float64)
    every = max(2, int(every))
    mask = np.ones(data.shape[1], dtype=bool)
    mask[every - 1 :: every] = False
    gappy = data.copy()
    gappy[:, ~mask] = 0.0
    return gappy, mask


def median_denoise(noisy: np.ndarray, kernel: int = 5) -> np.ndarray:
    """Медианный фильтр по окну ``kernel × kernel`` (подавляет выбросы и шум)."""
    noisy = np.asarray(noisy, dtype=np.float64)
    kernel = max(1, int(kernel))
    if kernel == 1:
        return noisy.copy()
    return median_filter(noisy, size=(kernel, kernel), mode="nearest")


def linear_interpolate(gappy: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Линейная интерполяция пропущенных трасс по известным соседям."""
    gappy = np.asarray(gappy, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    restored = gappy.copy()
    known = np.flatnonzero(mask)
    if known.size < 2:
        return restored
    for row in range(restored.shape[0]):
        restored[row, ~mask] = np.interp(
            np.flatnonzero(~mask), known, restored[row, known]
        )
    return restored


def fx_interpolate(gappy: np.ndarray, mask: np.ndarray, order: int = 4,
                   ridge: float = 1e-3) -> np.ndarray:
    """f-x предсказание: авторегрессия вдоль трасс на каждой частоте.

    Для каждой частоты оценивается комплексный AR-фильтр по полностью известным
    окнам, после чего пропущенные трассы предсказываются слева направо. Если
    известных окон мало, частота остаётся без изменений и заполняется линейно.
    """
    gappy = np.asarray(gappy, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    order = max(1, int(order))
    n_samples, n_traces = gappy.shape
    fallback = linear_interpolate(gappy, mask)
    if n_traces <= 2 or mask.sum() <= 2:
        return fallback
    # Длина самого длинного непрерывного участка известных трасс ограничивает
    # порядок AR-фильтра: окно оценки должно целиком лежать внутри участка.
    longest_run, current_run = 0, 0
    for known in mask:
        current_run = current_run + 1 if known else 0
        longest_run = max(longest_run, current_run)
    if longest_run < 2:
        return fallback
    order = min(order, longest_run - 1)

    spectrum = np.fft.rfft(gappy, axis=0)
    restored = spectrum.copy()
    for frequency in range(spectrum.shape[0]):
        column = spectrum[frequency, :].copy()
        rows, targets = [], []
        for index in range(order, n_traces):
            window = np.arange(index - order, index + 1)
            if mask[window].all():
                rows.append(column[index - order : index])
                targets.append(column[index])
        if len(rows) < 2:
            continue
        design = np.asarray(rows)
        target = np.asarray(targets)
        gram = design.conj().T @ design + ridge * np.eye(order)
        coefficients = np.linalg.solve(gram, design.conj().T @ target)
        available = mask.copy()
        scale = float(np.max(np.abs(column[mask]))) if mask.any() else 1.0
        for index in range(order, n_traces):
            if mask[index]:
                continue
            if not available[index - order : index].all():
                continue
            predicted = np.dot(coefficients, column[index - order : index])
            if not np.isfinite(predicted) or abs(predicted) > 20.0 * max(scale, 1e-9):
                continue
            column[index] = predicted
            available[index] = True
        restored[frequency, :] = column

    prediction = np.fft.irfft(restored, n=n_samples, axis=0)
    result = gappy.copy()
    result[:, ~mask] = prediction[:, ~mask]
    bad = ~np.isfinite(result)
    if bad.any():
        result[bad] = fallback[bad]
    return result


def snr_db(reference: np.ndarray, estimate: np.ndarray) -> float:
    """Отношение сигнал-шум оценки относительно эталона, дБ."""
    reference = np.asarray(reference, dtype=np.float64)
    estimate = np.asarray(estimate, dtype=np.float64)
    noise_power = float(np.sum((reference - estimate) ** 2))
    signal_power = float(np.sum(reference**2))
    if noise_power <= 1e-12:
        return 99.0
    return float(10.0 * np.log10(max(signal_power, 1e-12) / noise_power))


def rmse(reference: np.ndarray, estimate: np.ndarray, mask: np.ndarray = None) -> float:
    """Среднеквадратичная ошибка (при маске — только в её области)."""
    difference = np.asarray(reference, dtype=np.float64) - np.asarray(estimate, dtype=np.float64)
    if mask is not None:
        difference = difference[:, np.asarray(mask, dtype=bool)]
    if difference.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(difference**2)))


@dataclass
class DemoResult:
    """Результат синтетической демонстрации."""

    shape: Tuple[int, int]
    gap_fraction: float
    snr_in: float
    snr_out: float
    rmse_median: float
    rmse_linear: float
    rmse_fx: float
    method_best: str

    def as_dict(self) -> Dict[str, object]:
        return {
            "shape": list(self.shape),
            "gap_fraction": round(self.gap_fraction, 3),
            "snr_in": round(self.snr_in, 2),
            "snr_out": round(self.snr_out, 2),
            "rmse_median": round(self.rmse_median, 4),
            "rmse_linear": round(self.rmse_linear, 4),
            "rmse_fx": round(self.rmse_fx, 4),
            "method_best": self.method_best,
        }

    def to_text(self) -> str:
        """Таблица фактов для ответа ассистента (без шаблонных предложений)."""
        names = {"linear": "линейная интерполяция", "fx": "f-x предсказание", "median": "медианное сглаживание"}
        return (
            f"Разрез {self.shape[0]}×{self.shape[1]}, пропущено {self.gap_fraction * 100:.0f}% трасс.\n"
            f"SNR до обработки: {self.snr_in:.2f} дБ, после медианного фильтра: {self.snr_out:.2f} дБ.\n"
            f"RMSE в области пропуска: линейная {self.rmse_linear:.4f}, "
            f"f-x {self.rmse_fx:.4f}, медианное сглаживание {self.rmse_median:.4f}.\n"
            f"Лучший метод интерполяции в этом запуске: {names.get(self.method_best, self.method_best)}."
        )


def run_demo(seed: int = 42, gap_every: int = 4, noise_snr: float = 6.0) -> DemoResult:
    """Полный синтетический эксперимент: шум, пропуски, восстановление, метрики."""
    clean = synthetic_section(seed=seed)
    noisy = add_noise(clean, snr_db=noise_snr, seed=seed)
    denoised = median_denoise(noisy, kernel=5)

    gappy, mask = decimate_traces(clean, every=gap_every)
    linear = linear_interpolate(gappy, mask)
    fx = fx_interpolate(gappy, mask)
    median = median_denoise(gappy, kernel=5)

    scores = {
        "linear": rmse(clean, linear, mask=~mask),
        "fx": rmse(clean, fx, mask=~mask),
        "median": rmse(clean, median, mask=~mask),
    }
    best = min(scores, key=scores.get)
    return DemoResult(
        shape=clean.shape,
        gap_fraction=float((~mask).mean()),
        snr_in=snr_db(clean, noisy),
        snr_out=snr_db(clean, denoised),
        rmse_median=scores["median"],
        rmse_linear=scores["linear"],
        rmse_fx=scores["fx"],
        method_best=best,
    )
