# -*- coding: utf-8 -*-
"""Синтетическая сейсмическая демонстрация."""

from __future__ import annotations

import numpy as np

from lab_6.src.seismic import (add_noise, decimate_traces, fx_interpolate,
                               linear_interpolate, median_denoise, rmse,
                               run_demo, snr_db, synthetic_section)


def test_section_shape_and_range():
    section = synthetic_section(n_traces=32, n_samples=128)
    assert section.shape == (128, 32)
    assert np.max(np.abs(section)) <= 1.0 + 1e-9
    assert np.isfinite(section).all()


def test_section_is_deterministic():
    first = synthetic_section(seed=11)
    second = synthetic_section(seed=11)
    assert np.array_equal(first, second)
    assert not np.array_equal(first, synthetic_section(seed=12))


def test_noise_reduces_snr():
    clean = synthetic_section()
    noisy = add_noise(clean, snr_db=6.0)
    assert snr_db(clean, noisy) < 10.0
    assert snr_db(clean, clean) > 90.0


def test_median_filter_improves_snr():
    clean = synthetic_section()
    noisy = add_noise(clean, snr_db=6.0)
    denoised = median_denoise(noisy, kernel=5)
    assert snr_db(clean, denoised) > snr_db(clean, noisy)


def test_decimation_mask():
    data = np.ones((20, 16))
    gappy, mask = decimate_traces(data, every=4)
    assert (~mask).sum() == 4
    assert np.all(gappy[:, ~mask] == 0.0)


def test_linear_interpolation_reduces_error():
    clean = synthetic_section()
    gappy, mask = decimate_traces(clean, every=4)
    restored = linear_interpolate(gappy, mask)
    assert rmse(clean, restored, ~mask) < rmse(clean, gappy, ~mask)


def test_fx_interpolation_reduces_error():
    clean = synthetic_section()
    gappy, mask = decimate_traces(clean, every=4)
    restored = fx_interpolate(gappy, mask)
    assert np.isfinite(restored).all()
    assert rmse(clean, restored, ~mask) < rmse(clean, gappy, ~mask)


def test_demo_result_fields():
    result = run_demo()
    payload = result.as_dict()
    assert payload["shape"] == [256, 64]
    assert payload["snr_out"] > payload["snr_in"]
    assert payload["method_best"] in {"linear", "fx", "median"}
    assert "SNR" in result.to_text()
    assert "f-x" in result.to_text()
