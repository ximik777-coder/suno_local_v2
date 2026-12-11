# -*- coding: utf-8 -*-
"""Этап 28.13: ASTRA_FOURIER v2.1 — адаптивный порог + стерео-пан по X."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import astra_sonification as astra

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _scene(w=60, h=20):
    """Тёмный космос с двумя звёздами: слева ярко-красная, справа синяя."""
    rgb = np.zeros((h, w, 3), dtype=np.float64)
    rgb[3:7, 5:9] = [1.0, 0.2, 0.1]      # красная звезда в левой трети
    rgb[10:14, 45:49] = [0.1, 0.2, 0.9]  # синяя звезда в правой трети
    return rgb


def test_adaptive_threshold_from_image():
    lum = astra._lum(_scene())
    thr = astra.adaptive_threshold(lum)
    assert 0.10 <= thr <= 0.90
    assert thr > 0.05


def test_adaptive_threshold_percentile_env(monkeypatch):
    lum = astra._lum(_scene())
    base = astra.adaptive_threshold(lum, 70)
    low = astra.adaptive_threshold(lum, 20)
    monkeypatch.setenv("ASTRA_PERCENTILE", "20")
    via_env = astra.adaptive_threshold(lum)
    assert low < base
    assert abs(via_env - low) < 1e-9


def test_manual_threshold_overrides_adaptive():
    rgb = _scene()
    ev = astra.map_pixels_to_music(rgb, 60.0, threshold=0.5)
    ev2 = astra.map_pixels_to_music(rgb, 60.0)
    assert len(ev) == len(ev2) > 0


def test_dark_columns_are_pauses():
    rgb = _scene()
    ev = astra.map_pixels_to_music(rgb, 60.0)
    times = sorted({round(e["time"]) for e in ev})
    assert all(t < 20 or t > 35 for t in times)


def test_stereo_pan_left_right():
    rgb = _scene()
    ev = astra.map_pixels_to_music(rgb, 60.0)
    audio = astra.synthesize_audio(ev, 60.0, stereo=True)
    assert audio.ndim == 2 and audio.shape[1] == 2
    q = len(audio) // 4
    left = audio[:q, 0]
    right = audio[:q, 1]
    assert np.sqrt(np.mean(left ** 2)) > np.sqrt(np.mean(right ** 2))


def test_mono_flag_returns_1d():
    rgb = _scene()
    ev = astra.map_pixels_to_music(rgb, 60.0)
    audio = astra.synthesize_audio(ev, 60.0, stereo=False)
    assert audio.ndim == 1


def test_no_clipping():
    rgb = _scene()
    rgb[0:4, 0:4] = 1.0
    ev = astra.map_pixels_to_music(rgb, 30.0)
    audio = astra.synthesize_audio(ev, 30.0)
    assert np.max(np.abs(audio)) <= 1.0


def test_abc_keeps_v2_fixes(tmp_path):
    rgb = _scene()
    ev = astra.map_pixels_to_music(rgb, 60.0)
    p = tmp_path / "a.abc"
    astra.export_abc(ev, str(p), key="A", bpm=100)
    txt = p.read_text(encoding="utf-8")
    assert "Q:1/4=100" in txt
    assert "L:1/8" in txt and "K:A" in txt
    assert txt.count("[") == txt.count("]")


def test_launcher_has_audiocpp_spec():
    src = open(os.path.join(BASE, "launcher.py"), encoding="utf-8").read()
    assert "def spec_audiocpp()" in src
    assert "8091" in src
    assert "audiocpp-server.exe" in src


def test_studio_lists_audiocpp_engine():
    src = open(os.path.join(BASE, "studio.py"), encoding="utf-8").read()
    assert '"audio.cpp Engine", 8091' in src
    term = src.split("def api_engine_terminate")[1][:1200]
    assert '"audio.cpp Engine"' in term
