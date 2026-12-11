#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ASTRA_FOURIER v2 — сонификация снимков космоса (Хаббл / Джеймс Уэбб / Роман).

Этап 28.12 студии Suno Local Studio. Чистый numpy + soundfile (+ Pillow только
на чтение картинок): без scipy/librosa/torch — дисциплина проекта.

Оси маппинга (концепт MechaDAW 4.0):
  X (время)  — колонка пикселей = момент трека;
  Y (высота) — верхние пиксели = высокие ноты (пифагорейский строй);
  яркость    — амплитуда (чёрный космос = тишина);
  цвет       — тембр: красный = струнные, зелёный = флейта, синий = «стекло».

CLI:
    python astra_sonification.py nasa.jpg --duration 120 --key A --bpm 100
Результат: <имя>-astra.wav (32-bit Float), <имя>-astra.abc, <имя>-structure.txt.
"""
import argparse
import os
import sys

import numpy as np
import soundfile as sf

try:
    from PIL import Image
except ImportError:
    Image = None

# Пифагорейский строй: октава 2:1, квинта 3:2, кварта 4:3 («2500 лет звука», эп. I)
PYTH_RATIOS = [1.0, 9 / 8, 81 / 64, 4 / 3, 3 / 2, 27 / 16, 243 / 128, 2.0]
NOTE_NAMES = ["A", "B", "^c", "d", "e", "^f", "^g", "a"]   # A3..A4, округ баритона
BASE_FREQ = 220.0                                          # A3

SR = 44100            # Найквист-Шеннон: 44100 > 2 x 20 кГц
NOTE_LEN_S = 4.0      # нота тянется 4 секунды (хвост реверба допевает за неё)


def _lum(rgb):
    """Яркость пикселя (Rec.709): чёрный космос = тишина."""
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def load_image(path, width=300, height=100):
    if Image is None:
        raise SystemExit("[!!] Не установлен Pillow: pip install Pillow")
    img = Image.open(path).convert("RGB").resize((int(width), int(height)))
    return np.asarray(img, dtype=np.float64) / 255.0


def map_pixels_to_music(rgb, duration, threshold=0.55, base_freq=BASE_FREQ):
    """Монофонический маппинг: самая яркая точка колонки = нота.

    Фикс v2: клэмп ноты ВНУТРИ ветки яркости — в v1 строка стояла вне if,
    тёмная колонка до первой яркой роняла движок (NameError), а после яркой
    нота «залипала» из прошлой колонки.
    """
    h, w = rgb.shape[:2]
    t_col = duration / float(w)
    lum = _lum(rgb)
    events = []
    for x in range(w):
        col = lum[:, x]
        idx = int(np.argmax(col))
        b = float(col[idx])
        if b < threshold:
            continue                       # тёмная колонка = пауза
        y_up = (h - 1 - idx) / max(1, h - 1)
        ni = min(7, max(0, int(y_up * 7)))
        r, g, bl = rgb[idx, x]
        timbre = "strings" if (r >= g and r >= bl) else ("glass" if bl >= g else "flute")
        events.append({
            "time": x * t_col,
            "freq": base_freq * PYTH_RATIOS[ni],
            "amp": b,
            "timbre": timbre,
            "note": NOTE_NAMES[ni],
        })
    return events


def _timbre_wave(freq, t, timbre):
    """Аддитивный синтез Фурье: цвет -> состав гармоник (закон Ома: уху важны амплитуды)."""
    ph = 2.0 * np.pi * freq * t
    if timbre == "strings":                # виолончель/гитара: 6 гармоник, спад 1/k
        k = np.arange(1, 7)
        w = np.sum(np.sin(k[None, :] * ph[:, None]) / k[None, :], axis=1)
        return w / 1.87
    if timbre == "glass":                  # «стеклянный» синтовый: нечётные гармоники
        return (np.sin(ph) + 0.35 * np.sin(3 * ph) + 0.12 * np.sin(5 * ph)) / 1.47
    return (np.sin(ph) + 0.15 * np.sin(2 * ph)) / 1.15   # флейта: почти чистый


def _vacuum_reverb(audio, sr, tail_s=2.8, decay=3.0, wet=0.45):
    """Свёрточный «реверб вакуума»: импульс = затухающий шум, свёртка через FFT
    (Фурье, 1822; чистый numpy — без scipy)."""
    rng = np.random.default_rng(2500)
    n = int(tail_s * sr)
    t = np.arange(n) / sr
    ir = rng.standard_normal(n) * np.exp(-decay * t)
    ir[0] = 0.0
    ir /= np.sqrt(np.sum(ir ** 2)) + 1e-12
    total = len(audio) + n - 1
    nfft = 1 << (total - 1).bit_length()
    spec = np.fft.rfft(audio, nfft) * np.fft.rfft(ir, nfft)
    out = np.fft.irfft(spec, nfft)[:total]
    dry = np.zeros(total)
    dry[:len(audio)] = audio
    return (1.0 - wet) * dry + wet * out


def synthesize_audio(events, duration, sr=SR, note_len=NOTE_LEN_S):
    """Плавный аддитивный синтез + реверб + нормализация (без клиппинга)."""
    total = int(sr * duration)
    buf = np.zeros(total + int(sr * 6.0))          # запас под хвост
    for ev in events:
        s = int(ev["time"] * sr)
        n = int(note_len * sr)
        if s + n >= len(buf):
            break
        t = np.arange(n) / sr
        env = np.sin(np.pi * t / note_len) ** 2    # мягкая атака/спад, без щелчков
        buf[s:s + n] += _timbre_wave(ev["freq"], t, ev["timbre"]) * env * (ev["amp"] * 0.3)
    audio = _vacuum_reverb(buf[:int(sr * (duration + 5.0))], sr)
    peak = float(np.max(np.abs(audio)))
    if peak > 0:
        audio = audio / peak * 0.95
    return audio


def export_abc(events, path, key="A", bpm=100):
    """Корректный ABC: L:1/8, такты ровно по 8 восьмых, без висячих скобок.

    Фикс v2: в v1 в конец файла писался лишний ']' без '[', нота имела длину
    12 восьмых (полтора такта 4/4) и стирался маркер октавы.
    """
    eighth_s = 30.0 / max(1, bpm)                  # длительность восьмой, сек
    toks = []
    pos = 0
    last_end = 0.0
    for ev in events:
        gap = max(0, int(round((ev["time"] - last_end) / eighth_s)))
        toks.extend(["z"] * gap)
        pos = (pos + gap) % 8
        dur = max(1, min(4, 8 - pos))              # нота не переходит через такт
        toks.append(ev["note"] if dur == 1 else "%s%d" % (ev["note"], dur))
        pos += dur
        last_end = ev["time"] + dur * eighth_s
        if pos >= 8:
            toks.append("|")
            pos = 0
    if pos:
        toks.extend(["z"] * (8 - pos))
        toks.append("|")
    body, bars, line = [], 0, []
    for tok in toks:
        line.append(tok)
        if tok == "|":
            bars += 1
            if bars % 4 == 0:
                body.append(" ".join(line))
                line = []
    if line:
        body.append(" ".join(line))
    with open(path, "w", encoding="utf-8") as f:
        f.write("X:1\nT:Astra Sonification\nM:4/4\nL:1/8\nQ:1/4=%d\nK:%s\n\n%s\n"
                % (int(bpm), key, "\n".join(body)))
    with open(os.path.splitext(path)[0] + "-structure.txt", "w", encoding="utf-8") as f:
        f.write("[Intro]\n[Instrumental]\n\n[Chorus]\n\n[Outro]\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description="ASTRA_FOURIER v2: снимок космоса -> WAV + ABC")
    ap.add_argument("image", help="JPG/PNG снимка (Хаббл, Джеймс Уэбб, Роман)")
    ap.add_argument("--duration", type=float, default=120.0, help="длительность, сек")
    ap.add_argument("--width", type=int, default=300, help="колонок дискретизации")
    ap.add_argument("--key", default="A", help="тональность ABC, напр. A, Dm, F#m")
    ap.add_argument("--bpm", type=int, default=100)
    ap.add_argument("--threshold", type=float, default=0.55, help="порог яркости звезды")
    ap.add_argument("--out", default=None, help="имя итогового WAV")
    a = ap.parse_args(argv)
    stem = os.path.splitext(os.path.basename(a.image))[0]
    wav_path = a.out or (stem + "-astra.wav")
    abc_path = stem + "-astra.abc"
    rgb = load_image(a.image, width=a.width)
    events = map_pixels_to_music(rgb, a.duration, threshold=a.threshold)
    print("[Astra] ярких нот найдено: %d" % len(events))
    if not events:
        print("[!!] Ярких точек нет — снизь порог: --threshold 0.4")
        return 1
    audio = synthesize_audio(events, a.duration)
    sf.write(wav_path, audio, SR, subtype="FLOAT")
    export_abc(events, abc_path, key=a.key, bpm=a.bpm)
    print("[OK] WAV 32-bit Float: %s" % wav_path)
    print("[OK] ABC: %s -> вставь в поле «Партитура» Супер-режима" % abc_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
