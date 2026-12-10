# -*- coding: utf-8 -*-
"""
Этап 28.9 — «Ночь без дёрганья»: интерфейс перерисовывается только по факту
изменений, а не по таймеру впустую.

Fix 1 (P1): SectionTimelineWidget перекрашивался 30 раз в секунду, даже когда
            окно простаивало (пауза, пустой трек) — таймер тупо звал update().
            Теперь таймер срабатывает только когда изменилась видимая картина
            (позиция/скролл/зум/куски/размер); при воспроизведении плавность
            30 FPS сохранена.
Fix 2 (P1): QLabel.setText() с тем же текстом всё равно планирует перерисовку —
            ежесекундный UI-тик заставлял мерцать статус-строку и блок
            оборудования, из-за чего всё окно «дрожало» каждый тик. Теперь
            перерисовка только при реальной смене текста/цвета индикатора.

Тесты — source-contract (PySide6 в песочнице не импортируется).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _read(path):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, path), encoding="utf-8") as f:
        return f.read()


# ------------------------------------------------------------- Fix 1 ----

def test_timeline_timer_uses_dirty_check_not_bare_update():
    src = _read("desktop/widgets_kenny.py")
    assert "_refresh.timeout.connect(self._tick_repaint)" in src, \
        "таймер таймлайна должен вести на гряз-чек _tick_repaint, а не на update() впустую"
    assert "_last_paint_key" in src, "нужен ключ последней отрисовки для сравнения"
    assert "self._last_paint_key = key" in src and "self.update()" in src, \
        "репейнт только при изменившемся ключе"
    # прямое обновление по таймеру не должно остаться
    assert "self._refresh.timeout.connect(self.update)" not in src, \
        "старый путь update() по таймеру должен быть убран"


def test_timeline_keeps_30fps_timer_and_events():
    """Плавность при воспроизведении не должна пострадать: таймер живёт,
    события hide/show остаются (стоп на скрытой вкладке)."""
    src = _read("desktop/widgets_kenny.py")
    assert "self._refresh.start(33)" in src
    assert "def hideEvent" in src and "def showEvent" in src


# ------------------------------------------------------------- Fix 2 ----

def test_status_labels_repaint_only_on_change():
    src = _read("desktop/suno_app.py")
    assert "def _set_if_changed" in src, "нужен guarded setText"
    for lab in ("self.stat", "self.hw", "self.job_lab"):
        assert f"self._set_if_changed({lab}," in src, \
            f"{lab} должен обновляться через _set_if_changed"
    # в ежесекундном refresh() статус-лейбл не должен обновляться впустую
    # (разовый busy-setText в run_bg легитимен)
    refresh_body = src.split("def refresh")[1].split("def sysload")[0]
    assert "self.stat.setText(" not in refresh_body, \
        "refresh() не должен перерисовывать статус каждый тик"


def test_engine_dot_changes_style_only_on_color_change():
    src = _read("desktop/suno_app.py")
    assert "self._dot_green" in src, "индикатор должен помнить свой цвет"
    # ровно 4 setStyleSheet: стартовый в __init__ + 3 смены состояния
    # (зелёный/жёлтый/красный), каждая - только при реальной смене цвета
    assert src.count("self.dot.setStyleSheet") == 4, \
        "setStyleSheet индикатора только при смене состояния"
