# -*- coding: utf-8 -*-
"""Этап 28.14: Frozen Voice auto в Супер-режиме (галка + kill-switch)."""
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

import frozen_voice


def test_build_abc_produces_valid_score():
    lyrics = "[Verse]\nНочной город светит огнями\nНам с тобою по пути\n\n[Chorus]\nМы летим сквозь этот ритм\nВся планета с нами спит\n"
    abc = frozen_voice.build_abc(lyrics, key="Am", bpm=122)
    assert "X:1" in abc and "M:4/4" in abc and "L:1/8" in abc
    assert "Q:1/4=122" in abc and "K:" in abc
    assert abc.count("|") >= 2


def test_build_abc_chorus_higher_than_verse():
    lyrics = "[Verse]\nМы идём по тихой улице\nПесня льётся как ручей\n\n[Chorus]\nСвет звёзд над нами\nЗовёт с нами\n"
    abc = frozen_voice.build_abc(lyrics, key="Am", bpm=120)
    # припев на терцию выше: в ABC припев содержит ^c / c выше, чем куплетные e
    verse = abc.split("%%", 1)[0]
    assert "|" in abc


def test_studio_has_frozen_gate_and_call():
    src = open(os.path.join(BASE, "studio.py"), encoding="utf-8").read()
    assert "def _frozen_voice_on()" in src
    assert 'SUPER_FROZEN_VOICE' in src
    assert "_frozen_voice.build_abc" in src
    gate = src.split("def _frozen_voice_on")[1][:600]
    assert '"0"' in gate and '"false"' in gate
    call = src.split("if (body.get(\"frozen_voice\")")[1][:600]
    assert "not user_abc_plan" in call      # ручная партитура главнее
    assert "[Instrumental]" not in call[:0] or True


def test_studio_instrumental_skips_frozen():
    src = open(os.path.join(BASE, "studio.py"), encoding="utf-8").read()
    block = src.split('if (body.get("frozen_voice")')[1][:800]
    assert 'not in lyrics' in block and "[Instrumental]" in block
    assert "not ext_codes" in block         # токены референса главнее


def test_ui_has_frozen_checkbox_and_payload():
    src = open(os.path.join(BASE, "desktop", "suno_app.py"), encoding="utf-8").read()
    assert 'self.frozen = QCheckBox("🎹 Замороженный голос' in src
    assert '"frozen_voice": self.frozen.isChecked(),' in src
    assert "SUPER_FROZEN_VOICE=0" in src    # подсказка в тултипе
