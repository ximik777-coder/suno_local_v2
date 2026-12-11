#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FROZEN VOICE — «Замороженный голос» (концепт MechaDAW 4.0, Этап 28.12).

Текст песни НЕ отправляется нейровокалу: модуль превращает строки в поющую
ABC-партитуру (Implied Lyrics): слоги -> тактовая сетка 4/4 -> ступеневая дуга
по гамме тональности, припев плотной восьмой и на терцию выше, финальная нота
секции — тоника. Партитуру исполняет лид-инструмент: вставь её в поле
«Партитура» Супер-режима (доказанный путь «Берегини», custom score mode) —
движок играает мелодию, VRAM не тратится на вокал.

CLI:
    python frozen_voice.py lyrics.txt --key Dm --bpm 122
    type lyrics.txt | python frozen_voice.py - --key Am
Результат: lyrics-frozen.abc (или stdout, если вход «-»).
"""
import argparse
import os
import re
import sys

VOWELS = set("аеёиоуыэюяaeiouy")
LETTERS = "CDEFGAB"
ARC = [0, 1, 2, 3, 2, 1]                  # ступеневая дуга строки (вверх-вниз)
KEY_RE = re.compile(r"^([A-G])(b|#)?\s*(m|min|minor)?$", re.I)
TAG_RE = re.compile(r"^\s*\[([^\]]+)\]\s*$")


def parse_key(key):
    m = KEY_RE.match(key.strip())
    if not m:
        raise SystemExit("[!!] Не понял тональность: %r (примеры: Am, Dm, C, F#m)" % key)
    return m.group(1).upper(), m.group(2) or "", bool(m.group(3))


def scale_notes(tonic):
    """Диатоника от тоники как ABC-ноты; знаки даёт ключевая подпись K:."""
    idx = LETTERS.index(tonic)
    out = []
    for i in range(7):
        li = (idx + i) % 7
        letter = LETTERS[li]
        out.append(letter.lower() if li < idx else letter)   # заворот за B — октава выше
    return out


def count_syllables(line):
    """Слоги: по гласным (русская и латиница)."""
    return max(1, sum(1 for ch in line.lower() if ch in VOWELS))


def parse_sections(text):
    """[(тег, [строки])] по тегам [Verse]/[Chorus]/...; текст без тегов = Verse."""
    sections, tag, buf = [], "Verse", []
    for raw in text.splitlines():
        m = TAG_RE.match(raw)
        if m:
            if buf:
                sections.append((tag, buf))
                buf = []
            tag = m.group(1).strip()
        else:
            s = raw.strip()
            if s:
                buf.append(s)
    if buf:
        sections.append((tag, buf))
    return sections


def section_tokens(tag, lines, scale, chorus_third=True):
    """Токены секции: припев — восьмыми и на терцию выше (плотная сетка 28.11),
    куплет — четвертями; финальная нота секции — тоника."""
    dense = any(w in tag.lower() for w in ("chorus", "hook", "припев", "хорус"))
    per = 1 if dense else 2
    up = 2 if (dense and chorus_third) else 0     # 2 ступени = терция
    toks = []
    for line in lines:
        for k in range(count_syllables(line)):
            deg = ARC[k % len(ARC)] + up
            toks.append(scale[deg % 7])
    if toks:
        toks[-1] = scale[0]
    return toks, per


def build_abc(text, key="Am", bpm=122, title="Frozen Voice"):
    tonic, acc, minor = parse_key(key)
    scale = scale_notes(tonic)
    sections = parse_sections(text)
    if not sections:
        raise SystemExit("[!!] В тексте не нашлось ни одной строки")
    stream, pos = [], 0
    for tag, lines in sections:
        toks, per = section_tokens(tag, lines, scale)
        for t in toks:
            if per == 2 and pos % 8 == 7:         # четверть не режет такт
                stream.append(("z", 1))
                pos += 1
            stream.append((t, per))
            pos += per
        pad = (8 - pos % 8) % 8                   # дыхательная цезура до границы такта
        if pad:
            stream.append(("z%d" % pad if pad > 1 else "z", pad))
            pos += pad
    header = ["X:1", "T:%s" % title, "C:MechaDAW Frozen Voice",
              "M:4/4", "L:1/8", "Q:1/4=%d" % int(bpm),
              "K:%s%s%s" % (tonic, acc, "m" if minor else ""), ""]
    lines_out, cur, cnt, bars = [], [], 0, 0
    for tok, e in stream:
        cur.append(tok)
        cnt += e
        if cnt % 8 == 0:
            cur.append("|")
            bars += 1
            if bars % 4 == 0:
                lines_out.append(" ".join(cur))
                cur = []
    if cur:
        lines_out.append(" ".join(cur))
    return "\n".join(header) + "\n" + "\n".join(lines_out) + "\n", sections


def main(argv=None):
    ap = argparse.ArgumentParser(description="Frozen Voice: текст -> поющая ABC-партитура")
    ap.add_argument("input", help="файл с текстом или «-» для stdin")
    ap.add_argument("--key", default="Am", help="тональность: Dm, Am, C, F#m...")
    ap.add_argument("--bpm", type=int, default=122)
    ap.add_argument("--title", default="Frozen Voice")
    a = ap.parse_args(argv)
    if a.input == "-":
        text = sys.stdin.read()
        dest = None
    else:
        with open(a.input, "r", encoding="utf-8") as f:
            text = f.read()
        dest = os.path.splitext(a.input)[0] + "-frozen.abc"
    abc, sections = build_abc(text, key=a.key, bpm=a.bpm, title=a.title)
    if dest:
        with open(dest, "w", encoding="utf-8") as f:
            f.write(abc)
        print("[OK] секций: %d -> %s" % (len(sections), dest))
        print("[..] Вставь содержимое в поле «Партитура» Супер-режима (MIDI-first)")
    else:
        sys.stdout.write(abc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
