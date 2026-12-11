#!/usr/bin/env python3
"""Suno Local Studio - native PySide6 desktop app (Stage 6).

Full replacement of the browser UI: create panel, queue, library,
track info with QC + Constructor, system monitor and audio player.
Talks to the FastAPI backend (studio.py) through desktop/bridge.py.

Run:  python desktop/suno_app.py   (backend must be up, e.g. via launcher)
Requires:  pip install PySide6
"""

import concurrent.futures as cf
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bridge import StudioClient, StudioError, StudioPoller, job_progress  # noqa: E402
from theme import QSS, ACCENT  # noqa: E402
from widgets import (GpuDashboard, MixerPanel, SpectrumView,
                     TrackDelegate, EQCurve)  # noqa: E402
from widgets_kenny import SectionTimelineWidget  # noqa: E402
from planner import parse_bpm, section_duration  # noqa: E402
from PySide6.QtCore import Qt, QEvent, QObject, QSettings, QTimer, QUrl  # noqa: E402
from PySide6.QtGui import QColor, QFont, QKeySequence, QShortcut  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication, QCheckBox, QComboBox, QDialog, QFileDialog, QGridLayout,
    QGroupBox, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar,
    QPushButton, QSlider, QSplitter, QTabWidget, QVBoxLayout, QWidget)

try:
    from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
    HAVE_PLAYER = True
except Exception:
    HAVE_PLAYER = False



class ConstructorPanel(QWidget):
    """Chunk reorder/drop/play panel (same as web Constructor)."""

    def __init__(self, app):
        super().__init__()
        self.app = app
        self.track = None
        self.order = []
        self.drop = set()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.title = QLabel("🎛 Конструктор")
        self.title.setObjectName("head")
        self.title.setStyleSheet("color:#8b78c6;")
        lay.addWidget(self.title)
        self.list = QListWidget()
        lay.addWidget(self.list)
        row = QHBoxLayout()
        for text, cb in (("▲", self.up), ("▼", self.down), ("▷", self.play),
                         ("✕", self.drop_chunk), ("↩", self.restore)):
            b = QPushButton(text)
            b.setFixedWidth(38)
            b.clicked.connect(cb)
            row.addWidget(b)
        lay.addLayout(row)
        build = QPushButton("🎛 Пересобрать трек")
        build.clicked.connect(self.rebuild)
        lay.addWidget(build)
        hint = QLabel("▲▼ порядок • ▷ слушать • ✕ исключить • ↩ вернуть\nСтарая версия остаётся в output")
        hint.setObjectName("muted")
        lay.addWidget(hint)

    def load(self, track):
        self.track = track
        self.drop = set()
        self.order = sorted(int(c["chunk"]) for c in (track.get("chunks") or []) if c.get("chunk") is not None)
        self.setVisible(bool(self.order))
        self.redraw()

    def redraw(self):
        self.list.clear()
        chunks = {int(c["chunk"]): c for c in ((self.track or {}).get("chunks") or []) if c.get("chunk") is not None}
        for i, n in enumerate(self.order):
            tag = chunks.get(n, {}).get("tag", f"Кусок {n}")
            if n in self.drop:
                tag += "  (исключён)"
            it = QListWidgetItem(f"{i + 1}. {tag}")
            if n in self.drop:
                it.setForeground(Qt.gray)
            self.list.addItem(it)
        ver = (self.track or {}).get("version")
        self.title.setText("🎛 Конструктор" + (f" — версия v{ver}" if ver else ""))

    def _sel(self):
        r = self.list.currentRow()
        return r if 0 <= r < len(self.order) else -1

    def up(self):
        r = self._sel()
        if r > 0:
            self.order[r - 1], self.order[r] = self.order[r], self.order[r - 1]
            self.list.setCurrentRow(r - 1)
            self.redraw()

    def down(self):
        r = self._sel()
        if 0 <= r < len(self.order) - 1:
            self.order[r + 1], self.order[r] = self.order[r], self.order[r + 1]
            self.list.setCurrentRow(r + 1)
            self.redraw()

    def play(self):
        r = self._sel()
        if r < 0 or not self.track:
            return
        n = self.order[r]
        for c in (self.track.get("chunks") or []):
            if c.get("chunk") is not None and int(c["chunk"]) == n:
                self.app.play_url(c.get("url", ""))
                return

    def drop_chunk(self):
        r = self._sel()
        if r < 0:
            return
        n = self.order[r]
        if n in self.drop:
            self.drop.discard(n)
        else:
            if len(self.drop) + 1 >= len(self.order):
                QMessageBox.information(self, "Конструктор", "Нельзя исключить все куски!")
                return
            self.drop.add(n)
        self.redraw()

    def restore(self):
        if self.track:
            self.load(self.track)

    def rebuild(self):
        if not self.track:
            return

        def _done(r):
            QMessageBox.information(self, "Конструктор",
                                    f"Готово: версия v{r.get('version')} собрана ({r.get('duration')}s)")
            self.app.refresh()

        self.app.run_bg(lambda: self.app.client.rebuild(self.track["id"], self.order, self.drop),
                        on_done=_done,
                        on_error=lambda e: QMessageBox.warning(self, "Конструктор", str(e)),
                        busy="Конструктор: пересборка трека...", btn=self.apply_btn)


class CreatePanel(QWidget):
    def __init__(self, app):
        super().__init__()
        self.app = app
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)

        g1 = QGroupBox("Песня")
        f = QGridLayout(g1)
        self.title = QLineEdit()
        self.title.setPlaceholderText("Название трека")
        self.style = QLineEdit()
        self.style.setPlaceholderText("Коротко: поёт девушка, киберпанк-рок")
        self.lyrics = QPlainTextEdit()
        self.lyrics.setPlaceholderText("Текст песни, куплеты разделяй пустой строкой")
        self.lyrics.setFixedHeight(110)
        self.abc = QPlainTextEdit()
        self.abc.setPlaceholderText("ABC-партитура (необязательно): X:1, M:4/4, Q:1/4=128...")
        self.abc.setToolTip("Если партитура короче текста — студия сама разложит её секции повторами до нужной длины")
        self.abc.setFixedHeight(60)
        f.setColumnStretch(0, 0)
        f.setColumnStretch(1, 1)
        f.addWidget(QLabel("Название"), 0, 0)
        f.addWidget(self.title, 0, 1)
        f.addWidget(QLabel("Стиль"), 1, 0)
        f.addWidget(self.style, 1, 1)
        f.addWidget(QLabel("Текст"), 2, 0, Qt.AlignTop)
        f.addWidget(self.lyrics, 2, 1)
        row = QHBoxLayout()
        ai = QPushButton("AI-текст")
        clr = QPushButton("Очистить")
        ai.clicked.connect(self.ai_lyrics)
        clr.clicked.connect(self.lyrics.clear)
        row.addWidget(ai)
        row.addWidget(clr)
        row.addStretch(1)
        f.addLayout(row, 3, 1)
        f.addWidget(QLabel("🎼 Партитура"), 4, 0, Qt.AlignTop)
        f.addWidget(self.abc, 4, 1)
        lay.addWidget(g1)

        g2 = QGroupBox("Режимы")
        v = QVBoxLayout(g2)
        self.inst = QCheckBox("Instrumental")
        self.smart = QCheckBox("Smart Producer (Авто-сек + Анти-стык)")
        self.smart.setChecked(True)
        self.super_ = QCheckBox("🏆 Супер-режим (минус → вокал → склейка)")
        self.super_.setStyleSheet("color:#f59e0b;")
        self.hybrid = QCheckBox("🧿 Гибрид (минус от ACE-Step)")
        self.hybrid.setStyleSheet("color:#eab308;")
        self.frozen = QCheckBox("🎹 Замороженный голос (текст поёт инструмент)")
        self.frozen.setToolTip("Frozen Voice: студия сама строит поющую ABC из текста и отдаёт её "
                               "лид-инструменту (проверенный путь «Берегини»). Работает в Супер-режиме; "
                               "kill-switch: SUPER_FROZEN_VOICE=0")
        for w in (self.inst, self.smart, self.super_, self.hybrid, self.frozen):
            v.addWidget(w)
        lay.addWidget(g2)
        self._hybrid_updating = False
        self._hybrid_touched = False
        self._hybrid_auto = False
        self.hybrid.toggled.connect(self._on_hybrid_toggled)
        self.super_.toggled.connect(self._auto_hybrid)
        self.lyrics.textChanged.connect(self._auto_hybrid)
        self.style.textChanged.connect(self._auto_hybrid)
        self.abc.textChanged.connect(self._auto_hybrid)

        g3 = QGroupBox("Золотая нить (Эталон студии)")
        gr = QGridLayout(g3)

        self.golden_badge = QLabel("🧵 48 шагов · 1 цельный трек · WAV 32-bit Float")
        self.golden_badge.setStyleSheet(
            "background:#1c1917; border:1px solid #f59e0b; border-radius:8px; "
            "padding:8px 10px; color:#fbbf24; font-weight:700;"
        )
        gr.addWidget(self.golden_badge, 0, 0, 1, 2)

        self.seed = QLineEdit()
        self.seed.setPlaceholderText("пусто = случайный")
        gr.addWidget(QLabel("Seed"), 1, 0)
        gr.addWidget(self.seed, 1, 1)
        gr.setColumnStretch(1, 1)
        lay.addWidget(g3)

        self.create = QPushButton("Create")
        self.create.setObjectName("primary")
        self.create.clicked.connect(self.app.submit)
        lay.addWidget(self.create)
        lay.addStretch(1)

    def _est_song_seconds(self):
        lyrics = self.lyrics.toPlainText()
        if not lyrics.strip():
            return 0.0
        bpm = parse_bpm(self.style.text(), self.abc.toPlainText())
        sections, tag, cur = [], None, []
        for ln in lyrics.splitlines():
            st = ln.strip()
            if st.startswith("[") and st.endswith("]") and len(st) > 2:
                if any(c.strip() for c in cur):
                    sections.append((tag or "Verse", "\n".join(cur).strip()))
                tag, cur = st[1:-1], []
            else:
                cur.append(ln)
        if any(c.strip() for c in cur):
            sections.append((tag or "Verse", "\n".join(cur).strip()))
        if not sections:
            sections = [("Verse", lyrics.strip())]
        try:
            return float(sum(section_duration(t, x, bpm) for t, x in sections))
        except Exception:
            return 0.0

    def _on_hybrid_toggled(self, on):
        if self._hybrid_updating:
            return
        self._hybrid_touched = True
        self._hybrid_auto = on

    def _auto_hybrid(self, *args):
        if self._hybrid_touched or not self.super_.isChecked():
            return
        want = self._est_song_seconds() > 180.0
        self._hybrid_updating = True
        try:
            if want and not self.hybrid.isChecked():
                self.hybrid.setChecked(True)
                self.hybrid.setToolTip("Длинная песня (>3 мин): единый минус ACE-Step "
                                       "даёт цельную гармонию — Гибрид включён автоматически")
            elif not want and self.hybrid.isChecked():
                self.hybrid.setChecked(False)
                self.hybrid.setToolTip("")
            self._hybrid_auto = self.hybrid.isChecked()
        finally:
            self._hybrid_updating = False

    def payload(self):
        return {
            "title": self.title.text().strip() or "Без названия",
            "style": self.style.text().strip(),
            "lyrics": self.lyrics.toPlainText(),
            "abc": self.abc.toPlainText().strip(),
            "seed": self.seed.text().strip(),
            "instrumental": self.inst.isChecked(),
            "auto_duration": self.smart.isChecked(),
            "super_mode": self.super_.isChecked(),
            "ace_minus": self.hybrid.isChecked(),
            "frozen_voice": self.frozen.isChecked(),
            "duration": 270,
            # Золотая нить: эталон студии зафиксирован
            "batch_size": "1",
            "output_format": "wav32",
            "steps": "48",
            "source_tokens": "",
            "semantic_tokens": "",
        }

    def ai_lyrics(self):
        topic, ok = QInputDialog.getText(self, "AI-текст (Ollama)", "Опиши тему песни:")
        if not ok or not topic:
            return

        def _done(d):
            if d.get("lyrics"):
                self.lyrics.setPlainText(d["lyrics"])
            else:
                QMessageBox.warning(self, "AI", d.get("error", "Ollama не ответила"))

        self.app.run_bg(lambda: self.app.client.ai_lyrics(topic, self.style.text()),
                        on_done=_done,
                        on_error=lambda e: QMessageBox.warning(self, "AI", str(e)),
                        busy="AI-текст: ждём Ollama (до 30 с)...")


class RepairDialog(QDialog):
    """Audio Repair Engine: scan for clicks / clipping / dropouts, fix by button."""

    TYPES = {"click": "щелчок", "clip": "клиппинг", "dropout": "провал"}

    def __init__(self, app, track):
        super().__init__(app)
        self.app = app
        self.track = track
        self.issues = []
        self.setWindowTitle(f"🩺 Диагностика аудио — {track.get('title', '')}")
        self.resize(560, 460)
        lay = QVBoxLayout(self)
        self.info = QLabel("Сканирую финал и куски…")
        self.info.setObjectName("muted")
        lay.addWidget(self.info)
        self.listw = QListWidget()
        lay.addWidget(self.listw, 1)
        self.hint = QLabel("Починка щелчков создаёт новую версию финала (старая остаётся).")
        self.hint.setObjectName("muted")
        lay.addWidget(self.hint)
        row = QHBoxLayout()
        self.fix_btn = QPushButton("🩹 Починить щелчки")
        self.fix_btn.setObjectName("primary")
        self.fix_btn.clicked.connect(self.fix)
        self.fix_btn.setEnabled(False)
        close = QPushButton("Закрыть")
        close.clicked.connect(self.reject)
        row.addWidget(self.fix_btn)
        row.addWidget(close)
        lay.addLayout(row)
        self._load()

    def _load(self):
        self.listw.clear()
        try:
            d = self.app.client.repair_scan(self.track["id"])
            self.issues = d.get("issues") or []
        except Exception as e:
            self.info.setText(f"Ошибка сканирования: {e}")
            return
        for it in self.issues:
            mm, ss = divmod(int(it["t"]), 60)
            typ = self.TYPES.get(it["type"], it["type"])
            item = QListWidgetItem(f"{mm}:{ss:02d} — {typ} (увер. {it.get('conf', 0):.0%}) [{it.get('where', '?')}]")
            item.setData(Qt.UserRole, it)
            color = {"click": "#f97316", "clip": "#ef4444", "dropout": "#eab308"}.get(it["type"], "#c8c8d0")
            item.setForeground(QColor(color))
            self.listw.addItem(item)
        n = len(self.issues)
        self.info.setText(f"Найдено дефектов: {n}" if n else "Дефектов не найдено — звук чистый ✅")
        clicks = [it["t"] for it in self.issues if it["type"] == "click" and it.get("where") == "final"]
        self.fix_btn.setEnabled(bool(clicks))
        if n and not clicks:
            self.hint.setText("Щелчков в финале нет; клиппинг/провалы чинятся repaint'ом куска (двойной клик в QC).")

    def fix(self):
        clicks = sorted({it["t"] for it in self.issues
                         if it["type"] == "click" and it.get("where") == "final"})
        if not clicks:
            return
        def _fix_done(r):
            self.app.msg("Диагностика", f"Починено щелчков: {r.get('fixed')} — версия v{r.get('version')}.")
            self._load()

        self.app.run_bg(lambda: self.app.client.repair_apply(self.track["id"], clicks),
                        on_done=_fix_done,
                        on_error=lambda e: QMessageBox.warning(self, "Диагностика", str(e)),
                        busy="Диагностика: ремонт щелчков...", btn=self.fix_btn)


class ScoreDialog(QDialog):
    """ABC score editor (YuE2-Studio style): read, fix notes, save, re-run."""

    def __init__(self, app, track):
        super().__init__(app)
        self.app = app
        self.track = track
        self.setWindowTitle(f"🎼 Партитура — {track.get('title', '')}")
        self.resize(640, 560)
        lay = QVBoxLayout(self)
        self.edit = QPlainTextEdit()
        self.edit.setPlaceholderText("X:1\nM:4/4\nQ:1/4=128\nK:Am\n...")
        lay.addWidget(self.edit, 1)
        self.hint = QLabel("")
        self.hint.setObjectName("muted")
        lay.addWidget(self.hint)
        row = QHBoxLayout()
        save = QPushButton("💾 Сохранить")
        save.setObjectName("primary")
        save.clicked.connect(self.save)
        close = QPushButton("Закрыть")
        close.clicked.connect(self.reject)
        row.addWidget(save)
        row.addWidget(close)
        lay.addLayout(row)
        try:
            d = app.client.score_get(track["id"])
            self.edit.setPlainText(d.get("abc", ""))
            self.hint.setText(f"источник: {d.get('source', '?')} — правь ноты/слова и сохраняй, потом перегенерируй трек")
        except Exception as e:
            self.hint.setText(f"не удалось загрузить партитуру: {e}")

    def save(self):
        abc = self.edit.toPlainText().strip()
        if not abc:
            QMessageBox.warning(self, "Партитура", "Пустая партитура — сохранять нечего.")
            return
        try:
            self.app.client.score_save(self.track["id"], abc)
        except Exception as e:
            QMessageBox.warning(self, "Партитура", f"Ошибка сохранения: {e}")
            return
        QMessageBox.information(self, "Партитура",
                                "Партитура сохранена в output. Запусти новый прогон с этим треком — движок споёт по исправленным нотам.")
        self.accept()


class ABDialog(QDialog):
    """Repaint A/B bench: compare old chunk vs repainted, accept or reject."""

    def __init__(self, app, track):
        super().__init__(app)
        self.app = app
        self.track = track
        self.cands = []
        self.setWindowTitle("🔁 A/B верстак — " + track.get("title", ""))
        self.resize(620, 420)
        lay = QVBoxLayout(self)
        self.info = QLabel("Ищу кандидатов после repaint…")
        self.info.setObjectName("muted")
        lay.addWidget(self.info)
        self.listw = QListWidget()
        lay.addWidget(self.listw, 1)
        prow = QHBoxLayout()
        self.old_btn = QPushButton("▷ Старый кусок")
        self.old_btn.setObjectName("ghost")
        self.new_btn = QPushButton("▷ Новый кусок")
        self.new_btn.setObjectName("ghost")
        self.old_btn.clicked.connect(self.play_old)
        self.new_btn.clicked.connect(self.play_new)
        prow.addWidget(self.old_btn)
        prow.addWidget(self.new_btn)
        lay.addLayout(prow)
        self.hint = QLabel("«Принять» заменяет кусок в треке и пересобирает финал; старый кусок сохраняется в -ab-bak.wav.")
        self.hint.setObjectName("muted")
        self.hint.setWordWrap(True)
        lay.addWidget(self.hint)
        row = QHBoxLayout()
        self.acc_btn = QPushButton("✅ Принять в трек")
        self.acc_btn.setObjectName("primary")
        self.acc_btn.clicked.connect(self.accept_cand)
        self.rej_btn = QPushButton("✖ Отклонить")
        self.rej_btn.clicked.connect(self.reject_cand)
        close = QPushButton("Закрыть")
        close.clicked.connect(self.reject)
        row.addWidget(self.acc_btn)
        row.addWidget(self.rej_btn)
        row.addWidget(close)
        lay.addLayout(row)
        self._load()

    def _sel(self):
        it = self.listw.currentItem()
        return it.data(Qt.UserRole) if it else None

    def _load(self):
        self.listw.clear()
        try:
            d = self.app.client.ab_list(self.track["id"])
            self.cands = d.get("candidates") or []
        except Exception as e:
            self.info.setText(f"Ошибка: {e}")
            return
        for c in self.cands:
            it = QListWidgetItem(f"кусок {c.get('chunk')} — {c.get('title', '')} ({c.get('duration', '?')}s, seed {c.get('seed') or '—'}, {c.get('at', '')})")
            it.setData(Qt.UserRole, c)
            it.setForeground(QColor("#f97316"))
            self.listw.addItem(it)
        n = len(self.cands)
        self.info.setText(f"Кандидатов ждут решения: {n}" if n else
                          "Новых repaint-кандидатов нет. Двойной клик в QC = repaint.")
        self.acc_btn.setEnabled(bool(n))
        self.rej_btn.setEnabled(bool(n))

    def play_old(self):
        c = self._sel()
        if c and c.get("parent_chunk_url"):
            self.app.play_url(c["parent_chunk_url"])

    def play_new(self):
        c = self._sel()
        if c and c.get("url"):
            self.app.play_url(c["url"])

    def accept_cand(self):
        c = self._sel()
        if not c:
            return
        try:
            d = self.app.client.ab_decide(self.track["id"], c["id"], "accept")
        except Exception as e:
            QMessageBox.warning(self, "A/B", str(e))
            return
        if d.get("ok"):
            self.app.msg("A/B верстак", f"Кусок {c.get('chunk')} принят в трек — финал пересобран (v{d.get('version')}).")
            self.app.refresh()
            self._load()
        else:
            QMessageBox.warning(self, "A/B", d.get("error", "ошибка"))

    def reject_cand(self):
        c = self._sel()
        if not c:
            return
        try:
            d = self.app.client.ab_decide(self.track["id"], c["id"], "reject")
        except Exception as e:
            QMessageBox.warning(self, "A/B", str(e))
            return
        if d.get("ok"):
            self.app.refresh()
            self._load()
        else:
            QMessageBox.warning(self, "A/B", d.get("error", "ошибка"))


class EffectsPanel(QWidget):
    """Spectrum snapshot + fade-in/fade-out, applied via Constructor rebuild."""

    def __init__(self, app):
        super().__init__()
        self.app = app
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        t = QLabel("🎚 Эффекты")
        t.setObjectName("head")
        t.setStyleSheet(f"color:{ACCENT};")
        lay.addWidget(t)
        self.spec = SpectrumView()
        lay.addWidget(self.spec, 1)
        eq_title = QLabel("🎚 3-полосный EQ")
        eq_title.setObjectName("muted")
        lay.addWidget(eq_title)
        self.eq_curve = EQCurve()
        lay.addWidget(self.eq_curve)
        eq_grid = QGridLayout()
        self.eq_low = QSlider(Qt.Horizontal)
        self.eq_low.setRange(-120, 120)
        self.eq_mid = QSlider(Qt.Horizontal)
        self.eq_mid.setRange(-120, 120)
        self.eq_high = QSlider(Qt.Horizontal)
        self.eq_high.setRange(-120, 120)
        for sl in (self.eq_low, self.eq_mid, self.eq_high):
            sl.setValue(0)
        self.eq_lab = QLabel("Низ 0.0 / Mid 0.0 / Верх 0.0 dB")
        self.eq_lab.setObjectName("muted")
        for sl in (self.eq_low, self.eq_mid, self.eq_high):
            sl.valueChanged.connect(self._eq_changed)
        eq_grid.addWidget(QLabel("Низ"), 0, 0)
        eq_grid.addWidget(self.eq_low, 0, 1)
        eq_grid.addWidget(QLabel("Mid"), 1, 0)
        eq_grid.addWidget(self.eq_mid, 1, 1)
        eq_grid.addWidget(QLabel("Верх"), 2, 0)
        eq_grid.addWidget(self.eq_high, 2, 1)
        eq_grid.addWidget(self.eq_lab, 3, 0, 1, 2)
        lay.addLayout(eq_grid)
        grid = QGridLayout()
        self.fade_in = QSlider(Qt.Horizontal)
        self.fade_in.setRange(0, 80)
        self.fade_in.setValue(0)
        self.fade_out = QSlider(Qt.Horizontal)
        self.fade_out.setRange(0, 80)
        self.fade_out.setValue(0)
        self.lab_in = QLabel("fade-in 0.0s")
        self.lab_out = QLabel("fade-out 0.0s")
        for lab in (self.lab_in, self.lab_out):
            lab.setObjectName("muted")
        self.fade_in.valueChanged.connect(lambda v: self.lab_in.setText(f"fade-in {v / 10:.1f}s"))
        self.fade_out.valueChanged.connect(lambda v: self.lab_out.setText(f"fade-out {v / 10:.1f}s"))
        grid.addWidget(QLabel("Вход"), 0, 0)
        grid.addWidget(self.fade_in, 0, 1)
        grid.addWidget(self.lab_in, 0, 2)
        grid.addWidget(QLabel("Конец"), 1, 0)
        grid.addWidget(self.fade_out, 1, 1)
        grid.addWidget(self.lab_out, 1, 2)
        lay.addLayout(grid)
        self.apply_btn = QPushButton("🎚 Применить эффекты (пересобрать)")
        self.apply_btn.clicked.connect(self.apply)
        lay.addWidget(self.apply_btn)
        hint = QLabel("Спектр финального WAV; фейды применяются при пересборке (создаётся новая версия)")
        hint.setObjectName("muted")
        lay.addWidget(hint)

    def load_spectrum(self, track_id):
        if getattr(self, "_spec_track", None) == track_id and self.spec.bands:
            return  # already loaded for this track
        self._spec_track = track_id
        # Background load: a synchronous spectrum() request used to freeze
        # the UI thread on every track selection (backend can be busy
        # polling engine health for several seconds).
        def _done(d):
            if self.app.selected_id == track_id:
                self.spec.set_bands((d or {}).get("bands") or [])

        self.spec.set_bands([])
        self.app.run_bg(lambda: self.app.client.spectrum(track_id),
                        on_done=_done, on_error=lambda _e: None)

    def _eq_changed(self):
        lo, mi, hi = self.eq_values()
        self.eq_curve.set_gains(lo, mi, hi)
        self.eq_lab.setText(f"Низ {lo:+.1f} / Mid {mi:+.1f} / Верх {hi:+.1f} dB")

    def eq_values(self):
        return (self.eq_low.value() / 10.0, self.eq_mid.value() / 10.0, self.eq_high.value() / 10.0)

    def eq_dict(self):
        lo, mi, hi = self.eq_values()
        if abs(lo) < 1e-3 and abs(mi) < 1e-3 and abs(hi) < 1e-3:
            return None
        return {"low": lo, "mid": mi, "high": hi}

    def apply(self):
        self.app.apply_fades(self.fade_in.value() / 10.0, self.fade_out.value() / 10.0,
                             self.eq_dict())


class _KennyTimeline(SectionTimelineWidget):
    """Warm Kenny Pro arrangement view fed by the backend timeline payload."""

    def __init__(self, app):
        super().__init__(None)
        self.app = app

    def set_data(self, tl):
        qc_map = getattr(self.app, "_qc_map", {}) or {}
        chunks = []
        for c in (tl or {}).get("chunks") or []:
            rec = dict(c)
            try:
                q = qc_map.get(int(c.get("chunk")))
            except (TypeError, ValueError):
                q = None
            if q:
                rec["ref"] = bool(q.get("ref"))
                why = str(q.get("why") or "")
                rec["fallback"] = "fallback" in why.lower()
                rec["qc"] = "stutter" if q.get("stutter") else None
            chunks.append(rec)
        self.set_chunks(chunks, bpm=(tl or {}).get("bpm"))


# --- Этап 28.12 (vibe): окно всегда внутри рабочей области + сохранение геометрии ---
class _VibeWindowWatch(QObject):
    """Event filter окна: после Minimize/Restore и Maximize/Normal клампит окно
    в рабочую область монитора (панель задач, DPI-масштаб), при закрытии
    сохраняет геометрию в QSettings — раньше restoreGeometry читал значение,
    которое никто не писал (дефект рефакторинга 21.5)."""

    def eventFilter(self, obj, ev):
        t = ev.type()
        if t == QEvent.WindowStateChange and not obj.isMinimized():
            QTimer.singleShot(0, lambda: _vibe_clamp(obj))
        elif t == QEvent.Close:
            try:
                QSettings("SunoLocal", "Studio").setValue(
                    "hub/geometry", obj.saveGeometry())
            except Exception:
                pass
        return False


def _vibe_clamp(w):
    scr = w.screen() or QApplication.primaryScreen()
    if scr is None:
        return
    avail = scr.availableGeometry()
    w.resize(min(w.width(), avail.width()), min(w.height(), avail.height()))
    if not avail.intersects(w.frameGeometry()):
        w.move(avail.center() - w.rect().center())
    else:
        w.move(min(max(w.x(), avail.left()), avail.right() - w.width()),
               min(max(w.y(), avail.top()), avail.bottom() - w.height()))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.client = StudioClient()
        self.tracks = []
        self.jobs = []
        self.selected_id = None
        self.setWindowTitle("Suno Local Studio")
        self.resize(1280, 820)
        st = QSettings("SunoLocal", "Studio")
        geom = st.value("hub/geometry")
        if geom is not None:
            self.restoreGeometry(geom)
            _vibe_clamp(self)            # Этап 28.12: окно внутри монитора
        self._vibe_watch = _VibeWindowWatch(self)
        self.installEventFilter(self._vibe_watch)

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        # --- status strip ---
        srow = QHBoxLayout()
        self.dot = QLabel("●")
        self.dot.setStyleSheet("color:#d94854;")
        self.stat = QLabel("Бэкенд не отвечает — запусти start_suno.bat")
        self.stat.setObjectName("muted")
        srow.addWidget(self.dot)
        srow.addWidget(self.stat)
        srow.addStretch(1)
        self.eng_btn = QPushButton("🔄 Движок")
        self.eng_btn.setToolTip("Перезапуск yue-server: лечит «движок выдохся» и зависшую привязку (1-3 мин)")
        self.eng_btn.clicked.connect(self.restart_engine)
        srow.addWidget(self.eng_btn)
        self.seq_btn = QPushButton("📏 max-seq")
        self.seq_btn.setToolTip("Контекстное окно движка --max-seq (2048-32768). Больше = длиннее куски, но больше VRAM. Движок перезапустится.")
        self.seq_btn.clicked.connect(self.change_maxseq)
        srow.addWidget(self.seq_btn)
        self.gpu_btn = QPushButton("📊 GPU")
        self.gpu_btn.setToolTip("Gold Compute Dashboard: GPU/VRAM/Temp/Power + процессы")
        self.gpu_btn.clicked.connect(self.open_gpu)
        srow.addWidget(self.gpu_btn)
        self.hw = QLabel("")
        self.hw.setObjectName("muted")
        srow.addWidget(self.hw)
        root.addLayout(srow)

        # --- generation progress row ---
        jrow = QHBoxLayout()
        self.job_lab = QLabel("")
        self.job_lab.setObjectName("muted")
        self.pbar = QProgressBar()
        self.pbar.setRange(0, 100)
        self.pbar.setValue(0)
        self.pbar.setFixedHeight(14)
        self.pbar.setTextVisible(False)
        self.pbar.hide()
        jrow.addWidget(self.job_lab, 1)
        jrow.addWidget(self.pbar, 2)
        root.addLayout(jrow)

        self.create_panel = CreatePanel(self)

        mid = QWidget()
        mlay = QVBoxLayout(mid)
        mlay.setContentsMargins(0, 0, 0, 0)
        mlay.addWidget(QLabel("⏳ Очередь генераций"))
        self.jobs_list = QListWidget()
        self.jobs_list.setFixedHeight(90)
        self.jobs_list.itemDoubleClicked.connect(self.cancel_job)
        mlay.addWidget(self.jobs_list)
        head = QHBoxLayout()
        lab = QLabel("🎧 Библиотека")
        lab.setObjectName("head")
        head.addWidget(lab)
        head.addStretch(1)
        like = QPushButton("♥")
        like.setFixedWidth(34)
        like.clicked.connect(self.like_sel)
        wav = QPushButton("Скачать WAV")
        wav.clicked.connect(self.download_sel)
        dele = QPushButton("Удалить")
        dele.setObjectName("drop")
        dele.clicked.connect(self.delete_sel)
        for b in (like, wav, dele):
            head.addWidget(b)
        mlay.addLayout(head)
        self.tracks_list = QListWidget()
        self.tracks_list.setItemDelegate(TrackDelegate(self))
        self.tracks_list.itemSelectionChanged.connect(self.on_select)
        self.tracks_list.itemDoubleClicked.connect(lambda *_: self.play_sel())
        mlay.addWidget(self.tracks_list, 1)
        self.mid_panel = mid

        right = QWidget()
        rlay = QVBoxLayout(right)
        rlay.setContentsMargins(0, 0, 0, 0)
        self.i_title = QLabel("Выберите трек")
        self.i_title.setObjectName("head")
        self.i_style = QLabel("")
        self.i_style.setObjectName("muted")
        self.i_style.setWordWrap(True)
        self.i_lyr = QPlainTextEdit()
        self.i_lyr.setReadOnly(True)
        self.i_lyr.setFixedHeight(120)
        self.i_qc = QListWidget()
        self.i_qc.setFixedHeight(90)
        self.i_qc.itemDoubleClicked.connect(self.repaint_chunk)
        self.con = ConstructorPanel(self)
        self.eff = EffectsPanel(self)
        prow = QHBoxLayout()
        self.profile_box = QComboBox()
        self.profile_box.setToolTip("VRAM Guardian: кап кусков, перерывы движка и резерв видеопамяти")
        self.profile_box.activated.connect(self._on_profile_changed)
        srow.addWidget(QLabel("Профиль:"))
        srow.addWidget(self.profile_box)
        self.repair_btn = QPushButton("🩺 Диагностика аудио")
        self.repair_btn.setObjectName("ghost")
        self.repair_btn.clicked.connect(self.open_repair)
        self.ab_btn = QPushButton("🔁 A/B верстак")
        self.ab_btn.setObjectName("ghost")
        self.ab_btn.clicked.connect(self.open_ab)
        self.score_btn = QPushButton("🎼 Партитура (править ноты)")
        self.score_btn.setObjectName("ghost")
        self.score_btn.clicked.connect(self.open_score)
        self.proj_btn = QPushButton("📁 Папка проекта")
        self.proj_btn.setObjectName("ghost")
        self.proj_btn.clicked.connect(self.open_project)
        self.env_btn = QPushButton("🩺 Диагностика")
        self.env_btn.setObjectName("ghost")
        self.env_btn.clicked.connect(self.open_envcheck)
        self.bench_btn = QPushButton("📊 Бенчмарк")
        self.bench_btn.setObjectName("ghost")
        self.bench_btn.clicked.connect(self.open_benchmark)
        rlay.addWidget(self.i_title)
        rlay.addWidget(self.i_style)
        rlay.addWidget(QLabel("Текст"))
        rlay.addWidget(self.i_lyr)
        rlay.addWidget(QLabel("QC кусков (двойной клик = repaint)"))
        rlay.addWidget(self.i_qc)
        rlay.addWidget(self.repair_btn)
        rlay.addWidget(self.ab_btn)
        rlay.addWidget(self.score_btn)
        rlay.addWidget(self.proj_btn)
        rlay.addWidget(self.env_btn)
        rlay.addWidget(self.bench_btn)
        self.track_panel = right

        # --- DAW area: timeline + mixer ---
        daww = QWidget()
        daw = QHBoxLayout(daww)
        daw.setContentsMargins(0, 0, 0, 0)
        self.timeline_w = _KennyTimeline(self)
        self.mixer = MixerPanel(self)
        self.mixer.setFixedWidth(300)
        daw.addWidget(self.timeline_w, 1)
        daw.addWidget(self.mixer)
        self.daw_panel = daww
        self.timeline_w.on_play_chunk = self.play_url
        self.timeline_w.on_seek = lambda s: self.player.setPosition(int(s * 1000)) if self.player else None
        self.timeline_w.on_repaint = lambda c: self.repaint_chunk_no(c.get("chunk"))
        self.timeline_w.on_repaint_chunk = self.timeline_w.on_repaint

        # --- monolith: all panels as tabs, no floating windows ---
        tabs = QTabWidget()
        stud = QSplitter(Qt.Horizontal)
        stud.addWidget(self.create_panel)
        stud.addWidget(self.mid_panel)
        stud.setStretchFactor(0, 0)
        stud.setStretchFactor(1, 1)
        stud.setSizes([460, 800])
        tabs.addTab(stud, "🎛 Студия")
        trk = QSplitter(Qt.Horizontal)
        trk.addWidget(self.track_panel)
        trk.addWidget(self.con)
        trk.setStretchFactor(0, 1)
        trk.setStretchFactor(1, 0)
        trk.setSizes([560, 460])
        tabs.addTab(trk, "🧩 Трек")
        tabs.addTab(self.daw_panel, "🎚 DAW")
        tabs.addTab(self.eff, "✨ Эффекты")
        root.addWidget(tabs, 1)

        # --- player bar (Spotify-style) ---
        prow = QHBoxLayout()
        self.pp = QPushButton("▶")
        self.pp.setFixedWidth(44)
        self.pp.clicked.connect(self.toggle_play)
        QShortcut(QKeySequence("Ctrl+Space"), self, activated=self.toggle_play)
        QShortcut(QKeySequence("Ctrl+R"), self, activated=self.repaint_selected)
        self.p_title = QLabel("Нет трека")
        self.p_time = QLabel("0:00 / 0:00")
        self.p_time.setObjectName("muted")
        self.bar_lab = QLabel("")
        self.bar_lab.setObjectName("muted")
        self.seek = QSlider(Qt.Horizontal)
        self.seek.setRange(0, 1000)
        self.seek.sliderMoved.connect(self._seek_moved)
        self.vol = QSlider(Qt.Horizontal)
        self.vol.setRange(0, 100)
        self.vol.setValue(80)
        self.vol.setFixedWidth(110)
        self.vol.setToolTip("Громкость")
        if HAVE_PLAYER:
            self.audio = QAudioOutput()
            self.audio.setVolume(0.8)
            self.player = QMediaPlayer()
            self.player.setAudioOutput(self.audio)
            self.player.positionChanged.connect(self._pos)
            self.player.durationChanged.connect(self._dur)
            self.player.playbackStateChanged.connect(self._state)
            self.vol.valueChanged.connect(lambda v: self.audio.setVolume(v / 100.0))
        else:
            self.player = None
            self.pp.setEnabled(False)
            self.p_title.setText("Плеер недоступен (нет QtMultimedia)")
        prow.addWidget(self.pp)
        prow.addWidget(self.p_title, 1)
        prow.addWidget(self.p_time)
        prow.addWidget(self.bar_lab)
        prow.addWidget(self.seek, 3)
        prow.addWidget(QLabel("🔊"))
        prow.addWidget(self.vol)
        root.addLayout(prow)

        self.tl_bpm = 120
        self.gpu_win = None

        self._last_list_sig = None
        self._poll = StudioPoller(StudioClient(timeout=6))
        self._poll.start()
        self.refresh()
        self._load_profiles()
        self.t_ui = QTimer(self)
        self.t_ui.timeout.connect(self._ui_tick)
        self.t_ui.start(1000)

    def closeEvent(self, ev):
        poll = getattr(self, "_poll", None)
        if poll is not None:
            poll.stop()
        st = QSettings("SunoLocal", "Studio")
        st.setValue("hub/geometry", self.saveGeometry())
        pool = getattr(self, "_bg_pool", None)
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
        super().closeEvent(ev)

    # ---------- data ----------
    @staticmethod
    def _set_if_changed(lab, txt):
        """QLabel.setText with an identical string still schedules a repaint;
        the 1 s UI tick used to re-paint the status strip every second and
        made the whole window shimmer. Guard it."""
        if lab.text() != txt:
            lab.setText(txt)

    def _breather_suffix(self):
        bi = getattr(self, "_breather_info", None)
        if not bi:
            return ""
        n, every = bi
        if every <= 0:
            return f" · кусков без передышки: {n}"
        return f" · передышка {n}/{every}"

    def run_bg(self, fn, on_done=None, on_error=None, busy="", btn=None):
        """Run fn() in a worker thread; poll via QTimer so the window stays
        responsive during minute-long backend calls (engine restart, max-seq,
        rebuild, downloads). on_done/on_error run in the UI thread."""
        pool = getattr(self, "_bg_pool", None)
        if pool is None:
            pool = self._bg_pool = cf.ThreadPoolExecutor(max_workers=2, thread_name_prefix="bg")
        if btn is not None:
            btn.setEnabled(False)
        if busy:
            self.stat.setText(busy)
        fut = pool.submit(fn)

        def poll():
            if not fut.done():
                QTimer.singleShot(150, poll)
                return
            if btn is not None:
                btn.setEnabled(True)
            self.refresh()  # restore the real engine status instead of 'Готово'
            err = fut.exception()
            if err is not None:
                if on_error:
                    on_error(err)
                else:
                    QMessageBox.warning(self, "Ошибка", str(err))
                return
            if on_done:
                on_done(fut.result())
        poll()

    def kick_refresh(self):
        """Fetch fresh data right away, then paint it as soon as it lands."""
        self._poll.kick()
        QTimer.singleShot(600, self.refresh)

    def _ui_tick(self):
        self.refresh()
        self.sysload()

    @staticmethod
    def _fmt_mmss(sec):
        """Compact M:SS for the job timer (60:00+ still fits the label)."""
        sec = max(0, int(sec))
        return f"{sec // 60}:{sec % 60:02d}"

    @classmethod
    def _job_timing(cls, j, now=None):
        """'⏱ прошло M:SS · осталось ~M:SS' for a job dict, '' without started.

        ETA = elapsed / pct * (100 - pct): linear extrapolation of the stage
        counter ('Кусок 3/8'), honest enough for a 5–20 min run.
        """
        started = j.get("started")
        if not started:
            return ""
        now = time.time() if now is None else now
        try:
            elapsed = max(0.0, float(now) - float(started))
        except (TypeError, ValueError):
            return ""
        parts = [f"⏱ прошло {cls._fmt_mmss(elapsed)}"]
        pct = job_progress(str(j.get("stage") or ""))
        if pct and 0 < pct < 100:
            eta = elapsed * (100.0 - pct) / pct
            parts.append(f"осталось ~{cls._fmt_mmss(eta)}")
        return " · ".join(parts)

    def _update_job_bar(self):
        live = [j for j in self.jobs if not (j.get("dead") or j.get("failed_at"))]
        if not live:
            self.pbar.hide()
            self._set_if_changed(self.job_lab, "")
            return
        j = live[0]
        stage = str(j.get("stage") or "")
        timing = self._job_timing(j)
        self._set_if_changed(self.job_lab,
                             f"{j.get('title', '')}: {stage}" + (f" · {timing}" if timing else ""))
        pct = job_progress(stage)
        if pct is None:
            self.pbar.setRange(0, 0)
            self.pbar.setValue(0)
        else:
            self.pbar.setRange(0, 100)
            self.pbar.setValue(pct)
        self.pbar.show()

    def refresh(self):
        d = self._poll.snapshot()
        tracks, jobs = d.get("tracks"), d.get("jobs")
        if tracks is None:
            if getattr(self, "_dot_green", False):
                self.dot.setStyleSheet("color:#d94854;")
                self._dot_green = False
            self._set_if_changed(self.stat, "Бэкенд не отвечает — запусти start_suno.bat")
            self.pbar.hide()
            self.job_lab.setText("")
            return
        eng = (d.get("engines") or {}).get("engines") or []
        yue = eng[0] if eng else {}
        yue_healthy = bool(yue.get("healthy"))
        if any(j.get("yue_ok") for j in jobs) or yue_healthy:
            if getattr(self, "_dot_green", False) is not True:
                self.dot.setStyleSheet("color:#34b37a;")
                self._dot_green = True
            self._set_if_changed(self.stat, "Онлайн" + self._breather_suffix())
        else:
            if getattr(self, "_dot_green", False):
                self.dot.setStyleSheet("color:#eab308;")
                self._dot_green = False
            if yue.get("alive"):
                self._set_if_changed(self.stat, "Движок 8087 просыпается: грузит модель (1–3 мин) — смотри консоль лаунчера")
            elif yue.get("pid"):
                self._set_if_changed(self.stat, "Движок 8087 упал — перезапусти start_suno.bat; причина в logs/yue2_cuda_engine.log")
            else:
                self._set_if_changed(self.stat, "Студия работает, движок 8087 не запущен — запусти start_suno.bat")
        self.jobs = jobs
        self._update_job_bar()
        sig = tuple((j.get("id"), j.get("title"), j.get("stage")) for j in jobs)
        if sig != self._last_list_sig:
            self._last_list_sig = sig
            self.jobs_list.clear()
            for j in jobs:
                dead = bool(j.get("dead") or j.get("failed_at"))
                mark, hint = ("☠", "двойной клик = убрать") if dead else ("⏳", "двойной клик = отмена")
                it = QListWidgetItem(f"{mark} {j.get('title', '')} — {j.get('stage', '')} ({hint})")
                if dead:
                    it.setForeground(QColor("#848d9a"))
                self.jobs_list.addItem(it)
        sel = self.selected_id
        lsig = tuple((t["id"], t.get("title"), t.get("format"), t.get("duration"),
                      t.get("version"), bool(t.get("liked"))) for t in tracks)
        if lsig != getattr(self, "_last_tracks_sig", None):
            self._last_tracks_sig = lsig
            self.tracks = tracks
            scroll_pos = self.tracks_list.verticalScrollBar().value()
            self.tracks_list.blockSignals(True)
            self.tracks_list.clear()
            for t in tracks:
                sub = f"{t.get('format', '')} • {t.get('duration', 0)}s"
                if t.get("version"):
                    sub += f" • v{t['version']}"
                meta = {"id": t["id"], "title": t["title"], "sub": sub, "liked": bool(t.get("liked"))}
                it = QListWidgetItem()
                it.setData(Qt.UserRole, meta)
                self.tracks_list.addItem(it)
                if t["id"] == sel:
                    it.setSelected(True)
            self.tracks_list.blockSignals(False)
            self.tracks_list.verticalScrollBar().setValue(scroll_pos)
        if sel and not any(t["id"] == sel for t in tracks):
            self.selected_id = None

    def sysload(self):
        d = self._poll.snapshot().get("sys")
        if not d:
            return
        e = self._poll.snapshot().get("engines")
        if e:
            self._breather_info = (int(e.get("chunks_since_restart") or 0),
                                   int(e.get("breather_every") or 0))
            try:
                if e.get("max_seq"):
                    self._maxseq_cache = int(e.get("max_seq"))
            except (TypeError, ValueError):
                pass
        parts = []
        parts.append(f"CPU {d['cpu']}%" if d.get("cpu") is not None else "CPU n/a")
        if d.get("ram"):
            parts.append(f"RAM {d['ram']['used_gb']}/{d['ram']['total_gb']}G")
        if d.get("gpu") is not None:
            parts.append(f"GPU {d['gpu']}%")
        if d.get("vram"):
            parts.append(f"VRAM {d['vram']['used_gb']}/{d['vram']['total_gb']}G")
        self._set_if_changed(self.hw, " • ".join(parts))

    # ---------- actions ----------
    def submit(self):
        p = self.create_panel.payload()
        if not p["lyrics"] and not p["instrumental"] and not p["abc"]:
            QMessageBox.information(self, "Create", "Введи текст песни (или поставь Instrumental)")
            return
        # Background submit: a synchronous generate() call used to freeze the
        # UI thread while the backend planned the job. The title is cleared
        # only after the backend accepts the job, so an error never eats it.
        def _gen_done(_r):
            self.create_panel.title.setText("")
            self.kick_refresh()

        self.run_bg(lambda: self.client.generate(p),
                    on_done=_gen_done,
                    on_error=lambda e: QMessageBox.warning(self, "Create", str(e)),
                    busy="Отправляю задачу в студию...")

    def cancel_job(self, it):
        row = self.jobs_list.row(it)
        if 0 <= row < len(self.jobs):
            jid = self.jobs[row]["id"]
            self.run_bg(lambda: self.client.cancel(jid), on_error=lambda _e: None)
            self.kick_refresh()

    def change_maxseq(self):
        v, ok = QInputDialog.getInt(self, "max-seq",
                                    "Контекстное окно движка (2048-32768):\n"
                                    "Больше = длиннее куски, но больше VRAM.",
                                    int(self._current_max_seq()), 2048, 32768, 1024)
        if not ok:
            return
        def _maxseq_done(r):
            if r.get("ok"):
                QMessageBox.information(self, "max-seq", f"max-seq = {v} применено, движок перезапущен. 🟢")
            else:
                QMessageBox.warning(self, "max-seq", r.get("error") or "не применилось")
            self.kick_refresh()

        def _maxseq_err(e):
            QMessageBox.warning(self, "max-seq", f"Ошибка: {e}")
            self.kick_refresh()

        self.run_bg(lambda: self.client.engine_maxseq(v), on_done=_maxseq_done, on_error=_maxseq_err,
                    busy=f"max-seq -> {v}: перезапуск движка... (1-3 мин, окно живое)", btn=self.seq_btn)

    def _current_max_seq(self):
        # Cached from the poller snapshot: a synchronous engines() call here
        # used to freeze the max-seq dialog for seconds (4 health probes x 2 s).
        return int(getattr(self, "_maxseq_cache", 0) or 12288)

    def restart_engine(self):
        if self.jobs:
            QMessageBox.warning(self, "Движок",
                                "Идёт генерация — сначала отмени задачи (двойной клик по очереди).")
            return
        if QMessageBox.question(self, "Движок",
                                "Перезапустить yue-server? Модель загрузится заново (1-3 мин)."
                                ) != QMessageBox.StandardButton.Yes:
            return
        def _restart_done(r):
            if r.get("ok"):
                QMessageBox.information(self, "Движок", "Движок перезапущен и здоров. 🟢")
            self.kick_refresh()

        def _restart_err(e):
            QMessageBox.warning(self, "Движок", f"Ошибка перезапуска: {e}")
            self.kick_refresh()

        self.run_bg(lambda: self.client.engine_restart(), on_done=_restart_done, on_error=_restart_err,
                    busy="Перезапуск движка... (1-3 мин, окно живое)", btn=self.eng_btn)

    # ---------- daw ----------
    def msg(self, title, text):
        QMessageBox.information(self, title, text)

    def confirm(self, title, text):
        return QMessageBox.question(self, title, text) == QMessageBox.StandardButton.Yes

    def open_gpu(self):
        if self.gpu_win is None:
            self.gpu_win = GpuDashboard(self)
            self.gpu_win.show()
        else:
            self.gpu_win.show()
            self.gpu_win.raise_()
            self.gpu_win.activateWindow()

    def apply_gains(self, gains):
        t = self._track()
        if not t:
            self.msg("Микшер", "Сначала выбери трек в библиотеке.")
            return
        if not any(abs(v - 1.0) > 1e-6 for v in gains.values()):
            self.msg("Микшер", "Все фейдеры на 1.0 — менять нечего.")
            return
        self.run_bg(lambda: self.client.rebuild(t["id"], self.con.order, sorted(self.con.drop), gains),
                    on_done=lambda r: (self.msg("Микшер", f"Готово: версия v{r.get('version')} собрана с фейдерами ({r.get('duration')}s)."),
                                       self.kick_refresh()),
                    on_error=lambda e: QMessageBox.warning(self, "Микшер", str(e)),
                    busy="Микшер: пересборка трека...", btn=self.mixer.apply_btn)

    def on_select(self):
        items = self.tracks_list.selectedItems()
        if not items:
            return
        raw = items[0].data(Qt.UserRole)
        # refresh() stores a meta dict in UserRole (older builds stored the id)
        tid = raw.get("id") if isinstance(raw, dict) else raw
        if tid == self.selected_id:
            return
        self.selected_id = tid
        t = next((x for x in self.tracks if x["id"] == tid), None)
        if not t:
            return
        self.i_title.setText(t["title"])
        extra = f"\nSeed: {t['seed']}" if t.get("seed") else ""
        if t.get("key"):
            extra += f"\nКлюч: {t['key']}"
        self.i_style.setText(t["style"] + extra)
        self.i_lyr.setPlainText(t.get("lyrics") or "[Instrumental]")
        self.i_qc.clear()
        for q in (t.get("qc") or []):
            why = q.get("why", "")
            extra = f" • {why}" if why and why != "ok" else ""
            it = QListWidgetItem(f"Кусок {q['chunk']} ({q['tag']}): привязка {'✓' if q.get('ref') else '✗'}"
                                 f", {q.get('dur', 0):.0f}s{extra}")
            it.setForeground(QColor("#22c55e") if q.get("ref") else QColor("#ef4444"))
            self.i_qc.addItem(it)
        self.con.load(t)
        self.eff.load_spectrum(t["id"])
        self.p_title.setText(t["title"])
        self._qc_map = {}
        for q in (t.get("qc") or []):
            try:
                self._qc_map[int(q["chunk"])] = q
            except (KeyError, TypeError, ValueError):
                pass
        self.timeline_w.set_data(None)
        self.mixer.load([])
        self.play_url(t.get("url", ""))

        # Timeline loads in the background: a synchronous timeline() call on
        # the UI thread used to freeze the whole window for up to 6 s per
        # click while the backend was busy (engine health polls etc).
        def _timeline_done(tl):
            if self.selected_id != tid:
                return  # stale response: user already picked another track
            self.tl_bpm = float(tl.get("bpm") or 120)
            self.timeline_w.set_data(tl)
            self.mixer.load(tl.get("chunks") or [])

        def _timeline_err(_e):
            if self.selected_id == tid:
                self.tl_bpm = float(parse_bpm(t.get("style", "")) or 120)

        self.run_bg(lambda: self.client.timeline(tid),
                    on_done=_timeline_done, on_error=_timeline_err)

    def _track(self):
        return next((x for x in self.tracks if x["id"] == self.selected_id), None)

    def like_sel(self):
        if self._track():
            self.run_bg(lambda: self.client.like(self.selected_id),
                        on_error=lambda _e: None)
            self.kick_refresh()

    def delete_sel(self):
        t = self._track()
        if not t:
            self.msg("Удалить", "Сначала выбери трек в библиотеке.")
            return
        if QMessageBox.question(self, "Удалить", f"Удалить «{t['title']}»? Файл стирается с диска.") != QMessageBox.Yes:
            return
        if self.player:  # release the wav file lock on Windows before removal
            try:
                self.player.stop()
                self.player.setSource(QUrl())
            except Exception:
                pass
        tid = self.selected_id
        fname = t.get("filename", "")
        self.selected_id = None

        def _done(r):
            if not r.get("found"):
                self.msg("Удалить", "Трека уже нет в библиотеке — список обновлён.")
            elif r.get("file_error"):
                QMessageBox.warning(self, "Удалить",
                                    "Запись убрана из библиотеки, но файл не стёрся "
                                    "(занят другим приложением):\n" + str(r.get("file_error"))
                                    + "\nМожно удалить вручную: output/" + fname)

        self.run_bg(lambda: self.client.delete(tid), on_done=_done,
                    on_error=lambda e: QMessageBox.warning(self, "Удалить", f"Не удалось удалить трек: {e}"),
                    busy="Удаляю трек...")
        self.kick_refresh()

    def download_sel(self):
        t = self._track()
        if not t:
            return
        dest, _ = QFileDialog.getSaveFileName(self, "Сохранить WAV", t["title"] + ".wav", "WAV (*.wav)")
        if not dest:
            return
        self.run_bg(lambda: self.client.download(t.get("url", ""), dest),
                    on_done=lambda _: QMessageBox.information(self, "Скачать", "Сохранено: " + dest),
                    on_error=lambda e: QMessageBox.warning(self, "Скачать", str(e)),
                    busy=f"Скачивание: {t.get('title', '')}...")

    def open_repair(self):
        t = self._track()
        if not t:
            self.msg("Диагностика", "Сначала выбери трек в библиотеке.")
            return
        RepairDialog(self, t).exec()

    def _load_profiles(self):
        def _done(d):
            self.profile_box.blockSignals(True)
            self.profile_box.clear()
            for p in d.get("profiles", []):
                self.profile_box.addItem(f"{p['name']} — {p.get('title', '')}", p["name"])
            cur = d.get("current", "")
            idx = self.profile_box.findData(cur)
            if idx >= 0:
                self.profile_box.setCurrentIndex(idx)
            self.profile_box.blockSignals(False)

        self.run_bg(lambda: self.client.profiles_get(), on_done=_done,
                    on_error=lambda _e: None)

    def _on_profile_changed(self, idx):
        name = self.profile_box.itemData(idx)
        if not name:
            return

        def _done(d):
            if d.get("ok"):
                self.msg("Профиль", f"Активен: {name} (кап кусков и резерв VRAM обновлены)")
            else:
                QMessageBox.warning(self, "Профиль", d.get("error", "ошибка"))

        self.run_bg(lambda: self.client.profiles_set(name), on_done=_done,
                    on_error=lambda e: QMessageBox.warning(self, "Профиль", str(e)),
                    busy=f"Профиль -> {name}...")

    def open_project(self):
        t = self._track()
        if not t:
            self.msg("Папка проекта", "Сначала выбери трек в библиотеке.")
            return
        def _build_done(d):
            path = d.get("path", "")
            if path and os.path.isdir(path):
                try:
                    if os.name == "nt":
                        os.startfile(path)  # noqa: S606
                    else:
                        subprocess.Popen(["xdg-open", path])
                except Exception:
                    pass
                self.msg("Папка проекта", f"Проект собран: {len(d.get('files') or [])} файлов\n{path}")
            else:
                QMessageBox.warning(self, "Папка проекта", "Папка проекта не создана")

        self.run_bg(lambda: self.client.project_build(t["id"]), on_done=_build_done,
                    on_error=lambda e: QMessageBox.warning(self, "Папка проекта", str(e)),
                    busy="Собираю папку проекта...")

    def open_envcheck(self):
        def _done(d):
            icon = {"ok": "✅", "warn": "⚠️", "fail": "❌", "skip": "➖"}
            parts = []
            for c in d.get("checks") or []:
                parts.append(f"{icon.get(c.get('status'), '?')} {c.get('name', '?')}: {c.get('detail', '')}")
                if c.get("fix"):
                    parts.append(f"     → {c['fix']}")
            head = "🟢 Окружение в порядке" if d.get("ok") else "🔴 Есть проблемы — чини ❌ строки"
            QMessageBox.information(self, "🩺 Диагностика окружения", head + "\n\n" + "\n".join(parts))

        self.run_bg(lambda: self.client.envcheck(), on_done=_done,
                    on_error=lambda e: QMessageBox.warning(self, "🩺 Диагностика", f"Бэкенд не отвечает: {e}"),
                    busy="Диагностика окружения...")

    def open_benchmark(self):
        def _done(d):
            lines = []
            vp = d.get("vram_peak") or {}
            if vp.get("peak_mi"):
                lines.append(f"Пик VRAM: {vp['peak_mi']:.0f} MiB")
            for kind, a in (d.get("ops") or {}).items():
                lines.append(f"{kind}: {a['count']}x, avg {a['avg_s']}s, max {a['max_s']}s, всего {a['total_s']}s")
            for prof, a in (d.get("by_profile") or {}).items():
                lines.append(f"  профиль {prof}: {a['count']}x, avg {a['avg_s']}s")
            qc = d.get("qc") or {}
            rr = qc.get("ref_rate")
            lines.append(f"Треки: {qc.get('tracks', 0)}, куски: {qc.get('chunks', 0)}, "
                         f"привязок: {qc.get('bound', 0)}, fallback: {qc.get('fallbacks', 0)}"
                         + (f" (ref-rate {rr:.0%})" if rr is not None else ""))
            lines.append(f"Повторов: {qc.get('retries', 0)}, стуттеров: {qc.get('stutters', 0)}, "
                         f"аудио всего: {qc.get('audio_s', 0)}s")
            if d.get("saved"):
                lines.append(f"\nОтчёт: {d['saved']}")
            QMessageBox.information(self, "\U0001f4ca Бенчмарк",
                                    "\n".join(lines) if lines else "Пока нет данных — сгенерируй хотя бы один трек.")

        self.run_bg(lambda: self.client.benchmark(), on_done=_done,
                    on_error=lambda e: QMessageBox.warning(self, "\U0001f4ca Бенчмарк", f"Бэкенд не отвечает: {e}"),
                    busy="Собираю бенчмарк...")

    def open_ab(self):
        t = self._track()
        if not t:
            self.msg("A/B верстак", "Сначала выбери трек в библиотеке.")
            return
        ABDialog(self, t).exec()

    def open_score(self):
        t = self._track()
        if not t:
            self.msg("Партитура", "Сначала выбери трек в библиотеке.")
            return
        dlg = ScoreDialog(self, t)
        dlg.exec()

    def apply_fades(self, fade_in, fade_out, eq=None):
        t = self._track()
        if not t:
            self.msg("Эффекты", "Сначала выбери трек в библиотеке.")
            return
        eqd = eq or self.eff.eq_dict()
        if fade_in <= 0 and fade_out <= 0 and not eqd:
            self.msg("Эффекты", "Все эффекты на нуле — менять нечего.")
            return
        gains = {k: v for k, v in self.mixer.gains().items() if abs(v - 1.0) > 1e-6}
        self.run_bg(lambda: self.client.rebuild(t["id"], self.con.order, sorted(self.con.drop), gains,
                                                fade_in=fade_in, fade_out=fade_out, eq=eqd),
                    on_done=lambda r: (self.msg("Эффекты", f"Готово: версия v{r.get('version')} с фейдами {fade_in:.1f}s/{fade_out:.1f}s собрана."),
                                       self.kick_refresh()),
                    on_error=lambda e: QMessageBox.warning(self, "Эффекты", str(e)),
                    busy="Эффекты: пересборка трека...", btn=self.eff.apply_btn)

    def repaint_selected(self):
        it = self.i_qc.currentItem()
        if it is not None:
            self.repaint_chunk(it)

    def repaint_chunk_no(self, no):
        t = self._track()
        for r, q in enumerate((t or {}).get("qc") or []):
            if q.get("chunk") == no:
                self.i_qc.setCurrentRow(r)
                self.repaint_chunk(self.i_qc.item(r))
                return

    def repaint_chunk(self, it):
        t = self._track()
        if not t:
            return
        qc = t.get("qc") or []
        row = self.i_qc.row(it)
        if not (0 <= row < len(qc)):
            return  # empty area or stale index - nothing to repaint
        q = qc[row]
        dlg = QDialog(self)
        dlg.setWindowTitle(f"Repaint куска {q['chunk']} — редактор")
        lay = QVBoxLayout(dlg)
        lay.addWidget(QLabel("Seed (пусто = случайный):"))
        seed_edit = QLineEdit()
        lay.addWidget(seed_edit)
        lay.addWidget(QLabel("Текст куска (пусто = как сохранено):"))
        lyr_edit = QPlainTextEdit()
        lyr_edit.setPlainText(str(q.get("lyr") or ""))
        lyr_edit.setMinimumHeight(90)
        lay.addWidget(lyr_edit)
        lay.addWidget(QLabel("Партитура ABC куска (пусто = как сохранена):"))
        abc_edit = QPlainTextEdit()
        abc_edit.setPlainText(str(q.get("abc") or t.get("abc") or ""))
        abc_edit.setPlaceholderText("X:1\nM:4/4\nQ:1/4=128\nK:Am\n...")
        abc_edit.setMinimumHeight(90)
        lay.addWidget(abc_edit)
        btns = QHBoxLayout()
        ok_btn = QPushButton("Перегенерировать")
        cancel_btn = QPushButton("Отмена")
        btns.addStretch(1)
        btns.addWidget(ok_btn)
        btns.addWidget(cancel_btn)
        lay.addLayout(btns)
        ok_btn.clicked.connect(dlg.accept)
        cancel_btn.clicked.connect(dlg.reject)
        dlg.resize(520, 480)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            self.client.repaint(t["id"], q["chunk"], seed_edit.text().strip(),
                                lyr_edit.toPlainText(), abc_edit.toPlainText())
            QMessageBox.information(self, "Repaint", f"Кусок {q['chunk']} перегенерируется — результат появится в списке")
        except StudioError as e:
            QMessageBox.warning(self, "Repaint", str(e))

    # ---------- player ----------
    def play_url(self, url):
        if not (self.player and url):
            return
        if url.startswith("/"):
            url = self.client.base + url
        self.player.setSource(QUrl(url))
        self.player.play()
        self.pp.setText("||")

    def play_sel(self):
        t = self._track()
        if not t:
            return
        # Play via the server-side PCM-16 copy (float32 masters are often
        # rejected by Windows Media Foundation); fall back to the master.
        tid = t["id"]
        master_url = t.get("url", "")
        self.run_bg(lambda: self.client.playfile(tid),
                    on_done=lambda d: self.play_url(d.get("url") or master_url),
                    on_error=lambda _e: self.play_url(master_url))

    def toggle_play(self):
        if not self.player:
            return
        if self.player.playbackState() == QMediaPlayer.PlayingState:
            self.player.pause()
            self.pp.setText("▶")
        else:
            self.player.play()
            self.pp.setText("||")

    def _pos(self, ms):
        dur_ms = (self.player.duration() if self.player else 0) or 0
        if dur_ms:
            self.seek.blockSignals(True)
            self.seek.setValue(int(ms * 1000 / dur_ms))
            self.seek.blockSignals(False)
        self.p_time.setText(f"{ms // 60000}:{ms // 1000 % 60:02d} / {dur_ms // 60000}:{dur_ms // 1000 % 60:02d}")
        pos_s = ms / 1000.0
        self.timeline_w.set_position(pos_s)
        try:
            bar = pos_s / (4.0 * 60.0 / max(30.0, self.tl_bpm))
            self.bar_lab.setText(f"Такт {int(bar) + 1}.{int((bar % 1) * 4) + 1}")
        except Exception:
            pass

    def _seek_moved(self, val):
        if self.player and self.player.duration():
            self.player.setPosition(int(val * self.player.duration() / 1000))

    def _dur(self, _ms):
        pass

    def _state(self, st):
        self.pp.setText("||" if st == QMediaPlayer.PlayingState else "▶")


def _app_icon_path():
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, os.pardir, "assets", "icon.png"),
        os.path.join(here, "assets", "icon.png"),
    ]
    base = getattr(sys, "_MEIPASS", None)
    if base:
        candidates.append(os.path.join(base, "assets", "icon.png"))
    for c in candidates:
        if os.path.isfile(c):
            return os.path.abspath(c)
    return None


def main():
    app = QApplication(sys.argv)
    app.setStyleSheet(QSS)
    app.setFont(QFont("Segoe UI", 10))
    icon_path = _app_icon_path()
    if icon_path:
        from PySide6.QtGui import QIcon
        app.setWindowIcon(QIcon(icon_path))
    win = MainWindow()  # geometry is restored inside MainWindow.__init__
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
