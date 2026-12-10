"""Warm Kenny Pro add-on widgets.

SectionTimelineWidget, GradientMixerWidget and ArcGaugeWidget are additive:
existing desktop/widgets.py classes and APIs stay untouched.
Timeline waveform cache redraw is invalidated on chunk/zoom/scroll changes;
the playhead repaints on a 16 ms timer.
"""
from PySide6.QtCore import Qt, QPointF, QRectF, QTimer
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPen, QPixmap, QFont
from PySide6.QtWidgets import QWidget, QMenu
from theme import ACCENT, ORANGE_HI, EMERALD, EMERALD_HI, DANGER, LINE, PANEL, TEXT, MUTED


def _clamp(value, lo, hi):
    return max(lo, min(hi, value))


class SectionTimelineWidget(QWidget):
    """Cached chunk-wave arrangement; chunk records: start,dur,tag,peaks,url."""

    def __init__(self, parent=None, bpm=124.0, on_seek=None, on_play_chunk=None, on_repaint_chunk=None):
        super().__init__(parent)
        self.chunks = []
        self.bpm = max(30.0, float(bpm))
        self.position = 0.0
        self.zoom = 1.0
        self.scroll_px = 0.0
        self.on_seek = on_seek
        self.on_play_chunk = on_play_chunk
        self.on_repaint = None
        self.on_repaint_chunk = on_repaint_chunk
        self._wave_cache = QPixmap()
        self._cache_key = None
        self.setMinimumSize(320, 170)
        self.setToolTip("Клик = перемотка • двойной клик = слушать кусок • "
                        "правый клик = меню куска • Ctrl+колесо = зум")
        self._refresh = QTimer(self)
        self._refresh.timeout.connect(self._tick_repaint)
        self._last_paint_key = None
        self._refresh.start(33)  # ~30 FPS playhead repaint (was 60)

    def _tick_repaint(self):
        """Repaint only when something visible changed.

        While the track plays, `position` advances and the playhead needs its
        ~30 FPS repaint. When the window is idle (paused, empty timeline) the
        key stays identical and the widget stops repainting entirely - this
        used to burn CPU 30 times per second even on an idle DAW tab.
        """
        key = (round(self.position, 3), round(self.scroll_px, 1),
               round(self.zoom, 3), len(self.chunks), self.width(), self.height())
        if key != self._last_paint_key:
            self._last_paint_key = key
            self.update()


    def set_chunks(self, chunks, bpm=None):
        self.chunks = [dict(c) for c in (chunks or [])]
        if bpm is not None:
            self.bpm = max(30.0, float(bpm))
        self._cache_key = None
        self.update()

    def set_position(self, seconds):
        self.position = max(0.0, float(seconds))
        self.update()

    def _x(self, sec):
        return 58 + sec * 8 * self.zoom - self.scroll_px

    def _ensure_cache(self):
        key = (self.size(), round(self.zoom, 3), round(self.scroll_px, 1),
               tuple((c.get("start"), c.get("dur"), c.get("tag"), len(c.get("peaks") or []))
                     for c in self.chunks))
        if key == self._cache_key and not self._wave_cache.isNull():
            return
        pix = QPixmap(self.size())
        pix.fill(QColor("#141414"))
        p = QPainter(pix)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor(LINE), 1))
        beat_s = 60.0 / self.bpm
        bar_s = beat_s * 4
        max_sec = max(30.0, (self.width() + self.scroll_px) / (8 * self.zoom))
        t = 0.0
        while t <= max_sec + bar_s:
            x = self._x(t)
            p.setPen(QPen(QColor("#252b32" if round(t / bar_s) % 4 else "#343b45"), 1))
            p.drawLine(int(x), 24, int(x), self.height() - 8)
            if round(t / bar_s) % 2 == 0:
                p.setPen(QColor(MUTED))
                p.setFont(QFont("Segoe UI", 8))
                p.drawText(int(x + 3), 17, f"{int(t / bar_s) + 1:02d}")
            t += bar_s
        lane_h = max(30, (self.height() - 32) // max(1, min(6, len(self.chunks))))
        for i, c in enumerate(self.chunks):
            y = 28 + i * lane_h
            x0, x1 = self._x(float(c.get("start", 0))), self._x(float(c.get("start", 0)) + float(c.get("dur", 0)))
            if x1 < 58 or x0 > self.width():
                continue
            rect = QRectF(x0, y + 2, max(2, x1 - x0), lane_h - 5)
            color = QColor(EMERALD if c.get("ref") is True else ACCENT if c.get("qc") == "stutter" else "#638fc0")
            color.setAlpha(58)
            p.setBrush(color)
            p.setPen(QPen(color.darker(125), 1))
            p.drawRoundedRect(rect, 4, 4)
            peaks = c.get("peaks") or []
            if peaks:
                wave = QColor(EMERALD_HI if c.get("ref") is True else "#8bb5df")
                wave.setAlpha(220)
                p.setPen(QPen(wave, 1))
                mid = y + lane_h / 2
                avail = max(1, x1 - x0 - 6)
                for j, peak in enumerate(peaks):
                    xx = x0 + 3 + j * avail / max(1, len(peaks) - 1)
                    amp = max(1, min(lane_h / 2 - 5, float(peak) * (lane_h / 2 - 5)))
                    p.drawLine(QPointF(xx, mid - amp), QPointF(xx, mid + amp))
            p.setFont(QFont("Segoe UI", 8, QFont.Bold))
            p.setPen(QColor(TEXT))
            p.drawText(rect.adjusted(5, 2, -3, -2), Qt.AlignTop | Qt.AlignLeft, str(c.get("tag", "CLIP")).upper())
            qc = ("REF OK" if c.get("ref") is True else "STUTTER" if c.get("qc") == "stutter"
                  else "FALLBACK" if c.get("fallback") else "")
            if qc:
                badge = QColor(EMERALD if qc == "REF OK" else DANGER if qc == "STUTTER" else "#C6A15B")
                p.setPen(Qt.NoPen)
                p.setBrush(badge)
                p.drawRoundedRect(QRectF(x1 - 54, y + 4, 50, 13), 4, 4)
                p.setPen(QColor("#101317"))
                p.setFont(QFont("Segoe UI", 6, QFont.Bold))
                p.drawText(QRectF(x1 - 54, y + 4, 50, 13), Qt.AlignCenter, qc)
        p.end()
        self._wave_cache = pix
        self._cache_key = key

    def paintEvent(self, event):
        self._ensure_cache()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.drawPixmap(0, 0, self._wave_cache)
        x = self._x(self.position)
        p.setPen(QPen(QColor(ORANGE_HI), 2))
        p.drawLine(int(x), 0, int(x), self.height())
        p.setBrush(QColor(ORANGE_HI))
        p.setPen(Qt.NoPen)
        p.drawPolygon([QPointF(x - 5, 0), QPointF(x + 5, 0), QPointF(x, 8)])

    def _time_from_x(self, x):
        return max(0.0, (x - 58 + self.scroll_px) / (8 * self.zoom))

    def mousePressEvent(self, ev):
        if ev.button() == Qt.LeftButton and self.on_seek:
            self.on_seek(self._time_from_x(ev.position().x()))
        elif ev.button() == Qt.RightButton:
            c = self._chunk_at(ev.position().x(), ev.position().y())
            if c:
                menu = QMenu(self)
                play = menu.addAction("▶ Слушать кусок")
                repaint = menu.addAction("✦ Repaint куска")
                menu.addSeparator()
                copy_url = menu.addAction("Скопировать URL куска")
                chosen = menu.exec(ev.globalPosition().toPoint())
                if chosen == play and self.on_play_chunk:
                    self.on_play_chunk(c.get("url", ""))
                elif chosen == repaint:
                    cb = self.on_repaint_chunk or self.on_repaint
                    if cb:
                        cb(c)
                elif chosen == copy_url:
                    from PySide6.QtWidgets import QApplication
                    QApplication.clipboard().setText(str(c.get("url", "")))

    def mouseDoubleClickEvent(self, ev):
        c = self._chunk_at(ev.position().x(), ev.position().y())
        if c and self.on_play_chunk:
            self.on_play_chunk(c.get("url", ""))

    def _chunk_at(self, x, y):
        lane_h = max(30, (self.height() - 32) // max(1, min(6, len(self.chunks))))
        for i, c in enumerate(self.chunks):
            yy = 28 + i * lane_h
            x0 = self._x(float(c.get("start", 0)))
            x1 = self._x(float(c.get("start", 0)) + float(c.get("dur", 0)))
            if yy <= y <= yy + lane_h and x0 <= x <= x1:
                return c
        return None

    def hideEvent(self, ev):
        self._refresh.stop()
        super().hideEvent(ev)

    def showEvent(self, ev):
        self._last_paint_key = None  # repaint once after re-show
        self._refresh.start(33)
        super().showEvent(ev)

    def _max_scroll(self):
        """Rightmost scroll offset: content width minus the visible area."""
        total = sum(float(c.get("dur") or 0) for c in (self.chunks or []))
        return max(0, int(58 + total * 8 * self.zoom - self.width()) + 60)

    def wheelEvent(self, ev):
        if ev.modifiers() & Qt.ControlModifier:
            self.zoom = _clamp(self.zoom * (1.15 if ev.angleDelta().y() > 0 else 1 / 1.15), 0.25, 8.0)
            anchor = self._time_from_x(ev.position().x())
            self.scroll_px = _clamp(anchor * 8 * self.zoom - (ev.position().x() - 58), 0, self._max_scroll())
        else:
            self.scroll_px = _clamp(self.scroll_px - ev.angleDelta().y() * 0.5, 0, self._max_scroll())
        self._cache_key = None
        self.update()


class GradientMixerWidget(QWidget):
    """Vertical 0..2x fader, meter/peak hold, M/S controls and mouse gestures."""

    def __init__(self, label="YuE2 Vocal", parent=None, value=1.0, on_change=None, on_mute=None, on_solo=None):
        super().__init__(parent)
        self.label = label
        self.value = _clamp(float(value), 0.0, 2.0)
        self.on_change = on_change
        self.muted = False
        self.solo = False
        self.level = 0.0
        self.peak_hold = 0.0
        self.on_mute = on_mute
        self.on_solo = on_solo
        self.setMinimumSize(92, 250)
        self.setToolTip("Тяни фейдер • колесо = точная подстройка • двойной клик = сброс 1.00x")

    def set_level(self, level):
        self.level = _clamp(float(level), 0, 1)
        self.peak_hold = max(self.peak_hold, self.level)
        self.update()

    def _set(self, v):
        self.value = _clamp(v, 0, 2)
        if self.on_change:
            self.on_change(self.value)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(PANEL))
        p.setPen(QColor(TEXT))
        p.setFont(QFont("Segoe UI", 9, QFont.Bold))
        p.drawText(QRectF(4, 5, self.width() - 8, 20), Qt.AlignCenter, self.label)
        meter = QRectF(12, 36, 10, self.height() - 82)
        p.setPen(QPen(QColor(LINE), 1))
        p.setBrush(QColor("#0d1014"))
        p.drawRoundedRect(meter, 3, 3)
        fill_h = meter.height() * self.level
        grad = QLinearGradient(meter.bottomLeft(), meter.topLeft())
        grad.setColorAt(0, QColor(EMERALD))
        grad.setColorAt(.72, QColor("#C6A15B"))
        grad.setColorAt(1, QColor(DANGER))
        p.setPen(Qt.NoPen)
        p.setBrush(grad)
        p.drawRoundedRect(QRectF(meter.left() + 1, meter.bottom() - fill_h, meter.width() - 2, fill_h), 2, 2)
        peak_y = meter.bottom() - meter.height() * self.peak_hold
        p.setPen(QPen(QColor(ORANGE_HI), 2))
        p.drawLine(int(meter.left() - 2), int(peak_y), int(meter.right() + 2), int(peak_y))
        track = QRectF(38, 42, 18, self.height() - 88)
        p.setPen(QPen(QColor(LINE), 1))
        p.setBrush(QColor("#0c0f13"))
        p.drawRoundedRect(track, 4, 4)
        f = QLinearGradient(track.topLeft(), track.bottomLeft())
        f.setColorAt(0, QColor("#4b535e"))
        f.setColorAt(.5, QColor(ACCENT))
        f.setColorAt(1, QColor("#713b26"))
        p.setPen(Qt.NoPen)
        p.setBrush(f)
        p.drawRoundedRect(track, 4, 4)
        y = track.bottom() - self.value / 2 * track.height()
        knob = QRectF(31, y - 7, 32, 14)
        p.setPen(QPen(QColor("#090b0e"), 2))
        p.setBrush(QColor("#d4d8de"))
        p.drawRoundedRect(knob, 4, 4)
        p.setPen(QColor(MUTED))
        p.setFont(QFont("Segoe UI", 7))
        p.drawText(QRectF(58, track.top() - 2, 30, 12), Qt.AlignLeft, "2.0")
        p.drawText(QRectF(58, track.center().y() - 6, 30, 12), Qt.AlignLeft, "1.0")
        p.drawText(QRectF(58, track.bottom() - 10, 30, 12), Qt.AlignLeft, "0.0")
        p.setPen(QColor(TEXT))
        p.setFont(QFont("Consolas", 8))
        p.drawText(QRectF(4, self.height() - 43, self.width() - 8, 16), Qt.AlignCenter, f"{self.value:.2f}x")
        p.setPen(QColor(DANGER if self.muted else EMERALD))
        p.drawText(QRectF(4, self.height() - 25, 38, 18), Qt.AlignCenter, "M")
        p.setPen(QColor(ORANGE_HI if self.solo else MUTED))
        p.drawText(QRectF(48, self.height() - 25, 38, 18), Qt.AlignCenter, "S")

    def mouseMoveEvent(self, ev):
        if ev.buttons() & Qt.LeftButton:
            track_h = max(1, self.height() - 88)
            self._set(2 * (self.height() - 46 - ev.position().y()) / track_h)

    def mousePressEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            if ev.position().y() > self.height() - 28:
                if ev.position().x() < 46:
                    self.muted = not self.muted
                    if self.on_mute:
                        self.on_mute(self.muted)
                else:
                    self.solo = not self.solo
                    if self.on_solo:
                        self.on_solo(self.solo)
                self.update()
            else:
                self.mouseMoveEvent(ev)

    def wheelEvent(self, ev):
        self._set(self.value + (0.02 if ev.angleDelta().y() > 0 else -0.02))

    def mouseDoubleClickEvent(self, ev):
        self._set(1.0)


class ArcGaugeWidget(QWidget):
    """Smooth arc gauge plus rolling sparkline history.

    set_value(value, text=None): value None -> dash placeholder (no history
    sample), text overrides the center label (keeps GpuDashboard contract).
    """

    def __init__(self, title="GPU Utilization", unit="%", parent=None):
        super().__init__(parent)
        self.title = title
        self.unit = unit
        self.value = 0.0
        self.text_override = None
        self.show_value = False
        self.history = []
        self.setMinimumSize(150, 145)

    def set_value(self, value, text=None):
        self.text_override = text
        if value is None:
            self.show_value = False
            self.value = 0.0
            self.update()
            return
        self.show_value = True
        self.value = _clamp(float(value), 0, 100)
        self.history = (self.history + [self.value])[-48:]
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(PANEL))
        side = min(self.width() - 18, self.height() - 34)
        rect = QRectF((self.width() - side) / 2, 8, side, side)
        p.setPen(QPen(QColor(LINE), 10, Qt.SolidLine, Qt.RoundCap))
        p.drawArc(rect, 225 * 16, -270 * 16)
        if self.show_value:
            p.setPen(QPen(QColor(EMERALD), 10, Qt.SolidLine, Qt.RoundCap))
            p.drawArc(rect, 225 * 16, int(-270 * 16 * self.value / 100))
        label = self.text_override if self.text_override is not None else f"{self.value:.0f}{self.unit}"
        p.setPen(QColor(TEXT))
        p.setFont(QFont("Segoe UI", 13, QFont.Bold))
        p.drawText(rect, Qt.AlignCenter, label if self.show_value else "n/a")
        p.setPen(QColor(MUTED))
        p.setFont(QFont("Segoe UI", 8))
        p.drawText(QRectF(0, self.height() - 22, self.width(), 14), Qt.AlignCenter, self.title)
        if len(self.history) > 1:
            points = []
            w = self.width() - 18
            h = 16
            for i, v in enumerate(self.history):
                points.append(QPointF(9 + i * w / (len(self.history) - 1), self.height() - 5 - v / 100 * h))
            p.setPen(QPen(QColor(EMERALD_HI), 1.4))
            for a, b in zip(points, points[1:]):
                p.drawLine(a, b)
