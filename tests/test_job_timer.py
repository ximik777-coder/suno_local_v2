# -*- coding: utf-8 -*-
"""
Этап 28.9 — таймер задачи: «⏱ прошло M:SS · осталось ~M:SS» в строке задачи.

Бэкенд уже отдаёт `started` (epoch) для каждой активной задачи (/api/tracks →
active_jobs), поэтому таймер живёт целиком в UI: elapsed = now - started,
ETA = elapsed / pct * (100 - pct) — линейная экстраполяция счётчика стадий
('Кусок 3/8'). Достаточно честно для 5–20-минутных прогонов.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _load_job_timing():
    """Extract _fmt_mmss/_job_timing from suno_app.py without PySide6.

    The two helpers are pure (no Qt), so we compile the source fragment into
    a stub namespace - keeps the test runnable in the sandbox (PySide6 absent).
    """
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "desktop", "suno_app.py"), encoding="utf-8") as f:
        src = f.read()
    start = src.index("    @staticmethod\n    def _fmt_mmss")
    end = src.index("    def _update_job_bar")
    body = "\n".join(line[4:] if line.startswith("    ") else line
                     for line in src[start:end].splitlines())
    ns = {"time": time}
    # real job_progress from bridge.py (pure regex, PySide6-free at import)
    try:
        sys.path.insert(0, os.path.join(root, "desktop"))
        import bridge
        ns["job_progress"] = bridge.job_progress
    except Exception:
        import re
        def job_progress(stage):
            m = re.search(r"Кусок\s+(\d+)\s*/\s*(\d+)", str(stage))
            if m and int(m.group(2)) > 0:
                return max(2, min(100, int(int(m.group(1)) * 100 / int(m.group(2)))))
            if "Ошибка" in str(stage):
                return None
            if "План" in str(stage):
                return 3
            if "Гибрид" in str(stage):
                return 5
            return None
        ns["job_progress"] = job_progress
    exec(compile(body, "suno_app_job_timing", "exec"), ns)
    return type("TimingHost", (), ns)


HOST = _load_job_timing()


def test_fmt_mmss():
    assert HOST._fmt_mmss(0) == "0:00"
    assert HOST._fmt_mmss(65) == "1:05"
    assert HOST._fmt_mmss(600) == "10:00"
    assert HOST._fmt_mmss(-5) == "0:00"  # no negative times


def test_timing_elapsed_only_without_progress():
    now = 1000.0
    j = {"started": now - 130.0, "stage": "Мастеринг"}  # job_progress -> None
    out = HOST._job_timing(j, now=now)
    assert out == "⏱ прошло 2:10"


def test_timing_eta_from_stage_counter():
    now = 1000.0
    # 'Кусок 2/8' -> 25%; elapsed 60 s -> total 240 s -> ETA 180 s
    j = {"started": now - 60.0, "stage": "Кусок 2/8 (Verse): вокал"}
    out = HOST._job_timing(j, now=now)
    assert "прошло 1:00" in out
    assert "осталось ~3:00" in out


def test_timing_no_eta_at_zero_pct_or_complete():
    now = 1000.0
    j0 = {"started": now - 10.0, "stage": "План: 8 кусков"}  # pct=3 -> tiny eta ok
    assert "прошло 0:10" in HOST._job_timing(j0, now=now)
    assert HOST._job_timing({}, now=now) == ""  # no started -> no timer
    assert HOST._job_timing({"started": "garbage"}, now=now) == ""


def test_backend_jobs_carry_started_epoch():
    """The timer relies on the backend field - contract it."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "studio.py"), encoding="utf-8") as f:
        src = f.read()
    assert '"started": time.time()' in src, \
        "ACTIVE_JOBS должен нести started (epoch) - на нём строится UI-таймер"
