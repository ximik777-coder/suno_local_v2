#!/usr/bin/env python3
"""Suno Local Desktop Launcher (Stage 5).

One command that does everything the old .bat did, plus:
- environment check (Python, GPU/VRAM, models, engine executables, ports)
- engine startup with real /health polling (no blind "timeout /t 3")
- unified logs/ directory, PID files for process management
- graceful stop of every child on Ctrl+C or `launcher.py --stop`
- `--check` mode: verify the environment without starting anything

Usage:
  python launcher.py              # full startup
  python launcher.py --check      # environment check only
  python launcher.py --stop       # stop running engines/studio
"""

import argparse
import atexit
import ctypes
import importlib.util
import json
import environment_check as _envcheck
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request

from version import STUDIO_VERSION

BASE = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(BASE, "logs")
ENGINE_WAIT_S = 300.0   # Q8_0 model load into VRAM can be slow
STUDIO_WAIT_S = 60.0
STOP_GRACE_S = 8.0

YUE_EXE_CANDIDATES = ("yue2-server.exe", "yue-server.exe")


def _find_yue_exe():
    for name in YUE_EXE_CANDIDATES:
        p = os.path.join(BASE, "engine_win", name)
        if os.path.exists(p):
            return p
    return os.path.join(BASE, "engine_win", YUE_EXE_CANDIDATES[-1])


YUE_EXE = _find_yue_exe()
ACE_EXE = os.path.join(BASE, "acestep", "ace-server.exe")


AUDIOCPP_EXE_CANDIDATES = ("audiocpp-server.exe", "audiocpp_server.exe")


def _find_audiocpp_exe():
    """audio.cpp (0xShug0): опциональный третий движок (HeartMuLa / MiniMax Music 3
    / Stable Audio 3 / MuLaCover на ggml-CUDA). Флаги сервера зависят от сборки —
    при расхождении правится тут, на остальной конвейер движок не влияет."""
    env = os.environ.get("AUDIOCPP_EXE")
    if env:
        return env
    for name in AUDIOCPP_EXE_CANDIDATES:
        p = os.path.join(BASE, "engine_win", name)
        if os.path.exists(p):
            return p
    return os.path.join(BASE, "engine_win", AUDIOCPP_EXE_CANDIDATES[0])


AUDIOCPP_EXE = _find_audiocpp_exe()

# CUDA runtime DLLs the engine needs next to yue-server.exe. The engine zip
# does NOT ship them (STATUS_DLL_NOT_FOUND 0xC0000135 without any message).
CUDA_DLLS = ["cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll"]

YUE_MODELS = [
    "models/YuE2-3B-Q8_0.gguf",
    "models/YuE2-Vae-F32.gguf",
    "models/yue2-mothersuperior-realaudio-tokenizer-v4-Q8_0.gguf",
    "models/MERT-v2-FullSong-Q8_0.gguf",  # tokenizer GGUF expects it beside it, no MERT = every /tokenize job fails
    "models/SheetSage2-Q8_0.gguf",
]

ACE_MODELS = [
    "acestep-5Hz-lm-4B-Q8_0.gguf",
    "Qwen3-Embedding-0.6B-Q8_0.gguf",
    "acestep-v15-turbo-Q8_0.gguf",
    "vae-BF16.gguf",
]


YUE_MAX_SEQ = os.environ.get("YUE_MAX_SEQ", "12288")


def yue_cmd():
    return [YUE_EXE,
            "--model", "models/YuE2-3B-Q8_0.gguf",
            "--vae", "models/YuE2-Vae-F32.gguf",
            "--tokenizer", "models/yue2-mothersuperior-realaudio-tokenizer-v4-Q8_0.gguf",
            "--transcriber", "models/SheetSage2-Q8_0.gguf",
            "--max-seq", YUE_MAX_SEQ,
            "--port", "8087"]


def spec_yue():
    return {"name": "YuE2 CUDA Engine", "port": 8087, "path": "/health",
            "required": True, "cmd": yue_cmd(), "cwd": BASE,
            "models": YUE_MODELS}


def spec_ace():
    return {"name": "ACE-Step Engine", "port": 8089, "path": "/health",
            "required": False, "cmd": [ACE_EXE, "--models", "models",
                                       "--host", "127.0.0.1", "--port", "8089"],
            "cwd": os.path.join(BASE, "acestep"), "exe": ACE_EXE,
            "models": [f"acestep/models/{n}" for n in ACE_MODELS]}


def spec_audiocpp():
    return {"name": "audio.cpp Engine", "port": 8091, "path": "/health",
            "required": False, "cmd": [AUDIOCPP_EXE, "--host", "127.0.0.1",
                                       "--port", "8091"],
            "cwd": BASE, "exe": AUDIOCPP_EXE}


def spec_studio():
    return {"name": "Studio", "port": 8088, "path": "/api/health",
            "required": True, "cmd": [sys.executable, "-u", os.path.join(BASE, "studio.py")],
            "cwd": BASE}


def _http_ok(url, timeout=2.0):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def port_listening(port, host="127.0.0.1"):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(0.5)
    try:
        return s.connect_ex((host, port)) == 0
    finally:
        s.close()


def _vram_used_mib():
    """Total VRAM currently used (MiB) via nvidia-smi; None if unavailable."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def wait_vram_free(max_wait_s=90.0, ceiling_mib=1500):
    """Wait for the Windows driver to actually release VRAM after a restart.

    A yue-server killed moments ago can leave its VRAM booked for tens of
    seconds; starting the engine into a still-busy GPU crashes the CUDA
    self-test silently (the classic 'died at [Load] Self-test' log). Poll
    nvidia-smi until the GPU is free enough, then return.
    """
    if shutil.which("nvidia-smi") is None:
        return
    t0 = time.monotonic()
    first = _vram_used_mib()
    if first is None or first <= ceiling_mib:
        return
    print(f"  [..] VRAM busy ({first} MiB) - waiting for the driver to release it...")
    while time.monotonic() - t0 < max_wait_s:
        time.sleep(3.0)
        used = _vram_used_mib()
        if used is None or used <= ceiling_mib:
            print(f"  [OK] VRAM released ({used} MiB) after {int(time.monotonic() - t0)}s")
            return
    print(f"  [!!] VRAM still busy ({_vram_used_mib()} MiB) after {int(max_wait_s)}s - trying anyway")


def _pidfile_path(spc):
    return os.path.join(LOG_DIR, f"{spc['name'].replace(' ', '_').lower()}.pid")


def _clear_pidfile(spc):
    """Remove a stale pid file so the UI reports the true engine state."""
    try:
        os.remove(_pidfile_path(spc))
    except OSError:
        pass


def start_engine_resilient(spc, attempts=3):
    """Start the CUDA engine, tolerating the classic silent crash on the CUDA
    self-test right after a restart (VRAM not yet released by the driver).

    Up to `attempts` tries; between tries: free the port, clear the stale
    pidfile and wait for VRAM to drain. Returns (proc, healthy).
    """
    hint = "first start loads the model into VRAM (1-3 min) - silence is normal, do not press Ctrl+C"
    for i in range(1, attempts + 1):
        if i > 1:
            print(f"  [..] {spc['name']}: start attempt {i}/{attempts} "
                  f"(the usual suspect is VRAM not yet released by the driver)")
        wait_vram_free()
        proc = start_proc(spc)
        if wait_health(spc["port"], spc["path"], proc, ENGINE_WAIT_S, spc["name"], hint):
            return proc, True
        print(f"  [!!] {spc['name']}: start attempt {i} failed")
        _free_port(spc["port"])
        _clear_pidfile(spc)
    return None, False


def wait_health(port, path, proc=None, wait_s=STUDIO_WAIT_S, name="", hint=""):
    """Poll http://127.0.0.1:{port}{path} until 200, deadline, or proc death.

    Prints a heartbeat every 10s so the user can see the launcher is alive
    (first model load can take a few minutes of silence).
    """
    url = f"http://127.0.0.1:{port}{path}"
    deadline = time.monotonic() + wait_s
    t0 = time.monotonic()
    last_beat = t0
    if hint:
        print(f"  [..] {name}: {hint}")
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            print(f"  [!!] {name}: process exited with code {proc.returncode}")
            return False
        if _http_ok(url):
            return True
        now = time.monotonic()
        if now - last_beat >= 10.0:
            last_beat = now
            print(f"  [..] {name}: waiting for health on port {port}... ({int(now - t0)}s)")
        time.sleep(1.0)
    print(f"  [!!] {name}: no response from {url} after {int(wait_s)}s")
    return False


def _cuda_dlls_missing():
    """Return list of missing CUDA runtime DLLs next to the engine exe."""
    if os.name != "nt":
        return list()
    d = os.path.dirname(YUE_EXE)
    if not os.path.isdir(d):
        return list()
    return [dll for dll in CUDA_DLLS if not os.path.exists(os.path.join(d, dll))]


def _running_version(port, path):
    """Version stamp of the process that already owns the port ('' if unknown)."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=3) as r:
            d = json.loads(r.read().decode("utf-8"))
            return (d or {}).get("version") or ""
    except Exception:
        return ""


def _free_port(port):
    """Kill stale processes still listening on the port (zombie engines).

    Windows: netstat -ano -> taskkill. POSIX: pids from lsof/fuser -> SIGKILL.
    """
    pids = set()
    try:
        if os.name == "nt":
            out = subprocess.run(["netstat", "-ano", "-p", "tcp"],
                                 capture_output=True, text=True, timeout=10).stdout
            for line in out.splitlines():
                parts = line.split()
                if len(parts) >= 5 and parts[3].upper() == "LISTENING" \
                        and parts[1].endswith(f":{port}"):
                    pids.add(parts[4])
        else:
            out = subprocess.run(["lsof", "-t", "-i", f"tcp:{port}"],
                                 capture_output=True, text=True, timeout=10).stdout
            pids = {p.strip() for p in out.split() if p.strip().isdigit()}
    except Exception:
        pass
    for pid in pids:
        print(f"  [..] freeing port {port}: killing stale pid {pid}")
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/F", "/PID", pid],
                               capture_output=True, timeout=10)
            else:
                os.kill(int(pid), signal.SIGKILL)
        except Exception:
            pass
    if pids:
        time.sleep(1.0)


def _gpu_info():
    """Return (name, used_mi, total_mi) or None if nvidia-smi is unavailable.

    A frozen nvidia-smi (engines chewing the GPU) must never hang the
    launcher: the 3s timeout is enforced and any failure returns None.
    """
    exe = shutil.which("nvidia-smi") or (r"C:\Windows\System32\nvidia-smi.exe" if os.name == "nt" else None)
    if not exe or not os.path.exists(exe):
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3).stdout
        parts = out.strip().splitlines()[0].split(", ")
        return (parts[0], float(parts[1]), float(parts[2]))
    except subprocess.TimeoutExpired:
        print("  [!!] nvidia-smi timed out (GPU busy?) - skipping GPU info")
        return None
    except Exception:
        return None


def environment_check(specs):
    """Returns (rows, required_ok). rows: (status, label, detail)."""
    rows = list()
    ok = True

    v = sys.version_info
    rows.append(("OK" if v >= (3, 9) else "!!", "Python",
                 f"{v.major}.{v.minor}.{v.micro}" + ("" if v >= (3, 9) else " (need 3.9+)")))
    if v < (3, 9):
        ok = False

    gpu = _gpu_info()
    if gpu:
        rows.append(("OK", "GPU", f"{gpu[0]}, VRAM {gpu[1]:.0f}/{gpu[2]:.0f} MiB"))
    else:
        rows.append(["--", "GPU", "nvidia-smi not found - engines will fail on generation"])

    for spc in specs:
        exe = spc.get("exe") or (spc["cmd"][0] if spc.get("cmd") else None)
        have = exe and (exe.startswith(sys.executable) or os.path.exists(str(exe)))
        if not have and spc.get("required"):
            rows.append(("!!", f"{spc['name']} exe", f"missing: {exe}"))
            ok = False
        elif not have:
            rows.append(("--", f"{spc['name']} exe", f"not found: {exe} (optional)"))
        else:
            rows.append(("OK", f"{spc['name']} exe", str(exe)))
            if spc.get("required") and spc["port"] == 8087:
                missing = _cuda_dlls_missing()
                if missing:
                    rows.append(("!!", "CUDA DLLs",
                                 f"missing in engine_win: {', '.join(missing)} "
                                 "(engine would die with 0xC0000135 - get them from "
                                 "NVIDIA redistrib 12.9.1: cudart + cublas, copy to engine_win)"))
                    ok = False
                else:
                    rows.append(("OK", "CUDA DLLs", "cudart/cublas present in engine_win"))
        for rel in spc.get("models", list()):
            p = os.path.join(BASE, rel)
            if os.path.exists(p):
                rows.append(("OK", "model", f"{rel} ({os.path.getsize(p) // (1024 * 1024)} MB)"))
            elif spc.get("required"):
                rows.append(("!!", "model", f"MISSING: {p}"))
                ok = False
            else:
                rows.append(("--", "model", f"missing (optional): {rel}"))
        if port_listening(spc["port"]):
            rows.append(("OK", "port", f"{spc['port']} already listening (will reuse)"))

    if importlib.util.find_spec("PySide6"):
        rows.append(("OK", "PySide6", "desktop UI available (--desktop)"))
    else:
        rows.append(("--", "PySide6", "not installed - browser UI (pip install PySide6)"))

    for rel in ("studio.py", "templates/create.html"):
        p = os.path.join(BASE, rel)
        if os.path.exists(p):
            rows.append(("OK", "file", rel))
        else:
            rows.append(("!!", "file", f"MISSING: {p}"))
            ok = False
    return rows, ok


def start_proc(spc):
    os.makedirs(LOG_DIR, exist_ok=True)
    log = open(os.path.join(LOG_DIR, f"{spc['name'].replace(' ', '_').lower()}.log"), "ab", buffering=0)
    log.write(f"\n===== start {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n".encode())
    proc = subprocess.Popen(
        spc["cmd"], cwd=spc.get("cwd", BASE), env=spc.get("env"),
        stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    pidfile = os.path.join(LOG_DIR, f"{spc['name'].replace(' ', '_').lower()}.pid")
    with open(pidfile, "w") as f:
        f.write(str(proc.pid))
    print(f"  [..] {spc['name']}: started pid {proc.pid}, log logs/{os.path.basename(log.name)}")
    return proc


def _pidfiles():
    out = list()
    if os.path.isdir(LOG_DIR):
        for fn in sorted(os.listdir(LOG_DIR)):
            if fn.endswith(".pid"):
                with open(os.path.join(LOG_DIR, fn)) as f:
                    try:
                        out.append((fn[:-4], int(f.read().strip())))
                    except Exception:
                        pass
    return out


def _alive(pid):
    """True if the process is running. Windows-safe: os.kill(pid, 0) would
    actually TERMINATE the process there (TerminateProcess), so use
    OpenProcess(SYNCHRONIZE) instead."""
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            k = ctypes.windll.kernel32
            SYNCHRONIZE = 0x00100000
            h = k.OpenProcess(SYNCHRONIZE, False, int(pid))
            if not h:
                return False
            k.CloseHandle(h)
            return True
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except (OSError, ProcessLookupError):
        return False


def stop_all(procs=None, grace=None):
    """Terminate children (given or from pid files). Safe to call twice."""
    if grace is None:
        grace = STOP_GRACE_S
    targets = list()
    for p in (procs or list()):
        targets.append((getattr(p, "pid", 0), p))
    if not targets:
        targets = [(pid, None) for _, pid in _pidfiles()]
    for pid, proc in targets:
        if not _alive(pid):
            continue
        print(f"  [..] stopping pid {pid}...")
        try:
            if proc is not None:
                proc.terminate()
            else:
                os.kill(pid, signal.SIGTERM)
        except Exception:
            pass
    deadline = time.monotonic() + grace
    for pid, proc in targets:
        while _alive(pid) and time.monotonic() < deadline:
            time.sleep(0.2)
        if _alive(pid):
            print(f"  [!!] pid {pid} did not stop, killing")
            try:
                if proc is not None:
                    proc.kill()
                else:
                    os.kill(pid, signal.SIGKILL)
            except Exception:
                pass
    if os.path.isdir(LOG_DIR):
        for fn in os.listdir(LOG_DIR):
            if fn.endswith(".pid"):
                try:
                    os.remove(os.path.join(LOG_DIR, fn))
                except Exception:
                    pass


_ACTIVE_PROCS = list()


def _console_ctrl(etype):
    """Windows console handler: CTRL_CLOSE_EVENT / CTRL_LOGOFF_EVENT /
    CTRL_SHUTDOWN_EVENT. The finally-block in cmd_run never runs when the
    console window is closed with the X button, so stop children here.
    Windows force-terminates us ~5s after this handler starts, hence the
    short grace period."""
    try:
        stop_all(_ACTIVE_PROCS, grace=3.0)
    except Exception:
        pass
    return False


def _install_console_cleanup():
    atexit.register(stop_all, _ACTIVE_PROCS)
    if os.name != "nt":
        return
    try:
        handler = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_uint)(_console_ctrl)
        if ctypes.windll.kernel32.SetConsoleCtrlHandler(handler, True):
            globals()["_CONSOLE_HANDLER"] = handler
    except Exception:
        pass


def cmd_check(specs):
    print("Suno Local - environment check")
    rows, ok = environment_check(specs)
    for st, label, detail in rows:
        print(f"  [{st}] {label:<12} {detail}")
    try:
        deep = _envcheck.run_checks()
        print("  ---- deep diagnostics (environment_check) ----")
        print(_envcheck.format_report(deep))
        ok = ok and deep.get("ok", False)
    except Exception as e:
        print(f"  [!!] deep diagnostics failed: {e}")
        ok = False
    print("RESULT:", "READY" if ok else "PROBLEMS FOUND (see [!!] rows)")
    return 0 if ok else 1


def cmd_stop(specs):
    print("Suno Local - stopping engines/studio")
    for name, pid in _pidfiles():
        print(f"  [..] pid file: {name} -> {pid}")
    stop_all()
    print("DONE")
    return 0


def _exe_missing(spc):
    """True if the spec's executable does not exist on disk.

    Engine specs whose cmd is the python interpreter itself always count as
    present. Used to skip optional engines (e.g. ACE-Step) instead of
    crashing with FileNotFoundError inside start_proc.
    """
    exe = spc.get("exe") or (spc["cmd"][0] if spc.get("cmd") else None)
    if not exe:
        return False
    exe = str(exe)
    if exe.startswith(sys.executable) or not os.path.dirname(exe):
        return False  # interpreter itself or a bare name resolved via PATH
    return not os.path.exists(exe)


def cmd_run(specs, desktop=False):
    print("=" * 58)
    print(" SUNO LOCAL STUDIO - LAUNCHER")
    print("=" * 58)
    rows, ok = environment_check(specs)
    for st, label, detail in rows:
        print(f"  [{st}] {label:<12} {detail}")
    if not ok:
        print("[!!] environment check failed - fix [!!] rows above (models: python download_all.py)")
        return 1
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(os.path.join(LOG_DIR, "launcher.pid"), "w") as f:
        f.write(str(os.getpid()))
    _install_console_cleanup()
    if desktop:
        for spc in specs:
            if spc["port"] == 8088:
                spc["env"] = dict(os.environ, STUDIO_NO_BROWSER="1")

    procs = list()  # (proc, spec) - studio.py reads specs to revive engines
    try:
        for spc in specs:
            if _exe_missing(spc):
                if spc.get("required", False):
                    raise RuntimeError(f"{spc['name']}: executable missing: {spc['cmd'][0]}")
                print(f"  [--] {spc['name']}: executable not found - skipping (optional)")
                continue
            if port_listening(spc["port"]):
                if _http_ok(f"http://127.0.0.1:{spc['port']}{spc['path']}"):
                    if spc["port"] == 8088 and _running_version(spc["port"], spc["path"]) != STUDIO_VERSION:
                        print("  [!!] Studio: port 8088 serves an OLD build (stale process from a previous install)")
                        print("  [..] stopping it and starting the current code")
                        _free_port(spc["port"])
                        if port_listening(spc["port"]):
                            print("  [!!] port 8088 still busy - close old windows or run: python launcher.py --stop")
                            continue
                    else:
                        print(f"  [OK] {spc['name']}: port {spc['port']} already healthy - reusing")
                        continue
                print(f"  [!!] {spc['name']}: port {spc['port']} busy but not healthy - clearing stale process")
                _free_port(spc["port"])
                if port_listening(spc["port"]):
                    print(f"  [!!] {spc['name']}: port {spc['port']} still busy - skipping ({spc['name']})")
                    if spc.get("required"):
                        raise RuntimeError(f"{spc['name']}: port {spc['port']} is stuck - see logs/, try 'python launcher.py --stop'")
                    continue
            if spc["port"] == 8087:
                proc, healthy = start_engine_resilient(spc)
                if proc is not None:
                    procs.append((proc, spc))
                    _ACTIVE_PROCS.append(proc)
                if not healthy:
                    raise RuntimeError(
                        "YuE2 CUDA Engine failed to start 3 times in a row "
                        "(classic VRAM-release crash on the CUDA self-test).\n"
                        "     -> Close GPU-heavy apps (browsers with video), wait 30 s, or reboot the PC, "
                        "then run start_suno.bat again.\n"
                        "     -> Details: logs/yue2_cuda_engine.log")
                print(f"  [OK] {spc['name']}: healthy on {spc['port']}")
            else:
                proc = start_proc(spc)
                procs.append((proc, spc))
                _ACTIVE_PROCS.append(proc)
                wait_s = STUDIO_WAIT_S if spc["port"] == 8088 else ENGINE_WAIT_S
                hint = "starting FastAPI backend" if spc["port"] == 8088 else ""
                if wait_health(spc["port"], spc["path"], proc, wait_s, spc["name"], hint):
                    print(f"  [OK] {spc['name']}: healthy on {spc['port']}")
                elif spc["required"]:
                    raise RuntimeError(f"{spc['name']} failed to start - see logs/")
                else:
                    print(f"  [--] {spc['name']}: not healthy - continuing without it")
        desk = None
        if desktop:
            if getattr(sys, "frozen", False):
                print("  [..] starting desktop UI (SunoLocal.exe)...")
                desk = start_proc({"name": "Desktop UI", "port": 0, "path": "",
                                   "required": True,
                                   "cmd": [sys.executable, "--qt-ui"],
                                   "cwd": BASE})
            elif importlib.util.find_spec("PySide6"):
                print("  [..] starting desktop UI...")
                desk = start_proc({"name": "Desktop UI", "port": 0, "path": "",
                                   "required": True,
                                   "cmd": [sys.executable, "-u", os.path.join(BASE, "desktop", "suno_app.py")],
                                   "cwd": BASE})
            else:
                print("  [--] PySide6 not installed - browser UI (pip install PySide6)")
        print("=" * 58)
        print(" READY: http://127.0.0.1:8088  (Ctrl+C to stop everything)")
        print("=" * 58)
        restarts = {"n": 0, "t": time.monotonic()}
        while True:
            time.sleep(2)
            if desk is not None and desk.poll() is not None:
                print("[..] desktop window closed - stopping backend")
                break
            for p, spc in list(procs):
                if p.poll() is None:
                    continue
                if spc["port"] == 8087:
                    now = time.monotonic()
                    if now - restarts["t"] > 600.0:
                        restarts["n"] = 0
                        restarts["t"] = now
                    restarts["n"] += 1
                    if restarts["n"] > 10:
                        _clear_pidfile(spc)
                        raise RuntimeError("yue engine died 10 times in 10 min - giving up (see logs/)")
                    print(f"[..] {spc['name']} exited (code {p.returncode}) - auto-restart #{restarts['n']}")
                    procs.remove((p, spc))
                    _clear_pidfile(spc)
                    _free_port(spc["port"])
                    wait_vram_free()
                    np = start_proc(spc)
                    procs.append((np, spc))
                    _ACTIVE_PROCS.append(np)
                    if wait_health(spc["port"], spc["path"], np, ENGINE_WAIT_S, spc["name"],
                                   "auto-restart: reloading model into VRAM (1-3 min)"):
                        print(f"  [OK] {spc['name']}: healthy again on port {spc['port']}")
                    else:
                        print(f"  [!!] {spc['name']}: not healthy after auto-restart - keep watching")
                    break
                raise RuntimeError(f"a child process exited (code {p.returncode}) - stopping all")
    except KeyboardInterrupt:
        print("\n[..] Ctrl+C - stopping engines and studio...")
    finally:
        stop_all(procs)
        try:
            os.remove(os.path.join(LOG_DIR, "launcher.pid"))
        except OSError:
            pass
        print("[OK] all stopped. Logs are in logs/")
    return 0


def run_qt_ui():
    try:
        from desktop.suno_app import main as ui_main
    except ImportError as e:
        print(f"[!!] PySide6 UI is not available in this build: {e}")
        return 1
    return ui_main() or 0


def main(argv=None):
    if "--qt-ui" in (argv if argv is not None else sys.argv[1:]):
        rest = [x for x in (argv if argv is not None else sys.argv[1:]) if x != "--qt-ui"]
        return run_qt_ui() if not rest else main(rest)
    ap = argparse.ArgumentParser(description="Suno Local Desktop Launcher")
    ap.add_argument("--check", action="store_true", help="environment check only, do not start")
    ap.add_argument("--stop", action="store_true", help="stop running engines/studio")
    ap.add_argument("--desktop", action="store_true",
                    help="run the native PySide6 window instead of the browser")
    a = ap.parse_args(argv)
    specs = [spec_yue(), spec_ace(), spec_audiocpp(), spec_studio()]
    if a.check:
        return cmd_check(specs)
    if a.stop:
        return cmd_stop(specs)
    return cmd_run(specs, desktop=a.desktop)


if __name__ == "__main__":
    sys.exit(main())
