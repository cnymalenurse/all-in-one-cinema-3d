# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""📄 Error reports - when a job fails, everything needed to repair it later is saved in one file:
Documents\\All In One Cinema 3D Deluxe - Restore\\Error reports\\<date time> <job> - <video>.txt (kept when
uninstalling)

What went wrong in plain words, the exact error and where in the program it happened (traceback), the settings of
the job, this PC (graphics card, memory, Windows, versions) and the last lines of the log before it happened.
Send the file (or paste it) to Claude to have the problem repaired. Nothing is uploaded by the program."""
import json
import os
import platform
import sys
import time
import traceback

KEEP = 200                     # newest reports kept
LOG_LINES = 200


def report_dir():
    """Documents\\All In One Cinema 3D Deluxe - Restore\\Error reports - outside the program, so uninstalling or
    reinstalling never deletes them (a problem can still be repaired later)."""
    from .learn_backup import _OVERRIDE
    if _OVERRIDE["dir"] is None:
        try:
            from .config import FOLDERS
            if FOLDERS.get("_test_reports"):
                d = FOLDERS["_test_reports"]
                os.makedirs(d, exist_ok=True)
                return d
        except Exception:       # noqa
            pass
    from .learn_backup import restore_root
    d = os.path.join(restore_root(), "Error reports")
    os.makedirs(d, exist_ok=True)
    return d


def _safe(s, n=60):
    return "".join(c if c.isalnum() or c in " ._-()" else "_" for c in str(s))[:n].strip() or "job"


def _settings_text(settings):
    if settings is None:
        return "(none)"
    try:
        import dataclasses
        d = dataclasses.asdict(settings)
    except Exception:       # noqa
        d = {k: v for k, v in getattr(settings, "__dict__", {}).items() if not k.startswith("__")}
    try:
        return json.dumps(d, indent=1, default=str, sort_keys=True)
    except Exception:       # noqa
        return str(d)


def _pc_text():
    lines = [f"Windows / OS: {platform.platform()}", f"Python: {sys.version.split()[0]}"]
    try:
        from .config import APP_VERSION
        lines.insert(0, f"Program: All In One Cinema 3D Deluxe {APP_VERSION}")
    except Exception:       # noqa
        pass
    try:
        from . import sysprofile
        p = sysprofile.get()
        lines += [p.describe(), p.settings_line()]
    except Exception:       # noqa
        pass
    try:
        import torch
        lines.append(f"PyTorch {torch.__version__}, CUDA {'yes' if torch.cuda.is_available() else 'no'}")
        if torch.cuda.is_available():
            lines.append(f"Graphics card: {torch.cuda.get_device_name(0)}")
    except Exception:       # noqa
        pass
    try:
        from .safety_guard import read_commit, read_ram
        c, r = read_commit(), read_ram()
        if c:
            lines.append(f"Virtual memory free / total: {c[0]:.1f} / {c[1]:.1f} GB")
        if r is not None:
            lines.append(f"RAM free: {r:.1f} GB")
    except Exception:       # noqa
        pass
    try:
        import shutil
        from .config import FOLDERS
        free = shutil.disk_usage(FOLDERS["temp"]).free / 1024 ** 3
        lines.append(f"Free space on the work drive: {free:.1f} GB")
    except Exception:       # noqa
        pass
    return "\n".join(lines)


def _log_tail(log_file, n=LOG_LINES):
    if not log_file or not os.path.exists(log_file):
        return "(no log file)"
    try:
        with open(log_file, encoding="utf-8", errors="replace") as f:
            return "".join(f.readlines()[-n:])
    except OSError:
        return "(log not readable)"


def write(job, video="", error=None, tb=None, settings=None, log_file=None, extra=""):
    """Save one error report -> its path. error: the exception (or a text); tb: its traceback text."""
    from .errors import friendly
    if isinstance(error, BaseException):
        reason = friendly(error)
        what = f"{type(error).__name__}: {error}"
        tb = tb or "".join(traceback.format_exception(type(error), error, error.__traceback__))
    else:
        reason = what = str(error or "unknown error")
    when = time.strftime("%Y-%m-%d %H:%M:%S")
    name = f"{time.strftime('%Y-%m-%d %H-%M-%S')} {_safe(job, 30)} - {_safe(os.path.basename(video) or 'job')}.txt"
    path = os.path.join(report_dir(), name)
    text = "\n".join([
        "All In One Cinema 3D Deluxe - ERROR REPORT",
        "=" * 60,
        f"When:   {when}",
        f"Job:    {job}",
        f"Video:  {video or '-'}",
        "",
        "WHAT WENT WRONG (in plain words)",
        reason,
        "",
        "THE ERROR",
        what,
        "",
        "WHERE IN THE PROGRAM (traceback)",
        (tb or "(no traceback)").rstrip(),
        "",
        "SETTINGS OF THE JOB",
        _settings_text(settings),
        "",
        "THIS PC",
        _pc_text(),
        "",
        ("MORE\n" + extra + "\n") if extra else "",
        f"THE LAST {LOG_LINES} LINES OF THE LOG",
        _log_tail(log_file),
        "",
        "HOW TO GET IT REPAIRED",
        "Send this file to Claude (or paste its text) and say what you were doing - everything needed to find "
        "and repair the problem is in it. Your video itself is not needed.",
    ])
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    _prune()
    return path


def _prune():
    try:
        d = report_dir()
        fs = sorted((os.path.join(d, f) for f in os.listdir(d) if f.endswith(".txt")), key=os.path.getmtime)
        for p in fs[:-KEEP]:
            os.remove(p)
    except OSError:
        pass


def listing(n=20):
    d = report_dir()
    fs = sorted((os.path.join(d, f) for f in os.listdir(d) if f.endswith(".txt")), key=os.path.getmtime,
                reverse=True)
    return fs[:n]


def open_path(p):
    try:
        os.startfile(p)         # noqa
        return True
    except Exception:       # noqa
        try:
            import subprocess
            subprocess.Popen(["xdg-open", p])
            return True
        except Exception:       # noqa
            return False
