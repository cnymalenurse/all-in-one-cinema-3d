# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Entry point. No arguments -> GUI.  With arguments -> command line converter."""
from auto3d.timefmt import dhms as _dhms  # ⏱ 0D 01H 23M 45S
import argparse
import os
import sys

# Started with pythonw.exe (desktop icon) there is no console: sys.stdout / sys.stderr are None, and download
# progress bars (tqdm in huggingface_hub) or other libraries that write to them would fail or stall.
for _n in ("stdout", "stderr"):
    if getattr(sys, _n) is None:
        setattr(sys, _n, open(os.devnull, "w", encoding="utf-8"))
    else:       # a Windows console / redirected file may use a code page without emoji: never crash on them
        try:
            getattr(sys, _n).reconfigure(errors="replace")
        except Exception:
            pass


def cli_tab(argv):
    """⌨ Any tab from a script / a Windows scheduled task:
        python -m auto3d --tab colorize --recipe "Noir" D:\\Movies\\*.mkv -o D:\\Done
        python -m auto3d --list-recipes"""
    import glob
    from . import engines, recipes
    from .timefmt import dhms
    ap = argparse.ArgumentParser(prog="AllInOneCinema3DDeluxe", description="Run any tab without the window")
    ap.add_argument("inputs", nargs="*", help="video files (wildcards like *.mkv work)")
    ap.add_argument("--tab", default=None, help="3d, colorize, restore, upscale, allinone, audio")
    ap.add_argument("--recipe", default=None, help="a recipe saved in the program (📋), or a .a3drecipe file")
    ap.add_argument("-o", "--output-dir", default="")
    ap.add_argument("--list-recipes", action="store_true")
    a = ap.parse_args(argv)
    if a.list_recipes:
        for r in recipes.listing():
            print(f"{r['tab']:9}  {r['name']}  ({r.get('saved', '')})")
        return 0
    rec = recipes.load(a.recipe) if a.recipe else None
    tab = engines.key(a.tab or (rec or {}).get("tab") or "")
    if tab not in engines.TABS:
        print("Choose a tab with --tab (" + ", ".join(engines.TABS) + ") or a --recipe.")
        return 2
    if rec and rec["tab"] != tab:
        print(f"The recipe '{rec['name']}' is for the {rec['tab']} tab, not {tab}.")
        return 2
    settings = recipes.settings_of(rec) if rec else engines.settings_from(tab)
    files = []
    for i in a.inputs:
        files += sorted(glob.glob(i)) if any(c in i for c in "*?[") else [i]
    if not files:
        print("No video files given.")
        return 2
    failed = 0
    for src in files:
        print(f"▶ {engines.TABS[tab][0]}: {src}")
        import time as _t
        t0 = _t.time()

        def prog(**k):
            if "fraction" in k:
                print(f"\r  {k.get('stage', '')[:50]:50} {k['fraction']:6.1%}  ETA {dhms(k.get('eta'))}   ",
                      end="", flush=True)
        try:
            out = engines.run(tab, src, settings, a.output_dir, log=lambda m: print("\n  " + str(m)), progress=prog)
            print(f"\n✓ {out}  (⏱ {dhms(_t.time() - t0)})")
        except Exception as e:      # noqa
            failed += 1
            try:
                from .error_report import write
                rep = write(f"Command line ({tab})", src, e, settings=settings)
            except Exception:       # noqa
                rep = None
            print(f"\n✕ {src}: {e}" + (f"\n  📄 {rep}" if rep else ""))
    return 1 if failed else 0


def cli(argv):
    if "--update-selftest" in argv:                  # ⬆ used to test an update before it is installed
        from .updater import run_selftest
        return run_selftest()
    if any(x in argv for x in ("--tab", "--recipe", "--list-recipes")):
        return cli_tab(argv)
    from .config import AUTO, DEPTH_MODELS, FORMATS, PRESETS, JobSettings
    ap = argparse.ArgumentParser(prog="AllInOneCinema3DDeluxe", description="Convert 2D movies to Full SBS 3D")
    ap.add_argument("inputs", nargs="+", help="movie files")
    ap.add_argument("-o", "--output-dir", default="")
    ap.add_argument("-p", "--preset", choices=list(PRESETS), default="cinema")
    ap.add_argument("-m", "--model", choices=["auto", "small", "base", "large"], default="auto")
    ap.add_argument("--half-sbs", action="store_true")
    ap.add_argument("--format", choices=["full_sbs", "half_sbs", "full_ou", "half_ou", "lkg_portrait", "lkg_landscape"], default=None,
                    help="3D layout (overrides --half-sbs)")
    ap.add_argument("--mp4", action="store_true", help="MP4 file (the default)")
    ap.add_argument("--mkv", action="store_true", help="MKV file instead of MP4")
    ap.add_argument("--size-gb", type=float, default=5.0, help="3.0 - 5.0")
    ap.add_argument("--device", choices=["auto", "cuda", "directml", "cpu"], default="auto")
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--no-auto", action="store_true")
    a = ap.parse_args(argv)
    models = list(DEPTH_MODELS)
    s = JobSettings(preset=a.preset,
                    model={"auto": AUTO, "small": models[0], "base": models[1], "large": models[2]}[a.model],
                    output_format=a.format or ("half_sbs" if a.half_sbs else "full_sbs"),
                    container="mkv" if a.mkv else "mp4", target_size_gb=a.size_gb, device=a.device,
                    strength=a.strength, auto_adjust=not a.no_auto)
    from .pipeline import Converter

    def prog(**k):
        if "fps" in k:
            print(f"\r{k['frame']}/{k['total']}  {k['fps']:.1f} fps  ETA {_dhms(k['eta'])}   ",
                  end="", flush=True)
    tag = {"normal": "3D", "cinema": "3D Cinema", "popout": "3D PopOut"}[s.preset]
    for src in a.inputs:
        base = os.path.splitext(os.path.basename(src))[0]
        from .config import MULTIVIEW
        name = (f"{base} ({tag} glasses-free)_{FORMATS[s.output_format][1]}" if s.output_format in MULTIVIEW
                else f"{base} ({tag} {FORMATS[s.output_format][1]})")
        out = os.path.join(a.output_dir or os.path.dirname(os.path.abspath(src)), f"{name}.{s.container}")
        Converter(s, log=lambda m: print("\n" + m), progress=prog).convert(src, out)


def missing_components():
    """Return a list of missing pieces (checked before the GUI loads)."""
    import importlib.util
    from .config import APP_DIR
    missing = []
    for mod, label in (("torch", "PyTorch"), ("transformers", "transformers"),
                       ("customtkinter", "customtkinter"), ("PIL", "Pillow"),
                       ("huggingface_hub", "huggingface_hub"), ("onnxruntime", "ONNX Runtime (colorizer)")):
        if importlib.util.find_spec(mod) is None:
            missing.append(label)
    try:
        from .ffmpeg_io import ffmpeg_bin, ffprobe_bin
        ffmpeg_bin(), ffprobe_bin()
    except Exception:
        missing.append("ffmpeg")
    return missing


def run_repair(missing):
    """Ask the user, then run the component installer in a console window."""
    import subprocess
    import tkinter as tk
    from tkinter import messagebox
    from .config import APP_DIR
    root = tk.Tk()
    root.withdraw()
    ok = messagebox.askyesno(
        "All In One Cinema 3D Deluxe",
        "Some components needed by All In One Cinema 3D Deluxe are missing:\n\n  - " + "\n  - ".join(missing) +
        "\n\nDownload and install them automatically now?\n(This can take 10-30 minutes.)")
    root.destroy()
    if not ok:
        return False
    for cand in (os.path.join(APP_DIR, "setup", "setup.ps1"), os.path.join(APP_DIR, "installer", "setup.ps1")):
        if os.path.exists(cand):
            subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", cand,
                            "-AppDir", APP_DIR], creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))
            return True
    messagebox.showerror("All In One Cinema 3D Deluxe", "The repair script was not found. Please reinstall All In One Cinema 3D Deluxe.")
    return False


def _crash_report(exc_text):
    """The program could not start: write logs\\crash-<date>.txt and SHOW the error (with pythonw.exe from the
    desktop icon there is no console, so without this the program would just silently not open)."""
    path = ""
    try:
        import time
        app_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        logs = os.path.join(app_dir, "logs")
        os.makedirs(logs, exist_ok=True)
        path = os.path.join(logs, time.strftime("crash-%Y-%m-%d_%H-%M-%S.txt"))
        with open(path, "w", encoding="utf-8") as f:
            f.write("All In One Cinema 3D Deluxe could not start.\n\nPython: " + sys.version + "\n" +
                    "Program: " + sys.executable + "\n\n" + exc_text)
    except Exception:
        pass
    try:
        import tkinter as tk
        from tkinter import messagebox
        r = tk.Tk()
        r.withdraw()
        messagebox.showerror("All In One Cinema 3D Deluxe - could not start",
                             "All In One Cinema 3D Deluxe could not start because of this error:\n\n" +
                             exc_text.strip().splitlines()[-1][:400] +
                             ("\n\nThe full details are saved in:\n" + path if path else "") +
                             "\n\nPlease send that file so it can be fixed. 'Repair All In One Cinema 3D Deluxe "
                             "components' in the Start menu fixes most install problems.")
        r.destroy()
    except Exception:
        pass


def main():
    try:
        _main()
    except SystemExit:
        raise
    except BaseException:           # noqa - anything at all: never close silently
        import traceback
        _crash_report(traceback.format_exc())


def _main():
    if sys.argv[1:2] == ["--selftest"]:
        from .selftest import main as selftest_main
        sys.exit(selftest_main())
    if len(sys.argv) == 2 and sys.argv[1].lower().endswith(".ac3d") and os.path.exists(sys.argv[1]):
        try:                        # 💾 double-clicked project file: open it in the program
            from .project import prepare_open
            prepare_open(None, os.path.abspath(sys.argv[1]))
        except Exception:
            pass
    elif len(sys.argv) > 1:
        rc = cli(sys.argv[1:])
        if rc:
            sys.exit(rc)
        return
    missing = missing_components()
    if missing:
        if not run_repair(missing):
            return
        missing = missing_components()
        if missing:
            import tkinter as tk
            from tkinter import messagebox
            r = tk.Tk(); r.withdraw()
            messagebox.showerror("All In One Cinema 3D Deluxe", "Still missing: " + ", ".join(missing) +
                                 "\nSee logs\\install-log.txt in the program folder.")
            return
        # restart with the freshly installed environment
        import subprocess
        venv_py = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               "venv", "Scripts", "pythonw.exe")
        if os.path.exists(venv_py) and os.path.abspath(sys.executable) != os.path.abspath(venv_py):
            subprocess.Popen([venv_py, "-m", "auto3d"])
            return
    _fix_onnxruntime()
    _fix_hub()
    from .gui import main as gui_main
    gui_main()


def _fix_hub():
    """An install where another library pulled in huggingface_hub 1.0+ (transformers 4.x then refuses to load
    and the depth models / Whisper stop working): put the right version back once, before opening."""
    try:
        from .pipenv import hub_mismatch, repair_hub
        if not hub_mismatch():
            return
        import tkinter as tk
        from tkinter import messagebox
        root = tk.Tk()
        root.withdraw()
        messagebox.showinfo("All In One Cinema 3D Deluxe", "A library version does not match (huggingface_hub).\n\n"
                                                    "It is fixed now (under a minute, one time). Press OK.")
        try:
            repair_hub(log=lambda m: None)
            messagebox.showinfo("All In One Cinema 3D Deluxe", "Fixed.")
        except Exception as e:      # noqa
            messagebox.showwarning("All In One Cinema 3D Deluxe", f"Could not fix it automatically:\n\n{str(e)[-300:]}"
                                   "\n\nUse 'Repair All In One Cinema 3D Deluxe components' in the Start menu.")
        root.destroy()
    except Exception:
        pass


def _fix_onnxruntime():
    """Existing installs may have an ONNX Runtime built for another CUDA than PyTorch (e.g. 1.27+ =
    CUDA 13 with PyTorch CUDA 12 -> 'cublas64_13.dll not found'). Fix it once, before the program opens."""
    try:
        from .ort_setup import mismatch, repair
        if not mismatch():
            return
        import tkinter as tk
        from tkinter import messagebox
        root = tk.Tk()
        root.withdraw()
        messagebox.showinfo("All In One Cinema 3D Deluxe", "The colorizer's GPU engine (ONNX Runtime) does not match your "
                                                    "PyTorch / CUDA version.\n\nIt is fixed now (about 1 minute, "
                                                    "one time). Press OK to continue.")
        try:
            repair(log=lambda m: None)
            messagebox.showinfo("All In One Cinema 3D Deluxe", "Fixed - the colorizer can use your NVIDIA graphics card.")
        except Exception as e:      # noqa
            messagebox.showwarning("All In One Cinema 3D Deluxe", "Could not fix ONNX Runtime automatically:\n\n"
                                   f"{str(e)[-300:]}\n\nUse 'Repair All In One Cinema 3D Deluxe components' in the "
                                   "Start menu. The program still works (the colorizer uses the CPU).")
        root.destroy()
    except Exception:
        pass


if __name__ == "__main__":
    main()
