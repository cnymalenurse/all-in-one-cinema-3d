"""Prepares this (fully installed) program folder to be packed into the OFFLINE installer.

Run by build_offline_installer.bat with the program's own Python (venv\\Scripts\\python.exe), after the normal
install and the full model download. It checks that everything the offline setup.exe must carry is here and
inside this folder, copies a few files into place, and writes installer\\offline\\offline_size.iss (the space
the install needs) for Inno Setup.

    python installer\\make_offline.py [--report installer\\offline\\models.json] [--allow-missing]

Exit code 0 = ready to pack, 2 = something is missing (listed), 1 = a real problem (not packable).
"""
import glob
import json
import os
import shutil
import subprocess
import sys

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)
OFF = os.path.join(APP, "installer", "offline")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# never packed: your own work, logs and temporary files
SKIP_DIRS = {"settings", "logs", "temp", "3D Movies", "Output", "signing"}
# downloads that are allowed to be missing (online-only extras)
ONLINE_ONLY = ("Space", "example photos")


def say(m=""):
    print(m, flush=True)


def size_of(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def check_python(problems):
    py = os.path.join(APP, "python", "python.exe")
    cfg = os.path.join(APP, "venv", "pyvenv.cfg")
    if not os.path.exists(py):
        problems.append("python\\python.exe is missing - the program's private Python must be in this folder "
                        "(run Repair / install.bat in this folder first).")
        return
    if not os.path.exists(cfg):
        problems.append("venv\\pyvenv.cfg is missing - run install.bat in this folder first.")
        return
    home = ""
    with open(cfg, encoding="utf-8-sig") as f:
        for line in f:
            k, _, v = line.partition("=")
            if k.strip().lower() == "home":
                home = v.strip()
    want = os.path.normcase(os.path.abspath(os.path.join(APP, "python")))
    if os.path.normcase(os.path.abspath(home)) != want:
        problems.append(f"the program's Python environment uses a Python OUTSIDE this folder ({home}). An offline "
                        "installer can only carry the private one: delete the venv folder and run install.bat "
                        "in this folder again, then build again.")


def check_files(problems):
    if not os.path.exists(os.path.join(APP, "ffmpeg", "bin", "ffmpeg.exe")):
        problems.append("ffmpeg\\bin\\ffmpeg.exe is missing - run install.bat in this folder first.")
    if not os.path.exists(os.path.join(OFF, "vc_redist.x64.exe")):
        problems.append("installer\\offline\\vc_redist.x64.exe is missing (the builder downloads it).")


def copy_demucs():
    """Demucs weights from the user's torch cache -> models/demucs (where the program looks now)."""
    try:
        from auto3d.demucs_run import use_app_hub
        hub = use_app_hub()
        n = len(glob.glob(os.path.join(hub, "checkpoints", "*.th")))
        say(f"  Demucs weights in the program folder: {n}")
    except Exception as e:      # noqa
        say(f"  Demucs: {type(e).__name__}: {e}")


def clean():
    """Leftover lock / partial download files are not packed."""
    n = 0
    for pat in ("**/*.lock", "**/*.part", "**/*.incomplete", "**/*.tmp"):
        for f in glob.glob(os.path.join(APP, "models", pat), recursive=True):
            try:
                os.remove(f)
                n += 1
            except OSError:
                pass
    for d in glob.glob(os.path.join(APP, "auto3d", "**", "__pycache__"), recursive=True):
        shutil.rmtree(d, ignore_errors=True)
    if n:
        say(f"  removed {n} leftover partial/lock file(s)")


def model_report(path, missing, problems=None):
    if not path or not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for r in json.load(f):
            if r["ok"] or any(w in r["item"] for w in ONLINE_ONLY):
                continue
            if r["item"].startswith("Colorize") and problems is not None:     # colour models are required
                problems.append(f"colour model missing: {r['item']} - {r['error']} (run the builder again)")
            else:
                missing.append(f"{r['item']} - {r['error']}")


def check_colour(problems):
    """Every colour model must be inside the offline installer (the program never downloads them)."""
    try:
        from auto3d.colorize import missing_models
        for name, _ in missing_models():
            problems.append(f"colour model not installed: {name} (run the builder again with internet)")
    except Exception as e:      # noqa
        say(f"  (colour model check skipped: {type(e).__name__})")


def self_test(problems):
    vpy = os.path.join(APP, "venv", "Scripts", "python.exe")
    if not os.path.exists(vpy):
        return
    r = subprocess.run([vpy, os.path.join(APP, "installer", "verify.py")], cwd=APP, capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    say(r.stdout[-3000:])
    if r.returncode != 0:
        problems.append("the self-test (verify.py) found a problem - see above.")


def write_size():
    os.makedirs(OFF, exist_ok=True)
    total = 0
    for name in os.listdir(APP):
        p = os.path.join(APP, name)
        if name in SKIP_DIRS or name == "installer":
            continue
        total += size_of(p) if os.path.isdir(p) else os.path.getsize(p)
    need_mb = int(total / 1024 / 1024 * 1.1) + 2048        # + 10 % and 2 GB working room
    with open(os.path.join(OFF, "offline_size.iss"), "w", encoding="ascii") as f:
        f.write(f"#define NeedMB {need_mb}\n#define BundleGB \"{total / 1024 ** 3:.0f}\"\n")
    return total


def main(argv):
    report = argv[argv.index("--report") + 1] if "--report" in argv else None
    say("=== Checking the program folder for the offline installer ===")
    problems, missing = [], []
    check_python(problems)
    check_files(problems)
    copy_demucs()
    clean()
    model_report(report, missing, problems)
    check_colour(problems)
    self_test(problems)
    total = write_size()
    say(f"\nEverything that will be packed: about {total / 1024 ** 3:.1f} GB")
    for name in ("python", "venv", "ffmpeg", "models"):
        say(f"  {name:8s} {size_of(os.path.join(APP, name)) / 1024 ** 3:6.1f} GB")
    if problems:
        say("\nCANNOT BUILD THE OFFLINE INSTALLER YET:")
        for p in problems:
            say("  ✗ " + p)
        return 1
    if missing:
        say("\nThese models are NOT downloaded (the offline install would have to download them later):")
        for m in missing:
            say("  ! " + m)
        return 0 if "--allow-missing" in argv else 2
    say("\n✓ Everything is here - ready to pack.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
