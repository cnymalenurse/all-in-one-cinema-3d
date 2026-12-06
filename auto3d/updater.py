# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""⬆ Updates (version 1.3.0) - newer versions of the free things this program uses, tried and tested on YOUR PC
before you are told to install them, and ↶ undone with one click if you don't like the result.

What is checked (only things this program already uses - it can't judge models it has never heard of):
  • 🧠 the depth models you have downloaded (Hugging Face: a newer version of the same model);
  • 🎞 ffmpeg (a newer release of the build the program ships with);
  • 🐍 the Python packages in requirements.txt (within the versions the program is known to work with;
    torch is left to the installer - its graphics-card build must match your driver);
  • 📦 this program itself - from the GitHub page you enter (Updates window → "Program updates from").

How an update is tried before you hear about it:
  1. it is downloaded into a separate TRIAL folder - nothing in the program changes;
  2. it is tested here: a model must load on your graphics card and make a sensible depth picture (compared
     with the model you have now); ffmpeg must encode and decode a test clip; a package / a new program version
     must pass the program's quick self-test (--update-selftest) while using the trial copy;
  3. only an update that passed is shown as "✓ Ready - tested on your PC" with ⬆ Install.
Installing first saves the current files AND your settings (and makes a learning backup); ↶ Undo last update
puts them back exactly. What Claude learned is never undone (the learned files and the Restore folder are not
touched)."""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zipfile

from .config import APP_VERSION, FOLDERS

NO_WINDOW = 0x08000000 if os.name == "nt" else 0
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECK_DAYS = 7
NOT_PACKAGES = {"torch", "torchvision", "torchaudio", "torch-directml"}
FFMPEG_REPO = "BtbN/FFmpeg-Builds"
_LOCK = threading.Lock()


def _settings_file():
    return os.path.join(FOLDERS["settings"], "updates.json")


def state():
    try:
        with open(_settings_file(), encoding="utf-8") as f:
            return json.load(f)
    except Exception:       # noqa
        return {}


def save_state(st):
    os.makedirs(os.path.dirname(_settings_file()), exist_ok=True)
    tmp = _settings_file() + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(st, f, indent=1)
    os.replace(tmp, _settings_file())


def trial_root():
    return os.path.join(FOLDERS["temp"], "update_trials")


def backup_root():
    from .learn_backup import restore_root
    return os.path.join(restore_root(), "Update backups")


# ------------------------------------------------------------------ the internet (replaceable in tests)
def fetch_json(url, timeout=30):
    from .netguard import wait
    wait("the update check")                         # 🚦 never during a video job
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "AllInOneCinema3D-Deluxe-updater",
                                               "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def fetch_file(url, dest, log=print, stop=None):
    from .netguard import wait
    if not wait("the download", log, stop):          # 🚦 never during a video job
        raise InterruptedError
    from .hfget import fetch_url
    return fetch_url(url, dest, log=log, what="update", min_bytes=1000, stop=stop)


def _vt(v):
    """'v1.12.3' -> (1, 12, 3)"""
    return tuple(int(x) for x in re.findall(r"\d+", str(v))[:4]) or (0,)


# ------------------------------------------------------------------ 🧠 depth models
def hub_dir():
    return os.path.join(os.environ.get("HF_HOME") or FOLDERS["models"], "hub")


def _repo_dir(repo, hub=None):
    return os.path.join(hub or hub_dir(), "models--" + repo.replace("/", "--"))


def local_revision(repo, hub=None):
    try:
        with open(os.path.join(_repo_dir(repo, hub), "refs", "main"), encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return None


def check_models(log=print):
    from .config import MODEL_INFO
    out, seen = [], set()
    for name, info in MODEL_INFO.items():
        repo = info.get("repo")
        if not repo or repo in seen:
            continue
        seen.add(repo)
        have = local_revision(repo)
        if not have:                                    # not downloaded: nothing to update
            continue
        try:
            j = fetch_json(f"https://huggingface.co/api/models/{repo}")
        except Exception as e:      # noqa
            log(f"⬆ {name}: could not be checked ({type(e).__name__})")
            continue
        sha = j.get("sha")
        if sha and sha != have:
            out.append(dict(kind="model", key="model:" + repo, name=f"🧠 {name}", repo=repo, model=name,
                            old=have[:8], new=sha[:8], sha=sha, when=(j.get("lastModified") or "")[:10],
                            files=info.get("files")))
    return out


def _model_patterns(item):
    if item.get("files"):
        return list(item["files"])
    return ["*.json", "*.txt", "*.model", "*.safetensors"]


def _depth_of(path_or_repo, img):
    """A depth picture (H, W float) from a model folder - the program's own loader."""
    import numpy as np
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained(path_or_repo)
    m = AutoModelForDepthEstimation.from_pretrained(path_or_repo).to(dev).eval()
    with torch.no_grad():
        d = m(**{k: v.to(dev) for k, v in proc(images=img, return_tensors="pt").items()}).predicted_depth
    out = d.squeeze().float().cpu().numpy()
    del m
    if dev == "cuda":
        torch.cuda.empty_cache()
    return np.asarray(out, np.float32)


def test_picture():
    """A test picture with clear near / far (a floor going into the distance with objects on it)."""
    import numpy as np
    h, w = 384, 512
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.zeros((h, w, 3), np.float32)
    img[...] = (120 + 100 * (yy / h))[..., None] * np.array([0.6, 0.7, 0.8])
    for k in range(8):                                  # floor tiles getting smaller with distance
        img[(yy > h * 0.5) & (((xx / (12 + yy / 6)) + k).astype(int) % 2 == 0)] *= 0.85
    for cx, cy, r, c in ((140, 300, 70, (200, 60, 50)), (380, 250, 40, (60, 160, 70))):
        img[((xx - cx) ** 2 + (yy - cy) ** 2) < r * r] = c
    from PIL import Image
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def try_model(item, log=print, stop=None, depth_fn=None, download=None):
    """Download the new version into the trial folder and test it -> (ok, why)."""
    import numpy as np
    hub = os.path.join(trial_root(), "hub")
    os.makedirs(hub, exist_ok=True)
    if download is None:
        from huggingface_hub import snapshot_download

        def download():
            return snapshot_download(item["repo"], revision=item["sha"], cache_dir=hub,
                                     allow_patterns=_model_patterns(item))
    snap = download()
    item["trial"] = _repo_dir(item["repo"], hub)
    if item.get("files"):                               # ONNX models: they must at least load
        try:
            import onnx
            for f in item["files"]:
                if f.endswith(".onnx"):
                    onnx.load(os.path.join(snap, f), load_external_data=False)
            return True, "the model file loads"
        except Exception as e:      # noqa
            return False, f"the model file doesn't load ({type(e).__name__})"
    depth_fn = depth_fn or _depth_of
    img = test_picture()
    t0 = time.time()
    try:
        new = depth_fn(snap, img)
    except Exception as e:      # noqa
        return False, f"doesn't load on this PC ({type(e).__name__}: {str(e)[:120]})"
    secs = time.time() - t0
    if not np.isfinite(new).all() or float(new.std()) < 1e-6:
        return False, "makes an empty / broken depth picture"
    try:
        old = depth_fn(item["repo"], img)                # the version you have now
        import cv2
        new_r = cv2.resize(new, (old.shape[1], old.shape[0]))
        corr = float(np.corrcoef(new_r.ravel(), old.ravel())[0, 1])
        if not np.isfinite(corr) or abs(corr) < 0.8:
            return False, f"its depth is very different from the version you have (match {abs(corr):.2f})"
        return True, f"loads on this PC in {secs:.1f} s, depth matches the version you have ({abs(corr):.2f})"
    except Exception:       # noqa
        return True, f"loads on this PC in {secs:.1f} s and makes a sensible depth picture"


def install_model(item, rec):
    dst = _repo_dir(item["repo"])
    bak = os.path.join(rec["dir"], "model")
    if os.path.isdir(dst):
        shutil.move(dst, bak)
        rec["undo"].append(dict(op="move_back", src=bak, dst=dst))
    shutil.move(item["trial"], dst)


# ------------------------------------------------------------------ 🎞 ffmpeg
def ffmpeg_folder():
    from . import ffmpeg_io as fio
    return os.path.dirname(fio.ffmpeg_bin())


def local_ffmpeg():
    from . import ffmpeg_io as fio
    try:
        r = fio.run([fio.ffmpeg_bin(), "-version"])
        m = re.search(r"version n?(\d+\.\d+(?:\.\d+)?)", r.stdout or "")
        return m.group(1) if m else None
    except Exception:       # noqa
        return None


def check_ffmpeg(log=print):
    have = local_ffmpeg()
    if not have or os.name != "nt":
        return []
    try:
        j = fetch_json(f"https://api.github.com/repos/{FFMPEG_REPO}/releases/latest")
    except Exception as e:      # noqa
        log(f"⬆ ffmpeg: could not be checked ({type(e).__name__})")
        return []
    best = None
    for a in j.get("assets") or []:
        m = re.match(r"ffmpeg-n(\d+\.\d+)-latest-win64-gpl-[\d.]+\.zip$", a.get("name", ""))
        if m and (best is None or _vt(m.group(1)) > _vt(best[0])):
            best = (m.group(1), a.get("browser_download_url"))
    if best and _vt(best[0]) > _vt(have)[:2]:
        return [dict(kind="ffmpeg", key="ffmpeg", name="🎞 ffmpeg", old=have, new=best[0], url=best[1],
                     when=(j.get("published_at") or "")[:10])]
    return []


def test_ffmpeg(folder):
    """A 2-second test clip encoded and decoded with the new ffmpeg (and the graphics card's encoder, if any)."""
    exe = os.path.join(folder, "ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    if not os.path.exists(exe):
        return False, "ffmpeg.exe is missing in the download"
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "t.mkv")
        r = subprocess.run([exe, "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=24:d=2", "-c:v",
                            "libx264", out], capture_output=True, text=True, creationflags=NO_WINDOW)
        if r.returncode != 0 or not os.path.exists(out):
            return False, "it can't encode a test clip: " + (r.stderr or "")[-160:]
        r = subprocess.run([exe, "-v", "error", "-i", out, "-f", "null", "-"], capture_output=True, text=True,
                           creationflags=NO_WINDOW)
        if r.returncode != 0:
            return False, "it can't decode the test clip"
        from . import ffmpeg_io as fio
        hw = [e for e in ("hevc_nvenc", "hevc_amf", "hevc_qsv") if fio.encoder_works(e)]
        for e in hw:                                     # what works now must still work
            r = subprocess.run([exe, "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=24:d=1", "-c:v", e,
                                os.path.join(tmp, "h.mkv")], capture_output=True, text=True, creationflags=NO_WINDOW)
            if r.returncode != 0:
                return False, f"your graphics card's encoder ({e}) doesn't work with it"
    return True, "encodes and decodes a test clip" + (" (graphics card encoder too)" if hw else "")


def try_ffmpeg(item, log=print, stop=None):
    d = os.path.join(trial_root(), "ffmpeg")
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d, exist_ok=True)
    z = os.path.join(d, "ffmpeg.zip")
    fetch_file(item["url"], z, log=log, stop=stop)
    with zipfile.ZipFile(z) as zf:
        zf.extractall(d)
    os.remove(z)
    binf = next((os.path.join(r, "") for r, _, fs in os.walk(d) if "ffmpeg.exe" in fs or "ffmpeg" in fs), None)
    if not binf:
        return False, "ffmpeg.exe is missing in the download"
    item["trial"] = binf
    return test_ffmpeg(binf)


def install_ffmpeg(item, rec):
    dst = ffmpeg_folder()
    bak = os.path.join(rec["dir"], "ffmpeg")
    shutil.copytree(dst, bak)
    rec["undo"].append(dict(op="copy_back", src=bak, dst=dst))
    for f in os.listdir(item["trial"]):
        if os.path.isfile(os.path.join(item["trial"], f)):
            shutil.copy2(os.path.join(item["trial"], f), os.path.join(dst, f))


# ------------------------------------------------------------------ 🐍 Python packages
def requirements():
    """[(name, spec)] from requirements.txt (torch is the installer's job)."""
    out = []
    try:
        for line in open(os.path.join(ROOT, "requirements.txt"), encoding="utf-8"):
            line = line.split("#")[0].strip()
            m = re.match(r"([A-Za-z0-9_.\-]+)\s*(.*)", line)
            if m and m.group(1).lower() not in NOT_PACKAGES:
                out.append((m.group(1), m.group(2).replace(" ", "")))
    except OSError:
        pass
    return out


def allowed(version, spec):
    """Is version inside the spec ('>=4.50,<5')?"""
    for part in [p for p in spec.split(",") if p]:
        m = re.match(r"(>=|<=|==|<|>|!=|~=)(.+)", part)
        if not m:
            continue
        op, v = m.group(1), _vt(m.group(2))
        x = _vt(version)
        ok = {">=": x >= v, "<=": x <= v, "==": x[:len(v)] == v, "<": x < v, ">": x > v, "!=": x != v,
              "~=": x >= v and x[:len(v) - 1] == v[:len(v) - 1]}[op]
        if not ok:
            return False
    return True


def _norm(n):
    return re.sub(r"[-_.]+", "-", n).lower()


def compatible(name, version, dists=None):
    """Does every other installed package accept this version? (transformers 4 needs huggingface_hub below 1.0 …)"""
    from importlib import metadata
    want = _norm(name)
    for d in dists if dists is not None else metadata.distributions():
        for req in (d.requires or []):
            r = req.split(";")[0].strip()
            if "extra ==" in req:
                continue
            m = re.match(r"([A-Za-z0-9_.\-]+)\s*(?:\[[^\]]*\])?\s*\(?([^)]*)\)?", r)
            if m and _norm(m.group(1)) == want and m.group(2).strip() and not allowed(version, m.group(2).replace(" ", "")):
                return False
    return True


def check_packages(log=print):
    from importlib import metadata
    out = []
    for name, spec in requirements():
        try:
            have = metadata.version(name)
        except Exception:       # noqa
            continue
        try:
            j = fetch_json(f"https://pypi.org/pypi/{name}/json")
        except Exception as e:      # noqa
            log(f"⬆ {name}: could not be checked ({type(e).__name__})")
            continue
        good = [v for v, files in (j.get("releases") or {}).items()
                if files and not re.search(r"[a-zA-Z]", v) and allowed(v, spec)
                and not all(f.get("yanked") for f in files) and compatible(name, v)]
        if not good:
            continue
        best = max(good, key=_vt)
        if _vt(best) > _vt(have):
            out.append(dict(kind="package", key="pkg:" + name, name=f"🐍 {name}", pkg=name, old=have, new=best))
    return out


def selftest(extra_path=None, program=None, timeout=600):
    """The program's own self-test in a separate Python - using the trial copy first. -> (ok, why)"""
    env = dict(os.environ)
    paths = [p for p in (extra_path, program or ROOT) if p]
    env["PYTHONPATH"] = os.pathsep.join(paths + [env.get("PYTHONPATH", "")]).strip(os.pathsep)
    try:
        r = subprocess.run([sys.executable, "-m", "auto3d", "--update-selftest"], capture_output=True, text=True, env=env,
                           cwd=program or ROOT, timeout=timeout, creationflags=NO_WINDOW)
    except subprocess.TimeoutExpired:
        return False, "the self-test took too long"
    txt = (r.stdout or "") + (r.stderr or "")
    if r.returncode == 0 and "SELFTEST OK" in txt:
        return True, "the program's self-test passed with it"
    bad = [ln for ln in txt.splitlines() if "✕" in ln or "Error" in ln][-2:]
    return False, "the program's self-test failed: " + ("; ".join(bad) or txt.strip()[-200:])


def try_package(item, log=print, stop=None):
    d = os.path.join(trial_root(), "pkg_" + item["pkg"])
    shutil.rmtree(d, ignore_errors=True)
    r = subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--target", d,
                        f"{item['pkg']}=={item['new']}"], capture_output=True, text=True, creationflags=NO_WINDOW)
    if r.returncode != 0:
        return False, "it could not be downloaded: " + (r.stderr or "").strip()[-160:]
    item["trial"] = d
    return selftest(extra_path=d)


def install_package(item, rec):
    rec["undo"].append(dict(op="pip", pkg=item["pkg"], version=item["old"]))
    r = subprocess.run([sys.executable, "-m", "pip", "install", f"{item['pkg']}=={item['new']}"], capture_output=True,
                       text=True, creationflags=NO_WINDOW)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or "pip failed").strip()[-200:])


# ------------------------------------------------------------------ 📦 the program itself
def program_source():
    """Your setting, else the page the program was published from (auto3d/update_source.txt, put in by 🌐 Publish)."""
    s = (state().get("source") or "").strip().strip("/")
    if not s:
        try:
            with open(os.path.join(ROOT, "auto3d", "update_source.txt"), encoding="utf-8") as f:
                s = f.read().strip().strip("/")
        except OSError:
            s = ""
    if re.search(r"/all-in-one-cinema-3d$", s, re.I):      # (the old program's page - Deluxe is the only version)
        s += "-deluxe"
    return s


def is_deluxe(root):
    """Only All In One Cinema 3D Deluxe is ever installed by ⬆ Updates."""
    try:
        with open(os.path.join(root, "auto3d", "config.py"), encoding="utf-8") as f:
            return 'APP_NAME = "All In One Cinema 3D Deluxe"' in f.read()
    except OSError:
        return False


def check_program(log=print):
    src = program_source()
    if not re.match(r"^[\w.\-]+/[\w.\-]+$", src):
        return []
    try:
        j = fetch_json(f"https://api.github.com/repos/{src}/releases/latest")
    except Exception as e:      # noqa
        log(f"⬆ program: could not be checked ({type(e).__name__})")
        return []
    tag = j.get("tag_name") or ""
    asset = next((a for a in j.get("assets") or [] if a.get("name", "").lower().endswith(".zip")), None)
    if asset and _vt(tag) > _vt(APP_VERSION):
        return [dict(kind="program", key="program", name="📦 All In One Cinema 3D Deluxe", old=APP_VERSION,
                     new=tag.lstrip("v"), url=asset.get("browser_download_url"), notes=(j.get("body") or "")[:600],
                     when=(j.get("published_at") or "")[:10])]
    return []


PROGRAM_PARTS = ("auto3d", "video_colorizer", "installer", "assets", "README.md", "HELP.md", "LICENSE.md", "AUTHORSHIP.txt", "requirements.txt", "start.ps1",
                 "All In One Cinema 3D Deluxe.bat", "install.bat", "uninstall.bat", "download_models.bat",
                 "open_project.pyw", "build_installer.bat", "build_offline_installer.bat")


def try_program(item, log=print, stop=None):
    d = os.path.join(trial_root(), "program")
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d, exist_ok=True)
    z = os.path.join(d, "program.zip")
    fetch_file(item["url"], z, log=log, stop=stop)
    with zipfile.ZipFile(z) as zf:
        zf.extractall(d)
    os.remove(z)
    root = next((r for r, ds, _ in os.walk(d) if "auto3d" in ds), None)
    if not root or not is_deluxe(root):
        return False, "the download is not All In One Cinema 3D Deluxe"
    item["trial"] = root
    return selftest(program=root)


def install_program(item, rec):
    bak = os.path.join(rec["dir"], "program")
    os.makedirs(bak, exist_ok=True)
    for p in PROGRAM_PARTS:
        src = os.path.join(ROOT, p)
        if os.path.isdir(src):
            shutil.copytree(src, os.path.join(bak, p), ignore=shutil.ignore_patterns("__pycache__"))
        elif os.path.isfile(src):
            shutil.copy2(src, os.path.join(bak, p))
    rec["undo"].append(dict(op="program_back", src=bak, dst=ROOT))
    for p in PROGRAM_PARTS:                                # settings, models, learned files, venv stay
        src = os.path.join(item["trial"], p)
        dst = os.path.join(ROOT, p)
        if os.path.isdir(src):
            shutil.rmtree(dst, ignore_errors=True)
            shutil.copytree(src, dst)
        elif os.path.isfile(src):
            shutil.copy2(src, dst)


# ------------------------------------------------------------------ everything together
CHECKS = (check_program, check_ffmpeg, check_packages, check_models)
TRY = {"model": try_model, "ffmpeg": try_ffmpeg, "package": try_package, "program": try_program}
INSTALL = {"model": install_model, "ffmpeg": install_ffmpeg, "package": install_package,
           "program": install_program}


def check_all(log=print):
    found = []
    for f in CHECKS:
        try:
            found += f(log=log)
        except Exception as e:      # noqa
            log(f"⬆ {f.__name__}: skipped ({type(e).__name__})")
    st = state()
    st["last_check"] = time.time()
    save_state(st)
    return found


def try_all(items, log=print, stop=None, busy=None):
    """Download + test every update in the trial folder. Each item gets status 'ready' or 'failed' + why."""
    for it in items:
        if stop is not None and stop.is_set():
            break
        if busy and busy():                              # a job started: never slow it down / download now
            it.update(status="later", why="a job is running - tried later")
            continue
        log(f"⬆ Trying {it['name']} {it['new']} on this PC…")
        try:
            ok, why = TRY[it["kind"]](it, log=log, stop=stop)
        except InterruptedError:
            raise
        except Exception as e:      # noqa
            ok, why = False, f"{type(e).__name__}: {str(e)[:160]}"
        it.update(status="ready" if ok else "failed", why=why)
        log(f"   {'✓ works' if ok else '✕ not recommended'}: {why}")
    st = state()
    st["found"] = [{k: v for k, v in it.items()} for it in items]
    save_state(st)
    return items


def due():
    st = state()
    return st.get("auto", True) and time.time() - float(st.get("last_check", 0)) > CHECK_DAYS * 86400


PREF_FILES = ("settings.json",)          # your preferences - NOT the learned files (learning is never undone)


def _snapshot_settings(rec):
    os.makedirs(os.path.join(rec["dir"], "settings"), exist_ok=True)
    for f in PREF_FILES:
        src = os.path.join(FOLDERS["settings"], f)
        if os.path.isfile(src):
            bak = os.path.join(rec["dir"], "settings", f)
            shutil.copy2(src, bak)
            rec["undo"].append(dict(op="file_back", src=bak, dst=src))


def install(item, log=print):
    """⬆ Install one update that passed - the current files and your settings are saved first."""
    if item.get("status") != "ready":
        raise RuntimeError("only updates that passed the test on this PC are installed")
    with _LOCK:
        try:                                             # 💾 your learned information first
            from . import learn_backup
            learn_backup.backup(log=lambda m: None)
        except Exception:       # noqa
            pass
        stamp = time.strftime("%Y-%m-%d %H-%M-%S")
        safe = re.sub(r"[^\w.-]+", "_", item["key"])
        rec = dict(name=item["name"], old=item["old"], new=item["new"], kind=item["kind"], when=stamp,
                   dir=os.path.join(backup_root(), f"{stamp} {safe}"), undo=[])
        os.makedirs(rec["dir"], exist_ok=True)
        _snapshot_settings(rec)
        try:
            INSTALL[item["kind"]](item, rec)
        except Exception:
            _undo(rec, log)                              # half-done: put everything back at once
            raise
        st = state()
        st.setdefault("history", []).append(rec)
        st["found"] = [f for f in st.get("found", []) if f.get("key") != item["key"]]
        save_state(st)
        log(f"⬆ Installed {item['name']} {item['new']} (was {item['old']}) - ↶ Undo last update puts it back."
            + (" Restart the program to use it." if item["kind"] in ("program", "package") else ""))
        return rec


def _copy_over(src, dst):
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst)


def _undo(rec, log):
    for u in reversed(rec.get("undo", [])):
        try:
            if u["op"] == "move_back":
                shutil.rmtree(u["dst"], ignore_errors=True)
                shutil.move(u["src"], u["dst"])
            elif u["op"] == "copy_back":
                _copy_over(u["src"], u["dst"])
            elif u["op"] == "file_back":
                shutil.copy2(u["src"], u["dst"])
            elif u["op"] == "program_back":
                for p in os.listdir(u["src"]):
                    s, d = os.path.join(u["src"], p), os.path.join(u["dst"], p)
                    if os.path.isdir(s):
                        _copy_over(s, d)
                    else:
                        shutil.copy2(s, d)
            elif u["op"] == "pip":
                subprocess.run([sys.executable, "-m", "pip", "install", f"{u['pkg']}=={u['version']}"],
                               capture_output=True, creationflags=NO_WINDOW)
        except Exception as e:      # noqa
            log(f"↶ part of the undo failed ({type(e).__name__}: {e})")


def undo_last(log=print):
    """↶ The last update is taken back: the old files and your old settings return."""
    with _LOCK:
        st = state()
        hist = st.get("history") or []
        if not hist:
            log("↶ There is no update to undo.")
            return None
        rec = hist.pop()
        _undo(rec, log)
        st["history"] = hist
        save_state(st)
        log(f"↶ {rec['name']} is back to {rec['old']} and your settings are as they were before the update."
            + (" Restart the program." if rec["kind"] in ("program", "package") else ""))
        return rec


def run_selftest():
    """python -m auto3d --update-selftest : every part of the program loads and ffmpeg works -> exit code."""
    import importlib
    import pkgutil
    import auto3d
    bad = []
    for m in pkgutil.iter_modules(auto3d.__path__):
        if m.name.startswith("__"):
            continue
        try:
            importlib.import_module("auto3d." + m.name)
        except Exception as e:      # noqa
            bad.append(f"✕ {m.name}: {type(e).__name__}: {e}")
    try:
        from . import ffmpeg_io as fio
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "t.mkv")
            r = fio.run([fio.ffmpeg_bin(), "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=24:d=1",
                         "-c:v", "libx264", out])
            if r.returncode != 0 or fio.probe(out).frames < 20:
                bad.append("✕ ffmpeg: the test clip failed")
    except Exception as e:      # noqa
        bad.append(f"✕ ffmpeg: {type(e).__name__}: {e}")
    try:
        import numpy as np
        if float(np.linalg.norm(np.ones(4))) != 2.0:
            bad.append("✕ numpy gives wrong results")
    except Exception as e:      # noqa
        bad.append(f"✕ numpy: {e}")
    for b in bad:
        print(b)
    print("SELFTEST OK" if not bad else f"SELFTEST FAILED ({len(bad)})")
    return 0 if not bad else 1
