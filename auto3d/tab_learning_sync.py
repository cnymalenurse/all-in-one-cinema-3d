# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Merge compatible tab-learning snapshots and persist the shared state after jobs."""
import contextlib
import copy
import hashlib
import json
import math
import os
import tempfile
import threading
import zipfile

from . import learn_backup, tab_learn

NAME = "Shared Tab Learning.json"
KIND = "aio3d-shared-tab-learning"
MAX_BYTES = 16 * 1024 * 1024
KEYS = ("speed", "choices", "results", "films", "outputs")
_INIT_LOCK = threading.RLock()
_INITIALIZED = set()


def _encoded(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _check(data):
    if not isinstance(data, dict) or any(not isinstance(data.get(k, {}), dict) for k in KEYS):
        raise ValueError("Invalid tab learning tables")
    raw = _encoded(data)
    if len(raw) > MAX_BYTES:
        raise ValueError("Tab learning exceeds the size limit")
    for tab, choices in data.get("choices", {}).items():
        if not isinstance(tab, str) or not isinstance(choices, list):
            raise ValueError("Invalid learned choices")
        for item in choices:
            if (not isinstance(item, dict) or not isinstance(item.get("film"), str)
                    or not isinstance(item.get("kind"), dict) or not isinstance(item.get("used"), dict)
                    or not isinstance(item.get("rec"), dict) or not isinstance(item.get("same", []), list)
                    or not isinstance(item.get("t", 0), (int, float))
                    or any(not isinstance(v, (int, float)) or not math.isfinite(v)
                           for v in item["kind"].values())):
                raise ValueError("Invalid learned choice")
    for values in data.get("speed", {}).values():
        if (not isinstance(values, dict) or
                any(not isinstance(values.get(k, 0), (int, float)) or values.get(k, 0) < 0
                    for k in ("n", "secs", "film_s"))):
            raise ValueError("Invalid learned speed")
    for models in data.get("results", {}).values():
        if not isinstance(models, dict) or any(not isinstance(v, dict) for v in models.values()):
            raise ValueError("Invalid learned results")
        for result in models.values():
            if any(not isinstance(result.get(k, 0), (int, float)) or result.get(k, 0) < 0
                   for k in ("ok", "failed", "size_n", "size_err", "q_n", "q_sum")):
                raise ValueError("Invalid learned result")
    for film in data.get("films", {}).values():
        if (not isinstance(film, dict) or not isinstance(film.get("tabs", {}), dict)
                or not isinstance(film.get("kind", {}), dict)
                or not isinstance(film.get("last", 0), (int, float))
                or any(not isinstance(v, dict) for v in film.get("tabs", {}).values())):
            raise ValueError("Invalid film memory")
    if any(not isinstance(v, dict) or not isinstance(v.get("from", ""), str)
           for v in data.get("outputs", {}).values()):
        raise ValueError("Invalid output memory")
    return data


def _read_json(raw):
    if len(raw) > MAX_BYTES:
        raise ValueError("Learning file exceeds the size limit")
    value = json.loads(raw.decode("utf-8"),
                       parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    if isinstance(value, dict) and value.get("kind") == KIND:
        if value.get("version") != 1 or value.get("sha256") != hashlib.sha256(_encoded(value.get("data"))).hexdigest():
            raise ValueError("Shared learning file failed its integrity check")
        value = value["data"]
    return _check(value)


def _rank_result(value):
    return (value.get("ok", 0) + value.get("failed", 0), value.get("ok", 0))


def merge(base, incoming):
    """Conservative, idempotent union; cumulative counters are not summed across snapshots."""
    out = copy.deepcopy(_check(base))
    incoming = _check(incoming)
    for key in KEYS:
        out.setdefault(key, {})
    for key, value in incoming.get("speed", {}).items():
        if key not in out["speed"] or value.get("n", 0) > out["speed"][key].get("n", 0):
            out["speed"][key] = copy.deepcopy(value)
    for tab, choices in incoming.get("choices", {}).items():
        current = out["choices"].setdefault(tab, [])
        by_film = {c["film"]: c for c in current}
        for choice in choices:
            old = by_film.get(choice["film"])
            if old is None or choice.get("t", 0) > old.get("t", 0):
                by_film[choice["film"]] = copy.deepcopy(choice)
        out["choices"][tab] = sorted(by_film.values(), key=lambda c: c.get("t", 0))[-tab_learn.KEEP_CHOICES:]
    for tab, models in incoming.get("results", {}).items():
        target = out["results"].setdefault(tab, {})
        for model, result in models.items():
            if model not in target or _rank_result(result) > _rank_result(target[model]):
                target[model] = copy.deepcopy(result)
    for fid, film in incoming.get("films", {}).items():
        current = out["films"].get(fid)
        if current is None:
            out["films"][fid] = copy.deepcopy(film)
            continue
        if film.get("last", 0) > current.get("last", 0):
            current, film = copy.deepcopy(film), current
            out["films"][fid] = current
        for tab, data in film.get("tabs", {}).items():
            old = current.setdefault("tabs", {}).get(tab)
            if old is None or str(data.get("when", "")) > str(old.get("when", "")):
                current["tabs"][tab] = copy.deepcopy(data)
    for fid, output in incoming.get("outputs", {}).items():
        out["outputs"].setdefault(fid, copy.deepcopy(output))
    for key, value in incoming.items():
        if key not in out:
            out[key] = copy.deepcopy(value)
    return _check(out)


def _atomic(path, content):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=".tab-learning-", dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.remove(temp)


def _zip_data(path, brain=False):
    member = "learned/settings/tab_learning.json" if brain else "settings/tab_learning.json"
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if names.count(member) != 1 or names.count("manifest.json") != 1:
            return None
        info, manifest_info = archive.getinfo(member), archive.getinfo("manifest.json")
        if info.file_size > MAX_BYTES or manifest_info.file_size > MAX_BYTES:
            raise ValueError("Learning archive exceeds the size limit")
        manifest = json.loads(archive.read(manifest_info).decode("utf-8"))
        raw = archive.read(info)
        if brain:
            spec = manifest.get("files", {}).get("settings/tab_learning.json", {})
            if manifest.get("kind") != "aio3d-deluxe-brain" or hashlib.sha256(raw).hexdigest() != spec.get("sha256"):
                raise ValueError("Brain snapshot failed its integrity check")
        elif manifest.get("app") != "All In One Cinema 3D Deluxe" or member not in manifest.get("files", []):
            raise ValueError("Unsupported learning archive")
        return _read_json(raw)


def _snapshots(log):
    directory = learn_backup.backup_dir()
    shared = os.path.join(directory, NAME)
    if os.path.exists(shared):
        with open(shared, "rb") as stream:
            yield _read_json(stream.read(MAX_BYTES + 1))
    locations = [(directory, False), (os.path.join(learn_backup.restore_root(), "🧠 Brain"), True)]
    for folder, brain in locations:
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            if not brain and name.lower().endswith(".json") and name != NAME:
                path = os.path.join(folder, name)
                try:
                    with open(path, "rb") as stream:
                        raw = stream.read(MAX_BYTES + 1)
                    if len(raw) > MAX_BYTES:
                        raise ValueError("Learning file exceeds the size limit")
                    document = json.loads(raw.decode("utf-8"))
                    if isinstance(document, dict) and document.get("kind") == KIND:
                        yield _read_json(raw)
                except (OSError, ValueError, TypeError, UnicodeError) as exc:
                    log("Learning file was not merged ({}): {}".format(path, exc))
                continue
            is_brain = name.lower().endswith(".a3dbrain")
            if not (is_brain if brain else is_brain or name.lower().endswith(".zip")):
                continue
            path = os.path.join(folder, name)
            try:
                data = _zip_data(path, brain=is_brain)
                if data is not None:
                    yield data
            except (OSError, ValueError, TypeError, KeyError, zipfile.BadZipFile, UnicodeError) as exc:
                log("Learning snapshot was not merged ({}): {}".format(path, exc))


@contextlib.contextmanager
def _file_lock(directory):
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, ".tab-learning.lock")
    with open(path, "a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"\0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _merge_into_live(log):
    path = tab_learn._file()
    if os.path.exists(path):
        with open(path, "rb") as stream:
            data = _read_json(stream.read(MAX_BYTES + 1))
    else:
        data = {key: {} for key in KEYS}
    for snapshot in _snapshots(log):
        data = merge(data, snapshot)
    _atomic(path, _encoded(data))
    tab_learn.reset_cache()


def initialize(log=print):
    """Make compatible saved learning available before a new job or recommendation."""
    with _file_lock(learn_backup.backup_dir()), tab_learn._LOCK:
        _merge_into_live(log)


@contextlib.contextmanager
def restore_guard():
    with _INIT_LOCK, _file_lock(learn_backup.backup_dir()), tab_learn._LOCK:
        yield


def ensure_initialized(log=print):
    key = (os.path.abspath(learn_backup.backup_dir()), os.path.abspath(tab_learn._file()))
    with _INIT_LOCK:
        if key not in _INITIALIZED:
            initialize(log)
            _INITIALIZED.add(key)


def reset_initialization():
    with _INIT_LOCK:
        _INITIALIZED.clear()


def complete_job(tab, source, settings, seconds, ok=True, output="", film_s=0.0,
                 analysis=None, recommended=None, quality=None, log=print, components=()):
    """Record a job and synchronously update the shared backup; never change other backup files."""
    directory = learn_backup.backup_dir()
    with _file_lock(directory), tab_learn._LOCK:
        _merge_into_live(log)
        tab_learn.record_job(tab, source, settings, seconds, ok, output, film_s,
                             analysis=analysis, recommended=recommended, quality=quality)
        if ok:
            for component in dict.fromkeys(components):
                if component in ("restore", "color", "upscale", "audio") and component != tab:
                    tab_learn.record_job(component, source, {}, 0, True, output, 0,
                                         analysis=analysis)
        data = _check(tab_learn.load())
        digest = hashlib.sha256(_encoded(data)).hexdigest()
        content = _encoded({"kind": KIND, "version": 1, "sha256": digest, "data": data})
        if len(content) > MAX_BYTES:
            raise ValueError("Shared learning file exceeds the size limit")
        _atomic(os.path.join(directory, NAME), content)
        return os.path.join(directory, NAME)


def observe_job(tab, source, settings, seconds, ok=True, output="", film_s=None,
                analysis=None, recommended=None, quality=None, app=None, log=print, components=()):
    """Keep processing results even if learning fails, but report any failure."""
    if film_s is None:
        try:
            from .ffmpeg_io import probe
            film_s = float(probe(source).duration or 0)
        except Exception as exc:
            log("Learning could not read video duration: {}".format(exc))
            film_s = 0.0
    try:
        result = complete_job(tab, source, settings, seconds, ok, output, film_s,
                              analysis, recommended, quality, log, components)
    except Exception as exc:
        log("Learning was not backed up for this job: {}".format(exc))
        return False
    try:
        from . import brain
        brain.after_job(app, log=log)
    except Exception as exc:
        log("Additional learning backup could not start: {}".format(exc))
    return bool(result)
