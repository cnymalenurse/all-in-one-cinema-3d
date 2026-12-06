"""Portable backups and crash-recoverable restoration of learned color data."""

import copy
import hashlib
import json
import os
import shutil
import sys
import uuid

from color_learning import ColorPriorStore, _atomic_write


MAX_BACKUP_BYTES = 64 * 1024 * 1024
JOURNAL_NAME = "learning_restore_recovery.json"
BACKUP_FOLDER_NAME = "AI Video Colorizer - Learned Information Backup"
BACKUP_FILE_NAME = "Learned Information File.json"
FILES = {
    "prior": "color_prior.json",
    "pending": "color_prior_pending.json",
    "dictionary": "color_dictionary.json",
    "stats": "learning_stats.json",
}


def _create_backup_directory(documents_locations):
    errors = []
    seen = set()
    for documents in documents_locations:
        if not documents:
            continue
        directory = os.path.join(documents, BACKUP_FOLDER_NAME)
        key = os.path.normcase(os.path.abspath(directory))
        if key in seen:
            continue
        seen.add(key)
        try:
            os.makedirs(directory, exist_ok=True)
            if not os.path.isdir(directory):
                raise NotADirectoryError(directory)
            return directory
        except OSError as exc:
            errors.append("{}: {}".format(directory, exc))
    detail = "; ".join(errors) if errors else "Windows did not provide a usable Documents location."
    raise OSError("Could not create the learned information backup folder. Tried: " + detail)


def backup_directory():
    documents_locations = []
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        buffer = ctypes.create_unicode_buffer(32768)
        shell = ctypes.windll.shell32
        shell.SHGetFolderPathW.argtypes = [wintypes.HWND, ctypes.c_int,
                                          wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR]
        shell.SHGetFolderPathW.restype = ctypes.c_long
        try:
            result = shell.SHGetFolderPathW(None, 5, None, 0, buffer)
            if result == 0 and buffer.value:
                documents_locations.append(buffer.value)
        except (AttributeError, OSError):
            pass
        profile = os.environ.get("USERPROFILE") or os.path.expanduser("~")
        if profile:
            documents_locations.append(os.path.join(profile, "Documents"))
    else:
        documents_locations.append(os.path.join(os.path.expanduser("~"), "Documents"))
    return _create_backup_directory(documents_locations)


def managed_backup_path():
    return os.path.join(backup_directory(), BACKUP_FILE_NAME)


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("utf-8")


def _validate(data):
    if not isinstance(data, dict) or set(data) != set(FILES):
        raise ValueError("The backup does not contain the expected learning data.")
    if not ColorPriorStore._valid_prior(data["prior"]):
        raise ValueError("The saved color prior or attribution is invalid.")
    if not ColorPriorStore._valid_pending(data["pending"]):
        raise ValueError("The saved pending learning data or attribution is invalid.")
    dictionary = data["dictionary"]
    if not isinstance(dictionary, dict) or not all(
        isinstance(key, str) and isinstance(rgb, list) and len(rgb) == 3
        and all(type(value) is int and 0 <= value <= 255 for value in rgb)
        for key, rgb in dictionary.items()
    ):
        raise ValueError("The saved color dictionary is invalid.")
    stats = data["stats"]
    if not isinstance(stats, dict) or not all(
        isinstance(key, str) and type(value) is int and value >= 0
        for key, value in stats.items()
    ):
        raise ValueError("The saved learning statistics are invalid.")
    if not all(key in stats for key in ("frames_learned", "scenes_learned", "improvements")):
        raise ValueError("The saved learning statistics are incomplete.")


def _pack(data):
    _validate(data)
    digest = hashlib.sha256(_encode(data)).hexdigest()
    return _encode({"format": "ai-video-colorizer-learning", "version": 1,
                    "sha256": digest, "data": data})


def _unpack(raw):
    if len(raw) > MAX_BACKUP_BYTES:
        raise ValueError("The backup is too large.")
    try:
        value = json.loads(raw.decode("utf-8"),
                           parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise ValueError("The backup is not valid JSON.") from exc
    if not isinstance(value, dict) or value.get("format") != "ai-video-colorizer-learning" or value.get("version") != 1:
        raise ValueError("This is not a supported learning backup.")
    data = value.get("data")
    try:
        _validate(data)
        digest = hashlib.sha256(_encode(data)).hexdigest()
    except (TypeError, OverflowError, RecursionError) as exc:
        raise ValueError("The backup contains invalid learning data.") from exc
    if value.get("sha256") != digest:
        raise ValueError("The backup failed its integrity check.")
    return data


def _read_backup(path, allow_legacy=False):
    with open(path, "rb") as stream:
        raw = stream.read(MAX_BACKUP_BYTES + 1)
    if allow_legacy and len(raw) <= MAX_BACKUP_BYTES:
        try:
            legacy = json.loads(raw.decode("utf-8"))
            valid_legacy = ColorPriorStore._valid_prior(legacy)
        except (UnicodeDecodeError, ValueError, TypeError, OverflowError, RecursionError):
            valid_legacy = False
        if valid_legacy:
            name = os.path.basename(path)
            if name.startswith("color_prior_") and name.endswith(".json"):
                expected = name.rsplit("_", 1)[-1][:-5]
                if hashlib.sha256(raw).hexdigest() != expected:
                    raise ValueError("The older protected backup failed its integrity check.")
            return {"legacy_prior": legacy}
    return _unpack(raw)


def _snapshot(store, learner):
    return copy.deepcopy({
        "prior": store.prior,
        "pending": store.pending,
        "dictionary": learner.dictionary.data,
        "stats": learner.stats,
    })


def _write_new(path, content):
    with open(path, "xb") as stream:
        try:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        except Exception:
            stream.close()
            os.remove(path)
            raise


def export_learning(path, store, learner):
    with store.lock:
        content = _pack(_snapshot(store, learner))
    if len(content) > MAX_BACKUP_BYTES:
        raise ValueError("The learning data exceeds the maximum backup size.")
    _write_new(path, content)


def save_managed_backup(path, store, learner):
    with store.lock:
        content = _pack(_snapshot(store, learner))
    if len(content) > MAX_BACKUP_BYTES:
        raise ValueError("The learning data exceeds the maximum backup size.")
    _atomic_write(path, content)


def _write_state(directory, data):
    for key, filename in FILES.items():
        _atomic_write(os.path.join(directory, filename), _encode(data[key]))


def recover_interrupted_restore(directory):
    journal = os.path.join(directory, JOURNAL_NAME)
    if os.path.exists(journal):
        old = _read_backup(journal)
        _write_state(directory, old)
        os.remove(journal)


def restore_learning(path, store, learner):
    incoming = _read_backup(path, allow_legacy=True)
    with store.lock:
        if "legacy_prior" in incoming:
            legacy_prior = incoming["legacy_prior"]
            incoming = _snapshot(store, learner)
            incoming["prior"] = legacy_prior
            incoming["pending"] = store._empty_pending()
        journal = os.path.join(store.learned_dir, JOURNAL_NAME)
        if os.path.exists(journal):
            raise RuntimeError("An interrupted restore needs recovery. Restart the app before restoring.")
        old_content = _pack(_snapshot(store, learner))
        if len(old_content) > MAX_BACKUP_BYTES:
            raise ValueError("The current learning data exceeds the maximum backup size.")
        raw_dir = os.path.join(
            store.backup_dir, "before_restore_files_{}".format(uuid.uuid4().hex)
        )
        os.mkdir(raw_dir)
        for filename in FILES.values():
            source = os.path.join(store.learned_dir, filename)
            if os.path.exists(source):
                shutil.copyfile(source, os.path.join(raw_dir, filename))
        backup_path = os.path.join(
            store.backup_dir, "before_restore_{}.json".format(uuid.uuid4().hex)
        )
        _write_new(backup_path, old_content)
        _atomic_write(journal, old_content)
        try:
            _write_state(store.learned_dir, incoming)
            os.remove(journal)
        except Exception as exc:
            try:
                recover_interrupted_restore(store.learned_dir)
            except Exception as rollback_exc:
                raise RuntimeError(
                    "Restore failed and recovery is incomplete. Restart the app; "
                    "your previous data is saved at {}. Recovery error: {}".format(
                        backup_path, rollback_exc)
                ) from exc
            raise
        store.prior = incoming["prior"]
        store.pending = incoming["pending"]
        learner.dictionary.data = incoming["dictionary"]
        learner.stats = incoming["stats"]
        return backup_path
