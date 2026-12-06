"""Tracked per-job intermediates, with nonblocking cross-process cleanup."""

import errno
import json
import os
import re
import stat
import threading
import uuid

from color_learning import _atomic_write

if os.name == "nt":
    import msvcrt
else:
    import fcntl


_ID = re.compile(r"^[0-9a-f]{32}$")
_FILE = re.compile(r"^(?:chunk_[0-9]{6}\.mkv(?:\.partial\.mkv)?|concat\.txt|garment_fixed\.(?:mp4|mkv|avi|mov))$")
_REPARSE = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)


def _identity(path, directory=False):
    info = os.stat(path, follow_symlinks=False)
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & _REPARSE:
        raise ValueError("A tracked path is a link or reparse point: " + path)
    if not (stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)):
        raise ValueError("A tracked path has an unexpected file type: " + path)
    if not info.st_ino:
        raise ValueError("The filesystem cannot verify file identity: " + path)
    return [info.st_dev, info.st_ino]


def _lock(stream):
    try:
        if os.name == "nt":
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError as exc:
        if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK) or getattr(exc, "winerror", None) in (33, 36):
            return False
        raise


def _unlock(stream):
    if os.name == "nt":
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _root(app_data_dir):
    path = os.path.abspath(os.path.join(app_data_dir, "video_work_registry"))
    os.makedirs(path, exist_ok=True)
    _identity(path, directory=True)
    return path


def _read_record(path, job_id):
    with open(path, "rb") as stream:
        raw = stream.read(1024 * 1024 + 1)
    if len(raw) > 1024 * 1024:
        raise ValueError("Work registry entry is too large: " + path)
    try:
        record = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise ValueError("Invalid work registry entry: " + path) from exc
    if not isinstance(record, dict) or record.get("version") != 1 or record.get("id") != job_id:
        raise ValueError("Invalid work registry entry: " + path)
    directory = record.get("directory")
    if (not isinstance(directory, str) or not os.path.isabs(directory)
            or os.path.basename(directory) != ".aivc-work-" + job_id
            or os.path.normcase(os.path.abspath(directory)) != os.path.normcase(directory)):
        raise ValueError("Invalid work directory in registry: " + path)
    entries = record.get("files")
    directory_id = record.get("directory_id")
    if (not isinstance(entries, dict)
            or (directory_id is not None and
                (not isinstance(directory_id, list) or len(directory_id) != 2
                 or any(type(v) is not int or v < 0 for v in directory_id) or not directory_id[1]))
            or any(not isinstance(n, str) or not _FILE.fullmatch(n)
                   or not isinstance(i, list) or len(i) != 2
                   or any(type(v) is not int or v < 0 for v in i) or not i[1]
                   for n, i in entries.items())):
        raise ValueError("Invalid work file records: " + path)
    return record


def _clean_record(record):
    directory = record["directory"]
    if not os.path.lexists(directory):
        return
    if record["directory_id"] is None:
        raise ValueError("Work folder ownership was not recorded; it was kept: " + directory)
    if _identity(directory, directory=True) != record["directory_id"]:
        raise ValueError("Work directory was replaced; nothing removed: " + directory)
    errors = []
    for name, identity in record["files"].items():
        path = os.path.join(directory, name)
        if not os.path.lexists(path):
            continue
        try:
            if _identity(path) != identity:
                errors.append("File was replaced and was kept: " + path)
                continue
            os.remove(path)
        except (OSError, ValueError) as exc:
            errors.append(str(exc))
    try:
        os.rmdir(directory)
    except OSError as exc:
        errors.append("Work folder was kept (it may contain untracked files): {} ({})".format(directory, exc))
    if errors:
        raise RuntimeError("\n".join(errors))


class VideoWork:
    def __init__(self, app_data_dir, output_path):
        self.root = _root(app_data_dir)
        self.id = uuid.uuid4().hex
        self.record_path = os.path.join(self.root, self.id + ".json")
        self.lock_path = os.path.join(self.root, self.id + ".lock")
        self.lock_stream = open(self.lock_path, "x+b")
        self.lock_stream.write(b"1")
        self.lock_stream.flush()
        if not _lock(self.lock_stream):
            self.lock_stream.close()
            raise RuntimeError("Could not lock video work registry.")
        self.mutex = threading.Lock()
        self.directory = os.path.join(os.path.dirname(os.path.abspath(output_path)),
                                      ".aivc-work-" + self.id)
        self.record = {"version": 1, "id": self.id, "directory": self.directory,
                       "directory_id": None, "files": {}}
        try:
            self._save()
            os.mkdir(self.directory)
            self.record["directory_id"] = _identity(self.directory, directory=True)
            self._save()
        except Exception:
            _unlock(self.lock_stream)
            self.lock_stream.close()
            raise

    def _save(self):
        _atomic_write(self.record_path, json.dumps(self.record).encode("utf-8"))

    def reserve(self, name):
        if not _FILE.fullmatch(name):
            raise ValueError("Invalid temporary video filename.")
        with self.mutex:
            path = os.path.join(self.directory, name)
            with open(path, "xb"):
                pass
            self.record["files"][name] = _identity(path)
            self._save()
            return path

    def promote(self, source, destination):
        with self.mutex:
            identity = _identity(source)
            if self.record["files"].get(os.path.basename(source)) != identity:
                raise RuntimeError("Temporary video file changed unexpectedly.")
            name = os.path.basename(destination)
            if not _FILE.fullmatch(name) or os.path.dirname(destination) != self.directory:
                raise ValueError("Invalid completed chunk path.")
            if os.path.lexists(destination):
                raise FileExistsError("An untracked file already exists: " + destination)
            self.record["files"][name] = identity
            self._save()
            if os.name == "nt":
                os.rename(source, destination)
            else:
                os.link(source, destination)
                os.remove(source)

    def close(self, cleanup):
        try:
            if cleanup:
                _clean_record(self.record)
                os.remove(self.record_path)
        finally:
            _unlock(self.lock_stream)
            self.lock_stream.close()
        if cleanup:
            os.remove(self.lock_path)


def cleanup_stale(app_data_dir):
    root = _root(app_data_dir)
    errors = []
    for name in os.listdir(root):
        if not name.endswith(".json") or not _ID.fullmatch(name[:-5]):
            continue
        job_id = name[:-5]
        lock_path = os.path.join(root, job_id + ".lock")
        record_path = os.path.join(root, name)
        try:
            _identity(lock_path)
            with open(lock_path, "r+b") as lock_stream:
                if not _lock(lock_stream):
                    continue
                try:
                    if not os.path.exists(record_path):
                        continue
                    _identity(record_path)
                    record = _read_record(record_path, job_id)
                    _clean_record(record)
                    os.remove(record_path)
                finally:
                    _unlock(lock_stream)
            os.remove(lock_path)
        except (OSError, ValueError, RuntimeError) as exc:
            errors.append("Could not clean previous video work: {}".format(exc))
    return errors
