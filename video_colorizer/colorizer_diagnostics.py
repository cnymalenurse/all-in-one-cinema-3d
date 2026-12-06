"""Local diagnostic reports for the AI Video Colorizer."""
import datetime
import faulthandler
import os
import platform
import sys
import threading
import traceback
import uuid

_fault_file = None


def report_dir():
    appdata = os.environ.get("APPDATA") or os.path.expanduser(r"~\AppData\Roaming")
    return os.path.join(appdata, "AI Video Colorizer", "logs")


def write_exception(exc, context):
    """Write a traceback locally, returning its path; report logging failures to stderr."""
    try:
        directory = report_dir()
        os.makedirs(directory, exist_ok=True)
        name = "error-{}-{}.txt".format(
            datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"), uuid.uuid4().hex[:8])
        path = os.path.join(directory, name)
        with open(path, "x", encoding="utf-8") as stream:
            stream.write("AI Video Colorizer error report\n")
            stream.write("Time: {}\nContext: {}\n".format(
                datetime.datetime.now().isoformat(timespec="seconds"), context))
            stream.write("OS: {}\nPython: {}\n".format(platform.platform(), sys.version))
            cv2 = sys.modules.get("cv2")
            if cv2 is not None:
                stream.write("OpenCV: {}\n".format(getattr(cv2, "__version__", "unknown")))
            stream.write("\nTraceback:\n")
            traceback.print_exception(type(exc), exc, exc.__traceback__, file=stream)
        return path
    except (OSError, UnicodeError) as log_error:
        print("Could not save AI Video Colorizer error report: {}".format(log_error), file=sys.stderr)
        return None


def error_message(exc, context):
    path = write_exception(exc, context)
    if path:
        return "{}\n\nError report saved to:\n{}".format(exc, path)
    return "{}\n\nCould not save an error report; check the console and folder permissions.".format(exc)


def install_standalone_hooks():
    """Install process hooks only in the standalone app, not in an embedding host."""
    global _fault_file
    previous_sys_hook = sys.excepthook
    previous_thread_hook = threading.excepthook

    def sys_hook(exc_type, exc, tb):
        write_exception(exc.with_traceback(tb), "Unhandled main-thread exception")
        previous_sys_hook(exc_type, exc, tb)

    def thread_hook(args):
        write_exception(args.exc_value.with_traceback(args.exc_traceback),
                        "Unhandled thread exception: {}".format(args.thread.name if args.thread else "unknown"))
        previous_thread_hook(args)

    sys.excepthook = sys_hook
    threading.excepthook = thread_hook
    try:
        os.makedirs(report_dir(), exist_ok=True)
        path = os.path.join(report_dir(), "fault-{}-{}.txt".format(
            datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"), uuid.uuid4().hex[:8]))
        _fault_file = open(path, "w", encoding="utf-8")
        faulthandler.enable(file=_fault_file, all_threads=True)
    except (OSError, RuntimeError) as exc:
        if _fault_file is not None:
            _fault_file.close()
            _fault_file = None
        print("Could not enable AI Video Colorizer fatal-crash logging: {}".format(exc), file=sys.stderr)
