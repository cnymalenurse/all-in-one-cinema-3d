# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🌙 Overnight queue + recipes.

A *recipe* is a saved chain of steps (Restore -> Upscale -> Colorize -> 3D, any subset) together
with the settings each tab had when the recipe was saved. The queue runs many movies, each with
its own recipe, one after another; each step feeds the next and in-between files are deleted
once the next step succeeded. When everything is done it can sleep / shut down the PC and send
a push notification to your phone (free ntfy app - no account needed)."""
import os
import re
import subprocess
import sys
import urllib.request

STEP_ORDER = ["restore", "upscale", "color", "audio", "3d"]
STEP_NAMES = {"restore": "🧹 Restore", "color": "🎨 Colorize", "upscale": "⬆ Upscale", "audio": "🔊 Audio",
              "3d": "🎬 3D"}
AFTER = ["Do nothing", "Sleep the PC", "Shut down the PC"]


def settings_class(step):
    if step == "3d":
        from .config import JobSettings
        return JobSettings
    if step == "color":
        from .vc_colorizer import ColorSettings
        return ColorSettings
    if step == "audio":
        from .audio import AudioSettings
        return AudioSettings
    from .restore import RestoreSettings
    return RestoreSettings


def make_recipe(steps, settings_by_step, bw_only=True):
    """steps: iterable of step keys; settings_by_step: {step: settings object or dict}."""
    steps = [s for s in STEP_ORDER if s in steps]
    return {"steps": steps, "bw_only": bool(bw_only),
            "settings": {s: (v.to_dict() if hasattr(v, "to_dict") else dict(v))
                         for s, v in settings_by_step.items() if s in steps}}


def describe(recipe):
    return " → ".join(STEP_NAMES[s] for s in recipe.get("steps", [])) or "(no steps)"


class Job:
    def __init__(self, path, recipe_name, recipe):
        self.path, self.recipe_name, self.recipe = path, recipe_name, recipe
        self.status, self.output = "Waiting", None


def _smart_overrides(step, path, log):
    """Best settings of `step` for this video (🔍 Smart analyse), or {} if unavailable."""
    try:
        from .smart import analyse, for_tab
        o, _ = for_tab(step, analyse(path, log=log))
        return {k: v for k, v in o.items() if not k.startswith("_")}
    except Exception as e:      # noqa
        log(f"Smart settings skipped ({e})")
        return {}


def run_queue(jobs, run_tool, log=print, progress=None, stop=None, out_dir="", keep_between=False,
              on_update=None, is_bw=None, smart=False):
    """Run every job. run_tool(step, settings, path, log, progress, stop, out_dir) -> output path."""
    progress = progress or (lambda **k: None)       # engines always get a progress callback
    done = failed = 0
    for n, job in enumerate(jobs, 1):
        if stop is not None and stop.is_set():
            break
        if job.status.startswith("✓"):
            continue
        path, made = job.path, []
        try:
            steps = list(job.recipe["steps"])
            if "color" in steps and job.recipe.get("bw_only", True) and is_bw is not None and not is_bw(path):
                steps.remove("color")
                log(f"{os.path.basename(path)} is already in colour - skipping Colorize.")
            for k, step in enumerate(steps, 1):
                if stop is not None and stop.is_set():
                    raise KeyboardInterrupt
                job.status = f"Step {k}/{len(steps)}: {STEP_NAMES[step]}"
                on_update and on_update(job)
                settings = settings_class(step).from_dict(job.recipe["settings"].get(step, {}))
                if smart:          # analyse the ORIGINAL video once; each step gets its best settings
                    from .smart import merge
                    merge(settings, _smart_overrides(step, job.path, log))
                for flag in ("then_3d", "then_colorize"):
                    if hasattr(settings, flag):
                        setattr(settings, flag, False)
                out = run_tool(step, settings, path, log, progress, stop, out_dir)
                if made and not keep_between:        # previous in-between file no longer needed
                    try:
                        os.remove(made[-1])
                    except OSError:
                        pass
                made.append(out)
                path = out
            job.status, job.output = "✓ Done", path
            done += 1
        except KeyboardInterrupt:
            job.status = "Paused"
            on_update and on_update(job)
            break
        except Exception as e:      # noqa
            from .errors import friendly
            job.status = "✕ " + friendly(e)
            failed += 1
            try:                                         # 📄 everything needed to repair it later
                from .error_report import write
                job.report = write("Overnight queue", job.path, e, log_file=getattr(log, "log_file", None))
                log(f"📄 Error report saved: {job.report}")
            except Exception:       # noqa
                job.report = None
        on_update and on_update(job)
    return done, failed


# ---------------------------------------------------------------- when everything is finished
def after_queue(action, log=print):
    if sys.platform != "win32" or action == AFTER[0]:
        return
    if action == AFTER[2]:
        subprocess.run(["shutdown", "/s", "/t", "120", "/c",
                        "All In One Cinema 3D Deluxe finished. The PC shuts down in 2 minutes "
                        "(run 'shutdown /a' or press Cancel in the program to stop it)."],
                       creationflags=0x08000000)
        log("PC will shut down in 2 minutes.")
    elif action == AFTER[1]:
        log("Putting the PC to sleep...")
        subprocess.run(["rundll32.exe", "powrprof.dll,SetSuspendState", "0,1,0"], creationflags=0x08000000)


def cancel_shutdown():
    if sys.platform == "win32":
        subprocess.run(["shutdown", "/a"], creationflags=0x08000000)


TOPIC_RE = re.compile(r"^[A-Za-z0-9_-]{6,64}$")


def notify_phone(topic, title, message, log=print):
    """Push notification through ntfy.sh (install the free 'ntfy' app and subscribe to the topic).
    Only the short message below is sent - no file names or other data."""
    if not topic:
        return False
    if not TOPIC_RE.match(topic):
        log("Phone notification skipped: topic must be 6-64 letters, digits, - or _.")
        return False
    def send():
        req = urllib.request.Request(f"https://ntfy.sh/{topic}", data=message.encode("utf-8"), method="POST",
                                     headers={"Title": title.encode("ascii", "ignore").decode(),
                                              "Tags": "clapper"})
        urllib.request.urlopen(req, timeout=15).read()
    try:
        from .netguard import later, video_running
        if video_running():                          # 🚦 the next job is already running: sent when it is done
            later(send, "the phone notification")
            return True
        send()
        return True
    except Exception as e:      # noqa
        log(f"Phone notification failed ({e}).")
        return False
