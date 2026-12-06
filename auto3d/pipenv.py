# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""pip helpers: every pip call of the program uses pip_constraints.txt, so no package can pull in a
huggingface_hub / transformers that breaks the others."""
import os

CONSTRAINTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pip_constraints.txt")


def pip_env():
    """Environment for pip. The constraints go in as  -c "<file>"  (see constraint_args): the PIP_CONSTRAINT
    variable is split at spaces by pip, and the program folder can have spaces in its path."""
    env = dict(os.environ)
    env.pop("PIP_CONSTRAINT", None)
    env.setdefault("PYTHONIOENCODING", "utf-8")
    return env


def constraint_args():
    """["-c", <pip_constraints.txt>] for every  pip install  (one argument each - spaces are fine)."""
    return ["-c", CONSTRAINTS] if os.path.exists(CONSTRAINTS) else []


def _ver(name):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return None


def _major_minor(v):
    try:
        return tuple(int(x) for x in v.split(".")[:2])
    except Exception:
        return (0, 0)


def hub_mismatch():
    """True when huggingface_hub is 1.0+ but transformers is 4.x (transformers then refuses to load)."""
    hub, tr = _ver("huggingface_hub"), _ver("transformers")
    return bool(hub and tr and _major_minor(hub) >= (1, 0) and _major_minor(tr) < (5, 0))


def repair_hub(log=print):
    """Put back a huggingface_hub that fits transformers 4.x, and a diffusers that fits that hub."""
    import subprocess
    import sys
    py = sys.executable.replace("pythonw.exe", "python.exe")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    run = lambda *a: subprocess.run([py, "-m", "pip", *a, "--disable-pip-version-check"], capture_output=True,
                                    text=True, env=pip_env(), creationflags=flags)
    had_diffusers = _ver("diffusers") is not None
    if had_diffusers:
        run("uninstall", "-y", "diffusers")
    r = run("install", "huggingface_hub>=0.34,<1.0", *constraint_args())
    if r.returncode != 0:
        raise RuntimeError((r.stdout + r.stderr)[-400:])
    if had_diffusers:
        r2 = run("install", "diffusers>=0.35", *constraint_args())
        if r2.returncode != 0:
            log("  diffusers could not be re-installed (needed for the 🎨 AI photo maker)")
    log("  huggingface_hub repaired: " + str(_ver("huggingface_hub")))
