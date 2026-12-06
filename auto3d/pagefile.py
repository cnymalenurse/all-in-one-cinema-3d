# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🧠 Windows' virtual memory (the page file) - checked once when the program starts, fixed with one click.

AI libraries (CUDA, PyTorch, ONNX Runtime) reserve a lot of virtual memory. When Windows' virtual memory (RAM + page
file, the "commit limit") runs out, Windows closes the program without any error. Windows' own default -
"Automatically manage paging file size for all drives" - is right for this program: the page file grows by itself
when it is needed and shrinks again, nothing has to be chosen and nothing has to be put back afterwards.

  • read_config(): how the page file is set up (from the registry - no administrator rights needed).
  • assess(): a problem only when the page file is switched OFF or set to a FIXED size that is too small
    (or set to a huge fixed size that only wastes disk space). Automatic / system-managed: never a problem.
  • fix_automatic(): 🛠 Fix it for me - switches on automatic management (Windows asks once: "Yes"). Windows
    uses it after the next restart of the PC.
  • open_settings(): opens Windows' Performance Options window directly (all Windows 10 / 11 versions) - from
    there: Advanced tab → Change… → tick "Automatically manage…" → OK."""
import base64
import os
import subprocess
import sys

KEY = r"SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management"
NEED_GB = 40.0             # RAM + page file this program needs to be safe for big AI jobs
HUGE_GB = 32.0             # a fixed page file bigger than this AND bigger than the RAM only wastes disk space
NO_WINDOW = 0x08000000


def _ram_gb():
    try:
        import psutil
        return psutil.virtual_memory().total / 1024 ** 3
    except Exception:       # noqa
        return None


def parse(entries):
    """PagingFiles registry lines -> {"kind": auto|system|custom|none, "initial_gb", "max_gb", "drives"}.
    '?:\\pagefile.sys' = automatic for all drives; 'C:\\pagefile.sys 0 0' (or no sizes) = system managed;
    'C:\\pagefile.sys 16384 32768' = fixed sizes in MB; nothing = switched off."""
    kind, ini, mx, drives = "none", 0.0, 0.0, []
    lines = [str(e).strip() for e in (entries or []) if str(e).strip()]
    for ln in lines:
        parts = ln.split()
        path = parts[0]
        drives.append(path[:2].upper())
        if path.startswith("?:"):
            return {"kind": "auto", "initial_gb": 0.0, "max_gb": 0.0, "drives": ["all"]}
        nums = [int(p) for p in parts[1:3] if p.lstrip("-").isdigit()]
        if len(nums) < 2 or (nums[0] == 0 and nums[1] == 0):
            kind = "system" if kind in ("none", "system") else kind
            continue
        kind = "custom" if kind != "system" else "system"
        ini += nums[0] / 1024.0
        mx += nums[1] / 1024.0
    return {"kind": kind, "initial_gb": ini, "max_gb": mx, "drives": drives}


def read_config():
    """How Windows' page file is set up, or None when it can't be read (not Windows)."""
    if sys.platform != "win32":
        return None
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, KEY) as k:
            val, _ = winreg.QueryValueEx(k, "PagingFiles")
        if isinstance(val, str):
            val = [val]
        return parse(val)
    except FileNotFoundError:
        return parse([])
    except Exception:       # noqa
        return None


def mb(gb):
    """Sizes as Windows' own Virtual Memory window shows them: in MB (1 GB = 1,024 MB)."""
    return f"{int(round(gb * 1024)):,} MB"


def custom_sizes(ram_gb):
    """(initial MB, maximum MB) to type under 'Custom size' - for anyone who prefers that to 'Automatically manage'.
    RAM + maximum >= what big AI jobs need, never less than 16,384 / 32,768 MB."""
    need = max(0.0, NEED_GB - ram_gb)
    ini = int(max(16.0, need) * 1024)
    mx = int(max(32.0, need * 2, ram_gb / 2) * 1024)
    return ini, mx


def assess(cfg=None, ram_gb=None):
    """(problem, plain-English text) - problem: None (all fine), "off", "small" or "huge"."""
    cfg = cfg if cfg is not None else read_config()
    if not cfg:
        return None, ""
    ram = ram_gb if ram_gb is not None else (_ram_gb() or 16.0)
    if cfg["kind"] in ("auto", "system"):
        return None, "Windows manages the virtual memory by itself - nothing to do."
    if cfg["kind"] == "none":
        if ram >= NEED_GB + 24:
            return None, "The page file is off, but this PC has plenty of memory."
        return "off", (f"Windows' virtual memory (page file) is switched OFF. With {ram:.0f} GB of memory, big AI "
                       "jobs can run out of memory - and then Windows closes the program without any warning.")
    if ram + cfg["max_gb"] < NEED_GB:
        return "small", (f"Windows' virtual memory (page file) is set to a fixed {mb(cfg['max_gb'])}. With "
                         f"{ram:.0f} GB of memory that is too little for big AI jobs - when it runs out, Windows "
                         "closes the program without any warning.")
    if cfg["initial_gb"] > max(HUGE_GB, ram):
        return "huge", (f"Windows' virtual memory (page file) is set to a fixed {mb(cfg['initial_gb'])} - far "
                        f"more than needed, and it takes {mb(cfg['initial_gb'])} of your disk. 'Automatically "
                        "manage' is just as safe for this program and gives that disk space back.")
    return None, "The virtual memory is big enough."


# ------------------------------------------------------------------ fixing it
FIX_PS = ("$ErrorActionPreference='Stop'; "
          "try { $cs = Get-CimInstance -ClassName Win32_ComputerSystem; "
          "Set-CimInstance -InputObject $cs -Property @{AutomaticManagedPagefile=$true} } "
          "catch { reg add 'HKLM\\" + KEY + "' /v PagingFiles /t REG_MULTI_SZ /d '?:\\pagefile.sys' /f | Out-Null }")


def _encoded(cmd):
    return base64.b64encode(cmd.encode("utf-16-le")).decode()


def fix_command():
    """The command that runs (as administrator - Windows asks 'Yes / No' once)."""
    inner = _encoded(FIX_PS)
    outer = ("Start-Process -FilePath powershell.exe -Verb RunAs -Wait -WindowStyle Hidden "
             f"-ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-EncodedCommand','{inner}'")
    return ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", outer]


def fix_automatic(log=print, run=None):
    """🛠 Switch on 'Automatically manage paging file size for all drives'. True when it is set now
    (Windows uses it after the next restart of the PC)."""
    run = run or (lambda cmd: subprocess.run(cmd, creationflags=NO_WINDOW, timeout=180))
    try:
        run(fix_command())
    except Exception as e:      # noqa
        log(f"🧠 Virtual memory could not be changed ({type(e).__name__}).")
        return False
    cfg = read_config()
    ok = bool(cfg and cfg["kind"] == "auto")
    log("🧠 Virtual memory is now managed automatically by Windows - restart the PC to use it."
        if ok else "🧠 Virtual memory was not changed (the Windows question was answered 'No'?).")
    return ok


def open_settings():
    """Windows' Performance Options window, directly (then: Advanced tab → Change…)."""
    exe = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "SystemPropertiesPerformance.exe")
    try:
        subprocess.Popen([exe if os.path.exists(exe) else "SystemPropertiesPerformance.exe"])
        return True
    except Exception:       # noqa
        try:
            subprocess.Popen(["control", "sysdm.cpl,,3"])          # System Properties → Advanced
            return True
        except Exception:       # noqa
            return False


def restart_pc(log=print):
    """Restart Windows in 30 seconds (cancel: shutdown /a)."""
    try:
        subprocess.run(["shutdown", "/r", "/t", "30", "/c",
                        "All In One Cinema 3D Deluxe: restarting so Windows uses the new virtual memory setting."],
                       creationflags=NO_WINDOW)
        log("🧠 The PC restarts in 30 seconds.")
        return True
    except Exception as e:      # noqa
        log(f"🧠 Restart not possible ({type(e).__name__}) - please restart the PC yourself.")
        return False


# ------------------------------------------------------------------ asked once
def _state_file():
    from .config import FOLDERS
    return os.path.join(FOLDERS["settings"], "pagefile.json")


def dismissed(cfg):
    """'Not now' was answered for exactly this setting (asked again only when the setting changes)."""
    try:
        import json
        with open(_state_file(), encoding="utf-8") as f:
            return json.load(f).get("dismissed") == _sig(cfg)
    except Exception:       # noqa
        return False


def dismiss(cfg):
    import json
    os.makedirs(os.path.dirname(_state_file()), exist_ok=True)
    with open(_state_file(), "w", encoding="utf-8") as f:
        json.dump({"dismissed": _sig(cfg)}, f)


def _sig(cfg):
    return f"{cfg.get('kind')}|{cfg.get('initial_gb', 0):.1f}|{cfg.get('max_gb', 0):.1f}" if cfg else ""
