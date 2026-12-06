# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🛡 Hardware safety guard - keeps long jobs safe on THIS computer.

While the program is open it reads, every few seconds:
  • the graphics card (NVIDIA, via nvidia-smi that comes with the driver): temperature, power draw / limit, memory;
  • free memory (RAM) and free space on the drive used for temporary files;
  • on laptops: running on battery or mains, and the battery level.
A running job (any tab, the 🌙 queue, 🎨 AI photos) is PAUSED - never stopped - when
  • the graphics card reaches GPU_PAUSE °C       (it continues by itself once it has cooled to GPU_RESUME °C),
  • free memory drops below RAM_PAUSE GB         (continues above RAM_RESUME GB - close other programs),
  • free temp-drive space drops below DISK_PAUSE GB (continues above DISK_RESUME GB),
  • a laptop on battery drops below BATTERY_PAUSE %   (continues when plugged in);
and it warns once when a laptop runs a job on battery. The pause happens between frames (the job's progress
point), so nothing is lost; Stop still works while paused. The header badge shows the readings; click it to
switch the guard off / on. Processor temperature can't be read on Windows without administrator tools - the
processor is protected by Windows itself, and the program already leaves one core free."""
import os
import shutil
import subprocess
import sys
import threading
import time

INTERVAL = 5.0
GPU_PAUSE, GPU_RESUME = 87, 78          # °C - RTX cards slow themselves down from ~83-90 °C
RAM_PAUSE, RAM_RESUME = 1.0, 2.0        # GB free
COMMIT_PAUSE, COMMIT_RESUME = 1.5, 3.0  # GB of Windows virtual memory (RAM + page file) free
DISK_PAUSE, DISK_RESUME = 2.0, 4.0      # GB free on the temp drive
BATTERY_PAUSE = 20                      # % on battery
# 🔋 Low-power mode: cooler, quieter (laptops on battery, at night) - jobs rest a little between steps
LOW_POWER_MODES = ("Off", "Auto (on battery and at night)", "On")
LOW_REST = 0.30                         # rest 30 % of the time -> about 30 % less heat / fan noise
LOW_COOLER = 8                          # and pause for heat 8 °C sooner
NIGHT = (23, 7)                         # 11 PM - 7 AM
_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


# ------------------------------------------------------------------ readings
def read_gpu():
    """NVIDIA cards: {"temp": °C, "power": W, "limit": W, "mem_used": GB, "mem_total": GB, "name": str} or None."""
    exe = shutil.which("nvidia-smi") or (r"C:\Windows\System32\nvidia-smi.exe"
                                         if os.path.exists(r"C:\Windows\System32\nvidia-smi.exe") else None)
    if not exe:
        return None
    try:
        r = subprocess.run([exe, "--query-gpu=name,temperature.gpu,power.draw,power.limit,memory.used,memory.total",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=4,
                           creationflags=_NO_WINDOW)
        if r.returncode != 0 or not r.stdout.strip():
            return None
        parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]

        def num(x):
            try:
                return float(x)
            except ValueError:
                return None
        return dict(name=parts[0], temp=num(parts[1]), power=num(parts[2]), limit=num(parts[3]),
                    mem_used=(num(parts[4]) or 0) / 1024, mem_total=(num(parts[5]) or 0) / 1024)
    except Exception:       # noqa
        return None


def read_commit():
    """Windows virtual memory (RAM + page file, the 'commit limit'): (free GB, total GB) or None.
    When it runs out, Windows stops the program at once, without an error - even if RAM looks free."""
    if sys.platform != "win32":
        try:
            import psutil
            v, sw = psutil.virtual_memory(), psutil.swap_memory()
            return (v.available + sw.free) / 1024 ** 3, (v.total + sw.total) / 1024 ** 3
        except Exception:       # noqa
            return None
    try:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MS()
        m.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullAvailPageFile / 1024 ** 3, m.ullTotalPageFile / 1024 ** 3
    except Exception:       # noqa
        return None


def page_file_advice(commit=None, ram_total=None):
    """A plain-English warning when Windows' virtual memory is too small for big AI jobs, else None.
    AI libraries reserve a lot of virtual memory (CUDA, PyTorch, ONNX Runtime): with a small or switched-off page
    file Windows closes the program without an error part-way through a job."""
    commit = commit if commit is not None else read_commit()
    if not commit:
        return None
    if ram_total is None:
        try:
            import psutil
            ram_total = psutil.virtual_memory().total / 1024 ** 3
        except Exception:       # noqa
            return None
    page = commit[1] - ram_total
    if page >= max(16.0, ram_total):
        return None
    return (f"Windows' virtual memory (page file) is only {int(max(page, 0) * 1024):,} MB. AI video jobs can need more, and "
            "when it runs out Windows closes the program without warning.\n\nTo fix it (once): press Windows key + "
            "R, type SystemPropertiesPerformance and press Enter → Advanced tab → Virtual memory: Change… → tick "
            "'Automatically manage paging file size for all drives' → OK → OK, then restart the PC.")


def read_ram():
    """Free memory in GB (None if unknown)."""
    try:
        import psutil
        return psutil.virtual_memory().available / 1024 ** 3
    except Exception:       # noqa
        pass
    if sys.platform == "win32":
        try:
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.ullAvailPhys / 1024 ** 3
        except Exception:       # noqa
            return None
    return None


def read_power():
    """{"battery": bool on battery, "percent": int} - or None on desktops / unknown."""
    if sys.platform == "win32":
        try:
            import ctypes

            class PS(ctypes.Structure):
                _fields_ = [("ACLineStatus", ctypes.c_byte), ("BatteryFlag", ctypes.c_byte),
                            ("BatteryLifePercent", ctypes.c_byte), ("SystemStatusFlag", ctypes.c_byte),
                            ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]
            p = PS()
            if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(p)):
                return None
            if p.BatteryFlag & 128 or p.BatteryFlag == -128:      # 128 = no system battery (desktop)
                return None
            pct = p.BatteryLifePercent & 0xFF
            return dict(battery=p.ACLineStatus == 0, percent=None if pct == 255 else pct)
        except Exception:       # noqa
            return None
    try:
        import psutil
        b = psutil.sensors_battery()
        return None if b is None else dict(battery=not b.power_plugged, percent=int(b.percent))
    except Exception:       # noqa
        return None


def read_disk(path):
    try:
        return shutil.disk_usage(path).free / 1024 ** 3
    except Exception:       # noqa
        return None


# ------------------------------------------------------------------ 🎮 other programs on the graphics card
# Desktop parts of Windows / the driver always use a little of the graphics card - never mentioned
IGNORE = {"dwm.exe", "csrss.exe", "explorer.exe", "system", "idle", "textinputhost.exe", "shellexperiencehost.exe",
          "searchhost.exe", "startmenuexperiencehost.exe", "searchapp.exe", "lockapp.exe", "nvcontainer.exe",
          "nvidia share.exe", "nvidia overlay.exe", "nvdisplay.container.exe", "applicationframehost.exe",
          "widgets.exe", "phoneexperiencehost.exe", "ctfmon.exe", "sihost.exe", "systemsettings.exe",
          "python.exe", "pythonw.exe", "ffmpeg.exe", "ffprobe.exe"}
MEM_NOTE, BUSY_NOTE = 0.5, 5.0          # GB graphics memory / % busy that is worth mentioning
_PS = ("$ErrorActionPreference='SilentlyContinue';"
       "(Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage').CounterSamples|"
       "?{$_.CookedValue -gt 0}|%{'M|'+$_.InstanceName+'|'+$_.CookedValue};"
       "(Get-Counter '\\GPU Engine(*)\\Utilization Percentage').CounterSamples|"
       "?{$_.CookedValue -gt 0.5}|%{'U|'+$_.InstanceName+'|'+$_.CookedValue}")


def _name(pid):
    try:
        import psutil
        return psutil.Process(pid).name()
    except Exception:       # noqa
        return f"process {pid}"


def parse_counters(text):
    """Windows GPU performance counters -> {pid: {"mem": GB, "busy": %}}."""
    import re
    out = {}
    for line in (text or "").splitlines():
        parts = line.strip().split("|")
        if len(parts) != 3:
            continue
        m = re.search(r"pid_(\d+)_", parts[1])
        if not m:
            continue
        try:
            v = float(parts[2].replace(",", "."))
        except ValueError:
            continue
        d = out.setdefault(int(m.group(1)), {"mem": 0.0, "busy": 0.0})
        if parts[0] == "M":
            d["mem"] += v / 1024 ** 3
        else:
            d["busy"] = max(d["busy"], v)        # the busiest engine (3D, video, compute …)
    return out


def gpu_users(exclude=None, runner=None):
    """Other programs using the graphics card -> [{"name", "pid", "mem" GB, "busy" %}], biggest first.
    Windows: its GPU performance counters (every graphics card maker, games and browsers included);
    otherwise NVIDIA's list of compute programs. This program and Windows' own desktop parts are left out."""
    mine = {os.getpid()}
    try:
        import psutil
        me = psutil.Process()
        mine |= {c.pid for c in me.children(recursive=True)} | {me.ppid()}
    except Exception:       # noqa
        pass
    mine |= set(exclude or ())
    found = {}
    run = runner or (lambda cmd: subprocess.run(cmd, capture_output=True, text=True, timeout=8,
                                                creationflags=_NO_WINDOW).stdout)
    if sys.platform == "win32" or runner:
        try:
            found = parse_counters(run(["powershell", "-NoProfile", "-Command", _PS]))
        except Exception:       # noqa
            found = {}
    if not found:
        exe = shutil.which("nvidia-smi")
        if exe:
            try:
                txt = run([exe, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
                for line in (txt or "").splitlines():
                    a = [x.strip() for x in line.split(",")]
                    if len(a) == 2 and a[0].isdigit():
                        mem = float(a[1]) / 1024 if a[1].replace(".", "").isdigit() else 0.0
                        found[int(a[0])] = {"mem": mem, "busy": 0.0}
            except Exception:       # noqa
                pass
    users = []
    for pid, d in found.items():
        if pid in mine:
            continue
        name = _name(pid)
        if name.lower() in IGNORE:
            continue
        if d["mem"] >= MEM_NOTE or d["busy"] >= BUSY_NOTE:
            users.append(dict(name=name, pid=pid, mem=round(d["mem"], 1), busy=round(d["busy"])))
    users.sort(key=lambda u: (u["mem"], u["busy"]), reverse=True)
    return users


def competition_text(users):
    """Plain-English note for the start question, or None when nobody else is really using the card."""
    if not users:
        return None
    lines = []
    for u in users[:8]:
        bits = []
        if u["mem"] >= MEM_NOTE:
            bits.append(f"{u['mem']:.1f} GB graphics memory")
        if u["busy"] >= BUSY_NOTE:
            bits.append(f"{u['busy']}% busy")
        lines.append(f"  • {u['name']} - " + ", ".join(bits))
    mem = sum(u["mem"] for u in users)
    return ("🎮 Other programs are using your graphics card right now:\n" + "\n".join(lines) +
            (f"\n\nTogether they hold {mem:.1f} GB of graphics memory." if mem >= 1 else "") +
            "\n\nClosing them before a long job makes it faster (the AI gets the whole card) and avoids "
            "'graphics memory full' slow-downs. Nothing is closed by this program - save your work in them "
            "and close them yourself if you like.")


# ------------------------------------------------------------------ the guard
class Guard:
    def __init__(self, readers=None):
        from .config import FOLDERS
        self.readers = readers or dict(gpu=read_gpu, ram=read_ram, power=read_power, commit=read_commit,
                                       disk=lambda: read_disk(FOLDERS["temp"] if os.path.isdir(FOLDERS["temp"])
                                                              else os.path.expanduser("~")))
        self.enabled = True
        self.reading = {}
        self.reason = None                # why jobs are paused right now (None = all fine)
        self.warned_battery = False
        self.log = lambda m: None
        self.pauses = 0
        self.asked = set()                # GPU competitors already mentioned this session
        self._lock = threading.Lock()
        self._thread = None
        self._stop = threading.Event()
        self.low_power = LOW_POWER_MODES[1]
        self._last_cp = None

    # ---------------------------------------------------- 🔋 low-power mode
    def quiet(self, now=None, power=None):
        """Is low-power mode on right now?"""
        m = self.low_power
        if m == "On":
            return True
        if m == "Off":
            return False
        pw = power if power is not None else self.reading.get("power")
        if pw and pw.get("battery"):
            return True
        h = (now or time.localtime()).tm_hour
        return h >= NIGHT[0] or h < NIGHT[1]

    def rest(self, sleep=time.sleep, clock=time.time):
        """Rest a little after each step of work (only in low-power mode)."""
        now = clock()
        last, self._last_cp = self._last_cp, now
        if last is None or not self.quiet():
            return 0.0
        work = min(max(now - last, 0.0), 10.0)
        r = min(work * LOW_REST / (1 - LOW_REST), 3.0)
        if r > 0.01:
            sleep(r)
        self._last_cp = clock()
        return r

    # ---------------------------------------------------- monitoring
    def start(self, log=None):
        if log:
            self.log = log
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, daemon=True, name="safety-guard")
            self._thread.start()

    def shutdown(self):
        self._stop.set()

    def _loop(self):
        while not self._stop.is_set():
            self.poll()
            self._stop.wait(INTERVAL)

    def poll(self):
        """One reading + decision (also called directly by tests)."""
        rd = {}
        for k, f in self.readers.items():
            try:
                rd[k] = f()
            except Exception:       # noqa
                rd[k] = None
        try:
            self.last_temp = (rd.get("gpu") or {}).get("temp")
        except Exception:       # noqa
            pass
        with self._lock:
            self.reading = rd
            self.reason = self._decide(rd, self.reason)
        return self.reason

    def _decide(self, rd, was):
        """Pause reasons with hysteresis: a reason stays until its 'resume' level is reached."""
        g, ram, pw, disk = rd.get("gpu"), rd.get("ram"), rd.get("power"), rd.get("disk")
        why = []
        if g and g.get("temp") is not None:
            t = g["temp"]
            cool = LOW_COOLER if self.quiet(power=pw) else 0
            hot = t >= GPU_PAUSE - cool or (was and "graphics card" in was and t > GPU_RESUME - cool)
            if hot:
                why.append(f"the graphics card is {t:.0f} °C - cooling down to {GPU_RESUME - cool} °C"
                           + (" (🔋 low-power mode)" if cool else ""))
        if ram is not None:
            low = ram < RAM_PAUSE or (was and "memory" in was and ram < RAM_RESUME)
            if low:
                why.append(f"only {ram:.1f} GB memory (RAM) free - close other programs")
        cm = rd.get("commit")
        if cm:
            low = cm[0] < COMMIT_PAUSE or (was and "virtual memory" in was and cm[0] < COMMIT_RESUME)
            if low:
                why.append(f"only {cm[0]:.1f} GB of Windows virtual memory free - close other programs")
        if disk is not None:
            low = disk < DISK_PAUSE or (was and "drive" in was and disk < DISK_RESUME)
            if low:
                why.append(f"only {disk:.1f} GB free on the temporary-files drive - free some space")
        if pw and pw.get("battery"):
            if not self.warned_battery:
                self.warned_battery = True
                self.log("🛡 This laptop is running on battery - plug it in for long jobs (the job pauses at "
                         f"{BATTERY_PAUSE}% so the PC never switches off in the middle).")
            if pw.get("percent") is not None and pw["percent"] <= BATTERY_PAUSE:
                why.append(f"battery at {pw['percent']}% - plug the charger in")
        elif pw is not None:
            self.warned_battery = False
        return "; ".join(why) or None

    # ---------------------------------------------------- pausing jobs
    def checkpoint(self, stop=None, report=None):
        """Called at every progress point of a job: waits here while something is unsafe (and rests a little in
        🔋 low-power mode)."""
        if self.enabled:
            self.rest()
        if not self.enabled or not self.reason:
            return
        self.pauses += 1
        first = self.reason
        self.log(f"🛡 Paused for safety: {first}. The job continues by itself.")
        last_note = 0.0
        while self.enabled and self.reason:
            if stop is not None and stop.is_set():
                return
            now = time.time()
            if report and now - last_note > 5:
                last_note = now
                try:
                    report(stage=f"⏸ Paused for safety - {self.reason}")
                except Exception:       # noqa
                    pass
            time.sleep(0.5)
        self.log("🛡 Safe again - the job continues.")

    def wrap(self, progress, stop=None):
        """A job's progress callback that also pauses the job while it is unsafe."""
        def p(**k):
            self.checkpoint(stop, progress)
            return progress(**k)
        return p

    # ---------------------------------------------------- header badge
    def badge(self):
        rd = self.reading or {}
        bits = []
        g = rd.get("gpu")
        if g and g.get("temp") is not None:
            bits.append(f"GPU {g['temp']:.0f}°C")
            if g.get("power") and g.get("limit"):
                bits.append(f"{g['power']:.0f}/{g['limit']:.0f} W")
        if rd.get("ram") is not None:
            bits.append(f"RAM {rd['ram']:.0f} GB free")
        pw = rd.get("power")
        if pw and pw.get("battery"):
            bits.append(f"🔋 {pw.get('percent', '?')}%")
        if not self.enabled:
            return "🛡 Guard off"
        if self.reason:
            return "🛡 ⏸ " + (" · ".join(bits) or "paused")
        return "🛡 " + (" · ".join(bits) or "Guard on")


    # ---------------------------------------------------- 🎮 before a job
    def gpu_check(self, ask, users=None, window=None):
        """Before a job: if other programs use the graphics card, window(users) (the 🎮 window with a Close
        button per program) or ask(text) -> True to start now. Each program is mentioned once per session.
        Returns True when the job should start."""
        if not self.enabled:
            return True
        try:
            users = gpu_users() if users is None else users
        except Exception:       # noqa
            return True
        new = [u for u in users if u["name"].lower() not in self.asked]
        txt = competition_text(new)
        if not txt:
            return True
        self.asked |= {u["name"].lower() for u in new}
        self.log("🎮 " + ", ".join(f"{u['name']} ({u['mem']:.1f} GB, {u['busy']}% busy)" for u in new)
                 + " also use the graphics card.")
        if window is not None:
            try:
                return bool(window(new))
            except Exception:       # noqa  (no window possible -> the plain question)
                pass
        return bool(ask(txt + "\n\nStart the job now anyway?\n(No = wait, close them, then press Start again.)"))


GUARD = Guard()


_ADVISED = {"done": False}


def before_job(ask, log=print):
    """🛩 Before a big job: give the graphics memory of an idle AI photo model back, and (once per session) warn
    when Windows' virtual memory is too small. ask(text) -> True to continue anyway."""
    try:
        import sys as _s
        if "auto3d.ai_examples" in _s.modules:
            from .ai_examples import park, unload
            from . import sysprofile
            prof = sysprofile._P.get("p")
            (park if prof is not None and prof.park_in_ram else unload)()     # 🧠 RAM keeps it, or let it go
    except Exception:       # noqa
        pass
    if _ADVISED["done"]:
        return True
    _ADVISED["done"] = True
    try:                       # 🧠 virtual memory: asked when the program starts (pagefile.py) - never mid-job
        from .pagefile import assess
        problem, text = assess()
        if problem in ("off", "small"):
            log("⚠ " + text + " (restart the program: it offers 🛠 Fix it for me.)")
    except Exception:       # noqa
        pass
    return True
