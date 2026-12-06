# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🌐 Publish this version to GitHub (☰ Tools) - so ⬆ Updates on every PC with this program finds new versions.

Uses GitHub's own free command-line tool (GitHub CLI, "gh"): it is set up in the program's tools folder the first
time. Signing in is GitHub's official device approval: the window shows a one-time code and opens
github.com/login/device - you sign in THERE (in your browser) and type the code. This program never sees or asks
for your password; GitHub CLI keeps the approval in Windows' own credential store.

Then: the repository is made if it isn't there (public, so every copy of the program can download updates without
signing in), this version is packed (only the program's own files - never your settings, learned files, models or
movies) and uploaded as a release "v<version>" with the What's new notes, and ⬆ Updates is pointed at it."""
import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
import zipfile

from .config import APP_VERSION
from .updater import PROGRAM_PARTS, ROOT, fetch_json, fetch_file, save_state, state

NO_WINDOW = 0x08000000 if os.name == "nt" else 0
TOOLS = os.path.join(ROOT, "tools", "gh")
REPO_NAME = "all-in-one-cinema-3d-deluxe"
DEVICE_URL = "https://github.com/login/device"


def gh_exe():
    for p in (os.path.join(TOOLS, "bin", "gh.exe"), os.path.join(TOOLS, "bin", "gh")):
        if os.path.isfile(p):
            return p
    return shutil.which("gh")


def install_gh(log=print, stop=None):
    """GitHub CLI (portable zip from GitHub's own release page) into the program's tools folder."""
    j = fetch_json("https://api.github.com/repos/cli/cli/releases/latest")
    asset = next((a for a in j.get("assets") or []
                  if re.match(r"gh_[\d.]+_windows_amd64\.zip$", a.get("name", ""))), None)
    if not asset:
        raise RuntimeError("GitHub CLI for Windows was not found on its release page")
    os.makedirs(TOOLS, exist_ok=True)
    z = os.path.join(TOOLS, "gh.zip")
    log(f"🌐 Setting up GitHub CLI {j.get('tag_name', '')}…")
    fetch_file(asset["browser_download_url"], z, log=log, stop=stop)
    with zipfile.ZipFile(z) as zf:
        zf.extractall(TOOLS)
    os.remove(z)
    exe = gh_exe()
    if not exe:
        raise RuntimeError("gh.exe is missing in the download")
    return exe


def gh(args, exe=None, timeout=600):
    from .netguard import wait
    wait("GitHub")                                   # 🚦 never during a video job
    exe = exe or gh_exe()
    env = dict(os.environ, GH_PROMPT_DISABLED="1", GH_NO_UPDATE_NOTIFIER="1")
    env.pop("GH_TOKEN", None)
    env.pop("GITHUB_TOKEN", None)
    return subprocess.run([exe] + list(args), capture_output=True, text=True, timeout=timeout, env=env,
                          creationflags=NO_WINDOW)


def signed_in(exe=None):
    try:
        return gh(["auth", "status", "--hostname", "github.com"], exe, 60).returncode == 0
    except Exception:       # noqa
        return False


def sign_in(on_code, exe=None, timeout=900, scopes="repo"):
    """GitHub's device approval: on_code(code, url) is called with the one-time code to type at the url."""
    exe = exe or gh_exe()
    return _device_flow([exe, "auth", "login", "--hostname", "github.com", "--git-protocol", "https", "--web",
                         "--scopes", scopes], on_code, timeout)


def scopes(exe=None):
    """The permissions this sign-in has, e.g. {'repo', 'workflow'}."""
    r = gh(["api", "-i", "user"], exe, 60)
    m = re.search(r"(?im)^x-oauth-scopes:\s*(.*)$", r.stdout or "")
    return {s.strip() for s in (m.group(1) if m else "").split(",") if s.strip()}


def ensure_workflow_scope(on_code, exe=None, timeout=900):
    """🤖 Putting the automatic learning check on the page needs GitHub's 'workflow' permission (only the maker).
    Asked once - with the same one-time code in your browser."""
    if "workflow" in scopes(exe):
        return False
    _device_flow([exe or gh_exe(), "auth", "refresh", "--hostname", "github.com", "--scopes", "workflow"], on_code,
                 timeout)
    return True


def _device_flow(cmd, on_code, timeout=900):
    from .netguard import wait
    wait("GitHub")
    env = dict(os.environ, GH_NO_UPDATE_NOTIFIER="1")
    env.pop("GH_TOKEN", None)
    env.pop("GITHUB_TOKEN", None)
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, env=env, creationflags=NO_WINDOW)
    shown = False
    out = []
    try:
        for line in p.stdout:
            out.append(line)
            m = re.search(r"one-time code:\s*([A-Z0-9]{4}-[A-Z0-9]{4})", line)
            if m and not shown:
                shown = True
                on_code(m.group(1), DEVICE_URL)
                try:
                    p.stdin.write("\n")                  # ("Press Enter to open github.com in your browser")
                    p.stdin.flush()
                except Exception:       # noqa
                    pass
        p.wait(timeout=timeout)
    finally:
        if p.poll() is None:
            p.kill()
    if p.returncode != 0:
        raise RuntimeError("GitHub sign-in did not finish: " + "".join(out).strip()[-200:])
    return True


def user(exe=None):
    r = gh(["api", "user", "--jq", ".login"], exe, 60)
    if r.returncode != 0 or not r.stdout.strip():
        raise RuntimeError("your GitHub user name could not be read")
    return r.stdout.strip()


def lock_down(full, exe=None):
    """🔒 Only you can change the page (GitHub allows that only for the owner and people the owner adds - this
    program adds nobody). 💬 Issues are ON so people can report problems and ideas - posting an issue never lets
    anyone change a file; you can answer, close or delete issues. Wiki, projects and discussions stay off."""
    gh(["repo", "edit", full, "--enable-issues=true", "--enable-wiki=false", "--enable-projects=false",
        "--enable-discussions=false", "--description", DESCRIPTION] + [x for t in TOPICS for x in ("--add-topic", t)],
       exe, 60)


DESCRIPTION = ("Free Windows program: restore, colorize, upscale, clean the sound of and convert old films to 3D - "
               "never sold")
TOPICS = ("2d-to-3d", "colorization", "video-restoration", "upscaling", "depth-estimation", "sbs-3d", "windows",
          "free-software")
README = ("# All In One Cinema 3D Deluxe\n\nReleases of All In One Cinema 3D Deluxe by Michael Curkendall, for the "
          "program's built-in ⬆ Updates.\n\n**This program is free of charge. It must never be bought or sold.**\n")


def ensure_readme(full, exe=None):
    """Releases need at least one file on the page - a short README (also made for a page you created empty)."""
    if gh(["api", f"repos/{full}/readme", "--jq", ".name"], exe, 60).returncode == 0:
        return
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as t:
        json.dump(dict(message="README", content=base64.b64encode(README.encode("utf-8")).decode("ascii")), t)
        tj = t.name
    try:
        gh(["api", "-X", "PUT", f"repos/{full}/contents/README.md", "--input", tj], exe, 60)
    finally:
        os.remove(tj)


# ---------------------------------------------------------------- 📄 the repository's front page
PAGE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "github_page")
HELP_IMAGES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "help_images")


def page_files(full, version=APP_VERSION, page_dir=None):
    """📄 The front page: README.md (everything the program does, in order, with example pictures) and the
    pictures it shows -> [(path in the repository, bytes)]."""
    page_dir = page_dir or PAGE_DIR
    with open(os.path.join(page_dir, "README.md"), encoding="utf-8") as f:
        text = f.read()
    text = (text.replace("{{RELEASES}}", f"https://github.com/{full}/releases/latest")
            .replace("{{ISSUES}}", f"https://github.com/{full}/issues").replace("{{VERSION}}", version))
    out = [("README.md", text.encode("utf-8")), ("CHANGES.md", changes_text().encode("utf-8"))]
    from .config import APP_DIR
    for name in ("LICENSE.md", "AUTHORSHIP.txt"):                     # 📜 ✍ (GitHub shows the license on the page)
        fp = os.path.join(APP_DIR, name)
        if os.path.isfile(fp):
            with open(fp, "rb") as f:
                out.append((name, f.read()))
    for name in ISSUE_TEMPLATES:
        out.append((f".github/ISSUE_TEMPLATE/{name}", ISSUE_TEMPLATES[name].replace("{{REPO}}", full).encode("utf-8")))
    for name in sorted(set(re.findall(r"images/([\w.-]+\.png)", text))):
        for d in (os.path.join(page_dir, "images"), HELP_IMAGES):
            fp = os.path.join(d, name)
            if os.path.isfile(fp):
                with open(fp, "rb") as f:
                    out.append(("images/" + name, f.read()))
                break
    return out



def _notes():
    """whatsnew.NOTES - read from the file itself (works without the window toolkit loaded)."""
    import ast
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "whatsnew.py"), encoding="utf-8") as stream:
            tree = ast.parse(stream.read())
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "NOTES" for t in node.targets):
                return ast.literal_eval(node.value)
    except (OSError, ValueError, SyntaxError):
        pass
    return {}


ISSUE_TEMPLATES = {
    "problem_report.md": """---
name: 🧾 Problem report
about: Something does not work as it should
title: "Problem: "
labels: problem
---

**Tip:** open the local report from the Errors tab. Review and redact filenames, folders and personal details
before attaching it here. The program does not upload learned data or submit the report automatically.

**Version** (ⓘ About):
**Windows version and graphics card:**
**Which tab / step:**
**What happened, and what did you expect?**
**What did the log or error message say?** (please remove anything personal)
""",
    "idea.md": """---
name: 💡 Idea or improvement
about: Suggest something that would make the program better
title: "Idea: "
labels: idea
---

**What would you like the program to do?**
**Why would it help?**

By posting an idea you agree to the contribution terms in LICENSE.md (section 5.2): the author may use it in the
program, including in future versions.
""",
    "config.yml": """blank_issues_enabled: false
contact_links:
  - name: 📖 Help inside the program
    url: https://github.com/{{REPO}}#-help-inside-the-program
    about: The ❓ Help tab answers most questions, step by step.
""",
}


def changes_text():
    """📜 Version history page - from the What's new notes of every version."""
    lines = ["# Version history", "", "What changed in each version of All In One Cinema 3D Deluxe (newest first). "
             "The program is free of charge - it must never be bought or sold.", ""]
    NOTES = _notes()

    def key(v):
        return tuple(int(x) for x in re.findall(r"\d+", v))
    for v in sorted(NOTES, key=key, reverse=True):
        lines += [f"## {v}", ""] + [f"- **{t}** - {d}" for t, d, _ in NOTES[v]] + [""]
    return "\n".join(lines)


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _blob_sha(data):
    import hashlib
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()   # how GitHub names a file's content


def post_page(full, exe=None, log=print, version=APP_VERSION, page_dir=None):
    """📄 Put the README and its pictures on the repository's page - only files that changed are sent.
    -> number of files sent."""
    sent = 0
    for path, data in page_files(full, version, page_dir):
        r = gh(["api", f"repos/{full}/contents/{path}", "--jq", ".sha"], exe, 60)
        old = r.stdout.strip() if r.returncode == 0 else ""
        if old == _blob_sha(data):
            continue
        body = dict(message=f"{'Update' if old else 'Add'} {path} ({version})",
                    content=base64.b64encode(data).decode("ascii"))
        if old:
            body["sha"] = old
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as t:
            json.dump(body, t)
            tj = t.name
        try:
            w = gh(["api", "-X", "PUT", f"repos/{full}/contents/{path}", "--input", tj], exe, 120)
        finally:
            os.remove(tj)
        if w.returncode != 0:
            raise RuntimeError(f"the page file {path} could not be sent: " + (w.stderr or "").strip()[-200:])
        sent += 1
    log(f"📄 The repository's page is up to date ({sent} file(s) sent)." if sent else
        "📄 The repository's page was already up to date.")
    return sent


def ensure_repo(login, name=REPO_NAME, exe=None, log=print):
    full = f"{login}/{name}"
    if gh(["repo", "view", full, "--json", "name"], exe, 60).returncode == 0:
        lock_down(full, exe)
        ensure_readme(full, exe)
        return full
    log(f"🌐 Making the repository {full} (public - so every copy can download updates)…")
    r = gh(["repo", "create", full, "--public", "--description",
            "All In One Cinema 3D Deluxe - releases for the built-in ⬆ Updates"], exe, 120)
    if r.returncode != 0:
        raise RuntimeError("the repository could not be made: " + (r.stderr or "").strip()[-200:])
    lock_down(full, exe)
    ensure_readme(full, exe)
    return full


def release_zip(dest, root=ROOT, source=None):
    """Package program files and the explicit update source, never local learned data."""
    top = "All In One Cinema 3D Deluxe"
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        if source:
            z.writestr(f"{top}/auto3d/update_source.txt", source)
        for part in PROGRAM_PARTS:
            src = os.path.join(root, part)
            if os.path.isfile(src):
                z.write(src, f"{top}/{part}")
            elif os.path.isdir(src):
                for r, ds, fs in os.walk(src):
                    ds[:] = [x for x in ds if x != "__pycache__"]
                    for f in fs:
                        p = os.path.join(r, f)
                        rel = os.path.relpath(p, root).replace(os.sep, "/")
                        if source and rel == "auto3d/update_source.txt":
                            continue
                        z.write(p, f"{top}/{rel}")
    return dest


def notes_for(version=APP_VERSION):
    return "\n".join(f"- **{t}** - {d}" for t, d, _ in _notes().get(version, [])) or f"Version {version}"


def publish(on_code, name=REPO_NAME, log=print, stop=None, version=APP_VERSION):
    """Everything: GitHub CLI, sign-in (only the first time), repository, release upload, ⬆ Updates pointed at it.
    -> 'login/name'"""
    exe = gh_exe() or install_gh(log=log, stop=stop)
    if not signed_in(exe):
        log("🌐 Approve this program on GitHub's page (type the code shown in the window)…")
        sign_in(on_code, exe)
    login = user(exe)
    try:                                                 # 🤖 the automatic learning check needs this (once)
        if ensure_workflow_scope(on_code, exe):
            log("🤖 GitHub allowed this program to put the automatic learning check on your page.")
    except Exception as e:      # noqa
        log(f"🤖 (the automatic learning check was not allowed: {type(e).__name__} - the rest still works)")
    full = ensure_repo(login, name, exe, log)
    try:                                                 # 📄 the front page: what the program does, with pictures
        post_page(full, exe, log, version)
    except Exception as e:      # noqa  (the release still goes up)
        log(f"📄 The page text could not be updated ({type(e).__name__}: {str(e)[:120]}) - the release is still sent.")
    tag = "v" + version
    with tempfile.TemporaryDirectory() as tmp:
        z = release_zip(os.path.join(tmp, f"AllInOneCinema3D-Deluxe-{version}.zip"), source=full)
        check = sha256(z)                                # 🔐 so anyone can check the download was not changed
        notes = (notes_for(version) + f"\n\n**Check your download (SHA-256):** `{check}`\n\nThis program is free "
                 "of charge - it must never be bought or sold.")
        if gh(["release", "view", tag, "--repo", full], exe, 60).returncode == 0:
            log(f"🌐 {tag} is already on GitHub - its zip is replaced with this one…")
            r = gh(["release", "upload", tag, z, "--repo", full, "--clobber"], exe, 1800)
            if r.returncode == 0:
                gh(["release", "edit", tag, "--repo", full, "--notes", notes], exe, 60)   # (the new check code)
        else:
            log(f"🌐 Uploading {tag} to {full}…")
            r = gh(["release", "create", tag, z, "--repo", full, "--title",
                    f"All In One Cinema 3D Deluxe {version}", "--notes", notes], exe, 1800)
        if r.returncode != 0:
            raise RuntimeError("the upload failed: " + (r.stderr or "").strip()[-200:])
    st = state()
    st["source"] = full                                  # ⬆ Updates now checks here
    save_state(st)
    log(f"🌐 Published {tag} at https://github.com/{full}/releases - ⬆ Updates on every copy finds it there.")
    return full


def window(app):
    """☰ Tools → 🌐 Publish this version to GitHub…"""
    import threading
    import webbrowser
    import customtkinter as ctk
    from .tutorial import ACCENT, BG, BORDER, CARD, GOOD, MUTED, TEXT
    from .uiq import UIQueue
    w = ctk.CTkToplevel(app)
    w.title("🌐 Publish this version to GitHub")
    w.geometry("640x460")
    w.configure(fg_color=BG)
    ui = UIQueue(w)
    c = ctk.CTkFrame(w, fg_color=CARD, corner_radius=16, border_width=1, border_color=BORDER)
    c.pack(fill="both", expand=True, padx=14, pady=14)
    ctk.CTkLabel(c, text=f"🌐  Publish version {APP_VERSION} to GitHub", text_color=TEXT,
                 font=ctk.CTkFont(size=18, weight="bold")).pack(anchor="w", padx=18, pady=(14, 4))
    ctk.CTkLabel(c, wraplength=580, justify="left", text_color=MUTED, text=(
        "Uploads this version so ⬆ Updates on every PC with the program finds it. The first time, a code appears "
        "here and GitHub's own page opens: sign in there and type the code. This program never asks for your "
        "password. Only the program's files are uploaded - never your settings, learned files, models or movies."
    )).pack(anchor="w", padx=18)
    row = ctk.CTkFrame(c, fg_color="transparent")
    row.pack(fill="x", padx=18, pady=10)
    ctk.CTkLabel(row, text="Repository name:", text_color=MUTED).pack(side="left")
    name = ctk.CTkEntry(row, width=260)
    name.insert(0, (state().get("source") or "").split("/")[-1] or REPO_NAME)
    name.pack(side="left", padx=8)
    code = ctk.CTkLabel(c, text="", text_color=TEXT, font=ctk.CTkFont(size=30, weight="bold"))
    code.pack(pady=(6, 0))
    status = ctk.CTkLabel(c, text="", text_color=MUTED, wraplength=580, justify="left")
    status.pack(anchor="w", padx=18, pady=6)

    def show_code(cd, url):
        def f():
            code.configure(text=cd)
            status.configure(text=f"Type this code on GitHub's page ({url}) - it opens now. Sign in there if asked, "
                                  "then press Continue / Authorize.")
            try:
                w.clipboard_clear()
                w.clipboard_append(cd)
            except Exception:       # noqa
                pass
            webbrowser.open(url)
        ui.put(f)

    def log(m):
        ui.put(lambda: status.configure(text=m))
        try:
            app._log(m)
        except Exception:       # noqa
            pass

    def go():
        btn.configure(state="disabled")
        nm = re.sub(r"[^\w.\-]", "-", name.get().strip()) or REPO_NAME

        def work():
            try:
                full = publish(show_code, nm, log=log)
                ui.put(lambda: (code.configure(text="✓"), status.configure(
                    text=f"✓ Published to github.com/{full} - ⬆ Updates now checks there.", text_color=GOOD)))
            except Exception as e:      # noqa
                ui.put(lambda e=e: (status.configure(text=f"✕ {e}", text_color="#ef4444"),
                                    btn.configure(state="normal")))
        threading.Thread(target=work, daemon=True, name="gh-publish").start()
    btn = ctk.CTkButton(c, text=f"🌐 Publish {APP_VERSION}", height=40, fg_color=ACCENT, command=go)
    btn.pack(pady=8)
    return w
