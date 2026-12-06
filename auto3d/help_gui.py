# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""❓ Help tab: search "how do I…" guides and the full README in plain English.

Left: a search bar and the list of topics (grouped by what you want to do; while searching: the best matches with
a short preview). Right: the chosen topic, nicely laid out, with the searched words highlighted and a button that
opens the tab it is about."""
import os
import re
import tkinter as tk
import webbrowser

import customtkinter as ctk

from . import help_content as hc
from .gui import ACCENT, ACCENT_HOVER, BORDER, CARD, CARD_2, MUTED, TAB_COLORS, TEXT

HELP_COLOR = "#0ea5e9"
CAT_COLORS = {"Start here": HELP_COLOR, "3D": TAB_COLORS["3d"], "Colorize": TAB_COLORS["color"],
              "Restore": TAB_COLORS["restore"], "Upscale": TAB_COLORS["upscale"],
              "All-in-One": TAB_COLORS["allinone"], "Audio": TAB_COLORS["audio"], "Tools": "#64748b",
              "Problems & fixes": "#ef4444", "Full reference": "#475569"}
TAB_NAMES = {"3d": "🎬 3D", "color": "🎨 Colorize", "restore": "🧹 Restore", "upscale": "⬆ Upscale",
             "allinone": "✨ All-in-One", "audio": "🔊 Audio"}
PLACEHOLDER = "Search help - e.g. colorize, watch on Quest, remove logo, out of memory…"
MAX_RESULTS = 40
IMG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "help_images")


class HelpPage(ctk.CTkFrame):
    worker = None                     # not a job page: nothing runs here
    rows = []

    def __init__(self, master, app):
        super().__init__(master, fg_color="transparent")
        import threading
        self.app = app
        self.stop_event = threading.Event()
        self.topics = hc.all_topics()
        self.by_id = {t[0]: t for t in self.topics}
        self.current = None
        self._after = None
        self._buttons = []
        self._build()
        self.show_list()
        self.open_topic("start")

    # ------------------------------------------------------------------ layout
    def _build(self):
        head = ctk.CTkFrame(self, fg_color=CARD, corner_radius=16)
        head.pack(fill="x", pady=(0, 10))
        tl = ctk.CTkFrame(head, fg_color="transparent")
        tl.pack(fill="x", padx=18, pady=(14, 4))
        ctk.CTkLabel(tl, text="❓  Help & how-to", font=ctk.CTkFont(size=22, weight="bold"),
                     text_color=TEXT).pack(side="left")
        guide = os.path.join(os.path.dirname(os.path.dirname(__file__)), "HELP.md")
        ctk.CTkButton(tl, text="Open full written guide", width=170, height=30, corner_radius=12,
                      fg_color=CARD_2, hover_color=BORDER, text_color=TEXT,
                      command=lambda: _open_file(guide)).pack(side="right")
        ctk.CTkLabel(head, text="Type what you want to do, or pick a topic. Every answer is written step by step.",
                     text_color=MUTED, anchor="w").pack(fill="x", padx=18)
        sb = ctk.CTkFrame(head, fg_color="transparent")
        sb.pack(fill="x", padx=18, pady=(8, 14))
        self.q = ctk.StringVar(value="")
        self.entry = ctk.CTkEntry(sb, textvariable=self.q, placeholder_text=PLACEHOLDER, height=42,
                                  corner_radius=21, border_width=2, border_color=HELP_COLOR, fg_color=CARD_2,
                                  font=ctk.CTkFont(size=15))
        self.entry.pack(side="left", fill="x", expand=True)
        self.clear_btn = ctk.CTkButton(sb, text="✕  Clear", width=90, height=42, corner_radius=21,
                                       fg_color=CARD_2, hover_color=BORDER, text_color=TEXT, command=self.clear)
        self.clear_btn.pack(side="left", padx=(8, 0))
        self.q.trace_add("write", lambda *a: self._schedule())
        self.entry.bind("<Return>", lambda e: self._open_first())
        self.entry.bind("<Escape>", lambda e: self.clear())
        chips = ctk.CTkFrame(head, fg_color="transparent")
        chips.pack(fill="x", padx=18, pady=(0, 14))
        ctk.CTkLabel(chips, text="Popular:", text_color=MUTED).pack(side="left", padx=(0, 6))
        for word, tid in (("First video", "start"), ("Colorize", "colorize"), ("3D for headsets", "watch3d"),
                          ("Wrong colours", "scenecolour"), ("Remove logo", "logo"), ("4K", "upscale"),
                          ("Out of memory", "memory")):
            ctk.CTkButton(chips, text=word, height=26, width=10, corner_radius=13, fg_color=CARD_2,
                          hover_color=BORDER, text_color=TEXT, font=ctk.CTkFont(size=12),
                          command=lambda t=tid: self.open_topic(t)).pack(side="left", padx=3)

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True)
        body.grid_columnconfigure(0, weight=2, uniform="h")
        body.grid_columnconfigure(1, weight=5, uniform="h")
        body.grid_rowconfigure(0, weight=1)
        left = ctk.CTkFrame(body, fg_color=CARD, corner_radius=16)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        self.list_title = ctk.CTkLabel(left, text="Topics", anchor="w", text_color=MUTED,
                                       font=ctk.CTkFont(size=13, weight="bold"))
        self.list_title.pack(fill="x", padx=14, pady=(12, 4))
        self.listbox = ctk.CTkScrollableFrame(left, fg_color="transparent")
        self.listbox.pack(fill="both", expand=True, padx=6, pady=(0, 8))

        right = ctk.CTkFrame(body, fg_color=CARD, corner_radius=16)
        right.grid(row=0, column=1, sticky="nsew")
        bar = ctk.CTkFrame(right, fg_color="transparent")
        bar.pack(fill="x", padx=18, pady=(12, 0))
        self.crumb = ctk.CTkLabel(bar, text="", text_color=MUTED, anchor="w", font=ctk.CTkFont(size=12))
        self.crumb.pack(side="left")
        self.go_btn = ctk.CTkButton(bar, text="", height=30, corner_radius=12, fg_color=ACCENT,
                                    hover_color=ACCENT_HOVER, command=self._go_tab)
        self.copy_btn = ctk.CTkButton(bar, text="⧉  Copy", width=80, height=30, corner_radius=12, fg_color=CARD_2,
                                      hover_color=BORDER, text_color=TEXT, command=self._copy)
        self.copy_btn.pack(side="right", padx=(8, 0))
        self.reader = ctk.CTkTextbox(right, fg_color=CARD, text_color=TEXT, wrap="word", border_width=0,
                                     activate_scrollbars=True)
        self.reader.pack(fill="both", expand=True, padx=10, pady=(4, 8))
        self.foot = ctk.CTkLabel(right, text="Not what you needed? Try other words, hold the mouse over any button "
                                             "for help, or press 🧾 Report in the header.",
                                 text_color=MUTED, anchor="w", font=ctk.CTkFont(size=11))
        self.foot.pack(fill="x", padx=18, pady=(0, 10))
        self._tags()

    def _tags(self):
        t = self.reader._textbox
        base = ("Segoe UI", 11)
        t.configure(font=base, spacing1=2, spacing3=4, padx=14, pady=10, cursor="arrow", insertwidth=0)
        t.tag_configure("h1", font=("Segoe UI", 19, "bold"), foreground="#ffffff", spacing1=4, spacing3=10)
        t.tag_configure("h2", font=("Segoe UI", 14, "bold"), foreground=HELP_COLOR, spacing1=14, spacing3=4)
        t.tag_configure("h3", font=("Segoe UI", 12, "bold"), foreground=TEXT, spacing1=10, spacing3=2)
        t.tag_configure("b", font=("Segoe UI", 11, "bold"), foreground="#ffffff")
        t.tag_configure("i", font=("Segoe UI", 11, "italic"))
        t.tag_configure("code", font=("Consolas", 10), background=CARD_2, foreground="#f0abfc")
        t.tag_configure("bullet", lmargin1=14, lmargin2=32)
        t.tag_configure("bullet2", lmargin1=36, lmargin2=54)
        t.tag_configure("num", lmargin1=10, lmargin2=34, spacing1=4)
        t.tag_configure("numlbl", font=("Segoe UI", 11, "bold"), foreground=HELP_COLOR)
        t.tag_configure("tip", background="#13283a", lmargin1=12, lmargin2=12, rmargin=12, spacing1=8,
                        spacing3=8, foreground="#d6ecfb")
        t.tag_configure("warn", background="#3a2a10", lmargin1=12, lmargin2=12, rmargin=12, spacing1=8,
                        spacing3=8, foreground="#fde9b8")
        t.tag_configure("pre", font=("Consolas", 10), background=CARD_2, lmargin1=12, lmargin2=12)
        t.tag_configure("pic", lmargin1=8, spacing1=6)
        t.tag_configure("caption", font=("Segoe UI", 10, "italic"), foreground=MUTED, lmargin1=14, lmargin2=14,
                        spacing3=10)
        t.tag_configure("hit", background="#facc15", foreground="#111111")
        t.tag_raise("hit")

    # ------------------------------------------------------------------ the list
    def _clear_list(self):
        for b in self._buttons:
            try:
                b.destroy()
            except Exception:
                pass
        self._buttons = []

    def show_list(self):
        """No search: every guide by category, then the full reference."""
        self._clear_list()
        self.list_title.configure(text="Topics")
        for cat in hc.CATEGORIES:
            items = [t for t in self.topics if t[1] == cat]
            if not items:
                continue
            lbl = ctk.CTkLabel(self.listbox, text=("📖  " if cat == "Full reference" else "") + cat.upper(),
                               anchor="w", text_color=CAT_COLORS.get(cat, MUTED),
                               font=ctk.CTkFont(size=11, weight="bold"))
            lbl.pack(fill="x", padx=8, pady=(10, 2))
            self._buttons.append(lbl)
            for t in items:
                self._item(t)

    def _item(self, t, snip=None):
        tid, cat, title = t[0], t[1], t[2]
        f = ctk.CTkFrame(self.listbox, fg_color=CARD_2 if tid == self.current else "transparent", corner_radius=10)
        f.pack(fill="x", padx=2, pady=1)
        f._tid = tid
        txt = ctk.CTkLabel(f, text=title, anchor="w", justify="left", text_color=TEXT, wraplength=260,
                           font=ctk.CTkFont(size=13, weight="bold" if snip else "normal"))
        txt.pack(fill="x", padx=10, pady=(6, 0 if snip else 6))
        widgets = [f, txt]
        if snip:
            c = ctk.CTkLabel(f, text=cat, anchor="w", text_color=CAT_COLORS.get(cat, MUTED),
                             font=ctk.CTkFont(size=10, weight="bold"))
            c.pack(fill="x", padx=10)
            s = ctk.CTkLabel(f, text=snip, anchor="w", justify="left", text_color=MUTED, wraplength=260,
                             font=ctk.CTkFont(size=11))
            s.pack(fill="x", padx=10, pady=(0, 6))
            widgets += [c, s]
        for w in widgets:
            w.bind("<Button-1>", lambda e, i=tid: self.open_topic(i))
            w.bind("<Enter>", lambda e, fr=f: fr.configure(fg_color=BORDER))
            w.bind("<Leave>", lambda e, fr=f, i=tid: fr.configure(fg_color=CARD_2 if i == self.current
                                                                    else "transparent"))
            try:
                w.configure(cursor="hand2")
            except Exception:
                pass
        self._buttons.append(f)
        return f

    def _schedule(self):
        if self._after is not None:
            try:
                self.after_cancel(self._after)
            except Exception:
                pass
        self._after = self.after(180, self.run_search)

    def run_search(self):
        self._after = None
        q = (self.q.get() or "").strip()
        if not q:
            self.show_list()
            if self.current:
                self.open_topic(self.current, keep_list=True)
            return []
        res = hc.search(q, self.topics)[:MAX_RESULTS]
        self._clear_list()
        if not res:
            self.list_title.configure(text="No results")
            m = ctk.CTkLabel(self.listbox, text=f"Nothing found for “{q}”.\n\nTry fewer or simpler words, for "
                                                "example: colour, 3D, logo, sound, slow, memory.",
                             justify="left", anchor="w", text_color=MUTED, wraplength=260)
            m.pack(fill="x", padx=10, pady=10)
            self._buttons.append(m)
            return []
        self.list_title.configure(text=f"{len(res)} result{'s' if len(res) != 1 else ''} for “{q}”")
        for _, t, snip in res:
            self._item(t, snip)
        self.open_topic(res[0][1][0], keep_list=True)
        return res

    def _open_first(self):
        res = self.run_search()
        if res:
            self.open_topic(res[0][1][0], keep_list=True)

    def clear(self):
        self.q.set("")
        self.entry.focus_set()

    # ------------------------------------------------------------------ the reader
    def open_topic(self, tid, keep_list=False):
        tid = hc.ALIASES.get(tid, tid)
        t = self.by_id.get(tid)
        if t is None:
            return
        self.current = tid
        _, cat, title, tab, _, body = t
        self.crumb.configure(text=f"{cat}  ›  {title}", text_color=CAT_COLORS.get(cat, MUTED))
        if tab and tab in TAB_NAMES:
            self.go_btn.configure(text=f"Open the {TAB_NAMES[tab]} tab  ›", fg_color=TAB_COLORS.get(tab, ACCENT),
                                  hover_color=TAB_COLORS.get(tab, ACCENT_HOVER))
            self.go_btn._tab = tab
            self.go_btn.pack(side="right", before=self.copy_btn)
        else:
            self.go_btn.pack_forget()
        self.render(body)
        self.highlight(hc.match_terms(self.q.get() or ""))
        for f in self._buttons:                 # mark the open topic in the list
            if hasattr(f, "_tid"):
                try:
                    f.configure(fg_color=CARD_2 if f._tid == tid else "transparent")
                except Exception:
                    pass

    def render(self, md):
        t = self.reader._textbox
        t.configure(state="normal")
        t.delete("1.0", "end")
        in_pre = False
        self._thead = None
        for raw in md.splitlines():
            line = raw.rstrip()
            if not line.strip().startswith("|"):
                self._thead = None
            if line.strip().startswith("```"):
                in_pre = not in_pre
                continue
            if in_pre:
                t.insert("end", line + "\n", "pre")
                continue
            m = re.match(r"^\s*!\[([^\]]*)\]\(([^)]+)\)\s*$", line)
            if m:                                             # 🖼 a picture that shows how the setting works
                self._picture(m.group(2).strip(), m.group(1).strip())
                continue
            m = re.match(r"^(#{1,4})\s+(.*)", line)
            if m:
                lvl = min(3, len(m.group(1)))
                self._inline(m.group(2), ("h%d" % lvl,))
                t.insert("end", "\n")
                continue
            s = line.strip()
            if not s:
                t.insert("end", "\n")
                continue
            if s.startswith("|"):
                cells = [c.strip() for c in s.strip("|").split("|")]
                if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                    continue
                self._table_row(cells)
                continue
            if s.startswith("!>") or s.startswith(">"):
                warn = s.startswith("!>")
                txt = s[2:].strip() if warn else s[1:].strip()
                t.insert("end", ("⚠  " if warn else "💡  "), ("warn" if warn else "tip",))
                self._inline(txt, ("warn" if warn else "tip",))
                t.insert("end", "\n", ("warn" if warn else "tip",))
                continue
            m = re.match(r"^(\s*)[-*]\s+(.*)", line)
            if m:
                tag = "bullet2" if len(m.group(1)) >= 3 else "bullet"
                t.insert("end", "•  ", (tag, "numlbl"))
                self._inline(m.group(2), (tag,))
                t.insert("end", "\n", (tag,))
                continue
            m = re.match(r"^\s*(\d+)[.)]\s+(.*)", line)
            if m:
                t.insert("end", m.group(1) + ".  ", ("num", "numlbl"))
                self._inline(m.group(2), ("num",))
                t.insert("end", "\n", ("num",))
                continue
            self._inline(s, ())
            t.insert("end", "\n")
        t.configure(state="disabled")
        t.yview_moveto(0)

    def _picture(self, name, caption):
        t = self.reader._textbox
        img = self._load_image(name)
        if img is None:
            t.insert("end", "Illustration unavailable: " + name + "\n", ("warn",))
            return
        t.insert("end", "\n", ("pic",))
        t.image_create("end", image=img, padx=6, pady=4)
        t.insert("end", "\n", ("pic",))
        if caption:
            t.insert("end", caption + "\n", ("caption",))

    def _load_image(self, name):
        cache = self.__dict__.setdefault("_imgs", {})
        if name in cache:
            return cache[name]
        path = os.path.join(IMG_DIR, os.path.basename(name) + ("" if name.endswith(".png") else ".png"))
        img = None
        if os.path.exists(path):
            try:
                img = tk.PhotoImage(file=path)
            except tk.TclError:
                img = None
        cache[name] = img
        return img

    def _table_row(self, cells):
        """A table row as a readable entry: the first cell in bold, the others as "Heading: value" lines."""
        t = self.reader._textbox
        if self._thead is None:
            self._thead = cells
            return
        t.insert("end", "▸  ", ("bullet", "numlbl"))
        self._inline("**" + re.sub(r"\*\*", "", cells[0]) + "**", ("bullet",))
        t.insert("end", "\n", ("bullet",))
        for h, c in zip(self._thead[1:], cells[1:]):
            if not c:
                continue
            if h:
                t.insert("end", re.sub(r"[*`]", "", h) + ":  ", ("bullet2", "numlbl"))
            self._inline(c, ("bullet2",))
            t.insert("end", "\n", ("bullet2",))

    def _inline(self, s, tags):
        """**bold**, `code`, *italic* and [links](…) inside a line."""
        t = self.reader._textbox
        for part in re.split(r"(\[[^\]]+\]\(https?://[^)]+\)|\*\*[^*]+\*\*|`[^`]+`|(?<![\w*])\*[^*\s][^*]*\*(?![\w*]))", s):
            if not part:
                continue
            if part.startswith("**") and part.endswith("**") and len(part) > 4:
                t.insert("end", part[2:-2], tags + ("b",))
            elif part.startswith("`") and part.endswith("`") and len(part) > 2:
                t.insert("end", part[1:-1], tags + ("code",))
            elif part.startswith("*") and part.endswith("*") and len(part) > 2:
                t.insert("end", part[1:-1], tags + ("i",))
            else:
                link = re.fullmatch(r"\[([^\]]+)\]\((https?://[^)]+)\)", part)
                if link:
                    tag = "link-" + t.index("end")
                    t.tag_configure(tag, foreground=HELP_COLOR, underline=True)
                    t.tag_bind(tag, "<Button-1>", lambda _event, url=link[2]: webbrowser.open(url))
                    t.tag_bind(tag, "<Enter>", lambda _event: t.configure(cursor="hand2"))
                    t.tag_bind(tag, "<Leave>", lambda _event: t.configure(cursor="arrow"))
                    t.insert("end", link[1], tags + (tag,))
                else:
                    t.insert("end", part.replace("**", ""), tags)

    def highlight(self, terms):
        t = self.reader._textbox
        t.tag_remove("hit", "1.0", "end")
        first = None
        for w in terms:
            if len(w) < 2:
                continue
            start = "1.0"
            while True:
                pos = t.search(w, start, stopindex="end", nocase=True)
                if not pos or not isinstance(pos, str):
                    break
                end = f"{pos}+{len(w)}c"
                t.tag_add("hit", pos, end)
                if first is None or t.compare(pos, "<", first):
                    first = pos
                start = end
        if first is not None:
            t.see(first)
        return first

    # ------------------------------------------------------------------ buttons
    def _go_tab(self):
        tab = getattr(self.go_btn, "_tab", "")
        if tab:
            self.app.show_page(tab)

    def _copy(self):
        t = self.by_id.get(self.current)
        if t is None:
            return
        text = re.sub(r"\*\*|`", "", hc.IMG_RE.sub(lambda m: m.group(1), t[5]))
        try:
            self.clipboard_clear()
            self.clipboard_append(text)
            self.copy_btn.configure(text="✓  Copied")
            self.after(1500, lambda: self.copy_btn.configure(text="⧉  Copy"))
        except Exception:
            pass

    @staticmethod
    def _manual_pdf():
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        p = os.path.join(root, "User Manual.pdf")
        return p if os.path.exists(p) else ""

    # ------------------------------------------------------------------ page hooks
    def on_open(self):
        try:
            self.entry.focus_set()
        except Exception:
            pass

    def add_paths(self, paths):
        """Videos dropped while Help is open go to the 3D tab, as before."""
        self.app.show_page("3d")
        self.app._add_paths(paths)

    def collect(self):
        return None


def _open_file(p):
    try:
        os.startfile(p)                     # noqa - Windows
    except AttributeError:
        import subprocess
        import sys
        subprocess.Popen(["xdg-open" if sys.platform.startswith("linux") else "open", p])
    except OSError:
        pass
