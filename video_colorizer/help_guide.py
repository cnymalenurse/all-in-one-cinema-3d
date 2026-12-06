"""Searchable, local illustrated help. Reading help never starts a video job."""
import os
import re
import tkinter as tk
from tkinter import ttk
import webbrowser

from PIL import Image, ImageTk


IMG_RE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
TOPIC_RE = re.compile(r"^<!-- topic:([^|]+)\|([^|]+)\|([^|]+)\|([^|]*)\|([^>]*) -->$", re.M)
STOP = {"how", "do", "i", "the", "a", "to", "my", "is", "it", "can", "for", "and", "with"}


def load_topics(path):
    with open(path, encoding="utf-8") as stream:
        text = stream.read()
    markers = list(TOPIC_RE.finditer(text))
    topics = []
    for i, marker in enumerate(markers):
        end = markers[i + 1].start() if i + 1 < len(markers) else len(text)
        topics.append((*marker.groups(), text[marker.end():end].strip()))
    if not topics or len({topic[0] for topic in topics}) != len(topics):
        raise ValueError("Help must contain unique, named topics: " + path)
    return topics


def _norm(text):
    return re.sub(r"\s+", " ", text.casefold().replace("colourise", "colorize").replace("colour", "color"))


def match_terms(query):
    words = re.findall(r"[\w.]+", _norm(query))
    return list(dict.fromkeys(word for word in words if word not in STOP))


def snippet(body, words, width=150):
    plain = re.sub(r"[#*`]", "", IMG_RE.sub(lambda m: m.group(1), body))
    plain = re.sub(r"\s+", " ", plain).strip()
    start = min((max(0, _norm(plain).find(word) - 35) for word in words
                 if word in _norm(plain)), default=0)
    return ("..." if start else "") + plain[start:start + width] + ("..." if len(plain) > start + width else "")


def search(query, topics):
    words = match_terms(query)
    if not words:
        return []
    results = []
    for topic in topics:
        title = _norm(topic[2])
        keys = _norm(topic[1] + " " + topic[4])
        body = _norm(topic[5])
        scores = [8 * (word in title) + 4 * (word in keys) + (word in body) for word in words]
        if all(scores):
            results.append((sum(scores), topic, snippet(topic[5], words)))
    return sorted(results, key=lambda item: -item[0])


class HelpWindow(tk.Toplevel):
    def __init__(self, parent):
        super().__init__(parent)
        self.title("Help me - AI Video Colorizer")
        self.geometry("1060x740")
        self.minsize(720, 480)
        self.configure(bg="#161922")
        self.topics = load_topics(os.path.join(os.path.dirname(__file__), "HELP.md"))
        self.images = []
        self.current = None
        head = tk.Frame(self, bg="#161922")
        head.pack(fill="x", padx=16, pady=12)
        tk.Label(head, text="Help me", bg="#161922", fg="white",
                 font=("Segoe UI", 19, "bold")).pack(side="left")
        tk.Label(self, text="Find a task, understand a control, then preview before processing.",
                 bg="#161922", fg="#a6aec1").pack(anchor="w", padx=16)
        self.query = tk.StringVar()
        self.search_entry = tk.Entry(head, textvariable=self.query, font=("Segoe UI", 12))
        self.search_entry.pack(side="left", fill="x", expand=True, padx=20)
        tk.Button(head, text="Clear search", command=lambda: self.query.set("")).pack(side="right")
        self.search_entry.bind("<Return>", lambda _: self.open_selected())
        self.search_entry.bind("<Escape>", lambda _: self.query.set(""))
        self.query.trace_add("write", lambda *_: self.refresh())
        self.status = tk.Label(self, bg="#161922", fg="#a6aec1", anchor="w")
        self.status.pack(fill="x", padx=16, pady=6)
        panes = tk.PanedWindow(self, orient="horizontal", bg="#161922", sashwidth=6)
        panes.pack(fill="both", expand=True, padx=16, pady=(0, 12))
        navigation = tk.Frame(panes, bg="#161922")
        self.listbox = tk.Listbox(navigation, bg="#222838", fg="white", selectbackground="#6852cc",
                                  exportselection=False, font=("Segoe UI", 11), width=30)
        scroll = ttk.Scrollbar(navigation, command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.listbox.pack(fill="both", expand=True)
        self.listbox.bind("<<ListboxSelect>>", lambda _: self.open_selected())
        panes.add(navigation, minsize=200)
        reading = tk.Frame(panes, bg="#161922")
        self.text = tk.Text(reading, wrap="word", bg="#161922", fg="#e8eaf0", padx=18, pady=14,
                            font=("Segoe UI", 11), spacing3=5, cursor="arrow")
        scroll = ttk.Scrollbar(reading, command=self.text.yview)
        self.text.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.text.pack(fill="both", expand=True)
        panes.add(reading, minsize=400)
        for name, size, color in (("h1", 20, "white"), ("h2", 16, "#b9aaff"), ("h3", 12, "#b9aaff")):
            self.text.tag_configure(name, font=("Segoe UI", size, "bold"), foreground=color, spacing1=12)
        self.text.tag_configure("bold", font=("Segoe UI", 11, "bold"))
        self.text.tag_configure("code", font=("Consolas", 10), background="#222838")
        self.text.tag_configure("caption", foreground="#a6aec1", font=("Segoe UI", 10, "italic"))
        self.text.tag_configure("warning", foreground="#facc83")
        self.text.tag_configure("found", background="#facc15", foreground="#161922")
        self.refresh()
        self.search_entry.focus_set()

    def read_help(self):
        return "\n\n".join(topic[5] for topic in self.topics)

    def refresh(self):
        query = self.query.get().strip()
        self.visible = [item[1] for item in search(query, self.topics)] if query else self.topics
        self.listbox.delete(0, "end")
        for topic in self.visible:
            self.listbox.insert("end", topic[1] + " - " + topic[2])
        self.status.configure(text=(str(len(self.visible)) + " matching topics" if query else
                                    "Search examples: saturation, automatic finishing, wrong colors, backup"))
        if self.visible:
            self.listbox.selection_set(0)
            self.open_selected()
        else:
            self._render("# No matching topics\nTry fewer words, such as color, noise, preview or internet.")

    def open_selected(self):
        selected = self.listbox.curselection()
        if selected and self.visible:
            self.current = self.visible[selected[0]]
            self._render(self.current[5])

    def _inline(self, line):
        for part in re.split(r"(\*\*[^*]+\*\*|`[^`]+`|\[[^\]]+\]\(https?://[^)]+\))", line):
            if part.startswith("**") and part.endswith("**"):
                self.text.insert("end", part[2:-2], "bold")
            elif part.startswith("`") and part.endswith("`"):
                self.text.insert("end", part[1:-1], "code")
            else:
                link = re.fullmatch(r"\[([^\]]+)\]\((https?://[^)]+)\)", part)
                if link:
                    tag = "link-" + str(self.text.index("end"))
                    self.text.tag_configure(tag, foreground="#8fcfff", underline=True)
                    self.text.tag_bind(tag, "<Button-1>", lambda _, url=link[2]: webbrowser.open(url))
                    self.text.insert("end", link[1], tag)
                else:
                    self.text.insert("end", part)

    def _render(self, body):
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.images.clear()
        for line in body.splitlines():
            picture = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", line)
            heading = re.match(r"^(#{1,3}) (.*)", line)
            if picture:
                path = os.path.join(os.path.dirname(__file__), "help_images", os.path.basename(picture[2]))
                try:
                    with Image.open(path) as image:
                        image.thumbnail((600, 650))
                        photo = ImageTk.PhotoImage(image.copy(), master=self)
                    self.images.append(photo)
                    self.text.image_create("end", image=photo)
                    self.text.insert("end", "\n" + picture[1] + "\n", "caption")
                except (OSError, tk.TclError) as exc:
                    self.text.insert("end", "Illustration unavailable: " + str(exc) + "\n", "warning")
            elif heading:
                self.text.insert("end", heading[2] + "\n", "h" + str(len(heading[1])))
            else:
                self._inline(line.removeprefix("!> ").removeprefix("> "))
                self.text.insert("end", "\n")
        self.text.yview_moveto(0)
        for term in match_terms(self.query.get()):
            start = "1.0"
            while True:
                start = self.text.search(term, start, stopindex="end", nocase=True)
                if not start:
                    break
                end = f"{start}+{len(term)}c"
                self.text.tag_add("found", start, end)
                start = end
        self.text.configure(state="disabled")
