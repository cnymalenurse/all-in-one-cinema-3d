# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Model Manager window: see/download every free depth model and build custom blends."""
import threading

import customtkinter as ctk

from .config import CUSTOM_PREFIX, MAX_BLEND, MODEL_INFO, RECOMMENDED_BLENDS
from .tutorial import ACCENT, BG, BORDER, CARD, CARD_2, GOOD, MUTED, TEXT, info_icon

NONE = "— none —"
SPEED_COLORS = {"Very fast": GOOD, "Fast": GOOD, "Medium": "#f59e0b", "Slow": "#f97316", "Very slow": "#ef4444"}


def is_downloaded(name):
    try:
        from huggingface_hub import try_to_load_from_cache
        info = MODEL_INFO[name]
        files = info.get("files") or ["config.json"]
        return all(isinstance(try_to_load_from_cache(info["repo"], f), str) for f in files)
    except Exception:
        return False


def download_model(name):
    from huggingface_hub import HfApi, snapshot_download
    repo = MODEL_INFO[name]["repo"]
    if MODEL_INFO[name].get("files"):            # ONNX models: exact file list
        snapshot_download(repo, allow_patterns=MODEL_INFO[name]["files"])
        return
    pats = ["*.json", "*.txt", "*.model"]
    try:
        files = HfApi().list_repo_files(repo)
        pats.append("*.safetensors" if any(f.endswith(".safetensors") for f in files) else "*.bin")
    except Exception:
        pats += ["*.safetensors", "*.bin"]
    snapshot_download(repo, allow_patterns=pats)


class ModelManager(ctk.CTkToplevel):
    def __init__(self, app, custom_models, recommended=None, on_save=None, on_delete=None):
        super().__init__(app)
        from .uiq import UIQueue
        self.ui = UIQueue(self)       # thread-safe screen updates
        self.title("All In One Cinema 3D Deluxe – Depth models & custom blends")
        self.geometry("980x760")
        self.minsize(900, 640)
        self.configure(fg_color=BG)
        self.transient(app)
        self.custom_models = custom_models          # dict name -> [[model, weight], ...]
        self.on_save, self.on_delete = on_save, on_delete
        self.recommended = recommended

        tabs = ctk.CTkTabview(self, fg_color=CARD, segmented_button_selected_color=ACCENT,
                              segmented_button_selected_hover_color=ACCENT, corner_radius=14)
        tabs.pack(fill="both", expand=True, padx=16, pady=16)
        self._build_models(tabs.add("Depth models"))
        self._build_blend(tabs.add("Blend models (custom model)"))
        tabs.set("Depth models")
        self.after(150, self.lift)

    # ------------------------------------------------------------ models list
    def _build_models(self, tab):
        top = ctk.CTkFrame(tab, fg_color="transparent")
        top.pack(fill="x", padx=6, pady=(0, 6))
        rec = f"★ Recommended for your GPU: {self.recommended}" if self.recommended else ""
        ctk.CTkLabel(top, text="All models are free and run on your own PC. " + rec, text_color=MUTED,
                     font=ctk.CTkFont(size=12)).pack(side="left")
        ctk.CTkButton(top, text="⬇ Download all missing", width=170, height=30, fg_color=ACCENT,
                      command=self._download_all).pack(side="right")
        box = ctk.CTkScrollableFrame(tab, fg_color="transparent")
        box.pack(fill="both", expand=True)
        self.rows = {}
        for name, info in MODEL_INFO.items():
            r = ctk.CTkFrame(box, fg_color=CARD_2, corner_radius=10)
            r.pack(fill="x", pady=4, padx=4)
            left = ctk.CTkFrame(r, fg_color="transparent")
            left.pack(side="left", fill="x", expand=True, padx=12, pady=8)
            title = name + ("   ★ recommended" if name == self.recommended else "")
            ctk.CTkLabel(left, text=title, text_color=GOOD if name == self.recommended else TEXT, anchor="w",
                         font=ctk.CTkFont(size=14, weight="bold")).pack(fill="x")
            ctk.CTkLabel(left, text=info["note"], text_color=MUTED, anchor="w", justify="left",
                         wraplength=560, font=ctk.CTkFont(size=12)).pack(fill="x")
            meta = ctk.CTkFrame(left, fg_color="transparent")
            meta.pack(fill="x", pady=(4, 0))
            for txt, col in ((f"Speed: {info['speed']}", SPEED_COLORS.get(info["speed"], MUTED)),
                             (f"{info['size_gb']} GB", MUTED), (f"Licence: {info['license']}", MUTED),
                             ("metric→converted" if info["kind"] == "metric" else "relative depth", MUTED)):
                ctk.CTkLabel(meta, text=txt, text_color=col, fg_color=CARD, corner_radius=8,
                             font=ctk.CTkFont(size=11)).pack(side="left", padx=(0, 6), ipadx=6)
            btn = ctk.CTkButton(r, text="Checking…", width=130, height=32, state="disabled",
                                fg_color=BORDER, command=lambda n=name: self._download(n))
            btn.pack(side="right", padx=12)
            self.rows[name] = btn
        threading.Thread(target=self._refresh_status, daemon=True).start()

    def _refresh_status(self):
        for name in MODEL_INFO:
            ok = is_downloaded(name)
            self.ui.put(lambda n=name, o=ok: self._set_status(n, o))

    def _set_status(self, name, ok, busy=False, failed=False):
        btn = self.rows[name]
        if not btn.winfo_exists():
            return
        if busy:
            btn.configure(text="Downloading…", state="disabled", fg_color=BORDER)
        elif ok:
            btn.configure(text="✓ Installed", state="disabled", fg_color="#14241a", text_color_disabled=GOOD)
        else:
            btn.configure(text="⚠ Retry" if failed else "⬇ Download", state="normal", fg_color=ACCENT)

    def _download(self, name):
        self._set_status(name, False, busy=True)

        def work():
            try:
                download_model(name)
                ok = is_downloaded(name)
                self.ui.put(lambda: self._set_status(name, ok, failed=not ok))
            except Exception:
                self.ui.put(lambda: self._set_status(name, False, failed=True))
        threading.Thread(target=work, daemon=True).start()

    def _download_all(self):
        def work():
            for name in MODEL_INFO:
                if not is_downloaded(name):
                    self.ui.put(lambda n=name: self._set_status(n, False, busy=True))
                    try:
                        download_model(name)
                    except Exception:
                        pass
                    ok = is_downloaded(name)
                    self.ui.put(lambda n=name, o=ok: self._set_status(n, o, failed=not o))
        threading.Thread(target=work, daemon=True).start()

    # ------------------------------------------------------------ blend builder
    def _build_blend(self, tab):
        intro = ("Blend up to 3 depth models into one new custom model. The first model is the base: "
                 "the others are automatically aligned to it and mixed in by weight. Blends are slower "
                 "(each model runs on every frame) but often give more stable, more detailed depth.")
        ctk.CTkLabel(tab, text=intro, text_color=MUTED, wraplength=900, justify="left",
                     font=ctk.CTkFont(size=12)).pack(anchor="w", padx=8, pady=(0, 8))

        recf = ctk.CTkFrame(tab, fg_color="transparent")
        recf.pack(fill="x", padx=8, pady=(0, 8))
        ctk.CTkLabel(recf, text="Recommended blends:", text_color=TEXT,
                     font=ctk.CTkFont(size=12, weight="bold")).pack(side="left", padx=(0, 6))
        for bname, parts in RECOMMENDED_BLENDS.items():
            ctk.CTkButton(recf, text=bname, height=28, width=10, corner_radius=14, fg_color=CARD_2,
                          hover_color=BORDER, command=lambda n=bname, p=parts: self._load(n, p)).pack(
                side="left", padx=3)

        card = ctk.CTkFrame(tab, fg_color=CARD_2, corner_radius=12)
        card.pack(fill="x", padx=8, pady=4)
        card.grid_columnconfigure(1, weight=1)
        names = [NONE] + list(MODEL_INFO.keys())
        self.slot_vars, self.weight_vars, self.weight_lbls = [], [], []
        for i in range(MAX_BLEND):
            ctk.CTkLabel(card, text=("Base model" if i == 0 else f"Model {i + 1}"), text_color=MUTED,
                         font=ctk.CTkFont(size=13)).grid(row=i, column=0, sticky="w", padx=14, pady=8)
            mv = ctk.StringVar(value=NONE)
            ctk.CTkOptionMenu(card, values=names, variable=mv, width=320, fg_color=CARD, button_color=BORDER,
                              button_hover_color=ACCENT, command=lambda v: self._update_total()).grid(
                row=i, column=1, sticky="w", pady=8)
            wv = ctk.DoubleVar(value=0)
            lbl = ctk.CTkLabel(card, text="0%", width=50, text_color=TEXT)
            ctk.CTkSlider(card, from_=0, to=100, number_of_steps=20, variable=wv, width=260,
                          button_color=ACCENT, progress_color=ACCENT,
                          command=lambda v, l=lbl: (l.configure(text=f"{v:.0f}%"), self._update_total())).grid(
                row=i, column=2, padx=10)
            lbl.grid(row=i, column=3, padx=(0, 14))
            self.slot_vars.append(mv)
            self.weight_vars.append(wv)
            self.weight_lbls.append(lbl)
        self.total_lbl = ctk.CTkLabel(card, text="", text_color=MUTED, font=ctk.CTkFont(size=12))
        self.total_lbl.grid(row=MAX_BLEND, column=1, columnspan=3, sticky="w", pady=(0, 10))

        save = ctk.CTkFrame(tab, fg_color="transparent")
        save.pack(fill="x", padx=8, pady=10)
        ctk.CTkLabel(save, text="Name your custom model:", text_color=TEXT).pack(side="left")
        self.name_var = ctk.StringVar(value="My Blend")
        ctk.CTkEntry(save, textvariable=self.name_var, width=260, fg_color=CARD_2, border_color=BORDER).pack(
            side="left", padx=8)
        ctk.CTkButton(save, text="💾  Save & use this custom model", height=34, fg_color=ACCENT,
                      font=ctk.CTkFont(size=13, weight="bold"), command=self._save).pack(side="left", padx=6)
        info_icon(save, "The custom model appears in the Depth model menu as “★ Custom: name”. "
                        "Use Preview to compare it with single models.").pack(side="left")
        self.msg = ctk.CTkLabel(tab, text="", text_color=GOOD)
        self.msg.pack(anchor="w", padx=10)

        ctk.CTkLabel(tab, text="Your custom models", text_color=TEXT,
                     font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w", padx=8, pady=(10, 4))
        self.saved_box = ctk.CTkScrollableFrame(tab, fg_color="transparent", height=150)
        self.saved_box.pack(fill="both", expand=True, padx=4)
        self._render_saved()
        self._load("Balanced Blend", RECOMMENDED_BLENDS["Balanced Blend"])

    def _load(self, name, parts):
        for i in range(MAX_BLEND):
            m, w = (parts[i] if i < len(parts) else (NONE, 0))
            self.slot_vars[i].set(m)
            self.weight_vars[i].set(w)
            self.weight_lbls[i].configure(text=f"{float(w):.0f}%")
        self.name_var.set(name)
        self._update_total()

    def _parts(self):
        parts, seen = [], set()
        for mv, wv in zip(self.slot_vars, self.weight_vars):
            m, w = mv.get(), float(wv.get())
            if m != NONE and w > 0 and m not in seen:
                parts.append([m, round(w)])
                seen.add(m)
        return parts

    def _update_total(self):
        parts = self._parts()
        if not parts:
            self.total_lbl.configure(text="Pick at least one model with a weight above 0%.", text_color="#f59e0b")
            return
        tot = sum(w for _, w in parts)
        mix = "  +  ".join(f"{m.split(' (')[0]} {w / tot:.0%}" for m, w in parts)
        cost = sum(MODEL_INFO[m]["size_gb"] for m, _ in parts)
        speed = "≈ {}× the time of one model".format(len(parts)) if len(parts) > 1 else "single model"
        self.total_lbl.configure(text=f"Final mix: {mix}   ·   {speed}   ·   needs ~{cost:.1f} GB of models",
                                 text_color=MUTED)

    def _save(self):
        parts = self._parts()
        name = self.name_var.get().strip()[:40]
        if not parts or not name:
            self.msg.configure(text="Choose at least one model and a name.", text_color="#f59e0b")
            return
        self.custom_models[name] = parts
        if self.on_save:
            self.on_save(name, parts)
        self.msg.configure(text=f"Saved “{CUSTOM_PREFIX}{name}” and selected it.", text_color=GOOD)
        self._render_saved()
        for m, _ in parts:   # fetch any blend member that isn't downloaded yet
            if m in self.rows and not is_downloaded(m):
                self._download(m)

    def _render_saved(self):
        for w in self.saved_box.winfo_children():
            w.destroy()
        if not self.custom_models:
            ctk.CTkLabel(self.saved_box, text="None yet.", text_color=MUTED).pack(anchor="w", padx=8)
        for name, parts in self.custom_models.items():
            r = ctk.CTkFrame(self.saved_box, fg_color=CARD_2, corner_radius=10)
            r.pack(fill="x", pady=3)
            tot = sum(w for _, w in parts) or 1
            ctk.CTkLabel(r, text=f"★ {name}", text_color=TEXT, font=ctk.CTkFont(size=13, weight="bold")).pack(
                side="left", padx=10, pady=6)
            ctk.CTkLabel(r, text="  +  ".join(f"{m.split(' (')[0]} {w / tot:.0%}" for m, w in parts),
                         text_color=MUTED, font=ctk.CTkFont(size=12)).pack(side="left")
            ctk.CTkButton(r, text="Delete", width=70, height=26, fg_color=BORDER, hover_color="#ef4444",
                          command=lambda n=name: self._delete(n)).pack(side="right", padx=8)
            ctk.CTkButton(r, text="Edit", width=60, height=26, fg_color=BORDER, hover_color=ACCENT,
                          command=lambda n=name, p=parts: self._load(n, p)).pack(side="right")

    def _delete(self, name):
        self.custom_models.pop(name, None)
        if self.on_delete:
            self.on_delete(name)
        self._render_saved()
