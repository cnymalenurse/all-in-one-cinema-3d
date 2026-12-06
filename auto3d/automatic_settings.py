"""Stage-local recommendations on copies of settings, never on saved manual controls."""
import copy
import importlib


def prepare(settings, tab, path, log, progress=None, stop=None):
    result = copy.deepcopy(settings)
    if not getattr(result, "automatic_settings", False):
        return result
    def check_stop():
        if stop is not None and stop.is_set():
            module = {"3d": "pipeline", "color": "vc_colorizer", "audio": "audio"}.get(tab, "restore")
            raise importlib.import_module("." + module, __package__).Cancelled("Stopped during automatic analysis.")

    check_stop()
    if progress:
        progress(stage="Scanning for automatic settings", fraction=0,
                 activity=f"Analysing the current {tab} input for recommended corrections.",
                 next_stage=f"Apply recommended {tab} settings and process the video")
    from .smart import analyse, for_tab
    analysis = analyse(path, log=log, fresh=True)
    check_stop()
    if tab == "color":
        noisy = analysis["upscale"]["denoise"] >= 0.6
        overrides = dict(chroma_gain=0.9 if noisy else 1.0, warm_cast_reduction=0.4)
        reasons = ["Calmer chroma for grainy footage." if noisy else "Natural chroma for clean footage.",
                   "Retaining the selected licensed colorizer engine, style and brightness."]
    else:
        overrides, reasons = for_tab(tab, analysis)
    # Keep output choices, selected models and workflow/consent controls.
    protected = {"model", "engine", "blend", "preset", "output_format", "container",
                 "target_size_gb", "then_3d", "then_colorize", "upscale", "auto_review",
                 "repair_incomplete", "automatic_settings", "force_colorize"}
    for key, value in overrides.items():
        if key not in protected and not key.startswith("_") and hasattr(result, key):
            setattr(result, key, copy.deepcopy(value))
    if tab == "upscale":
        from .filters import build
        result.ff_pre = build(overrides.get("_flags", {}), overrides.get("_ff_denoise", "Off"))
        result.ai = analysis["upscale"]["model"] != "classic"
        result.auto = False
    elif tab == "audio":
        result.auto = False
    for reason in reasons:
        if "model" not in reason.lower() and "gpu" not in reason.lower():
            log(f"Automatic {tab}: {reason}")
    log(f"Automatic {tab}: settings selected from this stage's input; saved manual settings unchanged.")
    if tab == "3d":
        result.manual = False
        if settings.depth_resolution > 0:
            result.depth_resolution = min(result.depth_resolution, settings.depth_resolution)
    return result


def manual(settings):
    """Disable internal automatic correction overrides for a manually controlled job."""
    for name in ("auto", "auto_adjust"):
        if hasattr(settings, name):
            setattr(settings, name, False)
    return settings


def add_switch(parent, app, key):
    import customtkinter as ctk
    from tkinter import messagebox
    storage_key = key + "_automatic_settings"
    previous = bool(app.settings_extra.get(storage_key, True))
    variable = ctk.BooleanVar(value=previous)

    def save():
        old = app.settings_extra.get(storage_key, True)
        app.settings_extra[storage_key] = bool(variable.get())
        try:
            app._save_settings()
        except Exception as exc:
            app.settings_extra[storage_key] = old
            variable.set(bool(old))
            messagebox.showerror("Automatic settings", f"Could not save the mode: {exc}", parent=parent)

    ctk.CTkSwitch(parent, text="Automatic settings (OFF = use my manual settings)",
                  variable=variable, command=save).pack(anchor="w", padx=18, pady=8)
    return variable
