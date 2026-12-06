# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Hover help for EVERY control: tabs, buttons, switches, sliders, menus, boxes.

attach_all(root) walks the window tree (it runs again every few seconds, so tabs and windows that
are opened later get their help too). Each control gets a description from, in order:
  1. its own explicit tooltip (already set where the control is created),
  2. the table below, matched by the text on the control,
  3. the ⓘ help of the setting it belongs to (same row),
  4. a short description built from what the control is.
The box appears after a short pause and disappears as soon as the pointer leaves the control."""
import re

import customtkinter as ctk


def norm(text):
    t = re.sub(r"[^0-9a-zA-Z+.%& ]", " ", str(text or "")).lower()
    t = re.sub(r"\s+", " ", t).strip(" .")
    return t


# ------------------------------------------------------------------ tabs
TABS = {
    "all in one": "✨ ALL-IN-ONE - one click does Restore → Colorize → Upscale (and the sound) in the best order, "
                  "with high-quality temporary files between the steps. Turn on 🪄 Fix All to let the AI decide "
                  "everything, or 🛡 Titan for maximum quality. 3D is made afterwards on tab ⑤.",
    "restore": "① RESTORE - repairs old or damaged film: dust and specks, line scratches, flicker, grain and noise "
               "(Real-ESRGAN AI), camera shake (automatic stabilisation) and soft faces (GFPGAN). Start here with "
               "old footage.",
    "colorize": "② COLORIZE - adds natural colour to black & white video with AI (DDColor / DeOldify). 12 styles plus "
                "option 9 'Reference Image': one frame of each video is colorized (free, no login) and the whole film "
                "follows its colours.",
    "upscale": "③ UPSCALE - enlarges video to 720p / 1080p / 2K / 4K with AI (aspect ratio always kept), cleans it "
               "with FFmpeg filters, can change the frame rate (RIFE AI), make slow motion, restore faces and output "
               "HDR10. ✨ One-click fix sets everything for each video.",
    "audio": "④ AUDIO - repairs the soundtrack (hum, hiss, clicks, distortion, quiet dialogue, uneven volume) and "
             "upmixes mono/stereo to 5.1 or 7.1 surround. The picture is copied untouched.",
    "3d": "⑤ 3D - converts 2D movies into 3D (Full/Half Side-by-Side or Over-Under) for 3D TVs, projectors and VR "
          "headsets. Depth AI, automatic per-scene depth, clean edges and 3D subtitles. Do this last.",
    "quality": "⚡ Speed: QUALITY - every frame gets the full AI treatment; slowest, best result.",
    "balanced": "⚡ Speed: BALANCED (recommended) - skips repeated / near-identical frames safely; about 1.5-2x "
                "faster with no visible difference.",
    "turbo": "⚡ Speed: TURBO - re-uses AI results on still or slow scenes and uses faster encoder presets; "
             "2-4x faster, tiny quality cost.",
    "h.265": "🎞 Codec H.265 (HEVC) - plays on practically every TV, projector, media player and headset. Safest choice.",
    "h265": "🎞 Codec H.265 (HEVC) - plays on practically every TV, projector, media player and headset. Safest choice.",
    "av1": "🎞 Codec AV1 - noticeably sharper at the same file size (great for Full SBS and 4K). Needs a TV or "
           "player that supports AV1. Uses the AV1 encoder of RTX 40 / RX 7000 / Intel Arc cards.",
    "av1 + grain": "🎞 Codec AV1 + film grain - removes film grain before compressing and lets the player re-create "
                   "it, so the bits go to the picture. Slower (CPU encoder); helps grainy films at small sizes.",
}

# ------------------------------------------------------------------ buttons / switches by their text
TEXT = {
    "add videos": "Choose video files to work on (or drag & drop them onto the list). They are analysed "
                  "automatically and get their own best settings.",
    "add movies": "Choose movie files to convert to 3D (or drag & drop them onto the list).",
    "clear": "Remove all videos from the list (finished files are not deleted).",
    "smart analyse": "🔍 Looks at each video - real resolution, grain, compression, black & white, animation, "
                     "shake, frame rate and sound - sets the best settings of this tab for each video, and opens a "
                     "report with tips you can try yourself.",
    "test 30 s": "🧪 Processes only 30 seconds from the middle of each video with the current settings, saved with "
                 "(TEST) in the name - check the result in a minute before running the whole film.",
    "stop": "Stop the job. Finished blocks are kept: press Start again later and it continues where it stopped.",
    "preview": "Renders one frame with the current settings and shows it before / after in the preview pane.",
    "result": "Show the finished result in the preview pane.",
    "convert to 3d": "Start converting every movie in the list to 3D with the settings on this tab.",
    "restore": "Start restoring every video in the list with the settings on this tab.",
    "colorize": "Start colorizing. The style gallery opens first so you can compare the looks and confirm.",
    "upscale clean": "Start upscaling and cleaning every video in the list.",
    "remaster all in one": "Start the All-in-One remaster (restore → colorize → upscale → sound) for every video.",
    "restore upmix sound": "Start restoring (and upmixing) the sound of every video in the list.",
    "mkv": "MKV container: keeps every audio track and subtitle, supports 3D subtitles, the 3D tag and lossless "
           "FLAC sound.",
    "mp4": "MP4 container (default): plays on almost every TV, phone, console and headset.",
    "browse": "Choose the folder where finished videos are saved.",
    "open folder": "Open the folder that contains the finished video(s).",
    "self test": "🩺 Runs every tool and AI model on a short sample clip and reports what works at full speed, "
                 "what used a slower backup and what is broken - with a report you can copy.",
    "queue": "🌙 Overnight queue: many movies, each with a recipe (chain of tools), one after another; can sleep "
             "or shut down the PC and send a phone notification when everything is finished.",
    "guide": "Step-by-step guide to every tab and setting.",
    "about": "Program information and the free tools and AI models it uses.",
    "models blending": "Open the depth-model manager: see, download and blend the free depth AI models.",
    "auto best 3 for my gpu": "Pick the three depth models that work best together on your graphics card "
                              "(steady temporal model + detail models).",
    "titan 3d": "🛡 Maximum-quality 3D: best 3-model blend, edge-aware depth, detail boost, clean edges, highest "
                "depth detail and Quality speed. Slowest, best.",
    "save as profile": "Save the chosen models and weights as your own depth profile (appears in the Depth model menu).",
    "clear temporary files": "Delete leftover temporary files of stopped or finished jobs to free disk space.",
    "scenes": "🎬 Scene depth editor: see every scene of this movie with a thumbnail and make the 3D stronger, "
              "weaker or flat for any scene.",
    "play": "Play the finished video with your default player.",
    "show in folder": "Open the folder and highlight the finished file.",
    "save to": "Copy the finished video to another folder or drive.",
    "make 3d": "Send this finished video to the 3D tab.",
    "one click fix": "✨ Analyses each video and sets everything for it: size from the REAL detail, live-action or "
                     "animation model, denoise, sharpening, clean-up filters and frame rate.",
    "compare 12 styles": "Open the gallery that shows one frame in all 12 colour styles (plus Reference Image) side by "
                        "side, full-screen capable, so you can pick a look.",
    "profiles": "📷 Colour profiles: make one from a colorized frame (automatically, or yours e.g. from ChatGPT) so the "
                "whole film follows its "
                "palette - skin, sky, clothing.",
    "save frame for chatgpt": ("💾 Saves the clearest frame of the first video as a black & white PNG (Pictures\\"
                               "All In One Cinema 3D Deluxe), copies a ready-made colorizing prompt and opens ChatGPT in your "
                               "browser. Sign in there yourself, attach the PNG, paste the prompt, download the "
                               "result - then press 📥 Import colorized picture."),
    "import colorized picture": ("📥 Choose the picture you colorized yourself (ChatGPT or any other tool). It becomes "
                                 "this video's colour profile and option 9 'Reference Image' is selected."),
    "colorize this frame": ("⚡ Colorizes the frame shown with 🤖 Claude Colorizer AI on this PC and makes a "
                            "profile from it. Free, no login."),
    "before": "Listen to 12 seconds of the ORIGINAL sound (press 👁 Preview first).",
    "after": "Listen to 12 seconds of the RESTORED sound (press 👁 Preview first).",
    "run self test": "Start the self-test (about 3-10 minutes).",
    "run again": "Run the self-test again.",
    "copy report": "Copy the self-test report to the clipboard to paste it into a chat.",
    "open report": "Open the saved self-test report file.",
    "start queue": "Start processing every movie in the queue, one after another.",
    "save tab settings as recipe": "Save a chain of tools with the settings currently on those tabs as a reusable "
                                   "recipe.",
    "send test": "Send a test notification to your phone (ntfy app) to check the topic name.",
    "reset all to auto": "Set every scene back to the program's automatic depth.",
    "save": "Save these choices.",
    "previous": "Show the previous page of scenes.",
    "next": "Show the next page of scenes.",
    "ok": "Close this window.",
    "close": "Close this window.",
    "no thanks": "Close this window without starting the next tool.",
    "apply best settings to all tabs": "Use this one analysis to set the best settings on every tab at once.",
    "save key": "Save the API key (stored securely in Windows Credential Manager).",
    "remove saved key": "Delete the saved API key from this PC.",
    "live": "LIVE PREVIEW: when on, the preview re-renders by itself about a second after you move a slider, "
            "flip a switch, choose a menu option, or when settings are changed automatically (Smart analyse, "
            "One-click fix, presets). It also opens in its own window that can be shown full screen.",
    "example photos": ("🖼 Example photos for Claude Colorizer AI. Opens a window where you can: 📥 import your own "
                       "photos or whole folders (checked, sorted into people / objects by faces, up to 1500 per "
                       "folder, max 1 MB each); ⬇ download free colour photos; 🗂 sort every picture into people "
                       "(a visible face) or objects (no face); and open both folders."),
    "import photos": ("📥 Pick colour photos to add to Claude Colorizer AI's examples. Each is checked (real colour "
                      "photo, in focus), sorted by face or put where the menu says, and copied (max 1 MB). Your "
                      "originals are not changed."),
    "import a folder": ("📁 Pick a folder (sub-folders included): every colour photo in it is checked, sorted into "
                        "people / objects and copied in - up to 1500 per folder."),
    "auto": "✨ Measure the first video in the list and choose the colour-correction preset that suits it "
            "(casts, faded colour, grey blacks). You can still pick any other preset.",
    "models": "See, download or add colorization models - DDColor Artistic / L, DeOldify Stable "
              "and 🤖 Claude Colorizer AI.",
    "auto colorize": "✨ Colour the preview frame with up to 16 options (Claude Colorizer AI and seven of its looks, "
                     "DDColor Artistic / L, DeOldify Stable, Reference Image) side by side, "
                     "and use the one you like best.",
    "report": "🧾 Make ONE file (on your Desktop) with the logs, the latest self-test, system information and "
              "settings, to send when something does not work. No API keys, tokens, videos or pictures are "
              "included, and nothing is sent automatically.",
    "project": "💾 Save the whole set-up as a project file (every tab's videos, their own settings and scene "
               "edits, all tab settings) or open one again later. The videos stay where they are.",
    "on top": "Keep this preview window above all other windows.",
    "full screen f11": "Show the preview on the whole screen (F11). Drag the window to another monitor first to "
                       "use that screen. Esc leaves full screen.",
    "split slider": "Split view: original on the left of the line, result on the right - drag over the picture.",
    "side by side": "Original and result next to each other.",
}
SYMBOLS = {
    "⛶": "Open the preview in its own window - resizable, full screen (F11) and movable to a second monitor. "
         "It follows the live preview, the running job and the finished result.",
    "ⓘ": "Hover here for an explanation of this setting.",
}

TYPE_TEXT = {
    "CTkSwitch": "Switch - click to turn on or off.",
    "CTkCheckBox": "Tick box - click to turn on or off.",
    "CTkOptionMenu": "Click to open the list and choose an option.",
    "CTkComboBox": "Click to open the list and choose an option, or type your own.",
    "CTkSlider": "Drag to adjust; the value is shown beside the slider.",
    "CTkEntry": "Type here.",
    "CTkSegmentedButton": "Click one of the options.",
    "CTkButton": "Click to use this function.",
}
INTERACTIVE = tuple(TYPE_TEXT)


class HoverBox:
    """Help box that appears after a short pause and disappears as soon as the pointer leaves."""

    def __init__(self, widget, text, width=360, delay=450):
        self.widget, self.text, self.width, self.delay = widget, text, width, delay
        self.tip = self.job = None
        widget._tooltip = self
        for ev, fn in (("<Enter>", self._enter), ("<Leave>", self._leave), ("<ButtonPress>", self._hide),
                       ("<Destroy>", self._hide)):
            try:
                widget.bind(ev, fn, add="+")
            except Exception:
                pass

    def _inside(self):
        w = self.widget
        try:
            x, y = w.winfo_pointerxy()
            return w.winfo_rootx() <= x < w.winfo_rootx() + w.winfo_width() and \
                w.winfo_rooty() <= y < w.winfo_rooty() + w.winfo_height()
        except Exception:
            return False

    def _enter(self, _e=None):
        if self.tip is None and self.job is None:
            try:
                self.job = self.widget.after(self.delay, self._show)
            except Exception:
                pass

    def _leave(self, _e=None):
        try:
            self.widget.after(30, lambda: None if self._inside() else self._hide())
        except Exception:
            self._hide()

    def _show(self):
        self.job = None
        if self.tip is not None or not self._inside():
            return
        w = self.widget
        tw = ctk.CTkToplevel(w)
        tw.wm_overrideredirect(True)
        try:
            tw.attributes("-topmost", True)
        except Exception:
            pass
        tw.configure(fg_color="#3b4256")
        ctk.CTkLabel(tw, text=self.text, wraplength=self.width, justify="left", text_color="#e8eaf0",
                     fg_color="#1d212d", corner_radius=8, font=ctk.CTkFont(size=12)).pack(padx=1, pady=1,
                                                                                       ipadx=10, ipady=8)
        tw.update_idletasks()
        sw, sh = w.winfo_screenwidth(), w.winfo_screenheight()
        x = w.winfo_rootx() + 16
        y = w.winfo_rooty() + w.winfo_height() + 6
        tw_w, tw_h = tw.winfo_reqwidth(), tw.winfo_reqheight()
        if x + tw_w > sw - 8:
            x = max(8, sw - tw_w - 8)
        if y + tw_h > sh - 40:                          # no room below: show above the control
            y = max(8, w.winfo_rooty() - tw_h - 6)
        tw.geometry(f"+{x}+{y}")
        self.tip = tw
        self._watch()

    def _watch(self):
        """Safety net: hide the box the moment the pointer is no longer over the control."""
        if self.tip is None:
            return
        if not self._inside():
            self._hide()
            return
        try:
            self.widget.after(200, self._watch)
        except Exception:
            self._hide()

    def _hide(self, _e=None):
        if self.job is not None:
            try:
                self.widget.after_cancel(self.job)
            except Exception:
                pass
            self.job = None
        if self.tip is not None:
            try:
                self.tip.destroy()
            except Exception:
                pass
            self.tip = None


def _row_help(w):
    """ⓘ help of the setting this control belongs to (same frame, or same grid row)."""
    master = getattr(w, "master", None)
    if master is None:
        return None

    def find(widget, depth=0):
        if getattr(widget, "_help", None):
            return widget._help
        if depth < 2:
            for c in widget.winfo_children():
                h = find(c, depth + 1)
                if h:
                    return h
        return None
    try:
        kids = list(master.winfo_children())
        i = kids.index(w) if w in kids else 0
        for sib in kids[i + 1:] + kids[:i][::-1]:      # the ⓘ right after this control first
            if getattr(sib, "_help", None):
                return sib._help
        gi = w.grid_info()
        if gi:
            for sib in master.grid_slaves(row=int(gi["row"])):
                if sib is not w:
                    h = find(sib)
                    if h:
                        return h
    except Exception:
        pass
    return None


def describe(w):
    cls = type(w).__name__
    try:
        text = w.cget("text") if cls in ("CTkButton", "CTkSwitch", "CTkCheckBox") else ""
    except Exception:
        text = ""
    if str(text).strip() in SYMBOLS:
        return SYMBOLS[str(text).strip()]
    n = norm(text)
    if n in TEXT:
        return TEXT[n]
    for key, val in TEXT.items():          # longer texts like "▶ Start now with these settings"
        if len(key) > 4 and n.startswith(key):
            return val
    if n.startswith("yes"):
        return "Start the suggested next tool with the finished video(s)."
    row = _row_help(w)
    if row:
        if cls == "CTkOptionMenu":
            try:
                return row + "\n\nCurrent choice: " + str(w.get()) + " - click to open the list."
            except Exception:
                return row
        return row
    if text:
        return f"{text.strip()}\n\n{TYPE_TEXT.get(cls, '')}"
    return TYPE_TEXT.get(cls)


def _segments(seg):
    """Help per option of a segmented button (tabs, speed, codec, choices)."""
    try:
        buttons = seg._buttons_dict
    except Exception:
        return False
    row = _row_help(seg)
    for value, b in buttons.items():
        if getattr(b, "_tooltip", None):
            continue
        n = norm(value)
        text = TABS.get(n) or TEXT.get(n)
        if text is None:
            text = (row + f"\n\nOption: {value}") if row else f"Option: {value} - click to choose it."
        HoverBox(b, text)
    seg._tooltip = True
    return True


def attach_all(root):
    """Give every interactive control that has no help yet a hover box."""
    count = 0
    stack = [root]
    while stack:
        w = stack.pop()
        try:
            kids = w.winfo_children()
        except Exception:
            continue
        stack.extend(kids)
        cls = type(w).__name__
        if getattr(w, "_tooltip", None) or cls not in INTERACTIVE:
            continue
        if cls == "CTkSegmentedButton":
            if _segments(w):
                count += 1
            continue
        text = describe(w)
        if text:
            HoverBox(w, text)
            count += 1
    return count
