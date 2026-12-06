# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""In-app tutorial window and hover tooltips."""
import customtkinter as ctk

BG = "#0d0f14"
CARD = "#161922"
CARD_2 = "#1d212d"
BORDER = "#262b3a"
TEXT = "#e8eaf0"
MUTED = "#8b91a5"
ACCENT = "#7c5cff"
GOOD = "#22c55e"


class Tooltip:
    """Hover help box (kept for existing callers) - see tooltips.HoverBox."""

    def __init__(self, widget, text, width=360):
        from .tooltips import HoverBox
        self.box = HoverBox(widget, text, width=width)


def info_icon(master, text):
    lbl = ctk.CTkLabel(master, text="ⓘ", text_color=MUTED, cursor="question_arrow",
                       font=ctk.CTkFont(size=14))
    Tooltip(lbl, text)
    lbl._help = text          # controls in the same row reuse this text for their own hover box
    return lbl


# Plain-language help for each setting (also used by the tooltips)
HELP = {
    "effect": "Normal = relaxed depth for long movies. Cinema = theatre-style depth (best all-rounder). "
              "Pop-Out = things come out of the screen; most dramatic, but can tire your eyes.",
    "auto": "Leave ON. It measures every scene (close-ups, landscapes, black bars, objects at the "
            "frame edge) and tunes depth and focus automatically.",
    "fastdepth": "⚡ Fast depth (like ⚡ Fast in Colorize): the main depth model runs on every frame so the 3D "
                 "stays steady, but the slower extra models of a blend (or the big model on its own) run only on "
                 "key frames - scene starts, fast motion and about every half second. Their extra detail is "
                 "carried to the frames in between. Often 2-3x faster with multi-model or Large depth; switch off "
                 "for the full result on every frame.",
    "repair3d": "After the conversion the finished 3D movie is checked every 3 seconds (pop-out, depth, frame "
                "edges, the eyes lined up and matching). Shots with a problem are converted again with the fix for "
                "that problem (gentler depth, floating window, Studio 3D painting) or the eyes are lined up; each "
                "repair is checked again and only used when it is clearly better. You see a before / after of every "
                "repaired shot and keep or reject each one (nobody at the PC: the better ones are kept after 15 "
                "minutes). Takes a few extra minutes; only the shots that need it are converted again.",
    "cinepop": "Like a 3D film's stereographer: in shots where the person or object you look at stands clearly in "
               "front of everything at the frame edges, the screen plane moves back behind it, so it comes out "
               "of the screen towards you. Only when nothing at the frame edges would be cut off in front of the "
               "screen (comfortable to watch); changes smoothly within a scene. Needs Auto adjust on.",
    "aipaint": "🖌 AI painting: the strips beside objects that each eye sees but the camera never filmed are "
               "painted by an inpainting AI (LaMa) that continues the real textures and lines around them - "
               "after Studio 3D has first used the real background from earlier frames. Only strips wide enough "
               "to matter are painted. Needs the model from download_models.bat; otherwise the mirror fill is "
               "used.",
    "softedges": "🪶 Soft edges: hair, fur, smoke, glass and motion blur get a matte (how much of each edge pixel "
                 "belongs to the thing in front), so they blend softly between the near and the far depth "
                 "instead of tearing into a cut-out outline with a halo. Only on frames with people or a clear "
                 "main subject; off in Turbo speed. Needs the model from download_models.bat.",
    "studio3d": "🎬 Studio 3D - the three stages professional 3D conversion studios use (rotoscoping, depth "
                "creation, painting), done automatically on every frame, like a Nuke / Resolve / After Effects "
                "stereo team would:\n1. Rotoscoping: every frame is cut into objects (people, sky, ground, things) "
                "along their real borders.\n2. Depth per object: each object gets clean depth with its own shape "
                "(no flat cardboard cut-outs), the sky goes far away, people stand out from the background, the "
                "depth follows motion so nothing flickers, and depth edges are snapped to the picture's edges.\n"
                "3. Painting: the strips that appear beside objects in each eye are filled with the REAL "
                "background seen earlier in the shot.\nWhile it converts it checks its own work and corrects it: "
                "too much invented picture -> that scene's depth is eased; flicker -> steadier; edges off -> "
                "refined; very different next shot -> the depth is eased across the cut. A block that was still "
                "off is converted once more. Slower (about +30-60%), noticeably cleaner 3D.",
    "occlusion": "When objects are shifted for each eye, thin strips of background that were hidden behind "
                 "them become visible. This fills those strips with background picture from the correct side - "
                 "the background's texture is mirrored into the strip, so there are no smeared streaks - and "
                 "keeps every object at its true width, so outlines of people look clean. Recommended on.",
    "vr": "Adds the tag that VR video players look for at the end of the file name (_LR = Full SBS, "
          "_3dh = Half SBS, _TB = Full OU, _3dv = Half OU). Skybox, DeoVR, Moon Player, HereSphere and similar "
          "apps on Meta Quest and Apple Vision Pro then open the movie in 3D on a big virtual screen "
          "automatically. Tip: Half SBS or Full SBS at 1080p plays smoothest on standalone headsets.",
    "subs3d": "Text subtitles (SRT/ASS) are re-made as a 3D track: each line is drawn in both eyes and "
              "placed just in front of whatever is nearest at the bottom of the picture, so it never looks "
              "'inside' a pop-out object. It becomes the default track; the original subtitles stay as extra "
              "choices. Needs MKV. Picture-based subtitles (DVD/Blu-ray PGS) are kept as they are.",
    "model": "The AI that works out how far away everything is. 'Auto' picks the best one for your "
             "graphics card. Click “Models & blending…” to download more free models or mix up to 3 "
             "into your own custom model.",
    "format": "Full SBS = two full-width pictures side by side (best quality; VR headsets, PC players, "
              "projectors). Half SBS = squeezed to normal width (works on almost every 3D TV). "
              "Full OU / Half OU = Over-Under (top-bottom): left eye on top, right eye below - "
              "used by many 3D TVs, projectors and 3D Blu-ray-style players. Half OU keeps the normal frame size.",
    "container": "MKV keeps all audio tracks, subtitles and chapters. MP4 plays on more devices "
                 "(phones, some TVs) but drops image-based subtitles.",
    "size": "Final file size. 4 GB is a good balance. Larger = better picture. Kept between 1.5 and 15 GB (every tab). 🤖 Auto size (on by default) saves each video at its own AI-recommended size - the ▼ marker on the slider shows it; move the slider to use your own size.",
    "device": "Auto-detect finds your NVIDIA or AMD card. Only change it if detection is wrong or "
              "you want to force CPU.",
    "strength": "Extra depth on top of the preset. 100% = as designed. Lower it if your eyes feel strained; "
                "raise it for more depth.",
    "encoder": "'auto' uses your graphics card's video encoder (NVENC on NVIDIA, AMF on AMD) - fastest. "
               "libx265 = CPU encoding, slightly better quality but much slower.",
    "depthres": "Detail of the depth map. Auto chooses for your GPU. 700 = finer edges (hair, leaves) "
                "but slower; 392 = fastest.",
    "batch": "How many frames the GPU works on at once. Auto sets it from your video memory. "
             "If you get 'out of memory', the app lowers it by itself.",
    "floating": "Adds a thin black edge when something pops out at the side of the frame, "
                "so it doesn't look 'cut off'. Leave ON.",
    "swap": "Only if the 3D looks 'inside out' on your player (near things look far away).",
    "keep": "Keeps the 5-minute blocks after finishing. Only useful for troubleshooting.",
}


def model_recommendation(profile):
    """Return (model_label, reason) for a hardware profile."""
    if profile is None:
        return "Auto", "Detecting your graphics card…"
    name = profile.describe()
    if profile.vendor == "cpu":
        return "Fast (Small)", f"No supported GPU found ({name}). Fast keeps CPU conversion bearable."
    if profile.vram_gb >= 14:
        return "Best (Large)", f"Your {name} has plenty of memory - Best gives the sharpest depth edges."
    if profile.vram_gb >= 5.5:
        return "Balanced (Base)", f"Your {name} is ideal for Balanced: great 3D at good speed."
    return "Fast (Small)", f"Your {name} has limited video memory - Fast avoids slowdowns."


def pages(profile):
    rec, why = model_recommendation(profile)
    return [
        ("Welcome to All In One Cinema 3D Deluxe",
         "Turn any 2D movie into a Full SBS 3D movie in four steps:\n\n"
         "  1.  Add your movies - drag them in or click “Add movies”.\n"
         "  2.  Pick a 3D effect - Normal, Cinema or Pop-Out.\n"
         "  3.  Check the output options (the defaults are already good).\n"
         "  4.  Press “Convert to 3D”.\n\n"
         "Everything else is automatic: the app detects your graphics card, black bars, scene cuts "
         "and close-ups, and tunes the 3D for every scene.\n\n"
         "Tip: you can press Stop at any time - the next Convert continues where it stopped.", None),
        ("Choosing the 3D effect",
         "◐  Normal 3D - depth stays mostly behind the screen, like looking through a window. "
         "Most comfortable for long films and first-time viewers.\n\n"
         "◉  Cinema 3D  (recommended) - stronger depth with light pop-out, similar to a 3D cinema.\n\n"
         "✦  Pop-Out 3D - the strongest effect; subjects come out toward you. Great for action and "
         "animation, but can tire your eyes in long dialogue scenes.\n\n"
         "Not sure? Use Preview: move the “Moment” slider to a busy scene and compare presets "
         "in Side-by-side view (or the Anaglyph view for a quick check on a normal monitor). "
         "The finished movie is Full SBS 3D - watch it on a 3D TV, projector or VR headset with "
         "polarized 3D glasses.", None),
        ("Choosing the depth model",
         "The depth model is the AI that works out how far away every pixel is.\n\n"
         "  •  Auto (recommended) - picks the right model for your graphics card.\n"
         "  •  Fast (Depth Anything V2 Small) - 4 GB video memory or less, laptops with basic GPUs, "
         "quick tests. About 2× faster than Balanced.\n"
         "  •  Balanced (Depth Anything V2 Base) - 6-12 GB cards such as RTX 3060-4070, "
         "RX 6600-7800. Best speed/quality trade-off.\n"
         "  •  Best (Depth Anything V2 Large) - 12 GB+ cards such as RTX 4080/4090/5080, RX 7900. "
         "Sharpest edges, about 2-3× slower.\n\n"
         "More free models (Distill-Any-Depth, Depth Anything V1, MiDaS, ZoeDepth, Apple Depth Pro) and "
         "custom blends of up to 3 models are in “🧠 Models & blending…” next to the model menu. "
         "Try the recommended “Cinema Detail Blend” on 12 GB+ cards or “Balanced Blend” on 8 GB cards.\n\n"
         "Some models (Depth Anything V2 Base/Large) are licensed for non-commercial use only.", (rec, why)),
        ("Output settings",
         "3D format\n"
         "  •  Full SBS - best quality. Use for VR headsets (Quest, Pico), PC 3D players and projectors.\n"
         "  •  Half SBS - use if your 3D TV or player won't play Full SBS.\n"
         "  •  Full OU / Half OU - Over-Under (top-bottom) for TVs and projectors that prefer it.\n\n"
         "File type\n"
         "  •  MKV - keeps every audio track, subtitle and chapter (recommended).\n"
         "  •  MP4 - for phones and players that don't support MKV.\n\n"
         "File size\n"
         "  Every movie is saved between 1.5 GB and 5 GB. 4 GB is a good balance; choose 5 GB "
         "for the best picture.", None),
        ("Advanced settings (optional)",
         "You normally never need these - everything is set to Auto.\n\n"
         "  •  Graphics card - change only if detection picked the wrong card.\n"
         "  •  Effect strength - lower it (80-90%) if your eyes feel strained, raise it for more depth.\n"
         "  •  Encoder - leave on auto (uses NVENC on NVIDIA, AMF on AMD).\n"
         "  •  Depth detail / GPU batch size - Auto is tuned for your card; lower them if you see "
         "“out of memory”.\n"
         "  •  Floating window - keep on for comfortable screen edges.\n"
         "  •  Swap left/right eyes - only if near objects look far away on your player.\n\n"
         "  •  ⚡ Speed (top bar) - Balanced is recommended; Turbo is fastest, Quality runs the AI on every new frame (exact repeats reuse it).\n\n"
         "Hover over any ⓘ symbol in the app for a quick explanation.", None),
        ("Colorizing black & white films",
         "Click “🎨 Colorize B&W” at the top to switch to the colorizer. It works on its own:\n\n"
         "  1.  Add black & white videos.\n"
         "  2.  Choose a style: “🎨 Compare styles” shows them all on your film - the four main ones "
         "Vivid cinema, Muted documentary, Warm nostalgia and Custom, plus Natural, Vivid Technicolor, "
         "Warm Vintage, Teal & Orange, Soft Pastel, Golden Age, Realistic and Fresh. Each can be opened full "
         "screen.\n"
         "  3.  Press “Colorize”.\n\n"
         "The AI (DDColor) adds colour only - the original sharpness is kept. Colour stability stops "
         "flicker and resets at every scene cut.\n\n"
         "Want it in 3D too? Turn on “Also convert to 3D when colorizing is finished”, or press "
         "“→ Make 3D” on a finished video to send it to the 3D converter.", None),
        ("Restore & Upscale old films",
         "🧹 Restore cleans old films automatically: it analyses the film, then removes dust and specks, "
         "line scratches, flicker, grain and noise (classic repair + Real-ESRGAN AI). Leave “Automatic” on.\n\n"
         "⬆ Upscale makes videos bigger and cleaner: choose 720p, 1080p, 2K (1440p) or 4K (2160p). The picture "
         "always keeps its original aspect ratio and frame rate (you can change the frame rate there too, e.g. 24 → 60 fps). Pick “Real-ESRGAN General” for films, “AnimeVideo” for "
         "cartoons, or the fast classic FFmpeg filters. Every tab saves between 1.5 and 15 GB (🤖 Auto size picks the recommended size per video).\n\n"
         "Shaky video? Turn on “Stabilize shaky video” on the Restore tab - the shake is measured and only "
         "removed when needed. ✨ All-in-One runs Restore → Stabilize → Colorize → Upscale with one click.\n\n"
         "When a tool finishes, All In One Cinema 3D Deluxe asks if you want to continue - for example colorize the restored "
         "film and then convert it to 3D - and shows you exactly what to do.", None),
        ("Watching your 3D movie",
         "  •  VR headset: copy the file to the headset (or stream it) and choose “3D Side-by-Side” "
         "in your video player.\n"
         "  •  3D TV: play from USB or a media player, then set the TV's 3D mode to Side-by-Side.\n"
         "  •  PC: use a player with SBS support (for example with a 3D monitor or VR).\n\n"
         "If 3D feels uncomfortable, convert again with Normal 3D or a lower Effect strength.\n\n"
         "Enjoy the show!", None),
    ]


class TutorialWindow(ctk.CTkToplevel):
    def __init__(self, master, profile=None, on_close=None, show_again=True):
        super().__init__(master)
        self.title("All In One Cinema 3D Deluxe – Guide")
        self.geometry("720x560")
        self.resizable(False, False)
        self.configure(fg_color=BG)
        self.transient(master)
        self.on_close = on_close
        self.pages = pages(profile)
        self.i = 0

        card = ctk.CTkFrame(self, fg_color=CARD, corner_radius=16, border_width=1, border_color=BORDER)
        card.pack(fill="both", expand=True, padx=20, pady=(20, 10))
        try:
            import os
            from PIL import Image
            from .config import FOLDERS
            im = Image.open(os.path.join(FOLDERS["assets"], "glasses.png"))
            self._glasses = ctk.CTkImage(light_image=im, dark_image=im, size=(120, 43))
            ctk.CTkLabel(card, text="", image=self._glasses).pack(anchor="e", padx=22, pady=(14, 0))
        except Exception:
            pass
        self.step_lbl = ctk.CTkLabel(card, text="", text_color=ACCENT, font=ctk.CTkFont(size=12, weight="bold"))
        self.step_lbl.pack(anchor="w", padx=26, pady=(20, 0))
        self.title_lbl = ctk.CTkLabel(card, text="", text_color=TEXT, font=ctk.CTkFont(size=22, weight="bold"))
        self.title_lbl.pack(anchor="w", padx=26, pady=(2, 10))
        self.rec_box = ctk.CTkFrame(card, fg_color="#14241a", corner_radius=10, border_width=1, border_color=GOOD)
        self.rec_lbl = ctk.CTkLabel(self.rec_box, text="", text_color=GOOD, justify="left", wraplength=600,
                                    font=ctk.CTkFont(size=13, weight="bold"))
        self.rec_lbl.pack(padx=14, pady=10, anchor="w")
        self.body = ctk.CTkLabel(card, text="", text_color="#c9cede", justify="left", wraplength=640,
                                 anchor="nw", font=ctk.CTkFont(size=14))
        self.body.pack(fill="both", expand=True, padx=26, pady=(0, 16))

        nav = ctk.CTkFrame(self, fg_color="transparent")
        nav.pack(fill="x", padx=20, pady=(0, 18))
        self.again_var = ctk.BooleanVar(value=show_again)
        ctk.CTkCheckBox(nav, text="Show this guide at startup", variable=self.again_var,
                        fg_color=ACCENT, hover_color=ACCENT, text_color=MUTED).pack(side="left")
        self.next_btn = ctk.CTkButton(nav, text="Next  ›", width=110, height=36, corner_radius=10,
                                      fg_color=ACCENT, hover_color="#6a49f0", command=self._next)
        self.next_btn.pack(side="right")
        self.back_btn = ctk.CTkButton(nav, text="‹  Back", width=90, height=36, corner_radius=10,
                                      fg_color=CARD_2, hover_color=BORDER, command=self._back)
        self.back_btn.pack(side="right", padx=8)
        self.dots = ctk.CTkFrame(nav, fg_color="transparent")
        self.dots.pack(side="right", padx=16)
        self.protocol("WM_DELETE_WINDOW", self._close)
        self._render()
        self.after(150, self.lift)
        self.after(200, self.focus_force)

    def _render(self):
        title, text, rec = self.pages[self.i]
        self.step_lbl.configure(text=f"STEP {self.i + 1} OF {len(self.pages)}")
        self.title_lbl.configure(text=title)
        self.body.configure(text=text)
        if rec:
            self.rec_lbl.configure(text=f"★  Recommended for you: {rec[0]}\n{rec[1]}")
            self.rec_box.pack(fill="x", padx=26, pady=(0, 12), before=self.body)
        else:
            self.rec_box.pack_forget()
        for w in self.dots.winfo_children():
            w.destroy()
        for k in range(len(self.pages)):
            ctk.CTkFrame(self.dots, width=18 if k == self.i else 8, height=8, corner_radius=4,
                         fg_color=ACCENT if k == self.i else BORDER).pack(side="left", padx=2)
        self.back_btn.configure(state="normal" if self.i else "disabled")
        self.next_btn.configure(text="Get started" if self.i == len(self.pages) - 1 else "Next  ›")

    def _next(self):
        if self.i == len(self.pages) - 1:
            return self._close()
        self.i += 1
        self._render()

    def _back(self):
        if self.i:
            self.i -= 1
            self._render()

    def _close(self):
        if self.on_close:
            self.on_close(bool(self.again_var.get()))
        self.destroy()
