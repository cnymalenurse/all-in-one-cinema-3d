# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""About / credits window."""
import os
import webbrowser

import customtkinter as ctk

from .config import APP_NAME, APP_VERSION, FOLDERS, MODEL_INFO
from .tutorial import ACCENT, BG, BORDER, CARD, CARD_2, MUTED, TEXT

AUTHOR = "Michael Curkendall"

CREDITS = [
    ("Claude AI (Anthropic)", "AI assistant that helped design and write this program", "https://www.anthropic.com"),
    ("Python", "Programming language", "https://www.python.org"),
    ("FFmpeg", "Video decoding, encoding and muxing (LGPL/GPL)", "https://ffmpeg.org"),
    ("PyTorch", "GPU deep-learning engine (BSD)", "https://pytorch.org"),
    ("torch-directml", "AMD / Intel GPU support for PyTorch (Microsoft)", "https://github.com/microsoft/DirectML"),
    ("Hugging Face Transformers & Hub", "Loading and downloading the depth AI models (Apache-2.0)", "https://huggingface.co"),
    ("CustomTkinter", "Modern user interface (MIT)", "https://github.com/TomSchimansky/CustomTkinter"),
    ("tkinterdnd2", "Drag & drop support (MIT)", "https://github.com/Eliav2/tkinterdnd2"),
    ("NumPy", "Numerical computing (BSD)", "https://numpy.org"),
    ("Pillow", "Image handling (HPND)", "https://python-pillow.org"),
    ("safetensors", "Model file format (Apache-2.0)", "https://github.com/huggingface/safetensors"),
    ("python-build-standalone", "Portable Python used by the installer", "https://github.com/astral-sh/python-build-standalone"),
    ("FFmpeg builds by BtbN and Gyan", "Windows builds of FFmpeg", "https://github.com/BtbN/FFmpeg-Builds"),
    ("ONNX Runtime", "Runs the AI colorizer on NVIDIA / AMD / Intel GPUs (MIT)", "https://onnxruntime.ai"),
    ("DDColor", "AI colorization model by Kang et al., ICCV 2023 (Apache-2.0)", "https://github.com/piddnad/DDColor"),
    ("edgetools/ddcolor", "ONNX export of DDColor-tiny used by the colorizer", "https://huggingface.co/edgetools/ddcolor"),
    ("DeOldify (Jason Antic)", "Classic AI colorization models, ONNX exports from FaceFusion (MIT)",
     "https://github.com/jantic/DeOldify"),
    ("RealVisXL V5.0 (SG161222)", "Image model behind 🎨 AI Photos (CreativeML Open RAIL++-M)",
     "https://huggingface.co/SG161222/RealVisXL_V5.0"),
    ("OpenCV Zoo: YuNet and SFace", "Face finder and face recognition for Claude Colorizer AI (Apache-2.0 / MIT)",
     "https://github.com/opencv/opencv_zoo"),
    ("Real-ESRGAN (Xintao Wang et al.)", "AI restoration and upscaling models (BSD-3-Clause)",
     "https://github.com/xinntao/Real-ESRGAN"),
    ("DDColor-L (Kang et al., ICCV 2023)", "Photo-realistic colorization model (Apache-2.0)",
     "https://github.com/piddnad/DDColor"),
    ("faster-whisper / Whisper (OpenAI)", "AI subtitles (MIT)", "https://github.com/SYSTRAN/faster-whisper"),
    ("OPUS-MT (Helsinki-NLP)", "Subtitle translation (Apache-2.0 / CC-BY 4.0)", "https://github.com/Helsinki-NLP/Opus-MT"),
    ("RIFE / Practical-RIFE (hzwer et al.)", "AI frame interpolation for smooth frame-rate changes (MIT)",
     "https://github.com/hzwer/Practical-RIFE"),
    ("Video Depth Anything (ByteDance)", "Temporally consistent video depth, Small model (Apache-2.0)",
     "https://github.com/DepthAnything/Video-Depth-Anything"),
    ("vid.stab (Georg Martius)", "Video stabilisation filters in FFmpeg (GPL)", "https://github.com/georgmartius/vid.stab"),
    ("FFmpeg filters", "bwdif, hqdn3d, atadenoise, nlmeans, deblock, deband, Lanczos scaling", "https://ffmpeg.org/ffmpeg-filters.html"),
    ("Inno Setup", "Windows installer", "https://jrsoftware.org/isinfo.php"),
    ("Microsoft Visual C++ Runtime", "Required by PyTorch on Windows", "https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist"),
]


class AboutWindow(ctk.CTkToplevel):
    def __init__(self, master):
        super().__init__(master)
        self.title(f"About {APP_NAME}")
        self.geometry("680x720")
        self.resizable(False, True)
        self.configure(fg_color=BG)
        self.transient(master)

        head = ctk.CTkFrame(self, fg_color=CARD, corner_radius=16, border_width=1, border_color=BORDER)
        head.pack(fill="x", padx=20, pady=(20, 10))
        icon = os.path.join(FOLDERS["assets"], "icon.png")
        if os.path.exists(icon):
            from PIL import Image
            im = Image.open(icon)
            self._icon = ctk.CTkImage(light_image=im, dark_image=im, size=(96, 96))
            ctk.CTkLabel(head, text="", image=self._icon).pack(pady=(18, 0))
        logo = ctk.CTkFrame(head, fg_color="transparent")
        logo.pack(pady=(6, 0))
        ctk.CTkLabel(logo, text="Cinema ", text_color=MUTED, font=ctk.CTkFont(size=30)).pack(side="left")
        ctk.CTkLabel(logo, text="Auto", text_color=TEXT, font=ctk.CTkFont(size=30, weight="bold")).pack(side="left")
        ctk.CTkLabel(logo, text="3D", text_color=ACCENT, font=ctk.CTkFont(size=30, weight="bold")).pack(side="left")
        ctk.CTkLabel(logo, text=" Deluxe", text_color="#f59e0b",
                     font=ctk.CTkFont(size=30, weight="bold", slant="italic")).pack(side="left")
        ctk.CTkLabel(head, text=f"Version {APP_VERSION}", text_color=MUTED).pack()
        ctk.CTkLabel(head, text=f"Created by {AUTHOR}", text_color=TEXT,
                     font=ctk.CTkFont(size=17, weight="bold")).pack(pady=(12, 2))
        ctk.CTkLabel(head, text="with the help of Claude AI, Python, FFmpeg, Torch\n"
                                "and all the other programs this program uses",
                     text_color=MUTED, justify="center", font=ctk.CTkFont(size=13)).pack(pady=(0, 6))
        from .config import FREE_NOTICE
        ctk.CTkLabel(head, text=FREE_NOTICE, text_color="#22c55e", wraplength=560, justify="center",
                     font=ctk.CTkFont(size=13, weight="bold")).pack(pady=(0, 18))

        body = ctk.CTkScrollableFrame(self, fg_color=CARD, corner_radius=16, border_width=1, border_color=BORDER)
        body.pack(fill="both", expand=True, padx=20, pady=(0, 10))
        ctk.CTkLabel(body, text="Built with", text_color=TEXT,
                     font=ctk.CTkFont(size=15, weight="bold")).pack(anchor="w", padx=10, pady=(8, 4))
        for name, desc, url in CREDITS:
            self._row(body, name, desc, url)
        ctk.CTkLabel(body, text="Depth AI models", text_color=TEXT,
                     font=ctk.CTkFont(size=15, weight="bold")).pack(anchor="w", padx=10, pady=(14, 4))
        for name, info in MODEL_INFO.items():
            self._row(body, name, f"{info['repo']}  ·  licence: {info['license']}",
                      f"https://huggingface.co/{info['repo']}")
        ctk.CTkLabel(body, text="All trademarks belong to their owners. Each component keeps its own licence.",
                     text_color=MUTED, font=ctk.CTkFont(size=11), wraplength=580).pack(anchor="w", padx=10, pady=12)

        from .authorship import AUTHOR_MARK
        ctk.CTkLabel(body, text=f"Copyright © 2026 {AUTHOR}. All rights reserved. Free of charge - never to be "
                                f"sold. Author mark: {AUTHOR_MARK}", text_color=MUTED, font=ctk.CTkFont(size=11),
                     wraplength=580, justify="left").pack(anchor="w", padx=10, pady=(0, 10))
        brow = ctk.CTkFrame(self, fg_color="transparent")
        brow.pack(pady=(0, 18))
        ctk.CTkButton(brow, text="📜 License", width=120, height=34, corner_radius=10, fg_color=BORDER,
                      hover_color=ACCENT, command=self._license).pack(side="left", padx=6)
        ctk.CTkButton(brow, text="Close", width=120, height=34, corner_radius=10, fg_color=ACCENT,
                      command=self.destroy).pack(side="left", padx=6)
        self.after(150, self.lift)

    def _license(self):
        from .license_terms import window
        return window(self)

    @staticmethod
    def _row(parent, name, desc, url):
        r = ctk.CTkFrame(parent, fg_color=CARD_2, corner_radius=10)
        r.pack(fill="x", padx=6, pady=3)
        txt = ctk.CTkFrame(r, fg_color="transparent")
        txt.pack(side="left", fill="x", expand=True, padx=10, pady=6)
        ctk.CTkLabel(txt, text=name, text_color=TEXT, anchor="w",
                     font=ctk.CTkFont(size=13, weight="bold")).pack(fill="x")
        ctk.CTkLabel(txt, text=desc, text_color=MUTED, anchor="w", wraplength=460,
                     justify="left", font=ctk.CTkFont(size=11)).pack(fill="x")
        ctk.CTkButton(r, text="Website", width=74, height=26, fg_color=BORDER, hover_color=ACCENT,
                      command=lambda: webbrowser.open(url)).pack(side="right", padx=8)
