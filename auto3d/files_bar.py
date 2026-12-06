# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""💾 Save finished videos to - right under the "Add videos" card on every tab: where the finished videos go.
(The videos themselves are added with the tab's "＋ Add videos" button - there is no separate input box.)"""
import os

import customtkinter as ctk

from .tutorial import BORDER, CARD, CARD_2, TEXT


class FilesBar(ctk.CTkFrame):
    """💾 Save finished videos to (where finished videos go), with an optional extra row (quick choices)."""

    def __init__(self, master, out_var, on_pick_out, on_open_out, accent, hover, word="video",
                 out_placeholder="Leave empty = same folder as the original"):
        super().__init__(master, fg_color=CARD, corner_radius=14)
        self.word = word
        bold = ctk.CTkFont(size=13, weight="bold")
        ctk.CTkLabel(self, text=f"💾  Save finished {word}s to", text_color=TEXT, font=bold, anchor="w").pack(
            fill="x", padx=14, pady=(10, 2))
        orow = ctk.CTkFrame(self, fg_color="transparent")
        orow.pack(fill="x", padx=14, pady=(0, 10))
        ctk.CTkEntry(orow, textvariable=out_var, height=32, fg_color=CARD_2, border_color=BORDER,
                     placeholder_text=out_placeholder).pack(side="left", fill="x", expand=True)
        ctk.CTkButton(orow, text="Change…", width=86, height=32, fg_color=accent, hover_color=hover,
                      command=on_pick_out).pack(side="left", padx=(6, 0))
        ctk.CTkButton(orow, text="📂", width=36, height=32, fg_color=BORDER, hover_color=CARD_2,
                      command=on_open_out).pack(side="left", padx=(6, 0))
        self.extra = ctk.CTkFrame(self, fg_color="transparent")       # optional row (e.g. quick choices)

    def show_extra(self):
        self.extra.pack(fill="x", padx=14, pady=(0, 10))
