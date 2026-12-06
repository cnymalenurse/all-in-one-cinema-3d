# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""✨ What's new - shown once after an update (and in ☰ Tools): the new features, each with a "Show me" button."""
import customtkinter as ctk

from .tutorial import ACCENT, BG, BORDER, CARD, CARD_2, MUTED, TEXT

NOTES = {
    "1.6.1": [
        ("💓 Colours going bright / dull", "🩺 Check & repair colours now finds colours that keep pulsing bright, "
                                          "dull, bright while the film plays, and holds each part's colour strength "
                                          "steady - the hue, brightness and detail stay. 🤖 Auto repair keeps it by "
                                          "itself; the editor recognises a pulsing area you highlight.",
         "help:colourqc"),
    ],
    "1.6.0": [
        ("🧠 A learning engine on every tab", "Restore, Upscale, Audio, All-in-One, 3D and the Final step now learn "
                                             "too: this PC's real speed, the settings you choose for each kind of "
                                             "film (🔍 Smart analyse follows you after 3 similar films agree - and "
                                             "says why) and how the results turned out.", "help:brain"),
        ("🎞 One film memory for all tabs", "Every tab knows what each film is and what was already done to it - also "
                                           "for the files made from it - so nothing is done twice.", "help:brain"),
        ("🧠 One brain file", "Everything every engine learned in one file - saved after every job (and one copy per "
                             "day), easy to load on another PC. ☰ Tools → 🧠 Learning brain.", "help:brain"),
        ("Local learning only", "GitHub learning sharing has been removed. Local learning and backups remain.",
         "help:brain"),
        ("✨ Deluxe only", "All In One Cinema 3D Deluxe is now the only version. The Deluxe Updater offers to remove the "
                          "old All in One Cinema 3D (what it learned is copied in first, your movies are kept).", None),
    ],
    "1.5.1": [
        ("🎓 Claude Colorizer AI teaches the other engines", "After every film you approve, DDColor-L, DDColor "
                                                            "Artistic, DeOldify, DDColor Tiny and any model you add "
                                                            "learn how their colours differed from the approved ones. "
                                                            "Each engine's correction is switched on only when it is "
                                                            "clearly better on test pictures - and used everywhere, "
                                                            "also inside Claude Colorizer AI.", "help:tutor"),
        ("Local backups", "Local lessons are kept in learning backups. GitHub learning sharing is no longer available.",
         "help:tutor"),
    ],
    "1.5.0": [
        ("🖌 Full-screen colour inspector & editor", "After the colour check & repair, a window that fills the whole "
                                                    "screen shows every place that was repaired, full size: zoom in, "
                                                    "step frame by frame, compare Repaired / Colorized / Side by side "
                                                    "/ ⟷ Slider, and highlight what the check found or what the "
                                                    "repair changed.", "help:coloureditor"),
        ("✨ Highlight it - the program repairs it", "Brush, box or outline any area that still looks wrong: the "
                                                    "program works out what is wrong there (no colour, a blotch, "
                                                    "bleeding, flicker, too red / green, unreal skin, patchy colour) "
                                                    "and repairs it - following the motion. Or paint it yourself "
                                                    "with the 💧 eyedropper and 🎨 brush.", "help:coloureditor"),
        ("🤖 Auto repair", "Colorize tab: choose 🤖 Auto repair and the program decides by itself what needs fixing, "
                          "keeps only the repairs that really make the colours better and saves the video without "
                          "asking. 👁 Let me inspect & fix opens the editor instead.", "help:coloureditor"),
    ],
    "1.4.0": [
        ("📜 License", "The program now comes with its own license: free of charge, never sold, forks and improvements "
                      "welcome under the same license. You agree to it once; read it any time in ⓘ About.",
         "help:license"),
        ("✍ Authorship record", "Every program file carries a copyright line and AUTHORSHIP.txt holds a fingerprint "
                               "of every file - evidence of who made the program and when.", "help:license"),
        ("💬 Problem reports on GitHub", "People can now report problems and ideas on the GitHub page (Issues, "
                                       "with forms) - posting never lets anyone change a file.", "help:publish"),
    ],
    "1.3.9": [
        ("🖌 Fix the colours of an area", "Drag a box around any area whose colours look wrong - ✨ Auto repairs "
                                         "it, or 🎚 Manual: your sliders or the exact colour. It follows the thing "
                                         "as it moves. On 👍 / 👎 step 10 (🖌 on each scene), under step 8 and in "
                                         "☰ Tools.", "help:areafix"),
        ("📚 Learns from your repairs", "Every colour repair you KEEP teaches Claude Colorizer AI: the mistakes "
                                       "each colour model makes are corrected while colouring the next film, and "
                                       "the repaired frames become lessons (3x in the overnight fine-tuning).",
         "help:areafix"),
    ],
    "1.3.8": [
        ("🎯 Unsure scenes first", "Step 10 shows first the scenes where the colour models disagreed most (🎯) - "
                                  "your 👍 / 👎 there helps the most and teaches the program twice as much.",
         "help:colorsmart"),
        ("⚓ 🧱 Steadier colour", "Each scene follows its surest frame, the same wall / lawn / room keeps its colour "
                                "through the film, and unsure new colour carries more of the last frame's.",
         "help:colorsmart"),
        ("💡 🎞 Light and film stock", "Night looks like night and candle-light glows warm; new film looks: "
                                     "Technicolor three-strip, Eastmancolor, Kodachrome-style - or learn one from "
                                     "your own photos.", "help:colorsmart"),
        ("📄 GitHub page", "🌐 Publish this version to GitHub now also puts a README on the page that explains "
                          "everything the program does, tab by tab, with example pictures.", "help:publish"),
        ("🌙 Smarter learning", "The colour benchmark now also tests on photos made to look like old film, and "
                               "the overnight fine-tuning practises the pictures it gets wrong most.",
         "help:colorsmart"),
    ],
    "1.3.7": [
        ("⚡ Test & tune this PC", "At the first start (and after new hardware) the program measures graphics memory, "
                                  "virtual memory, the graphics card, encoders, processor and drive - and sets itself "
                                  "up to work best with this PC.", "help:pctune"),
    ],
    "1.3.6": [
        ("🧹 Automatic cleanup", "After every job and at every start, files the program no longer needs are "
                                "deleted (repair clips, tests, trial downloads, old logs) - your movies, settings and "
                                "learned files are never touched.", "help:cleanup"),
    ],
    "1.3.5": [
        ("🛡 Steadier long jobs", "Graphics-card memory is kept tidy during hours of video (fewer 'out of memory' "
                                 "stops) and ffmpeg always keeps processor cores free to read and write the video.",
         "help:pcneeds"),
    ],
    "1.3.4": [
        ("🚦 Network work yields during a job", "While a video job runs, update checks, the model scout, "
                                                    "publishing and web learning wait - more resources go to "
                                                    "the video.", "help:netquiet"),
        ("🔋 Low-power mode", "Cooler and quieter: on battery and at night by itself (☰ Tools).", "help:lowpower"),
        ("Local reports", "In the Errors tab, open a local report and redact it before manually sharing.",
         "help:files"),
    ],
    "1.3.3": [
        ("🔭 Model scout - only better models", "Once a month the program looks for new free colour and depth AI "
                                               "models, tests each one on your PC and only adopts it when it measured "
                                               "better than what you have; ✕ Remove takes one back.", "help:scout"),
    ],
    "1.3.2": [
        ("Local learning", "GitHub learning sharing is removed. Local choices and backups are preserved.",
         "help:brain"),
        ("🆓 Free + 💻 What PC works best", "The program is free and must never be sold; Help lists the graphics cards, "
                                          "processors and Windows versions that work best (it is resource heavy).",
         "help:pcneeds"),
    ],
    "1.3.1": [
        ("🌐 Publish this version to GitHub", "☰ Tools: one click uploads the program to your GitHub page (you approve it once on GitHub's own page - no password here), and ⬆ Updates checks there.", "help:publish"),
    ],
    "1.3.0": [
        ("🎯 Device presets", "📦 Final step: one click for Meta Quest, 3D TV, AR glasses, Vision Pro (3D player apps), "
                             "red/cyan glasses, a 2D copy, Blu-ray player, old players, web, editing, archive.", "final"),
        ("🎞 More file types and codecs", "MOV, M2TS, TS, WebM and AVI; AV1 on your graphics card, VP9, MPEG-4, ProRes, "
                                         "DNxHR, FFV1 lossless, 10-bit.", "final"),
        ("🎚 Quality level, 2-pass, 🧪 30-second test", "Choose a quality instead of a size, the most exact size, or try "
                                                      "30 seconds first - with a 🎯 quality score.", "final"),
        ("🕶 3D layouts + 3D subtitles", "Full / half side-by-side, top-bottom, anaglyph, 2D copy; subtitles drawn on "
                                        "both eyes, just in front of the screen.", "final"),
        ("🔊 Sound, 🌈 HDR, 📑 chapters", "Volume levelling, night mode, headphone stereo, your language only; HDR to "
                                        "normal colour; chapters from the scenes.", "final"),
        ("🖼 Contact sheet, ✅ will it play?, 💤 queue", "A picture of 16 moments next to each movie, a check for the "
                                                      "chosen device, add movies and let the PC sleep when done.", "final"),
        ("🩺 Colour check: faces, reds, greens, clothing", "Unnatural face colours, too-red and too-green areas, patchy "
                                                          "suits and dresses, colour too strong for its light - checked "
                                                          "and repaired.", "help:colourcheck"),
        ("💾 Colorized movie saved in its own folder", "Right after step 8 - safe before the check; kept as '… (before "
                                                     "colour repair)' when you keep a repair.", "help:colourcheck"),
        ("➕ Check & repair any video", "Under step 8 on the Colorize tab: add any video, steps 9 and 10 check and "
                                        "repair its colours.", "help:colourcheck"),
        ("⬆ Updates, tested on your PC", "Newer models, ffmpeg, packages and the program - tried in a trial folder and "
                                         "tested before you're told; ↶ Undo last update.", "help:updates"),
    ],
    "1.2.0": [
        ("🧑 Beginner / 🛠 Advanced", "Beginner hides the expert settings - add a video, ▶ Start.", "mode"),
        ("🏁 What do you want to make?", "Big buttons that set up the right tab - also when you drop a movie on "
                                         "the window.", "start"),
        ("📦 Final step", "Your size (the recommended one suggested), MP4 or MKV, aspect ratio and frame rate kept, "
                          "its own folder.", "final"),
        ("🩺🔧 Check & repair on every tab", "Black / frozen / broken pictures, colour defects and sound dropouts "
                                            "are found and repaired before saving.", "help:repairall"),
        ("🩺🔧 3D check & repair", "Too much pop-out, frame-edge problems and mismatched eyes are repaired shot by "
                                  "shot.", "help:repair3d"),
        ("📋 Recipes", "Save a tab's settings under a name, start with it, share it - next to ▶ Start.", "help:recipes"),
        ("🎬 Per-scene settings", "Parts of a film made with another recipe (📋 → 🎬).", "help:recipes"),
        ("🆚 A/B compare", "Two settings on the same moment with a wipe (☰ Tools).", "help:tools"),
        ("📁 Watch folder", "Videos dropped into a folder are processed by themselves (☰ Tools).", "help:tools"),
        ("📊 Statistics, ↶ Previous versions, ⌨ shortcuts", "☰ Tools.", "help:tools"),
        ("🩺 Before you start", "Battery, driver, virtual memory, damaged videos - checked when you press ▶ Start.",
         "help:tools"),
        ("✕ Errors tab + 📄 error reports + 🛠 Try the fix", "In the job-complete window after every job.",
         "help:repairall"),
        ("💾 The Restore folder", "Everything learned is kept outside the program and comes back by itself after "
                                  "a reinstall.", "help:savedfiles"),
        ("⏱ Times as 0D 00H 00M 00S", "with the finish time next to the time left.", "help:times"),
    ],
}


def notes(version):
    return NOTES.get(version, [])


def show_me(app, action):
    if action == "mode":
        app.set_mode("beginner")
    elif action == "start":
        app.open_start_screen()
    elif action == "final":
        app.open_final_step()
    elif action.startswith("help:"):
        try:
            app.show_page("help")
            page = app.get_page("help")
            for fn in ("open_topic", "open_guide", "show_guide"):
                if hasattr(page, fn):
                    getattr(page, fn)(action[5:])
                    break
        except Exception:       # noqa
            pass


class WhatsNew(ctk.CTkToplevel):
    def __init__(self, app, version):
        super().__init__(app)
        self.title(f"✨ What's new in {version}")
        self.geometry("720x640")
        self.configure(fg_color=BG)
        try:
            self.transient(app)
        except Exception:
            pass
        c = ctk.CTkScrollableFrame(self, fg_color=CARD, corner_radius=14)
        c.pack(fill="both", expand=True, padx=14, pady=14)
        ctk.CTkLabel(c, text=f"✨ What's new in {version}", text_color=TEXT,
                     font=ctk.CTkFont(size=19, weight="bold")).pack(anchor="w", padx=12, pady=(10, 6))
        for title, desc, action in notes(version):
            r = ctk.CTkFrame(c, fg_color=CARD_2, corner_radius=10)
            r.pack(fill="x", padx=8, pady=3)
            ctk.CTkLabel(r, text=title, text_color=TEXT, font=ctk.CTkFont(size=14, weight="bold")).pack(
                anchor="w", padx=10, pady=(6, 0))
            ctk.CTkLabel(r, text=desc, text_color=MUTED, wraplength=520, justify="left").pack(anchor="w", padx=10,
                                                                                               pady=(0, 6))
            ctk.CTkButton(r, text="Show me", width=90, height=26, fg_color=ACCENT,
                          command=lambda a=action: show_me(app, a)).place(relx=1.0, rely=0.5, x=-10, anchor="e")
        ctk.CTkButton(c, text="Close", width=100, fg_color=CARD_2, hover_color=BORDER, command=self.destroy).pack(
            anchor="e", padx=12, pady=10)
