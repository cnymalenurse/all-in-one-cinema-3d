# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Presets and settings for All In One Cinema 3D Deluxe."""
import os
from dataclasses import dataclass, field, asdict

APP_NAME = "All In One Cinema 3D Deluxe"
APP_VERSION = "1.6.1"
FREE_NOTICE = ("🆓 This program is FREE of charge. It must never be bought or sold - if anyone asked you to pay "
               "for it, you were cheated.")
HEAVY_NOTICE = ("⚠ This program is resource heavy: it uses the graphics card, processor, memory and disk to the full "
                "for hours. A modern NVIDIA graphics card (8 GB or more) works best - Help → 💻 What PC works best.")

# ---- install folder layout (all created by the installer and again at startup)
APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALLOW_COLOUR_DOWNLOAD = True     # the program sets False: colour models come from install.bat / download_models.bat
FOLDERS = {
    "models": os.path.join(APP_DIR, "models"),          # downloaded depth AI models
    "ffmpeg": os.path.join(APP_DIR, "ffmpeg"),          # ffmpeg / ffprobe
    "python": os.path.join(APP_DIR, "python"),          # private Python
    "venv": os.path.join(APP_DIR, "venv"),              # Python libraries + PyTorch
    "setup": os.path.join(APP_DIR, "setup"),            # installer files / repair script
    "temp": os.path.join(APP_DIR, "temp"),              # resumable 5-minute 3D blocks
    "logs": os.path.join(APP_DIR, "logs"),              # conversion logs
    "settings": os.path.join(APP_DIR, "settings"),      # saved settings
    "output": os.path.join(APP_DIR, "3D Movies"),       # default place for finished movies
    "assets": os.path.join(APP_DIR, "assets"),
}


def ensure_folders():
    for path in FOLDERS.values():
        try:
            os.makedirs(path, exist_ok=True)
        except OSError:
            pass


MIN_SIZE_GB = 1.5          # every tab: the movie is saved between 1.5 and 15 GB (🤖 Auto: AI-recommended size)
MAX_SIZE_GB = 15.0


@dataclass(frozen=True)
class Preset:
    key: str
    name: str
    tagline: str
    # Total parallax budget (nearest-to-farthest) as % of frame width.
    depth_budget_pct: float
    # Where the main subject sits relative to the screen plane.
    # >0 = subject behind the screen, <0 = subject in front (pop-out).
    subject_offset: float
    # Max crossed (out-of-screen) parallax allowed, % of frame width.
    popout_limit_pct: float
    # Max uncrossed (behind-screen) parallax allowed, % of frame width.
    background_limit_pct: float
    # Depth curve gamma (<1 expands foreground separation).
    gamma: float


PRESETS = {
    "normal": Preset(
        key="normal", name="Normal 3D",
        tagline="Comfortable depth that stays mostly behind the screen. Good for long viewing.",
        depth_budget_pct=2.2, subject_offset=0.12,
        popout_limit_pct=0.5, background_limit_pct=1.8, gamma=1.0,
    ),
    "cinema": Preset(
        key="cinema", name="Cinema 3D",
        tagline="Stronger, theatre-style depth with a little pop-out.",
        depth_budget_pct=3.2, subject_offset=0.03,
        popout_limit_pct=1.2, background_limit_pct=2.2, gamma=0.9,
    ),
    "popout": Preset(
        key="popout", name="Pop-Out 3D",
        tagline="Strongest effect. Subjects come out of the screen toward you.",
        depth_budget_pct=4.4, subject_offset=-0.12,
        popout_limit_pct=2.4, background_limit_pct=2.2, gamma=0.8,
    ),
}

# ---------------------------------------------------------------- depth models
# Every model here is free and loads with HuggingFace transformers.
#   kind: "inverse" = relative inverse depth (bigger = nearer), "metric" = metres (converted)
#   multiple: input size must be a multiple of this; height: default input height
#   fixed: model needs a fixed square input (Depth Pro)
MODEL_FAST = "Fast (Depth Anything V2 Small)"
MODEL_BALANCED = "Balanced (Depth Anything V2 Base)"
MODEL_BEST = "Best (Depth Anything V2 Large)"
MODEL_VDA = "Video Depth Anything Small (temporal, steady)"
MODEL_DA3 = "Depth Anything 3 Mono Large (newest, sharp)"

MODEL_INFO = {
    MODEL_FAST: dict(repo="depth-anything/Depth-Anything-V2-Small-hf", kind="inverse", multiple=14,
                     height=518, size_gb=0.1, license="Apache-2.0", speed="Very fast",
                     note="Best choice for 4 GB GPUs, laptops and quick previews."),
    MODEL_BALANCED: dict(repo="depth-anything/Depth-Anything-V2-Base-hf", kind="inverse", multiple=14,
                         height=518, size_gb=0.4, license="CC-BY-NC-4.0", speed="Fast",
                         note="Recommended for 6-12 GB GPUs. Best speed/quality balance."),
    MODEL_BEST: dict(repo="depth-anything/Depth-Anything-V2-Large-hf", kind="inverse", multiple=14,
                     height=518, size_gb=1.3, license="CC-BY-NC-4.0", speed="Medium",
                     note="Sharpest, most detailed depth. Recommended for 12 GB+ GPUs."),
    "Distill-Any-Depth Large": dict(repo="xingyang1/Distill-Any-Depth-Large-hf", kind="inverse",
                                    multiple=14, height=518, size_gb=1.3, license="see model card",
                                    speed="Medium",
                                    note="2025 model distilled from several teachers. Very good fine detail; "
                                         "great blend partner for Depth Anything V2."),
    "Depth Anything V1 Large": dict(repo="LiheYoung/depth-anything-large-hf", kind="inverse", multiple=14,
                                    height=518, size_gb=1.3, license="Apache-2.0", speed="Medium",
                                    note="Previous generation. Smoother, less detailed - can calm noisy scenes."),
    "MiDaS 3.1 BEiT-Large 512": dict(repo="Intel/dpt-beit-large-512", kind="inverse", multiple=32,
                                     height=512, size_gb=1.4, license="MIT", speed="Slow",
                                     note="Classic MiDaS. Strong overall scene layout; softer edges."),
    "MiDaS 3.0 DPT-Large": dict(repo="Intel/dpt-large", kind="inverse", multiple=32, height=384,
                                size_gb=1.3, license="Apache-2.0", speed="Medium",
                                note="Older MiDaS. Stable, smooth depth."),
    "MiDaS DPT-Hybrid": dict(repo="Intel/dpt-hybrid-midas", kind="inverse", multiple=32, height=384,
                             size_gb=0.5, license="Apache-2.0", speed="Fast",
                             note="Light MiDaS. Good cheap blend partner."),
    "ZoeDepth (NYU+KITTI)": dict(repo="Intel/zoedepth-nyu-kitti", kind="metric", multiple=32, height=384,
                                 size_gb=1.4, license="MIT", speed="Slow",
                                 note="Metric depth (indoor + outdoor). Adds realistic distance scale in a blend."),
    "Apple Depth Pro": dict(repo="apple/DepthPro-hf", kind="metric", multiple=1, height=1536, fixed=1536,
                            size_gb=1.9, license="Apple research licence", speed="Very slow",
                            note="Very sharp metric depth, but several times slower. Best used at a low "
                                 "weight in a blend or for short clips."),
    # ---- added for advanced users ----
    MODEL_VDA: dict(repo="TheoreticallyTim/theoreticallypose-vda", engine="vda", kind="inverse", multiple=14,
                    height=518, size_gb=0.06, license="Apache-2.0", speed="Fast",
                    files=["vda_vits_encoder_518x910_fp16.onnx", "vda_vits_head_T32_37x65_fp16.onnx"],
                    note="Temporal model: looks at 32 frames at once, so depth never flickers or "
                         "'breathes'. Steadiest 3D of all models - best blend reference."),
    MODEL_DA3: dict(repo="Jens-Duttke/Depth-Anything-3-MONO-ONNX", engine="da3", kind="inverse", multiple=14,
                    height=518, size_gb=0.66, license="Apache-2.0", speed="Medium",
                    files=["da-v3-mono-large_fp16_opset21_optimized.onnx"],
                    note="Depth Anything 3 (2025), the newest generation: sharper object borders and better "
                         "distances than V2, with the sky placed far away by the model itself. Free for any use."),
    "Distill-Any-Depth Small": dict(repo="xingyang1/Distill-Any-Depth-Small-hf", kind="inverse", multiple=14,
                                    height=518, size_gb=0.1, license="see model card", speed="Very fast",
                                    note="Small, fast distilled model with good detail. Cheap blend partner."),
    "Depth Anything V1 Small": dict(repo="LiheYoung/depth-anything-small-hf", kind="inverse", multiple=14,
                                    height=518, size_gb=0.1, license="Apache-2.0", speed="Very fast",
                                    note="Older, smooth depth. Calms noisy scenes in a blend."),
    "Depth Anything V1 Base": dict(repo="LiheYoung/depth-anything-base-hf", kind="inverse", multiple=14,
                                   height=518, size_gb=0.4, license="Apache-2.0", speed="Fast",
                                   note="Older generation, medium size. Smooth and stable."),
    "MiDaS 3.1 SwinV2-Large 384": dict(repo="Intel/dpt-swinv2-large-384", kind="inverse", multiple=32,
                                       height=384, size_gb=0.8, license="MIT", speed="Medium",
                                       note="MiDaS with a Swin-V2 backbone. Strong scene layout, good speed."),
    "MiDaS 3.1 BEiT-Base 384": dict(repo="Intel/dpt-beit-base-384", kind="inverse", multiple=32, height=384,
                                    size_gb=0.4, license="MIT", speed="Fast",
                                    note="Lighter BEiT MiDaS. Good blend partner for layout."),
    "DA V2 Metric Indoor Small": dict(repo="depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
                                      kind="metric", multiple=14, height=518, size_gb=0.1,
                                      license="Apache-2.0", speed="Very fast",
                                      note="Real-distance depth tuned for rooms/interiors. Adds true scale "
                                           "to indoor scenes in a blend."),
    "DA V2 Metric Outdoor Small": dict(repo="depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
                                       kind="metric", multiple=14, height=518, size_gb=0.1,
                                       license="Apache-2.0", speed="Very fast",
                                       note="Real-distance depth tuned for streets/landscapes."),
    "GLPN (KITTI outdoor)": dict(repo="vinvino02/glpn-kitti", kind="metric", multiple=32, height=384,
                                 norm="none", size_gb=0.25, license="Apache-2.0", speed="Fast",
                                 note="Different architecture (global-local path). Distinct opinion of "
                                      "outdoor distance - useful as the 3rd model in a blend."),
}
DEPTH_MODELS = {k: v["repo"] for k, v in MODEL_INFO.items()}


def auto_blend(vram_gb):
    """'Auto best blend': three models that complement each other, sized for the GPU.
    The temporal model is the reference (steadiness); the others add detail and layout."""
    if vram_gb >= 12:
        return [[MODEL_VDA, 45], [MODEL_DA3, 35], ["Distill-Any-Depth Large", 20]]
    if vram_gb >= 6:
        return [[MODEL_VDA, 50], [MODEL_BALANCED, 30], ["Distill-Any-Depth Small", 20]]
    return [[MODEL_VDA, 60], [MODEL_FAST, 40]]
CUSTOM_PREFIX = "★ Custom: "
MAX_BLEND = 3

# ready-made blends offered in the Model Manager (name -> [(model, weight%)])
RECOMMENDED_BLENDS = {
    "Steady Cinema Blend (temporal)": [(MODEL_VDA, 45), (MODEL_BEST, 35), ("Distill-Any-Depth Large", 20)],
    "Steady Fast Blend (temporal)": [(MODEL_VDA, 60), (MODEL_FAST, 25), ("Distill-Any-Depth Small", 15)],
    "Cinema Detail Blend": [(MODEL_BEST, 60), ("Distill-Any-Depth Large", 25), ("MiDaS 3.1 BEiT-Large 512", 15)],
    "Balanced Blend": [(MODEL_BALANCED, 70), ("Distill-Any-Depth Large", 30)],
    "Fast Blend": [(MODEL_FAST, 70), ("MiDaS DPT-Hybrid", 30)],
    "Realistic Distance Blend": [(MODEL_BEST, 70), ("ZoeDepth (NYU+KITTI)", 30)],
}

AUTO = "Auto (best for my GPU)"
DEFAULT_MODEL = AUTO
DEVICES = {"Auto-detect": "auto", "NVIDIA (CUDA)": "cuda", "AMD / Intel (DirectML)": "directml", "CPU only": "cpu"}


# 3D output layouts: (label, short tag, over-under?, full resolution per eye?)
FORMATS = {
    "full_sbs": ("Full Side-by-Side (Full SBS)", "FSBS", False, True),
    "half_sbs": ("Half Side-by-Side (Half SBS)", "HSBS", False, False),
    "full_ou": ("Full Over-Under (Full OU / Top-Bottom)", "FOU", True, True),
    "half_ou": ("Half Over-Under (Half OU / Top-Bottom)", "HOU", True, False),
    # not 3D: the depth is used for a real lens look - subject sharp, background / foreground softly blurred
    "focus_2d": ("2D with cinematic focus (depth of field)", "Focus", False, False),
    # glasses-free 3D displays (many views in one "quilt" picture; the file-name tag tells the player its layout)
    "lkg_portrait": ("Glasses-free 3D: Looking Glass Portrait quilt (48 views)", "qs8x6a0.75", False, True),
    "lkg_landscape": ("Glasses-free 3D: Looking Glass 16:9 display quilt (45 views)", "qs5x9a1.78", False, True),
}
# quilt layout: views left-most camera first, filled left -> right, bottom row first (Looking Glass convention)
MULTIVIEW = {
    "lkg_portrait": dict(cols=8, rows=6, qw=3360, qh=3360, spread=0.9),
    "lkg_landscape": dict(cols=5, rows=9, qw=4096, qh=4096, spread=0.9),
}
FLAT_FORMATS = {"focus_2d"}       # 2D outputs made from the depth (no left/right views)


# file-name tags that headset players (Skybox, DeoVR, Moon Player, HereSphere ...) read to switch
# into flat-screen 3D automatically
VR_TAGS = {"full_sbs": "_LR", "half_sbs": "_3dh", "full_ou": "_TB", "half_ou": "_3dv"}


def view_size(fmt):
    """(width, height) of one view of a multi-view quilt (even numbers for the encoder)."""
    mv = MULTIVIEW[fmt]
    vw, vh = mv["qw"] // mv["cols"], mv["qh"] // mv["rows"]
    return vw - vw % 2, vh - vh % 2


def layout_size(fmt, w, h):
    """Output frame (width, height) for a 3D layout, even numbers."""
    if fmt in MULTIVIEW:
        mv = MULTIVIEW[fmt]
        vw, vh = view_size(fmt)
        return vw * mv["cols"], vh * mv["rows"]
    _, _, ou, full = FORMATS.get(fmt, FORMATS["full_sbs"])
    if ou:
        ow, oh = w, (h * 2 if full else h)
    else:
        ow, oh = (w * 2 if full else w), h
    return ow - ow % 2, oh - oh % 4 if ou else oh - oh % 2


@dataclass
class JobSettings:
    automatic_settings: bool = False
    preset: str = "cinema"
    model: str = DEFAULT_MODEL
    output_format: str = "full_sbs"      # full_sbs | half_sbs | full_ou | half_ou
    container: str = "mp4"               # mp4 (default, plays everywhere) | mkv
    encoder: str = "auto"                # auto | hevc_nvenc | h264_nvenc | hevc_amf | h264_amf | hevc_qsv | libx265 | libx264
    target_size_gb: float = 5.0          # final file size, always kept within 1.5-15 GB (🤖 Auto: recommended per movie)
    depth_resolution: int = 0            # model input height (multiple of 14); 0 = auto
    batch_size: int = 0                  # 0 = auto for the detected GPU
    device: str = "auto"                 # auto | cuda | directml | cpu
    auto_adjust: bool = True
    strength: float = 1.0                # user multiplier on top of preset
    floating_window: bool = True
    swap_eyes: bool = False
    segment_seconds: int = 300           # resume granularity
    keep_temp: bool = False
    speed: str = "Balanced"              # Quality | Balanced | Turbo (Turbo engine, all tools)
    # ---- manual 3D tuning (expert mode) ----
    manual: bool = False
    m_depth_pct: float = 3.2         # total depth budget, % of width
    m_convergence: float = 0.65      # screen plane: 0 = farthest, 1 = nearest
    m_popout_pct: float = 1.2        # max out-of-screen parallax, % of width
    m_background_pct: float = 2.2    # max behind-screen parallax, % of width
    m_gamma: float = 0.9             # depth curve (<1 = more foreground separation)
    m_edge: int = 2                  # foreground edge growth (px at depth-map scale)
    m_smooth: int = 2                # depth smoothing radius
    m_window: int = 12               # temporal stabilisation radius (frames)
    m_scene_sens: float = 1.0        # scene-cut sensitivity (higher = more cuts)
    # ---- advanced depth filters (0 = off) ----
    d_guided: float = 0.3            # edge-aware depth (snap depth edges to object edges)
    d_detail: float = 0.0            # depth detail / relief boost
    d_temporal: float = 0.0          # extra temporal depth smoothing (anti-flicker)
    subs_3d: bool = True             # add depth-placed 3D subtitle tracks (MKV)
    occlusion_fill: bool = True      # fill revealed background behind objects (cleaner 3D edges)
    studio3d: bool = True            # 🎬 Studio 3D: roto -> depth per object -> clean-plate painting + auto checks
    ai_paint: bool = True            # 🖌 AI painting of revealed areas (LaMa, when installed)
    qc_3d: bool = True               # 🩺 3D quality check of the finished file (stereo QC)
    repair_3d: bool = True           # 🔧 check & repair the finished 3D movie before it is handed over (repair3d)
    soft_edges: bool = True          # 🪶 soft-edge matting for hair / smoke / glass (ViTMatte, when installed)
    fast_depth: bool = False         # ⚡ Fast depth: slow models only on key frames (depth.FastDepth)
    cine_pop: float = 0.0            # 🎬 cinematic pop-out moments (0 = off, 0.6 = on): subject out of the screen
    scene_depth: list = field(default_factory=list)   # per-scene overrides [[start_s, end_s, factor]]
    vr_naming: bool = False
    color_fix: str = "Off"          # 🎨 auto colour correction preset before 3D (colorfix.PRESETS)          # add the tag VR players (Quest / Vision Pro apps) use to detect 3D
    # ---- custom blended model (up to 3 models) ----
    blend: list = field(default_factory=list)   # [[model name, weight %], ...]
    blend_on: bool = False                       # Advanced: combine the 3 models picked in the panel
    adv_blend: list = field(default_factory=list)   # panel picks [[model, weight], ...] (kept between runs)

    def manual_from_preset(self):
        p = PRESETS[self.preset]
        self.m_depth_pct = p.depth_budget_pct
        self.m_convergence = round(0.65 + p.subject_offset, 2)
        self.m_popout_pct = p.popout_limit_pct
        self.m_background_pct = p.background_limit_pct
        self.m_gamma = p.gamma

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)
