# All In One Cinema 3D Deluxe

**Work in progress. Free to use. Not to be sold.** Created by Michael Curkendall.

A Windows toolkit for video restoration, plausible AI colorization, enlargement, audio cleanup/surround upmixing and estimated 2D-to-3D conversion. Run a tab individually or combine selected processes in All-in-One.

## Download and install - no GitHub experience needed

### [Download the full installer ZIP](https://github.com/cnymalenurse/all-in-one-cinema-3d/releases/latest/download/All-In-One-Cinema-3D-Deluxe-Installer.zip)

1. Click the download link above. No GitHub account or Git installation is needed.
2. In Downloads, right-click **All-In-One-Cinema-3D-Deluxe-Installer.zip** and choose **Extract All**.
3. Keep the extracted folder in a permanent, writable location. **Do not run the installer from inside the ZIP.**
4. Open the extracted **All In One Cinema 3D Deluxe** folder and double-click **install.bat**.
5. Let setup prepare Python, FFmpeg and dependencies, and download its default model. Optional tab models may download separately on first use. Read and follow model-license prompts.
6. Keep the setup window open until it reports completion. Open **All In One Cinema 3D Deluxe** from the Desktop shortcut or its named `.bat` launcher.
7. Add a video, select a task and output folder, compare a short preview, then start.

**This is an internet-assisted installer, not an offline bundle.** The ZIP contains the application and setup scripts; large runtime libraries and model weights download separately. Use 64-bit Windows 10/11, internet for setup, several GB of disk space plus working room for videos, and compatible graphics drivers. CPU operation is possible for supported tasks but can be much slower. Memory requirements depend on chosen models and resolutions.

Windows may warn about unsigned scripts. Verify the repository/source and review downloaded files before running them; do not disable Windows security globally. If setup fails, read the installation log and use the component-repair shortcut or retry **install.bat** after correcting the problem.

The green **Code -> Download ZIP** button is for the source checkout. Beginners should use the **installer ZIP link above**, not GitHub's automatically generated “Source code” release files.

## Recommended hardware and compatibility warning

**Resource-intensive software:** AI restoration, upscaling, sound separation and 3D conversion can heavily load CPU, RAM, GPU memory and storage. **The program may not run on some computers or graphics cards, and some tabs/models may fail even if the interface opens.**

These are practical recommendations, not guaranteed minimums:

| Component | Recommended starting point |
| --- | --- |
| Operating system | 64-bit Windows 10 or 11, with current supported graphics drivers |
| CPU | Recent 6-8-core or better Intel Core i7 / AMD Ryzen 7; less powerful CPUs may be much slower |
| System RAM | 32 GB preferred; 16 GB may support lighter tasks with smaller models |
| GPU | NVIDIA RTX with 12 GB or more VRAM preferred for AI-heavy work |
| Example desktop GPUs | RTX 3060 **12 GB** or RTX 4070 **12 GB** for moderate workloads; RTX 4080 **16 GB** or another supported 16 GB+ card for more demanding settings |
| Storage | SSD; plan for 30 GB+ free for dependencies/selected models and 50-100 GB+ working room for long multi-stage videos |
| Power and cooling | Stable AC power, adequate cooling and room for sustained GPU/CPU load |

Actual needs depend on resolution, depth model, batch size, enabled stages, number of models and encoding. 4K, Studio 3D, model blends and AI audio can exceed these recommendations. An 8 GB GPU may work with smaller models/settings but has less headroom. The same GPU name can have different laptop/desktop VRAM.

CUDA-dependent features need supported NVIDIA hardware/software. Some host tasks offer DirectML or CPU paths for AMD/Intel, but support differs by model; the embedded DDColor colorizer currently uses CUDA or CPU, not universal GPU acceleration. Old/integrated GPUs, unsupported drivers/architectures and low memory may prevent operation. Start with small batches, modest resolution and a short sample. The app caps CPU use at at most 12 threads and does not change Windows' pagefile automatically.

The embedded colorizer uses a bounded OpenCV thread pool on CUDA and reuses frame-edge calculations without removing its motion or boundary checks. Actual speed gains depend on the video and settings.

The step tabs run in the order Restore → Upscale → Colorize → Audio → 3D. Every processing tab opens a ⏱ progress window with elapsed time, an estimated time left and average FPS (estimated from progress when a step does not count frames), and shows a popup with a sound when the job is complete or fails. All-in-One still colorizes before enlarging, because that is much faster.

## Choose the task you need

| Tab | Purpose |
| --- | --- |
| Restore | Motion-safe dust/scratch/flicker repairs, optional deep speck repair for larger dust blobs, optional stabilization, neural cleanup, face restoration and a Detail guard that returns distorted or lost detail from the original |
| Colorize | Embedded AI Video Colorizer, including **Github AI Colorize**, preview looks and guided palettes |
| Upscale | Neural/classic enlargement, optional filtering, frame-rate conversion and HDR treatment |
| Audio | Soundtrack cleanup, synthesized surround and optional local AI subtitles |
| 3D | Depth prediction, stereo rendering, optional object/refinement stages and stereo QC |
| All-in-One | Combine selected stages and use each tab's settings |
| Help me | Searchable illustrated instructions, controls, manual operation, troubleshooting and credits |

Typical combined order: **Restore (including stabilization) -> Colorize with inline cleanup -> Upscale -> Audio -> optional 3D**. Automatic suggestions are estimates, not guaranteed optimal choices. Disable **Speed optimized** and the relevant **Automatic settings** controls to retain manual quality choices. Fixed manual 3D also requires Smart auto-adjust OFF.

Open **Help me** or press **F1**, or read [the complete user guide](HELP.md). The embedded colorizer also has its own [detailed control guide](video_colorizer/HELP.md).

## Privacy and local learning

**GitHub learning sharing has been removed:** no learning-sharing page, consent switch, automatic upload hook or GitHub combine-learning workflow. Local learning, cross-tab file-based synchronization and backups remain.

Optional inbound Commons image learning, model downloads, update checks and explicit program-publishing tools are separate features. Your media, personal settings and learned data are not included in these public downloads.

## Comments, suggestions and problems

**This program is a work in progress. Suggestions will be considered for possible implementation in later versions; submission does not guarantee implementation or a timetable.**

Use [Discussions for comments, questions and suggestions](https://github.com/cnymalenurse/all-in-one-cinema-3d/discussions). For reproducible faults, [open an issue](https://github.com/cnymalenurse/all-in-one-cinema-3d/issues).

Include the release version, tab, expected result and error message. Review/redact local reports before attaching them. Do not post private paths, credentials, personal learning or unauthorized film clips. Commenting requires a GitHub account; public installer downloads do not.

## Terms, credits and limitations

Free to use and **not to be sold** under the existing [application license](LICENSE.md). Preserve authorship/copyright notices. Third-party software, assets and models keep their own licenses and restrictions; see [the guide's credits](HELP.md#credits-assets-and-terms), dependency documentation and bundled notices.

Python/Tk/CustomTkinter, FFmpeg, PyTorch, OpenCV, DDColor/ReOldify, Real-ESRGAN/GFPGAN, supported depth models, RIFE, Demucs, Whisper and optional filling/matting/translation components are credited in the guides. Development assistance: GitHub Copilot and Claude AI.

Colors, hidden surfaces, fine detail and surround channels are estimates, not recovered originals. Stereo depth can be inaccurate or uncomfortable; use conservative settings and stop viewing if uncomfortable. Processing speed, output size and player compatibility are not guaranteed. Keep original media and use only content you have permission to process.
