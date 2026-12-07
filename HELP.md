# All In One Cinema 3D Deluxe - User Guide

Created by Michael Curkendall. Free to use. Not to be sold.
Open the Help me tab or press F1. Search a task or control name, select a topic, and use its Open tab button.

<!-- topic:start|Start here|Start your first movie|allinone|beginner install setup workflow -->
# Start your first movie
This Windows application combines video restoration, plausible AI colorization, enlargement, soundtrack cleanup, surround upmixing and estimated 2D-to-3D conversion. Each task can run separately or in a combined job. Predictions are not recovered original colors, detail, depth or sound.

1. Extract the entire ZIP to a dedicated folder. Open the **All In One Cinema 3D Deluxe** folder, run **install.bat** and wait for dependency setup.
2. Open **All In One Cinema 3D Deluxe** with its launcher.
3. Choose a tab: **Restore** (step 1), **Upscale** (step 2), **Colorize** (step 3), **Audio**, **3D**, or **All-in-One** for a combined job. While a job runs, a ⏱ progress window shows the elapsed time, an estimated countdown and the average FPS; when it finishes, a popup and a sound tell you.
4. Add your media and choose the finished-file folder. Leave the original untouched.
5. Review suggested settings and required models. Compare a short preview before a long job.
6. Start processing. Wait for saving, checking and any chosen Final step to finish.
7. Play the output and check sound, subtitles, colors and comfortable 3D depth where relevant.

Model weights are downloaded separately; a small installer ZIP does not contain every AI model. Download size and license vary by model. Follow its prompt and model terms.

![The application's 3D starting controls. This screenshot uses clean demonstration settings.](host_3d.png)

<!-- topic:modes|Start here|Automatic versus manual settings||switches beginner advanced speed optimized mode controls -->
# Automatic versus manual settings
**Speed optimized ON:** allows the host to choose faster settings, including fast colorization, Turbo upscaling, classic audio and Turbo 3D. The exact effect depends on the task.
**OFF:** respects the selected quality settings instead. Check each tab before processing.

**Automatic settings (OFF = use my manual settings) ON:** permits this tab's analysis/recommendation pass to alter processing choices. Automatic suggestions are estimates, not objectively optimal settings.
**OFF:** use that tab's manual values. Restore and Audio also have an internal **Automatic** switch; turn that OFF when adjusting their noise/damage sliders.

**Beginner mode:** hides advanced controls. Hidden controls still retain settings and can affect the result; it does not reset them.

For a fixed 3D setup, turn OFF Speed optimized and the 3D tab's Automatic settings, turn ON **Manual 3D tuning**, and turn OFF **Smart auto-adjust per movie & scene**. Otherwise scene adjustment can still scale manual depth.

**One-click fix / Suggest / Apply recommended:** change settings when you invoke them. Review those changes before starting. Presets are starting points, not accuracy guarantees.

<!-- topic:allinone|All-in-One|Combined job and its order|allinone|pipeline tabs stages one pass titan fix all -->
# Combined job and its order
1. Add a video in All-in-One.
2. Review **Steps for this video**. Enable only the tasks you want.
3. Configure the corresponding individual tabs; their settings feed the combined job.
4. Choose output settings and preview, then start.

The usual order is **Restore (including stabilization) -> Colorize with inline cleanup -> Upscale -> Audio -> optional 3D**. There is no separate Color consensus pass.

**Fix All:** diagnoses the video and tests candidate correction strengths on sampled frames. It can change multiple settings and adds analysis time; scores are proxies for quality.
**Titan mode:** selects a more demanding quality-oriented configuration. It can be substantially slower and is not a guarantee of best-looking output.
**Colorize even if the video is already colored OFF:** skip colorization when analysis detects color.
**ON:** force recolorization, which may alter intended existing colors.
**One pass:** fuses eligible manual picture stages when multiple picture steps are enabled, automatic mode is OFF, and Colorize is NOT among them. It does not fuse every possible tab combination.
**HDR output:** chooses the combined job's HDR treatment. Leave OFF for ordinary SDR playback.
**Suggested steps:** restore the analyzed plan.
**Analyse again:** refresh analysis; it may replace your step choices.

In automatic mode, each later enabled stage analyzes its current intermediate video using that tab's mode. Multi-stage jobs use encoded intermediate files and can incur multiple lossy encodes. Final output compression is not the only possible compression.

Reuse of intermediates requires the same source metadata, step, settings and verified output identity. Keep source files unchanged. Old blank completion markers are not proof that a stage is safe to skip.

![All-in-One step and quality switches; enabling a step uses that tab's settings.](host_allinone.png)

<!-- topic:restore|Restore|Restore damaged video|restore|dust specks scratches flicker noise low light faces stability -->
# Restore damaged video
1. Add a video. Pick an output folder and size.
2. Try Automatic analysis or disable both automatic controls for manual adjustment.
3. Preview damage and motion, not just a sharp still. Start with small strengths.
4. Start restoration; inspect the finished picture for lost texture and repair mistakes.

Order: optional stabilization/preparation, damage analysis, classic dust/scratch/flicker repairs and low-light adjustment, optional AI cleanup/scaling and face restoration, temporal/post adjustments, then encoding and track handling.

**Dust & specks:** repairs short-lived light/dark marks. Marks that are also found nearby in the frame before or after, and larger changed areas, are treated as motion and kept; faint specks on busy or bright areas may be missed.
**🧹 Deep speck repair:** also repairs larger dust and dirt blobs that Dust & specks leaves. A spot is repaired only if it is small, appears in one frame only (a small fast-moving object found again nearby is left alone) and has calm surroundings; it is filled from the neighbouring frames or inpainted from the surrounding picture where those differ. 0% disables it (default); 70-100% for dusty films. It can occasionally remove a one-frame flash or spark.
**🛡 Detail guard:** compares each restored frame with the original and returns shapes and texture the clean-up distorted or smoothed away (luminance only, so colour is kept). Dust and scratch repairs and one-frame grain are not returned. 0% disables it; default 70%. Automatic settings leave it unchanged.
**Line scratches:** repairs persistent thin vertical marks using neighboring pixels.
**Deflicker:** evens out brightness variation, resetting at detected cuts. Can suppress intentional flashes.
**AI grain & noise:** adjusts neural cleanup strength. Higher values can smooth grain and real texture.
**Low-light fix:** lifts dark shadows/midtones before AI cleanup. It changes luminance and can reveal noise.
**Use AI clean-up ON:** enables Real-ESRGAN cleanup; model required.
**OFF:** retains classic repair only.
**Stabilize shaky video ON:** analyzes shake and uses available FFmpeg stabilization; may crop/zoom slightly and has limits on pans and motion blur.
**Size:** retain source dimensions or fit a larger frame while preserving aspect ratio.
**Face restoration:** mixes GFPGAN's estimated face details into the frame. Zero disables it. Strong values can alter identity or expressions.
**Temporal stability:** blends reliable still areas over time. Too much can smear motion.
**Detailed damage scan ON:** examines every frame before restoration. Costs more time and temporary storage; detection remains fallible.
**OFF:** uses the normal shorter analysis path.

![Restore controls: automatic/manual mode and individual repair strengths.](host_restore.png)

<!-- topic:logo|Restore|Remove a fixed logo|restore|watermark rectangle find mark coordinates -->
# Remove a fixed logo
**Find** examines the first video and proposes a stationary corner region. Review it before accepting.
**Mark** accepts **x, y, width, height** in source-video pixels.
**X / Clear** removes the selected box.

The same box is used for every queued video. Only batch videos with matching dimensions and logo position. Filling guesses pixels from the surrounding image; it cannot recover hidden original detail and can produce smears on moving backgrounds.

Remove only marks you have permission to remove. Do not remove an attribution or watermark to misrepresent ownership.

<!-- topic:colorize|Colorize|Colorize a black-and-white video|color|ddcolor github engines looks palette -->
# Colorize a black-and-white video
The Colorize tab embeds AI Video Colorizer. Choose input/output, open **Start: choose settings**, compare looks, adjust colors, try a short preview and start the full video.

Four engine options are supported: **DDColor Tiny**, **DDColor Large**, **DDColor Artistic**, and **Github AI Colorize**. The latter is Tiny plus custom motion-checked color consistency, not a newly trained checkpoint. Up to five looks per installed option are shown. A still cannot show the temporal difference.

Order: scene sampling and gallery, neural prediction, selected look/finishing, bounded manual guidance and inline motion-checked cleanup, encoded chunks and joining, supported-track muxing and verification.

The embedded **Help me** button provides the detailed colorizer control guide. The standalone **Automatic color finishing for full videos** switch is not the same as this host's per-tab Automatic settings control. Leave host automatic settings OFF to keep selected manual color choices.

After a colorization job, the comparison window offers **Side by side** and **Before / after wipe**. Drag the divider or use its slider; use the separate time slider to inspect another still frame. The wipe does not change the saved video.

<!-- topic:scenecolour|Colorize|Fix colors manually and by scene|color|saturation brightness variation warm cast stone clothing mask -->
# Fix colors manually and by scene
**Color saturation:** global chroma gain; 45 = 0.9x, 50 = 1.0x, about 93 = 1.85x. Raising it does not improve factual accuracy.
**Variation saturation:** strength of the look's color grade; compounds with global saturation.
**Brightness:** deliberate luminance adjustment, not a color-only change.
**Reduce red-orange cast:** suppresses warm hues; default 40%. It affects red objects as well as skin.
**Dark-scene assist:** temporarily lift dark neural inputs and restore their original luminance before deliberate brightness. It does not identify nighttime.

**Object category / Edit palette color:** choose a plausible category target.
**Mask blend:** mixes target color into a guidance mask.
**Guide an object color:** select a rectangle, outline or sampled target in a scene. Tighten the mask around the actual object.
**Reveal dark fabric:** locally lifts shadows, revealing texture and possibly noise.
**Protect bright stripes/numbers:** limits recoloring of bright details.
**Clear guided corrections:** removes current object guidance, not every slider.

**Review scene treatments:** check ranges and per-scene settings. Optional verified SigLIP classification proposes evening/night treatments locally; it requires additional opt-in model installation. Low confidence stays at baseline. Reviewed ranges override global color settings for that scanned video. Model reloads between treatments can be expensive.

Short previews matter: masks can drift, objects can be occluded, initial color estimates can be wrong and similar-looking cuts can be missed.

![Colorizer gallery controls shared by both editions.](color_controls.png)

<!-- topic:upscale|Upscale|Enlarge and enhance video|upscale|4k resolution denoise sharpen turbo presets real esrgan -->
# Enlarge and enhance video
1. Add media, then choose **One-click fix** for recommendations or select **Custom** and set your own values.
2. Disable automatic settings and Speed optimized if manual quality should be retained.
3. Choose resolution and upscaler, preview fine texture and motion, then start.

Order: FFmpeg cleanup, neural/classic enlargement, optional face restoration and post-sharpening, optional frame-rate conversion/HDR and output encoding.

**Resolution:** fit the chosen size without stretching the source aspect ratio. Larger output does not restore missing real detail.
**Upscaler:** General for live action, AnimeVideo for animation, or Classic FFmpeg for non-neural Lanczos/filter processing.
**Enhancement preset:** loads a group of starting settings. Switch to Custom to make independent manual choices.
**AI denoise:** blend strong/weak denoise models. Low values retain more grain; high values may erase texture.
**Face restoration:** blends estimated GFPGAN face detail; can change appearance.
**Sharpen:** extra unsharp-mask strength after scaling. Too much creates ringing.
**Turbo upscale ON:** infer closer to final size rather than a larger intermediate. Can reduce time and fine detail; speedup depends on hardware/video.
**OFF:** use the larger intermediate where supported; not universally the better-looking result.
**HDR output:** maps SDR brightness into HDR10. Leave OFF for SDR devices. This is estimated tone expansion, not recovered HDR information.

Recommendations are per video and sampled, not proof of optimal settings for every scene. Unreliable experimental automatic window/scene filter changes are not shipped.

![Upscale model, resolution and quality controls.](host_upscale.png)

<!-- topic:filters|Upscale|Every picture-cleanup switch|upscale|deinterlace deblock deband dot crawl chroma grain levels cas denoise -->
# Every picture-cleanup switch
An enabled filter runs only if that FFmpeg build provides it. Read diagnostics for unsupported features.

**Denoise:** OFF skips classic noise filtering. Light/Medium hqdn3d combine spatial/temporal cleanup. atadenoise is stronger temporal filtering. nlmeans, wavelet, frequency-domain and bm3d choices trade runtime, detail and noise differently; compare previews, not their marketing-style names.
**Deinterlace (auto):** bwdif acts on frames flagged interlaced and retains source frame rate. Incorrect source flags can limit detection.
**Remove blocky compression:** smooths compression blocks; may soften edges.
**Remove colour banding:** softens visible gradient steps.
**Remove dot crawl / rainbows:** targets analog composite artifacts.
**Auto levels:** adjusts faded contrast over time; can change intentional grading.
**Contrast-adaptive sharpen (CAS):** sharpens local contrast; excessive combined sharpening can look harsh.
**Reduce colour noise (chromanr):** smooths blotchy chroma, not geometric color-channel alignment.
**Add fine film grain:** adds synthetic temporal noise at the end of the FFmpeg pre-filter chain. It runs before AI upscaling, which may partly smooth it away; it is not a final post-AI grain layer.

These operations alter pixels. Turn OFF anything the source does not need. Watch fine text, faces, fabric and grain after treatment.

<!-- topic:framerate|Upscale|Change frame rate|upscale|rife interpolation smooth blend duplicate fps -->
# Change frame rate
**Keep original** is the most conservative choice. A custom rate must be 1-240 fps.
**RIFE:** optional AI in-between frames; needs supported runtime/models and can create motion artifacts.
**Smooth motion:** FFmpeg minterpolate; slower motion estimation.
**Blend:** mixes adjacent frames; can produce ghosting.
**Drop/duplicate:** fast rate conversion, not new motion detail.

Running time and audio synchronization should stay unchanged, but variable-frame-rate input and unusual timestamps need playback checks. Try cuts, fast pans and moving hands before interpolating a whole film.

<!-- topic:audio|Audio|Restore and upmix sound|audio|hum hiss clicks dialogue loudness original subtitles whisper demucs -->
# Restore and upmix sound
1. Add video and choose output.
2. Analyze automatically, or disable both Automatic controls and set hum/hiss/click strengths.
3. Choose channels, method and codec. Preview, then listen with **Before / After**; the square stops listening.
4. Optionally enable AI subtitles. Process and check lip sync and tracks.

Order: extract/analyze the selected soundtrack, hum/noise/click cleanup and dialogue treatment, optional separation/upmix and loudness normalization, optional local subtitle transcription/translation, then mux with copied video.

**Mains hum:** Auto, OFF, 50 Hz or 60 Hz; targets electrical buzz.
**Hiss & tape noise:** reduces steady noise; excessive strength can damage consonants/music.
**Clicks & crackle:** suppresses transients; can affect percussion.
**Dialogue clarity:** increases voice prominence; not guaranteed intelligibility recovery.
**Cinema loudness levelling:** targets EBU-style -24 LUFS; does not make every scene equally loud.
**Channels / Keep channels:** restore without surround conversion, or create 5.1/7.1.
**Method / Classic:** FFmpeg upmix; fast, synthesized surround.
**AI separation:** Demucs estimates voice/music/effect stems; slower and fallible. It does not reconstruct an original multichannel mix.
**Audio format:** select a codec your player supports. 7.1 needs a compatible codec such as FLAC/AAC; not all receivers support every combination.
**Keep original sound as a second track ON:** preserve a reference where supported. OFF omits that original-track copy.
**Create subtitles with AI ON:** local Whisper transcription, sidecar SRT and supported embedded subtitle track. First use downloads models.
**Spoken language:** Auto or explicit language.
**Translate to:** translated text may be inaccurate; proofread it.

The Audio tab copies picture streams rather than colorizing them. Audio processing is not lossless unless the chosen operations/codec make it so. Some incompatible source subtitle formats cannot be copied.

![Audio cleanup, surround and original-track controls.](host_audio.png)

<!-- topic:3d|3D|Convert 2D video into estimated 3D|3d|depth stereo normal cinema popout process -->
# Convert 2D video into estimated 3D
1. Add a movie. Choose Normal, Cinema or Pop-Out; start with Normal for comfort.
2. Choose a depth model supported by your hardware, file type and 3D layout.
3. Preview several moments in Original, Anaglyph and 3D frame modes.
4. Adjust depth conservatively. Start conversion and inspect the final result on the actual display.

Order: read/prepare frames, predict depth, optional motion-checked/object-based depth refinement and smoothing, estimate scene convergence/parallax, render left/right views and fill revealed regions, encode blocks/join, handle supported tracks/subtitles, then optional QC/repair and final verification.

**Smart auto-adjust per movie & scene:** adjusts depth/focus using analyzed scene content. It can miss cuts, misjudge objects and change a manual base effect.
**Depth model:** depth is estimated, not measured. Each model has its own license/download and memory needs.
**Depth detail:** neural input size, not output resolution.
**GPU batch size:** more frames per inference; large values can run out of VRAM.
**Graphics card / Encoder:** select supported device/codec or Auto. Hardware availability and driver support matter.
**Effect strength:** scales the preset; stronger is not more accurate.
**Auto colour correction:** optional pre-3D color adjustment, distinct from neural black-and-white colorization.

There is no guarantee of physically correct geometry, exact scale, hidden surfaces or comfortable depth on every screen. Stop watching if you experience discomfort.

<!-- topic:3dswitches|3D|Every 3D processing switch|3d|studio painting fast depth soft edges occlusion repair floating swap live -->
# Every 3D processing switch
**Check & repair finished 3D ON:** measure stereo QC before final saving and try bounded repair when measurements justify it. Unmeasurable/uncertain comparisons keep the original; it is not proof of perfect stereo.
**Studio 3D ON:** additional object/depth/refinement stages; costs time and depends on installed components.
**AI painting of revealed areas ON:** enable supported AI filling. It estimates missing background and may invent detail.
**Soft edges ON:** soften/blend object boundaries for hair/smoke/glass; segmentation remains fallible.
**Fast depth ON:** use costly models on key frames and propagate between them. Faster, but motion/cuts can reduce accuracy.
**Clean 3D edges ON:** fill holes left by stereo warping. The hidden pixels are guesses, not recovered originals.
**Cinematic pop-out moments ON:** increases selected subject emphasis; may be less comfortable.
**3D subtitles ON:** supported MKV subtitle placement in front of the image. Other containers/players can limit this.
**VR headset ready ON:** add player-compatible naming/tags; does not create Apple's native spatial MV-HEVC format.
**Floating window ON:** edge comfort masking; can reduce visible border area.
**Swap left/right eyes ON:** reverses stereo views. Use only when playback needs it.
**Keep temp files ON:** retain intermediate work for inspection/reuse; uses disk space.
**Live ON:** refresh previews after changes; may add preview work. OFF requires explicit Preview.

Most switches OFF disable their optional operation rather than reset unrelated settings. Even enabled operations depend on model/filter availability. Read errors and warnings.

<!-- topic:manual3d|3D|Manual depth and fine tuning|3d|screen plane convergence limits gamma smoothing temporal sensitivity -->
# Manual depth and fine tuning
Enable **Manual 3D tuning (expert)** and disable Smart auto-adjust for fixed settings. **Load preset values** copies the current preset into manual fields; review before using.

**Depth amount:** total near-to-far parallax, as a percentage of width. Begin low.
**Screen plane:** convergence depth that sits on the display; controls what appears in front/behind.
**Pop-out limit:** maximum outward parallax.
**Background limit:** maximum inward parallax. Large values can cause eye divergence on large screens.
**Depth curve:** changes distribution of foreground/background depth.
**Edge sharpness:** grows/refines depth boundaries; excess can look cut out.
**Depth smoothing:** calms noise; may remove relief.
**Temporal stability:** time window for depth/setting stability; stronger settings react more slowly.
**Scene-cut sensitivity:** adjust if depth crosses cuts or jumps inside shots; detection is not infallible.
**Edge-aware depth:** aligns depth edges toward image boundaries; image texture is not always a depth boundary.
**Depth detail boost:** boosts fine relief; excess makes surfaces bumpy.
**Temporal depth smoothing:** additional motion-gated within-shot blending, reset at detected cuts.

**Models & blending:** choose distinct models, weights and save a named blend. More models use more time/memory and can disagree; combining them is not guaranteed improvement.
**TensorRT acceleration:** optional compatible runtime/export; must match hardware and model support. Do not assume a saved engine works on every PC.

Use previews on your display. The controls' numeric ranges are not medical comfort limits or proof of accurate depth.

<!-- topic:watch3d|3D|Watch on a headset, TV or projector|3d|quest vision pro sbs over under layout vr anaglyph -->
# Watch on a headset, TV or projector
**Full SBS:** two full-width eye views side by side; larger stored width.
**Half SBS:** horizontally reduced eye views; common 3D-TV format.
**Over-Under:** one eye above the other; choose the full/half layout matching your player.
**Anaglyph preview:** red/cyan depth check on an ordinary monitor; color quality is not the finished SBS quality.

Use **Set up for Meta Quest**, **Apple Vision Pro**, or **3D TV / projector** as a playback starting preset. Open the result in a player supporting that layout and manually select layout/eye order if auto-detection fails.

Vision Pro presets target third-party SBS player apps, not Apple's native MV-HEVC spatial videos. On a 3D TV, choose the proper 3D layout mode and compatible glasses.

Check a short sample for eye order, aspect ratio, depth comfort and subtitles before copying a full film to the device.

<!-- topic:final|Tools|Final step before keeping a video||container compression quality sleep tracks test 30 seconds -->
# Final step before keeping a video
The Final step offers per-file actions such as compatible packaging, size/quality adjustments and track handling. It is not obligatory.

1. Review each proposed action and output name.
2. Choose the intended playback device and container.
3. Expand **More settings** to review codec/quality/track choices.
4. Try **Test 30 seconds** before re-encoding a long movie.
5. Run only switched-on actions, or **Skip** to keep the current result.

**Show this after every job:** controls the future Final step prompt, not the video pipeline itself.
**Per-file action switches:** enable only named actions; disabled actions are not performed.
**Keep original tracks / metadata options:** depend on container/codec support.
**Sleep when done:** a system action, not an image enhancement. Cancel the countdown to keep the PC awake.

Re-encoding is another quality loss unless a lossless path is used. A small target is not guaranteed to fit without visible artifacts. Inspect the test, then check actual playback and file size.

<!-- topic:tools|Tools|Other tools and AI Photos||photos actor models cleanup notification update local -->
# Other tools and AI Photos
**AI Photos:** local photo enhancement/colorization tools. Choose source/output, inspect preview and only then save. Optional models require their own downloads/licenses. Generated detail and colors are estimates.
**Actor library:** local named face reference data; recognition can be wrong. Store only authorized references and avoid publishing the library.
**Models & blending / model scout:** manage optional checkpoints and recommendations. A discovered model is not automatically licensed for every use.
**Update / repair installation:** network operations to obtain program files/dependencies. Save local backups first.
**PC tuning:** chooses resource estimates; does not promise constant throughput or alter Windows pagefile automatically.
**Clear temporary files:** use while no task needs those files. Do not manually delete active intermediate blocks.
**Local reports:** diagnostics for errors; review contents before manually posting.
**Program publishing tools:** user-directed release/page operations, separate from processing. No automatic learned-data upload is present.

A photo preview is not a video tracking test. Keep private photos, actor references and learning backups outside public repositories.

<!-- topic:brain|Tools|Local learning and backups||brain restore save shared tab memory community removed -->
# Local learning and backups
The **Learning brain** keeps local performance estimates, your choices, color guidance and film/task history. **Save** creates a local brain backup; **Load** restores a selected verified backup. Close other copies and stop jobs before restoring.

Local cross-tab learning synchronization and backup merging are preserved. They are file-based, not an internet community.

**All-in-One's GitHub learning sharing has been removed:** no sharing page, opt-in/out switch, startup consent prompt, automatic upload hook or generated GitHub combine-learning workflow remains. Old sharing permissions do not reactivate it. Existing local data is not deleted.

Optional Commons image learning in the embedded colorizer is separate inbound learning: explicitly enable it, pause/resume or disable it in the colorizer. It downloads eligible source thumbnails, records attribution and keeps compact local statistics. It does not send your video or local learning to GitHub.

Model downloads, update checks and explicit program publishing can still access the internet. Disabling colorizer internet permissions is not a global firewall for every host tool or other Windows app.

<!-- topic:files|Tools|Outputs, resume and private files||saved files folder subtitles metadata license logs backup -->
# Outputs, resume and private files
Choose output before processing and keep originals separate. Auto size chooses a recommended target, not an exact size. Codec/container and subtitle compatibility depend on the source and player.

3D resume blocks and All-in-One stage checkpoints are reused only when source/settings/output identities match. Changing a model or a key setting invalidates old work. This is not universal resume support: the standalone colorizer restarts interrupted jobs.

Logs, reports, learning, actor data and temporary files can contain filenames and machine details. They are local but not automatically anonymous. Review/redact a report before posting it in Issues or Discussions. Do not upload user media or credentials.

Back up learning separately from program updates. Installer ZIPs do not contain your videos, personal settings, learned data or the large optional model weights. Uninstall may retain external data; consult the uninstall prompt rather than assuming everything personal is deleted.

<!-- topic:memory|Problems & fixes|Slow work, memory and failed jobs||cpu gpu vram cancellation stop troubleshooting crash -->
# Slow work, memory and failed jobs
**Slow job:** neural inference, model reloads, separation and final encoding may dominate. Compare smaller models, output size and Fast/Turbo modes. Performance depends on footage and hardware.
**Out of memory:** close demanding apps, reduce batch/depth resolution, choose a smaller model and restart. Keep temporary disk space available. The app respects a CPU budget of at most 12 threads.
**Missing model/filter:** finish the named setup/download and check its license. Unsupported codecs/filters cannot be made available by turning a switch ON.
**Incorrect color/depth:** review masks/scenes, choose another model and reduce strength. No automatic mode guarantees accurate colors or geometry.
**Sound out of sync:** compare source timestamps, finished muxing diagnostics and another player; do not assume video-only preview proves audio correctness.
**Stop / Cancel:** wait for cooperative cleanup. Do not kill every Python process on the PC; other tasks may be running.
**Errors tab / local report:** open the local report, inspect it, and redact before manually sharing. No learned-data upload is performed.

Processing and final checking can have different progress indicators. Keep the program open until it confirms the saved output; watch for stage errors rather than treating 100% frames as success.

<!-- topic:repositories|Full reference|Public repositories, downloads and comments||github repository public feedback suggestions work progress -->
# Public repositories, downloads and comments
Both programs are **works in progress**, **free to use** and **not to be sold**.

[All In One Cinema 3D Deluxe - public repository](https://github.com/cnymalenurse/all-in-one-cinema-3d)
[AI Video Colorizer - public repository](https://github.com/cnymalenurse/ai-video-colorizer)

[Download All In One Cinema 3D Deluxe](https://github.com/cnymalenurse/all-in-one-cinema-3d/releases/latest)
[Download AI Video Colorizer](https://github.com/cnymalenurse/ai-video-colorizer/releases/latest)

Choose the named installer ZIP under Assets and follow its README extraction/setup steps. Large runtimes/models download separately. Read the resource-intensive hardware warning; some PCs and GPUs may not run these programs.

[All-in-One comments and suggestions](https://github.com/cnymalenurse/all-in-one-cinema-3d/discussions)
[Colorizer comments and suggestions](https://github.com/cnymalenurse/ai-video-colorizer/discussions)

Suggestions will be considered for possible implementation in later versions, without a guaranteed timetable.
Links open your browser only when clicked. Reading help does not upload media, reports or learned data.
Review/redact anything you choose to post.

<!-- topic:license|Full reference|Credits, assets and terms||free not sold copyright creator ffmpeg models licenses -->
# Credits, assets and terms
**Both programs are free to use and must not be sold.** Created by Michael Curkendall. Retain existing copyright/author notices and **LICENSE.md**. This application restriction does not replace third-party licenses or grant rights to input films.

**Python, Tcl/Tk, CustomTkinter and tkinterdnd2:** language, desktop interface and optional drag/drop.
**FFmpeg / ffprobe / vid.stab:** media IO, filters, encoding, track handling and stabilization; licensing depends on the build/options (LGPL/GPL and dependency licenses).
**PyTorch, NumPy, OpenCV, Pillow, psutil and ONNX Runtime:** inference, arrays, image processing, display and resource monitoring.
**Hugging Face Hub, Transformers, SentencePiece and protobuf:** model acquisition/runtime support.
**DDColor and ReOldify DDColor Artistic:** color checkpoints. **Github AI Colorize** combines Tiny with application temporal processing; not an independent newly trained model.
**OpenCV Zoo YuNet / optional SFace:** face detection/recognition; retain bundled model notices.
**Real-ESRGAN / GFPGAN:** optional restoration, upscaling and face-detail estimates; Xintao Wang and collaborators.
**Depth Anything / Video Depth Anything and supported depth model families:** optional depth estimation; each checkpoint's model card/license applies. Some variants impose noncommercial conditions.
**LaMa / ViTMatte and supported segmentation components:** optional filling/matting; terms vary. Their mention is not confirmation all weights are installed.
**RIFE:** optional frame interpolation; can estimate wrong in-between motion.
**Demucs / Whisper / Helsinki-NLP OPUS-MT:** optional sound separation, local transcription and translation; retain each project's/model's licenses.
**Google SigLIP:** optional scene classifier; Apache-2.0.
**TensorRT / CUDA / NVIDIA, DirectML / Microsoft and supported device backends:** optional acceleration governed by provider terms.
**Inno Setup / PowerShell:** Windows installation tooling.
**Claude AI and GitHub Copilot:** development assistance, not online runtime inference engines.
**Wikimedia Commons creators:** optional inbound learning sources; attribution is recorded with local learned statistics.

New control screenshots use synthetic demonstration settings/media and contain no user's film or learning. Existing program art, icons, sounds and historical help illustrations retain their original notices; unknown asset provenance must not be presented as a verified unrestricted license.

Read **video_colorizer\\HELP.md** for the shared colorizer's fuller component credits and individual control instructions. Upstream project links/licenses are in the bundled third-party notices and dependency/model documentation. No quality, historical-color accuracy, medical comfort or universal player-compatibility guarantee is made.
