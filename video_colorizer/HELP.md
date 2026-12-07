# AI Video Colorizer - User Guide

Free to use. Not to be sold. Created by Michael Curkendall.
Use Help me or F1 to read this guide locally. Search a task or the name printed beside a control.

<!-- topic:start|Start here|Start your first video||first beginner workflow operation -->
# Start your first video
AI Video Colorizer predicts plausible colors for black-and-white video. It preserves shading while applying your chosen look, optional object corrections and motion-checked color cleanup. It does not recover the original colors or replace a professional restoration.

1. Extract the installer ZIP into its own folder and run **setup.bat**. Let dependency and model installation finish.
2. Open **AI Video Colorizer**. Choose **Add video**, then **Save video as**.
3. Press **Start: choose settings**. The program scans the video and prepares the gallery.
4. Compare the available looks. Select a tile, adjust its colors, and try a short video preview.
5. Start the full video when satisfied. Approving an enlarged preview can start the full job immediately; do not approve until you are ready.
6. Wait for saving and verification to finish. Open the completed file, not a temporary preview.

The output is named **<original title> colorized.ext**. If that name exists, a number is added. Keep the original so you can try another treatment.

![Main controls: choose input and output, then open the preview gallery. Screenshot uses demonstration settings.](color_main.png)

<!-- topic:order|Start here|Processing order||pipeline process stages operations -->
# Processing order
1. Read the source and inspect available media information.
2. Detect scene boundaries and create representative preview frames.
3. Predict colors with each available checkpoint for the gallery; derive five looks per option.
4. Apply the selected look and any reviewed scene treatments.
5. For a full job, optionally sample noise for **Automatic color finishing**.
6. Colorize frames: neural prediction, color adjustments and any bounded object guidance, with inline motion-checked cleanup and conservative small-gap filling.
7. Encode scene chunks, join them, and attempt to preserve supported source tracks.
8. Verify the output and show completion information; clean up tracked temporary work.

There is no separate automatic post-colorization repair scan. Processing, saving and verification are different stages. A progress bar at 100% for frames does not mean the final file is ready.

<!-- topic:models|Color controls|Choose an engine and look||ddcolor tiny large artistic github model styles -->
# Choose an engine and look
**DDColor Tiny:** the lightweight checkpoint; a useful first comparison.
**DDColor Large:** a larger checkpoint with different color predictions; slower and more demanding.
**DDColor Artistic:** the ReOldify DDColor Artistic checkpoint; often a stronger-looking treatment.
**Github AI Colorize:** DDColor Tiny plus custom motion-checked consistency and conservative filling of small neutral gaps. It is not a newly trained neural model.

Five preview looks are offered per available option, up to 20 in total. A missing or invalid checkpoint is not replaced by a heuristic. Install the checkpoint through setup before using it.

Still previews for Github AI Colorize use Tiny's image. Its extra consistency work appears in moving video. Gallery order measures still-preview preparation, not full-video speed. No engine is best for every film; compare skin, fabric, walls and motion in a short preview.

<!-- topic:controls|Color controls|Every color slider||saturation brightness mask blend variation red orange palette manual -->
# Every color slider
To keep your preview adjustments for the full job, leave **Automatic color finishing for full videos** OFF. Scene treatments can still override the baseline for their ranges.

**Color saturation:** global color strength. Zero removes chroma. The displayed scale maps 0-100 to a gain of 0-2; 45 is 0.9x, 50 is 1.0x, and about 93 is 1.85x. Increasing it does not make colors more historically accurate. Watch for orange faces, colored shadows and flat-looking highlights.

**Variation saturation:** how strongly the selected look's chroma grade is applied. It is separate from global saturation; changing both compounds the effect. Begin near the default 60 and change one control at a time.

**Brightness:** deliberately darkens or lightens the result. Unlike chroma controls, this changes brightness. The usual starting value is 10; inspect highlights and shadows before raising it.

**Reduce red-orange cast:** selectively softens warm colors. Zero disables that adjustment; 40 is the default. It is not a skin detector and also affects genuinely red or orange clothes, wood and lamps.

**Object category / Edit palette color:** choose a plausible target for a category such as stone, damp surfaces, wood, skin or clothing. Editing a palette does not guarantee that every object is correctly detected.

**Mask blend:** mixes guided category color into its mask. A lower value is gentler; a higher value pushes toward the target. It is not a whole-frame saturation control.

Adjustments are shown in gallery thumbnails and the enlarged preview. Try representative light, dark and moving sections before committing to the full film.

![The real gallery controls: global saturation, category palette, mask blend, variation strength, brightness and warm-cast reduction.](color_controls.png)

<!-- topic:automatic|Switches|Automatic color finishing||auto full videos off manual noise grain -->
# Automatic color finishing for full videos
**OFF (default):** use your manual color-finishing values.

**ON:** before a full-video job, read up to six short sections locally. Estimate grain/noise from relatively still pixels. Use chroma gain **0.9** when the median estimate is above the noise threshold, or **1.0** otherwise. Set red-orange reduction to **40%**.

The engine, look and brightness remain selected. Reviewed scene settings take priority. Manual values are restored after the job, including failure or cancellation. If motion makes every estimate unreliable, the program reports that and retains manual finishing; an unreadable source is an error, not a recommendation.

This is a cautious two-control recommendation, not grain removal or a higher-quality mode. Still and short previews do not include it. For a result that matches your chosen preview, leave it OFF.

**All-in-One difference:** this exact switch belongs to the standalone program. The embedded colorizer's host uses its own per-tab Automatic settings control.

<!-- topic:switches|Switches|Speed and dark-scene switches||on off speed optimized shadows assist -->
# Speed and dark-scene switches
**Speed optimized ON:** use Fast processing quality for the next job. It may reduce denoising quality; it does not change the engine into a different neural model.
**Speed optimized OFF:** use your selected processing quality. Check the quality choice before starting. This program starts with speed optimization ON on launch.

**Dark-scene assist ON:** temporarily brighten dark frames for neural color prediction, then restore the source luminance before your deliberate brightness adjustment.
**Dark-scene assist OFF:** predict from the unlifted input. Some dark scenes may look better this way.

The assist is ON by default, but a saved manual choice is retained. Darkness alone does not mean a scene is at night. The gallery's **Dark-scene assist (rebuild previews)** controls the same feature and rebuilds affected previews.

**Preview a dark scene:** inspect a dark sampled frame; it does not automatically apply night/evening treatment to the entire video.

<!-- topic:guide|Manual corrections|Guide one object's color||outline rectangle eyedropper reveal fabric stripes scene mask -->
# Guide one object's color
1. In the gallery choose **Guide an object color in a scene**.
2. Pick the scene and identify the area that needs correction.
3. Use the dialog's selection method: a rectangle for a simple region, an outline for a closer boundary, or the color picker to sample a target color.
4. Choose the category and target color. Keep the selection inside the object; avoid including another person's clothes or the background.
5. Set the blend strength. Inspect shading and the edges, then save the correction.
6. Try a moving preview to see whether tracking stays with the object.

**Reveal dark fabric:** slightly lifts shadows inside the selected outline. This deliberately changes local brightness and may reveal noise.
**Protect bright stripes and numbers:** reduces recoloring of bright details inside the outline.
**Clear guided corrections:** removes the current guided corrections; it does not reset every global color slider.

Tracking is scene-bounded and can lose objects during turns, occlusion or similar-looking motion. A palette is a plausible estimate, not object recognition proof. Correct or clear a mask that spills into another object.

<!-- topic:scenes|Manual corrections|Review scene treatments||night evening detection classifier siglip per scene time -->
# Review scene treatments
**Review scene treatments** opens the ranges for the current video. Check start/end times and choose a checkpoint, look, saturation and warm-cast reduction for each treatment. Times can be seconds or whole-video timestamps such as **00:26:21**.

**Install / run automatic scene detection** optionally installs the verified SigLIP classifier, then proposes evening/night treatments locally. It needs approximately 775 MiB of model storage and the checkpoints required by proposed looks. Without it, semantic evening/night detection is unavailable.

The default evening treatment uses Artistic, Natural, chroma 1.0 and red-orange reduction 40; night uses Large, Natural, chroma 1.35 and reduction 80, with dark assist. Classification can confuse dim rooms, evening and night. Review the result.

Treatments apply to the scanned video, not arbitrary later files. They override baseline color settings in their ranges. Mixed-checkpoint work runs serially and can spend substantial time reloading models. Detected cuts can be missed; scene memory is not a guarantee of stable or correct color.

<!-- topic:preview|Preview and output|Preview without starting the full video||short test enlarged compare approval live -->
# Preview safely
Use a short video preview before full processing, particularly for Github AI Colorize, object tracking and flicker. A still cannot show temporal errors.

Changing sliders in an enlarged preview updates the engine's current values. Selecting and approving that preview can close the preview and gallery and begin the full job. Close it without approval if you only want to inspect.

The live window during processing shows sampled processed frames, not every frame or the final encoded quality. Closing the live preview does not stop the job.

A short preview usually covers the beginning of the selected job, not every difficult scene. Inspect dark interiors, faces, movement and cuts in the finished video too.

After processing, **Before / After and Processing Diagnostics** compares matching still frames. Choose **Side by side** or **Before / after wipe**. In wipe mode, drag the divider on the picture or move its slider: the original is on the left and the colorized frame is on the right. Use the separate time slider and **Show frame** to inspect another moment. If either video cannot be read or their frame shapes differ, use side-by-side or the player buttons instead. The wipe is a still-image comparison, not synchronized video playback; it does not change the saved video.

<!-- topic:output|Preview and output|Formats, file size and saving||codec h264 hevc mp4v ffv1 mp4 mkv subtitles vfr -->
# Formats, file size and saving
Choose a supported container and codec in the processing choices.
**H264:** a practical compatibility starting point.
**HEVC:** can use less space at comparable quality, but older players may not support it.
**MP4V:** older MPEG-4 video; compatibility depends on the player.
**FFV1:** lossless video, normally used with MKV or AVI; large files.

File size is an encoding target, not an exact promise. A smaller target can cause blocks and smear detail. Container and codec must be compatible, and the required encoder must be installed.

The program attempts to preserve supported audio, subtitles, chapters and metadata. Reported fallbacks can transcode audio or drop incompatible subtitles. Attachments and timed-data streams are not copied. Variable-frame-rate timestamps and rotation metadata can have limitations; read completion diagnostics.

Do not overwrite the source. Wait for final muxing and verification, then check playback, sound synchronization, subtitle tracks and the output folder.

<!-- topic:network|Privacy and learning|Internet and Commons learning||enable pause disable offline privacy license attribution -->
# Internet and Commons learning
**Allow this app to use the internet:** permits app-initiated network operations. OFF blocks its downloads and Commons requests, not Windows or other apps. ON does not itself enable learning. It is saved and normally starts enabled for compatibility.

**Enable Commons learning:** separate opt-in, initially OFF. It downloads eligible Wikimedia Commons thumbnails, derives compact color statistics and keeps source/license attribution. It does not send your videos to Commons or retrain DDColor.
**Pause / Resume:** temporarily pause or resume an enabled learner.
**Disable:** stop Commons learning until explicitly enabled again.

Downloads are bounded, checked and temporary; pixels are deleted after processing. Source metadata can be wrong. Learning yields during video work. Installed checkpoints can colorize offline.

This inbound Commons feature is not All-in-One's removed GitHub learning sharing. Neither edition sends its learned information to a GitHub page in this release. Updates and optional model downloads are separate network operations.

<!-- topic:backup|Privacy and learning|Save and restore local learning||documents backup folder restore uninstall knowledge -->
# Save and restore local learning
**Open learning folder:** opens the backup location shown in the main window.
**Save learned information backup:** writes **Learned Information File.json**, asking before replacing an existing backup.
**Restore learned information:** verifies and restores that named file, after making an internal safety copy.

Stop video work and close other copies before restoring. Keep a separate copy of a backup you need; saving again updates the fixed-name file.

The backup contains color priors, the local dictionary, statistics and attribution, not videos, neural weights or internet permissions. It does not retrain a neural checkpoint. The displayed Documents location may fall back to local Documents if a redirected folder is unavailable.

Uninstall keeps learned data and downloaded weights outside the application folder, and retains any locally bootstrapped Python/FFmpeg runtime. Your videos are not removed. Deleting the installation folder is not a complete personal-data cleanup.

<!-- topic:problems|Troubleshooting|Fix common problems||slow memory crash cancel stop errors logs installation -->
# Fix common problems
**No model / invalid checkpoint:** finish setup or reinstall the named verified checkpoint. Do not substitute an unknown weight file.
**Wrong or flickering colors:** compare another engine, lower saturation, review scene treatments and tighten guided masks. A wrong initial color can propagate.
**Slow processing:** Tiny, Fast quality and a smaller output are useful comparisons. Inference is often the bottleneck; closing the live preview does not make neural prediction faster by itself.
**Out of memory:** close demanding apps, use a smaller checkpoint/output and restart the job. The application respects a CPU budget of at most 12 threads and does not change Windows' pagefile.
**Pause / Cancel / Exit:** use the labeled processing controls. Cancellation is cooperative; wait for cleanup. Interrupted standalone jobs restart from the beginning, not from saved 3D blocks.
**No sound or subtitles:** read diagnostics, check container support and compare with the source.
**App will not open:** run the launcher/setup from the extracted installation folder. Verify the local environment and read the error shown.

Processing reports are saved locally under **%APPDATA%\\AI Video Colorizer\\logs**. They can contain paths, settings and machine details. Review and redact them before sharing. Do not post credentials or private video frames. Power loss or abrupt native crashes may not produce a complete report.

<!-- topic:repositories|Credits and license|Public repositories, downloads and comments||github repository public download feedback suggestions work progress -->
# Public repositories, downloads and comments
Both programs are **works in progress**, **free to use** and **not to be sold**.

[AI Video Colorizer - public repository](https://github.com/cnymalenurse/ai-video-colorizer)
[All In One Cinema 3D Deluxe - public repository](https://github.com/cnymalenurse/all-in-one-cinema-3d)

[Download AI Video Colorizer](https://github.com/cnymalenurse/ai-video-colorizer/releases/latest)
[Download All In One Cinema 3D Deluxe](https://github.com/cnymalenurse/all-in-one-cinema-3d/releases/latest)

Use the named installer ZIP under Assets, extract the whole ZIP and follow the README. Setup downloads runtimes/models separately; this is not a fully offline installer. Read the repository's resource-intensive hardware warning before installation.

[Colorizer comments and suggestions](https://github.com/cnymalenurse/ai-video-colorizer/discussions)
[All-in-One comments and suggestions](https://github.com/cnymalenurse/all-in-one-cinema-3d/discussions)

Suggestions will be considered for possible implementation in later versions, without a guaranteed timetable.
Links open your browser only when you click them. Reading this help does not upload media, reports or learning.
Review and redact anything you choose to post.

<!-- topic:credits|Credits and license|Credits, assets and terms||free not sold creator copyright licenses attribution -->
# Credits, assets and terms
**Both AI Video Colorizer and All In One Cinema 3D Deluxe are free to use and must not be sold.** Michael Curkendall is the program creator. Keep copyright and authorship notices. Third-party components retain their own licenses; those terms and each model card govern their use. Free download does not mean unrestricted commercial licensing.

**Python / Tkinter:** language and desktop interface; Python Software Foundation and Tcl/Tk contributors.
**PyTorch:** neural inference; PyTorch contributors, BSD-style license.
**DDColor:** Kang and collaborators, ICCV 2023; source and checkpoints used by this runtime, Apache-2.0. See the bundled **third_party\\ddcolor\\LICENSE** and [DDColor project](https://github.com/piddnad/DDColor).
**ReOldify DDColor Artistic:** the separately supplied artistic checkpoint; consult its model source and card.
**OpenCV / YuNet:** video/image processing and face detection. YuNet's bundled model/license are under **third_party\\yunet**. Optional SFace recognition is from OpenCV Zoo; see its model license.
**NumPy / Pillow:** numeric arrays and images; their project licenses apply.
**ONNX Runtime:** optional inference components; Microsoft and contributors, MIT.
**Ultralytics / optional clothing segmentation:** optional object-mask support; code and checkpoint licensing must be checked separately. No extra segmentation weights are silently bundled by this help update.
**Transformers, Hugging Face Hub, SentencePiece, protobuf and psutil:** model support, tokenization, serialization and hardware monitoring; retain their respective notices.
**Google SigLIP:** optional scene classifier, Apache-2.0; not required for baseline colorization.
**FFmpeg / ffprobe:** decoding, encoding, audio/subtitle muxing and verification. Licensing depends on the actual build and enabled codecs (LGPL/GPL).
**Inno Setup / Windows PowerShell:** installer and shortcut tooling. Windows system components belong to Microsoft.
**GitHub Copilot and Claude AI:** development assistance; these assistants are not runtime colorization engines.
**Wikimedia Commons contributors:** optional learning sources; creator, source URL and license attribution are recorded with learned statistics.

New help screenshots show this application's controls with synthetic demonstration media, not a user's film. Icons, logos and notification sounds retain the program's existing authorship/asset notices; do not invent third-party attribution where the original provenance is unknown. Earlier workflow references to UniFab are conceptual references, not included software or endorsement.

Use only media you have permission to process. Predicted colors can be wrong, and output quality is not guaranteed.
