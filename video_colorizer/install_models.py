"""Download and verify the three DDColor engines.

Run by setup.bat (running setup is the user's consent to download). Already-verified models are skipped, a failed
download never stops the others, and the app can still install any missing engine later from its own screen.
Usage: python install_models.py [--only tiny,large,artistic,clothing]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hardware import data_dirs  # noqa: E402
from model_bundle import install_model_bundle  # noqa: E402
from engine import VideoColorizer  # noqa: E402
from learning_backup import backup_directory  # noqa: E402
from garment_masks import install_garment_models  # noqa: E402

ENGINES = (
    ("tiny", "DDColor-Tiny", VideoColorizer.DDCOLOR_TINY_MODEL_INDEX),
    ("large", "DDColor-Large", VideoColorizer.DDCOLOR_LARGE_MODEL_INDEX),
    ("artistic", "ReOldify DDColor Artistic", VideoColorizer.REOLDIFY_DDCOLOR_MODEL_INDEX),
)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="")
    args = parser.parse_args(argv)
    wanted = {part.strip() for part in args.only.split(",") if part.strip()}
    if wanted - {"tiny", "large", "artistic", "clothing"}:
        parser.error("--only accepts tiny,large,artistic,clothing")
    _, learned_dir = data_dirs()
    os.makedirs(learned_dir, exist_ok=True)
    colorizer = VideoColorizer(
        learned_dir, None, network_allowed=lambda: True,
        recovery_backup_dir=os.path.join(backup_directory(), "Recovery"))
    installers = []
    for key, name, index in ENGINES:
        if wanted and key not in wanted:
            continue
        runtime = colorizer.neural_runtime_for_model(index)
        if runtime.verify():
            print("{}: already installed and verified.".format(name))
            continue
        installers.append((name, lambda progress, cancel, runtime=runtime: runtime.download(
            progress_cb=progress, cancel_check=cancel)))
    if "clothing" in wanted:
        def clothing_installer(progress, cancel):
            directory = os.path.join(learned_dir, "models", "clothing-matching")
            install_garment_models(directory, lambda: True, progress, cancel, kinds=("clothing",))
            return directory
        installers.append(("Review & Fix color inpainting model", clothing_installer))
    last = {}

    def report(name, index, total, downloaded, size):
        if downloaded is None:
            return
        if size:
            percent = int(downloaded * 100 / size)
            if last.get(name) != percent // 10:
                last[name] = percent // 10
                print("  {} ({}/{}): {}%".format(name, index, total, percent), flush=True)

    results = install_model_bundle(installers, progress_cb=report) if installers else []
    failed = [r for r in results if "error" in r]
    for r in results:
        print("{}: {}".format(r["name"], r.get("path") or "FAILED - " + r["error"]))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
