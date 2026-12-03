import subprocess
import sys
import time
from pathlib import Path

from .config import DEFAULT_SEGMENTATION_METHOD, DEFAULT_SIZE
from .utils import _get_parent_dir

COMMANDS = [
    # Phase 1: clean background + ghost image
    "--phase 1 --step-frames 1 --size 1920 1080 --video group_1_phase1_static_indoor.mp4",
    "--phase 1 --step-frames 1 --size 1920 1080 --video group_1_phase1_static_outdoor.mp4",
    "--phase 1 --step-frames 1 --size 1920 1080 --video group_2_phase1_static_indoor.mp4",
    "--phase 1 --step-frames 1 --size 1920 1080 --video group_2_phase1_static_outdoor.mp4",
    # Phase 2: panorama
    "--phase 2 --step-frames 1 --size 1920 1080 --video group_1_phase2_pan_indoor.mp4",
    "--phase 2 --step-frames 1 --size 1920 1080 --video group_1_phase2_pan_outdoor.mp4",
    "--phase 2 --step-frames 1 --size 1920 1080 --video group_2_phase2_pan_indoor.mp4",
    "--phase 2 --step-frames 1 --size 1920 1080 --video group_2_phase2_pan_outdoor.mp4",
    # Phase 3: clean panorama, then ghost panorama
    "--phase 3 --step-frames 1 --size 1920 1080 --video group_1_phase3_pan_dynamic_indoor.mp4",
    "--phase 3 --step-frames 1 --size 1920 1080 --video group_1_phase3_pan_dynamic_indoor.mp4 --ghostify",
    "--phase 3 --step-frames 1 --size 1920 1080 --video group_1_phase3_pan_dynamic_outdoor.mp4",
    "--phase 3 --step-frames 1 --size 1920 1080 --video group_1_phase3_pan_dynamic_outdoor.mp4 --ghostify",
    "--phase 3 --step-frames 1 --size 1920 1080 --video group_2_phase3_pan_dynamic_indoor.mp4",
    "--phase 3 --step-frames 1 --size 1920 1080 --video group_2_phase3_pan_dynamic_indoor.mp4 --ghostify",
    "--phase 3 --step-frames 1 --size 1920 1080 --video group_2_phase3_pan_dynamic_outdoor.mp4",
    "--phase 3 --step-frames 1 --size 1920 1080 --video group_2_phase3_pan_dynamic_outdoor.mp4 --ghostify",
]


def parse(args):
    """'--phase 1 --size 1920 1080 --ghostify' -> {'phase': ['1'], 'size': ['960', '540'], 'ghostify': []}"""
    opts, key = {}, None
    for token in args.split():
        if token.startswith("--"):
            key = token[2:]
            opts[key] = []
        else:
            opts[key].append(token)
    return opts


def output_name(args, ghosts):
    """e.g. group1_indoor_phase3_ghosts_DIFF_step5_960x540.png"""
    opts = parse(args)
    video = Path(opts["video"][0]).stem  # group_1_phase3_pan_dynamic_indoor
    group = video.split("_")[1]  # 1
    scene = video.split("_")[-1]  # indoor / outdoor
    phase = opts["phase"][0]

    parts = [f"group{group}", scene, f"phase{phase}", "ghosts" if ghosts else "noghosts"]
    if phase != "2":  # phase 2 has no segmentation
        parts.append(opts.get("segmentation", [DEFAULT_SEGMENTATION_METHOD])[0])
    parts.append(f"step{opts.get('step-frames', ['10'])[0]}")  # 10 = default of main.py
    parts.append("x".join(opts.get("size", map(str, DEFAULT_SIZE))))
    return "_".join(parts) + ".png"


def main():
    root = _get_parent_dir()
    outputs = root / "outputs"
    failed = []

    for i, args in enumerate(COMMANDS, start=1):
        command = f"uv run main {args}"
        print(f"\n[{i}/{len(COMMANDS)}] {command}", flush=True)
        start = time.time()

        # same as "uv run main <args>", in a fresh process so memory is freed between runs
        result = subprocess.run(
            [sys.executable, "-c", "from src.main import main; main()", *args.split()],
            cwd=root,
        )
        if result.returncode != 0:
            failed.append(command)
            continue

        # rename the images written during this run
        new = [p for p in outputs.glob("*.png") if p.stat().st_mtime >= start]
        for p in new:
            # phase 1 writes background_* and ghost_*, phase 3 ghosts only with --ghostify
            ghosts = p.stem.startswith("ghost_") or "--ghostify" in args
            p.replace(outputs / output_name(args, ghosts))

    print(f"\nDone: {len(COMMANDS) - len(failed)}/{len(COMMANDS)} commands succeeded.")
    for command in failed:
        print(f"FAILED: {command}")