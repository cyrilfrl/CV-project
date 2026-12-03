import argparse
import logging

from .IO.video import load_vid
from .phases import phase1, phase2, phase3
from .fourier_method.phases import phase2_3

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from .config import (
    DEFAULT_HEADLESS,
    DEFAULT_OUTPUT_NAME,
    DEFAULT_SEGMENTATION_METHOD,
    DEFAULT_PANO_METHOD,
    DEFAULT_SIZE,
    DEFAULT_VIDEO_NAME,
)

from .utils import resize_frames


def main():
    # parse command line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, default=DEFAULT_VIDEO_NAME)
    parser.add_argument(
        "--max-frames", type=int, default=0, help="0 reads the whole video"
    )
    parser.add_argument("--step-frames", type=int, default=10)
    parser.add_argument("--segmentation", type=str, default=DEFAULT_SEGMENTATION_METHOD)
    parser.add_argument(
        "--pano-method",
        type=str,
        default=DEFAULT_PANO_METHOD,
        choices=["SIRAN", "FOUR"],
    )
    parser.add_argument("--size", type=int, nargs=2, default=DEFAULT_SIZE)
    parser.add_argument("--headless", type=bool, default=DEFAULT_HEADLESS)
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT_NAME)
    parser.add_argument("--phase", type=int, required=True, choices=[1, 2, 3])
    parser.add_argument("--ghostify", action="store_true")
    parser.add_argument("--tracking-scale", type=int, default=1)
    args = parser.parse_args()

    # load video frames
    frames = load_vid(
        args.video, max_frames=args.max_frames or None, step=args.step_frames
    )
    logger.info(f"Number of frames loaded: {len(frames)}")
    frames = resize_frames(frames, size=args.size)
    logger.info(f"Frames resized to: {args.size}")

    # execute the selected phase
    if args.phase == 1:
        phase1(frames, args.segmentation, args.headless, args.output)
    if args.phase == 2:
        if args.pano_method == "SIRAN":
            phase2(frames)
        else:
            phase2_3(frames, False)
    if args.phase == 3:
        if args.pano_method == "SIRAN":
            phase3(frames, args.segmentation, ghostify=args.ghostify)
        else:
            phase2_3(frames, True)
