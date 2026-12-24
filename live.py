"""
Recolours a webcam or a video while it plays. Left of the line is the original, right of it the look.

    python live.py                     your webcam, with every look in the looks folder
    python live.py --video clip.mp4    a video file instead
    python live.py my-look.cube        your own look, as a CSV or a .cube file

Move the mouse to move the line. Press the space bar for the next look, and Q to stop.
"""

import argparse
import time
from pathlib import Path

import cv2

from lut import full_table, load_look, recolour

WINDOW = "3D LUT, live"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("looks", nargs="*", help="CSV or .cube files (default: everything in the looks folder)")
    parser.add_argument("--video", help="a video file to use instead of the webcam")
    parser.add_argument("--camera", type=int, default=0, help="which webcam, if there is more than one")
    args = parser.parse_args()

    looks = [Path(look) for look in args.looks] or sorted(Path(__file__).with_name("looks").glob("*.csv"))
    source = cv2.VideoCapture(args.video or args.camera)
    if not source.isOpened():
        raise SystemExit(f"Could not open {args.video or 'the webcam'}")

    tables = {}  # each look's full table, worked out the first time it is shown
    chosen, split = 0, 0.5
    width = 1

    def move_line(event, x, y, flags, data):
        nonlocal split
        split = x / width

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.setMouseCallback(WINDOW, move_line)
    while True:
        more, frame = source.read()
        if not more:
            break
        look = looks[chosen]
        if look not in tables:
            tables[look] = full_table(load_look(look))

        width = frame.shape[1]
        line = min(max(round(split * width), 0), width - 1)
        start = time.perf_counter()
        frame[:, line:] = recolour(frame[:, line:], tables[look])
        took = (time.perf_counter() - start) * 1000

        cv2.line(frame, (line, 0), (line, frame.shape[0]), (255, 255, 255), 2)
        cv2.putText(frame, f"{look.stem}, {took:.0f} ms", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow(WINDOW, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            chosen = (chosen + 1) % len(looks)
        if key == ord("q") or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
    source.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
