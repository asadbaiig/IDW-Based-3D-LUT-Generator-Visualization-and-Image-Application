"""
Builds a 3D colour lookup table (LUT) from a few colour pairs.

Each pair says "this colour should become that one". Every other colour is worked out with
inverse distance weighting (IDW): it moves by a weighted average of the pairs' moves, and
the closer a pair is, the more it counts.

    python lut.py looks/autumn.csv                             saves autumn.cube
    python lut.py looks/autumn.csv --photo images/skardu.jpg   and recolours a photo with it
"""

import argparse
from pathlib import Path

import cv2
import numpy as np


# Building the table. Colours are red, green and blue from 0 to 1.

def read_pairs(path):
    """Read a CSV file with one pair a row: red, green, blue before, then after, from 0 to 255."""
    rows = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2) / 255
    return rows[:, :3], rows[:, 3:]


def idw(points, source, target, power=2.0):
    """Move each point by the weighted average of the pairs' moves. A pair weighs 1 / distance ** power."""
    moves = np.zeros_like(points)
    total = np.zeros((len(points), 1))
    for colour, move in zip(source, target - source):  # one pair at a time, so it needs little memory
        distance = np.linalg.norm(points - colour, axis=1, keepdims=True)
        weight = 1 / np.maximum(distance, 1e-6) ** power  # never divides by zero on an exact match
        moves += weight * move
        total += weight
    return points + moves / total


def build_lut(source, target, size=33, power=2.0):
    """The table: `size` steps of red, green and blue. lut[r, g, b] is what that colour becomes."""
    steps = np.linspace(0, 1, size)
    grid = np.stack(np.meshgrid(steps, steps, steps, indexing="ij"), axis=-1)
    colours = idw(grid.reshape(-1, 3), source, target, power)
    return np.clip(colours, 0, 1).reshape(grid.shape)


# Saving and loading .cube files, which video editors such as Premiere Pro and DaVinci Resolve use.

def save_cube(path, lut, title="LUT"):
    header = f'TITLE "{title}"\nLUT_3D_SIZE {len(lut)}\nDOMAIN_MIN 0.0 0.0 0.0\nDOMAIN_MAX 1.0 1.0 1.0'
    rows = lut.transpose(2, 1, 0, 3).reshape(-1, 3)  # in a .cube file red changes fastest, then green, then blue
    np.savetxt(path, rows, fmt="%.6f", header=header, comments="")


def load_cube(path):
    size, rows = 0, []
    for line in Path(path).read_text().splitlines():
        words = line.split()
        if not words or words[0].startswith("#"):
            continue
        if words[0] == "LUT_3D_SIZE":
            size = int(words[1])
        elif not words[0][0].isalpha():
            rows.append([float(word) for word in words])
    if not size or len(rows) != size ** 3:
        raise ValueError(f"{path} is not a complete 3D .cube file")
    return np.array(rows).reshape(size, size, size, 3).transpose(2, 1, 0, 3)


def load_look(path, size=33, power=2.0):
    """A table from either kind of file: a CSV of colour pairs, or a finished .cube file."""
    if Path(path).suffix.lower() == ".cube":
        return load_cube(path)
    return build_lut(*read_pairs(path), size, power)


# Using the table.

def apply_lut(colours, lut):
    """Look up colours of any shape. Most fall between the table's steps, so blend the 8 entries around each one."""
    position = np.clip(colours, 0, 1) * (len(lut) - 1)
    below = np.minimum(position.astype(int), len(lut) - 2)
    part = position - below  # how far past the lower entry, from 0 to 1
    result = 0
    for corner in np.ndindex(2, 2, 2):
        weight = np.where(corner, part, 1 - part).prod(axis=-1, keepdims=True)
        r, g, b = np.moveaxis(below + corner, -1, 0)
        result = result + weight * lut[r, g, b]
    return np.clip(result, 0, 1)


def full_table(lut):
    """
    Work out all 16.7 million 8-bit colours in advance, so that recolouring needs one lookup a pixel.
    Each answer is stored as a single number holding blue, green and red, the order OpenCV uses.
    """
    position = np.linspace(0, len(lut) - 1, 256)
    below = np.minimum(position.astype(int), len(lut) - 2)
    share = np.zeros((256, len(lut)))  # how much each step of the table counts towards each 8-bit value
    share[np.arange(256), below] = 1 - (position - below)
    share[np.arange(256), below + 1] = position - below
    table = np.empty((256, 256, 256), np.uint32)
    for red in range(256):
        plane = np.tensordot(share[red], lut, 1)  # blend along red,
        plane = np.tensordot(share, plane, 1)     # then green,
        plane = share @ plane                     # then blue
        r, g, b = np.moveaxis(np.rint(np.clip(plane, 0, 1) * 255).astype(np.uint32), -1, 0)
        table[red] = b | g << 8 | r << 16
    return table.reshape(-1)


def recolour(image, table):
    """Recolour an 8-bit OpenCV image. A pixel's three bytes, read as one number, are its place in the table."""
    place = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA).view(np.uint32)[..., 0] & 0xFFFFFF
    result = table[place].view(np.uint8).reshape(*image.shape[:2], 4)
    return cv2.cvtColor(result, cv2.COLOR_BGRA2BGR)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("look", help="a CSV file of colour pairs, or a .cube file")
    parser.add_argument("--photo", help="a photo to recolour")
    parser.add_argument("--size", type=int, default=33, help="steps along each side of the table (default 33)")
    parser.add_argument("--power", type=float, default=2.0, help="higher makes each pair's effect more local (default 2)")
    args = parser.parse_args()

    name = Path(args.look).stem
    lut = load_look(args.look, args.size, args.power)
    if not args.look.lower().endswith(".cube"):
        save_cube(f"{name}.cube", lut, name)
        print(f"Saved {name}.cube")
    if args.photo:
        image = cv2.imread(args.photo)
        if image is None:
            raise SystemExit(f"Could not open {args.photo}")
        result = f"{Path(args.photo).stem}-{name}.jpg"
        cv2.imwrite(result, recolour(image, full_table(lut)), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"Saved {result}")


if __name__ == "__main__":
    main()
