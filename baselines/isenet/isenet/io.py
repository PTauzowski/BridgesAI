"""MVSNet file formats: PFM depth maps, cam.txt cameras, pair.txt view selection."""

import os
import re
import sys

import numpy as np


def read_pfm(filename):
    with open(filename, "rb") as f:
        return parse_pfm(f.read(), filename)


def parse_pfm(raw, name="<bytes>"):
    header, dims, scale, data = raw.split(b"\n", 3)
    header = header.decode("utf-8").rstrip()
    if header not in ("PF", "Pf"):
        raise ValueError(f"{name}: not a PFM file")
    channels = 3 if header == "PF" else 1
    match = re.match(r"^(\d+)\s(\d+)\s*$", dims.decode("utf-8"))
    if not match:
        raise ValueError(f"{name}: malformed PFM header")
    width, height = map(int, match.groups())
    endian = "<" if float(scale) < 0 else ">"
    shape = (height, width, 3) if channels == 3 else (height, width)
    values = np.frombuffer(data, endian + "f", count=int(np.prod(shape)))
    return np.flipud(values.reshape(shape)).astype(np.float32)


def read_depth(path):
    """A ground-truth depth map stored as .pfm, or as the .npz that pack_depths.py writes in its place."""
    path = str(path)
    if path.endswith(".pfm") and not os.path.exists(path):
        return np.load(path[:-4] + ".npz")["depth"]
    return read_pfm(path)


def write_pfm(filename, image):
    image = np.flipud(np.asarray(image, dtype=np.float32))
    color = image.ndim == 3 and image.shape[2] == 3
    with open(filename, "wb") as f:
        f.write(b"PF\n" if color else b"Pf\n")
        f.write(f"{image.shape[1]} {image.shape[0]}\n".encode())
        endian = image.dtype.byteorder
        scale = -1.0 if endian == "<" or (endian == "=" and sys.byteorder == "little") else 1.0
        f.write(f"{scale}\n".encode())
        image.tofile(f)


def read_cam_file(filename):
    """Returns intrinsics (3x3), extrinsics (4x4 world-to-camera), depth_min, depth_interval."""
    with open(filename) as f:
        lines = [line.rstrip() for line in f]
    extrinsics = np.array(" ".join(lines[1:5]).split(), dtype=np.float32).reshape(4, 4)
    intrinsics = np.array(" ".join(lines[7:10]).split(), dtype=np.float32).reshape(3, 3)
    depth = lines[11].split()
    return intrinsics, extrinsics, float(depth[0]), float(depth[1])


def read_pair_file(filename):
    """[(ref_view, [src_view, ...]), ...] in file order."""
    with open(filename) as f:
        num_viewpoint = int(f.readline())
        pairs = []
        for _ in range(num_viewpoint):
            ref_view = int(f.readline().rstrip())
            src_views = [int(x) for x in f.readline().rstrip().split()[1::2]]
            pairs.append((ref_view, src_views))
    return pairs
