# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0
"""Pack nist_assembly --record output into a replay file for the site's ReplayViewer.

usage: python scripts/nist_replay.py OUT.bin --run DIR:WORLD[:LABEL] [--run ...] [--start S] [--end S]

DIR is a `shelf play nist_assembly --record DIR --record-hz 100` folder. Each --run becomes one variant, placed
side by side. Meshes from DIR/scene.glb are decimated for display, poses are kept as int16 time deltas at
--pose-hz and each touching body pair's net contact force and load centre at --contact-hz, averaged over the
recorded steps each kept frame stands for. Needs numpy, trimesh and fast-simplification.

The file is gzip of: u32 header length, the header JSON (the tutorial recording layout, with mesh, pose and
contact arrays given as {"o": byte offset, "n": count, "t": type} into the payload), padding to 4 bytes, payload.
"""

import argparse
import gzip
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import trimesh

TYPES = {"i16": "<i2", "u16": "<u2", "u32": "<u4", "f32": "<f4", "u8": "u1"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    p.add_argument("--run", action="append", required=True, help="DIR:WORLD[:LABEL]")
    p.add_argument("--start", type=float, default=0.0, help="first second kept")
    p.add_argument("--end", type=float, default=None, help="last second kept (default: the longest run's end)")
    p.add_argument("--pose-hz", type=int, default=50)
    p.add_argument("--contact-hz", type=int, default=25)
    p.add_argument("--faces", type=int, default=2400, help="face budget per drawn mesh")
    p.add_argument("--spacing", type=float, default=1.6, help="metres between runs along y")
    args = p.parse_args()

    pack = Pack()
    mesh_cache: dict[bytes, list] = {}
    variants = []
    for spec in args.run:
        folder, world, *label = spec.split(":", 2)
        folder = Path(folder)
        # Runs of one seed draw the same scene; their meshes are stored once.
        key = hashlib.sha256((folder / "scene.glb").read_bytes()).digest()
        if key not in mesh_cache:
            mesh_cache[key] = scene_shapes(folder / "scene.glb", pack, args.faces)
        variants.append(variant(folder, int(world), label[0] if label else None, mesh_cache[key], pack, args))
    header = {"variants": variants, "meshes": pack.meshes, "spacing": [0, args.spacing, 0]}
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * (-(len(blob) + 4) % 4)
    data = struct.pack("<I", len(blob)) + blob + bytes(pack.payload)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(gzip.compress(data, compresslevel=9, mtime=0))
    print(f"{args.out}: {args.out.stat().st_size / 1e6:.2f} MB, {len(pack.meshes)} meshes, {len(variants)} runs")


class Pack:
    """The binary payload and the mesh table that the header points into."""

    def __init__(self):
        self.payload = bytearray()
        self.meshes: list[dict] = []

    def add(self, array: np.ndarray, kind: str) -> dict:
        self.payload += b"\0" * (-len(self.payload) % 4)
        ref = {"o": len(self.payload), "n": int(array.size), "t": kind}
        self.payload += np.ascontiguousarray(array, dtype=TYPES[kind]).tobytes()
        return ref


def scene_shapes(glb: Path, pack: Pack, faces: int) -> list[dict]:
    """One mesh per (body, colour) in body frame, decimated and quantized to int16."""
    scene = trimesh.load(str(glb), force="scene")
    groups: dict[tuple[int, str], list[trimesh.Trimesh]] = {}
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        mesh = scene.geometry[name].copy()
        mesh.apply_transform(transform)
        material = getattr(mesh.visual, "material", None)
        rgba = getattr(material, "baseColorFactor", None)
        color = "#%02x%02x%02x" % tuple(int(c) for c in rgba[:3]) if rgba is not None else "#b8bcc2"
        groups.setdefault((int(node.split("_")[0][1:]), color), []).append(mesh)
    shapes = []
    for (body, color), meshes in sorted(groups.items()):
        mesh = trimesh.util.concatenate(meshes)
        mesh.merge_vertices()
        if len(mesh.faces) > faces:
            mesh = mesh.simplify_quadric_decimation(face_count=faces)
        lo, hi = mesh.vertices.min(0), mesh.vertices.max(0)
        center, q = (lo + hi) / 2, max(float((hi - lo).max()) / 65000, 1e-7)
        verts = np.round((mesh.vertices - center) / q).astype(np.int16)
        index_kind = "u16" if len(verts) < 65536 else "u32"
        pack.meshes.append(
            {
                "v": pack.add(verts.reshape(-1), "i16"),
                "vq": q,
                "vo": [round(float(c), 6) for c in center],
                "i": pack.add(mesh.faces.reshape(-1), index_kind),
            }
        )
        shapes.append(
            {"b": body, "t": 8, "m": len(pack.meshes) - 1, "s": [1, 1, 1], "x": [0, 0, 0, 0, 0, 0, 1], "c": color}
        )
    return shapes


def variant(folder: Path, world: int, label: str | None, shapes: list[dict], pack: Pack, args) -> dict:
    manifest = json.loads((folder / "manifest.json").read_text())
    ((arm, run),) = next(iter(manifest["runs"][str(world)].values())).items()
    fps = run["fps"]
    pos_q, force_q = manifest["pos_q"], manifest["force_q"]
    bodies = len(manifest["bodies"])
    absolute = read_poses(folder / run["file"], bodies, run["frames"])  # [frames, bodies, 7] int
    first = int(round(args.start * fps))
    last = run["frames"] - 1 if args.end is None else min(run["frames"] - 1, int(round(args.end * fps)))
    for hz in (args.pose_hz, args.contact_hz):
        if hz <= 0 or fps % hz:
            raise SystemExit(f"--pose-hz and --contact-hz must divide the recording's {fps} Hz, got {hz}")
    step = fps // args.pose_hz
    kept = absolute[first : last + 1 : step]
    # Holds the final pose one sample longer when the episode ends between samples, so the last event stays on the clock.
    if (last - first) % step:
        kept = np.concatenate((kept, absolute[last : last + 1]))
    deltas = np.diff(kept, axis=0, prepend=0)
    deltas = ((deltas + 32768) % 65536 - 32768).astype(np.int16).transpose(1, 2, 0)
    out = {
        "label": label or f"{manifest['arms'][arm]}, world {world}",
        "fps": args.pose_hz,
        "bodies": bodies,
        "frames": int(len(kept)),
        "names": [b["name"] for b in manifest["bodies"]],
        "poses": {"enc": "dq16", "pos_q": pos_q, "data": pack.add(deltas.reshape(-1), "i16")},
        # The table top the parts drop onto.
        "shapes": [{"b": -1, "t": 1, "s": [0, 0, 0], "x": [0, 0, 0, 0, 0, 0, 1]}, *shapes],
        "metric": [],
        "notes": [n for n in notes(manifest, run, fps, args.start) if n["t"] <= (len(kept) - 1) / args.pose_hz + 1e-9],
    }
    if run.get("contacts"):
        if run.get("contacts_per") != "pair":
            raise SystemExit(f"{folder} records single contacts; record it again for per-pair forces")
        out["contacts"] = contacts(
            folder / run["contacts"],
            run["frames"],
            first,
            last,
            fps // args.contact_hz,
            pos_q,
            force_q,
            pack,
        )
        out["contacts"]["fps"] = args.contact_hz
    return out


def read_poses(path: Path, bodies: int, frames: int) -> np.ndarray:
    d = np.frombuffer(gzip.decompress(path.read_bytes()), "<i2").reshape(bodies, 7, frames).astype(np.int64)
    a = (np.cumsum(d, axis=-1) + 32768) % 65536 - 32768
    return a.transpose(2, 0, 1)


def contacts(path, frames, first, last, step, pos_q, force_q, pack) -> dict:
    """Per kept frame and body pair, the mean net force and load centre over the ``step`` recorded steps around it."""
    raw = gzip.decompress(path.read_bytes())
    counts = np.frombuffer(raw, "<u2", frames)
    total = int(counts.sum())
    off = frames * 2
    pts = np.frombuffer(raw, "<i2", total * 3, off).reshape(-1, 3).astype(np.float64)
    forces = np.frombuffer(raw, "<i2", total * 3, off + total * 6).reshape(-1, 3).astype(np.float64)
    pairs = np.frombuffer(raw, "u1", total * 2, off + total * 12).reshape(-1, 2)
    key = pairs[:, 0].astype(np.int64) * 256 + pairs[:, 1]
    start = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))
    n, p, f, k = [], [], [], []
    for frame in range(first, last + 1, step):
        lo = max(first, frame - (step - 1) // 2)
        hi = min(last, frame - (step - 1) // 2 + step - 1)
        rows = slice(start[lo], start[hi + 1])
        keys, pair = np.unique(key[rows], return_inverse=True)
        load = np.linalg.norm(forces[rows], axis=1)
        weight = np.bincount(pair, load, len(keys))
        net = np.stack([np.bincount(pair, forces[rows, a], len(keys)) for a in range(3)], -1) / (hi - lo + 1)
        centre = np.stack([np.bincount(pair, load * pts[rows, a], len(keys)) for a in range(3)], -1)
        live = np.abs(np.round(net)).max(axis=1) > 0
        n.append(int(live.sum()))
        p.append(np.round(centre[live] / weight[live, None]))
        f.append(np.round(net[live]))
        k.append(np.stack((keys[live] >> 8, keys[live] & 255), -1))
    return {
        "count": pack.add(np.array(n), "u16"),
        "pos_q": pos_q,
        "force_q": force_q,
        "p": pack.add(np.concatenate(p).reshape(-1), "i16"),
        "f": pack.add(np.concatenate(f).reshape(-1), "i16"),
        # Two viewer bodies per entry; the force acts on the first.
        "pair": pack.add(np.concatenate(k).reshape(-1), "u8"),
    }


def notes(manifest, run, fps, start) -> list[dict]:
    """A status line per assembled or lost part, from the episode's events."""
    out, done = [], 0
    for event in run["events"]:
        part = manifest["parts"][event["part"]]["label"]
        if event["kind"] == "assembled":
            done += 1
            text = f"{part} assembled · {done}/{len(manifest['parts'])}"
        else:
            text = f"{part} left the workspace"
        out.append({"t": round(event["f"] / fps - start, 3), "text": text})
    return out


if __name__ == "__main__":
    main()
