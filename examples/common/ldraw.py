# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Read part shapes from an LDraw parts library (https://www.ldraw.org), for drawing only.

``ldraw_parts/`` next to this file holds the files of every part the Technic kit draws, unchanged from the LDraw.org
library: © the LDraw.org contributors, CC BY 4.0 (parts edited before 2023-03-05: CC BY 2.0 and CC BY 4.0); see
``licenses/LDraw-parts-CC-BY-4.0-and-CC-BY-2.0.txt``. To draw other parts, download ``complete.zip`` from
https://library.ldraw.org, unzip it and set ``LDRAWDIR`` to the ``ldraw`` folder it makes.

LDraw units: 1 LDU = 0.4 mm, -y is up, one Technic hole to the next is 20 LDU. :func:`load` returns a part as
triangles in LDU in the part's own frame, wound counter-clockwise seen from outside (BFC), one vertex per corner.
"""

from __future__ import annotations

import os
from functools import cache
from pathlib import Path

import numpy as np

LDU = 0.0004  # [m]
SEARCH = ("parts", "parts/s", "p", "models")  # where a file named in a part is looked for, in order
BUNDLED = Path(__file__).with_name("ldraw_parts")  # the parts the Technic kit draws


def library() -> Path:
    """The LDraw folder ``LDRAWDIR`` names, or, when it is unset, the parts bundled with the examples."""
    root = os.environ.get("LDRAWDIR")
    if not root:
        return BUNDLED
    path = Path(root).expanduser()
    if not (path / "parts").is_dir():
        raise FileNotFoundError(
            f"LDRAWDIR={root} has no 'parts' folder: point it at the 'ldraw' folder of an LDraw library"
        )
    return path


def load(name: str, root: Path) -> tuple[np.ndarray, np.ndarray]:
    """Part ``name`` (e.g. ``"32278.dat"``) as (vertices [LDU] (3 m, 3), triangle indices (m, 3))."""
    tris = _triangles(name.lower().replace("\\", "/"), str(root))
    verts = tris.reshape(-1, 3)
    return verts, np.arange(len(verts), dtype=np.int32).reshape(-1, 3)


def _find(name: str, root: str) -> Path:
    for folder in SEARCH:
        path = Path(root) / folder / name
        if path.is_file():
            return path
    raise FileNotFoundError(f"LDraw file {name!r} is not in {root} (looked in {', '.join(SEARCH)})")


@cache
def _triangles(name: str, root: str) -> np.ndarray:
    """Every triangle of ``name`` with its subfiles expanded, (m, 3 corners, 3) [LDU], counter-clockwise outside."""
    out = []
    ccw = True  # winding of the polygons in this file (BFC CERTIFY CW flips it)
    invert_next = False
    with open(_find(name, root), encoding="utf-8", errors="replace") as f:
        for line in f:
            tok = line.split()
            if not tok:
                continue
            kind = tok[0]
            if kind == "0":
                words = [t.upper() for t in tok[1:]]
                if words[:1] == ["BFC"]:
                    if "CW" in words:
                        ccw = False
                    if "CCW" in words:
                        ccw = True
                    if "INVERTNEXT" in words:
                        invert_next = True
                continue
            if kind == "1" and len(tok) >= 15:
                x, y, z, a, b, c, d, e, g, h, i, j = map(float, tok[2:14])
                m = np.array([[a, b, c], [d, e, g], [h, i, j]])
                sub = _triangles(" ".join(tok[14:]).lower().replace("\\", "/"), root)
                if len(sub):
                    t = sub @ m.T + np.array([x, y, z])
                    if (np.linalg.det(m) < 0) != invert_next:
                        t = t[:, ::-1]
                    out.append(t)
                invert_next = False
                continue
            invert_next = False
            if kind == "3" and len(tok) >= 11:
                p = np.array(tok[2:11], float).reshape(1, 3, 3)
            elif kind == "4" and len(tok) >= 14:
                q = np.array(tok[2:14], float).reshape(4, 3)
                p = np.stack([q[[0, 1, 2]], q[[0, 2, 3]]])
            else:
                continue
            out.append(p if ccw else p[:, ::-1])
    return np.concatenate(out) if out else np.zeros((0, 3, 3))
