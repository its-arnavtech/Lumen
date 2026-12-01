#!/usr/bin/env python3
"""Generate the OBJ meshes the scene library uses (scenes/meshes/*.obj).

    python tools/make_meshes.py                 # rewrites scenes/meshes/
    python tools/make_meshes.py --check         # verify the committed files match

The meshes are procedural, so the repository has no licensing questions and the
files regenerate bit for bit: an icosphere, a torus and a trefoil-knot tube,
each about one unit across and counter-clockwise from outside. The icosphere
carries `vn` normals and `v//vn` corners (the importer parses them; shading uses
geometric normals), the others plain `f a b c` faces. NumPy only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "scenes" / "meshes"


def icosphere(subdivisions: int) -> tuple[np.ndarray, np.ndarray]:
    t = (1 + 5 ** 0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    verts = [np.array(p, dtype=np.float64) / np.linalg.norm(p) for p in v]
    faces = [tuple(x) for x in f]
    for _ in range(subdivisions):
        cache: dict[tuple[int, int], int] = {}

        def mid(a: int, b: int) -> int:
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = verts[a] + verts[b]
                verts.append(m / np.linalg.norm(m))
                cache[key] = len(verts) - 1
            return cache[key]

        nxt = []
        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nxt += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = nxt
    return np.array(verts), np.array(faces)


def grid_surface(points: np.ndarray, closed_u: bool = True, closed_v: bool = True) -> np.ndarray:
    """Two triangles per cell of an (nu, nv, 3) point grid, wrapping in both directions."""
    nu, nv, _ = points.shape
    faces = []
    for i in range(nu):
        for j in range(nv):
            a, b = i * nv + j, ((i + 1) % nu) * nv + j
            c, d = ((i + 1) % nu) * nv + (j + 1) % nv, i * nv + (j + 1) % nv
            faces += [(a, b, c), (a, c, d)]
    return np.array(faces)


def torus(nu: int, nv: int, major: float = 0.65, minor: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    u = np.linspace(0, 2 * np.pi, nu, endpoint=False)[:, None]
    v = np.linspace(0, 2 * np.pi, nv, endpoint=False)[None, :]
    x = (major + minor * np.cos(v)) * np.cos(u)
    z = (major + minor * np.cos(v)) * np.sin(u)
    y = minor * np.sin(v) + 0 * u
    pts = np.stack([x + 0 * v, y, z + 0 * v], axis=-1)
    return pts.reshape(-1, 3), grid_surface(pts)


def trefoil(nu: int, nv: int, radius: float = 0.11) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    c = np.stack([np.sin(t) + 2 * np.sin(2 * t), np.cos(t) - 2 * np.cos(2 * t), -np.sin(3 * t)], axis=-1) / 3.3
    d1 = np.stack([np.cos(t) + 4 * np.cos(2 * t), -np.sin(t) + 4 * np.sin(2 * t), -3 * np.cos(3 * t)], axis=-1)
    d2 = np.stack([-np.sin(t) - 8 * np.sin(2 * t), -np.cos(t) + 8 * np.cos(2 * t), 9 * np.sin(3 * t)], axis=-1)
    tan = d1 / np.linalg.norm(d1, axis=-1, keepdims=True)
    binorm = np.cross(d1, d2)
    binorm /= np.linalg.norm(binorm, axis=-1, keepdims=True)
    norm = np.cross(binorm, tan)
    a = np.linspace(0, 2 * np.pi, nv, endpoint=False)
    pts = c[:, None, :] + radius * (np.cos(a)[None, :, None] * norm[:, None, :] + np.sin(a)[None, :, None] * binorm[:, None, :])
    return pts.reshape(-1, 3), grid_surface(pts)


def signed_volume(v: np.ndarray, f: np.ndarray) -> float:
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    n = np.zeros_like(v)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)


def obj_text(name: str, v: np.ndarray, f: np.ndarray, normals: bool = False) -> str:
    """OBJ text; `normals` adds vn lines and v//vn corners (to exercise that syntax; shading ignores them)."""
    if signed_volume(v, f) < 0:  # make every mesh counter-clockwise from outside
        f = f[:, ::-1]
    lines = [f"# {name}: procedural mesh from tools/make_meshes.py ({len(v)} vertices, {len(f)} triangles)"]
    lines += [f"v {x:.5f} {y:.5f} {z:.5f}" for x, y, z in v]
    if normals:
        n = vertex_normals(v, f)
        lines += [f"vn {x:.4f} {y:.4f} {z:.4f}" for x, y, z in n]
        lines += [f"f {a + 1}//{a + 1} {b + 1}//{b + 1} {c + 1}//{c + 1}" for a, b, c in f]
    else:
        lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in f]
    return "\n".join(lines) + "\n"


def meshes() -> dict[str, str]:
    out = {}
    v, f = icosphere(4)
    out["icosphere.obj"] = obj_text("icosphere (subdivision 4)", v, f, normals=True)
    v, f = torus(80, 40)
    out["torus.obj"] = obj_text("torus 80x40", v, f)
    v, f = trefoil(192, 16)
    out["trefoil.obj"] = obj_text("trefoil knot tube 192x16", v, f)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="compare against the committed files instead of writing")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    bad = 0
    for name, text in meshes().items():
        path = OUT / name
        if args.check:
            same = path.exists() and path.read_text() == text
            print(f"{'ok  ' if same else 'DIFF'} {path.relative_to(REPO)}")
            bad += 0 if same else 1
        else:
            path.write_text(text)
            print(f"wrote {path.relative_to(REPO)} ({len(text) // 1024} KiB)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
