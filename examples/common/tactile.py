# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-FileCopyrightText: Copyright (c) 2026 MMintLab
# SPDX-License-Identifier: Apache-2.0 AND MIT
#
# The marker model (HydroFotsSensor.step_hydrosoft_forces, get_marker_shear and get_marker_dilation) is ported from
# HydroShear, https://github.com/MMintLab/hydroshear @ f815b82fdf3451852acd918933020a82cede1f3b,
# Copyright (c) 2026 MMintLab, MIT License (full text in licenses/hydroshear-LICENSE.txt). The image follows Taxim's
# example-based method (Si and Yuan, arXiv 2109.04027). No calibration table is bundled: by default the table is
# computed from three coloured lights, and a GelSight Mini polycalib.npz can be passed in.

"""Batched GelSight-style tactile pads for Steel and other Newton solvers, after HydroShear.

The gel pads are rigid box colliders, so the physics is ordinary rigid contact (with Steel's friction anchors a held
part does not creep) and runs at RL scale. Rigid contact barely penetrates, so each pad is given one linear gel spring:
its surface sits delta = F_n / gel_stiffness outside the box face, F_n being the pad's normal force from the solver's
CONTACT_F observable, and everything below is read against that surface. With compliant contact (real penetration),
pass gel_stiffness=None. After each step the sensor computes, per pad and fully batched on the GPU:

height    HydroShear's indentation height h = max(0, -sdf_object) on a rows x cols grid over the gel surface.
markers   HydroShear's marker field M = M_dilate + M_shear on a GelSight Mini 7 x 9 marker grid, in pixels
          (0.065 mm per pixel):
          M_dilate  every marker is pushed away from indented markers, s_d sum_j h_j (p_i - p_j) exp(-l_d |p_i - p_j|^2)
          M_shear   points sampled on the object surface (0.75 mm Poisson spacing) carry a stick force that follows
                    the object's motion while in contact and is clipped to the friction cone |f_t| <= mu f_n; the
                    markers move with s_s sum_j h_j f_j exp(-l_s |p_i - (x_j + f_j)|^2). Slip history therefore shows.
slip      Normal-force-weighted share of the object's contact points at the friction limit (0 = stuck, 1 = sliding).
features  Per pad (N_FEAT): in contact, area [mm^2], height centroid x, y [mm], normal force [N], tangential force
          x, y [N] (pad frame), twist about the pad normal [N m], mean marker shear x, y [mm], slip fraction.
          Forces and twist come from the solver's CONTACT_F observable.
image     ``render_rgb``: a Taxim-style GelSight Mini RGB image of chosen pads, with the markers drawn on it. The
          shading comes from three coloured lights unless a measured calibration is given (``calib``).

Pads come in pairs: pads 2e and 2e + 1 are the left and right pad of gripper e. Object shapes may be meshes, boxes,
cylinders (axis z) or spheres. Parameters default to HydroShear's ``configs/sensor/hydroshear.yaml``; ``randomize``
draws them per pad from that file's ranges.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import warp as wp

if TYPE_CHECKING:
    import newton

N_FEAT = 11
DATA = Path(__file__).with_name("data") / "gs_mini"
# HydroShear configs/sensor/hydroshear.yaml
HYDROSHEAR = dict(mu=0.5, lambda_d=20000.0, lambda_s=10800.0, dilate_scale=1000 / 0.065, shear_scale=1000 / 0.065)
HYDROSHEAR_RANGES = dict(mu=(0.5, 0.75), lambda_d=(11000.0, 22000.0), lambda_s=(7000.0, 13000.0),
                         dilate_scale=(1000 / 0.065 * 0.8, 1000 / 0.065 * 1.2),
                         shear_scale=(1000 / 0.065 * 0.9, 1000 / 0.065 * 1.1))
PIXMM = 0.065  # GelSight Mini, HydroShear's gs_mini configuration
IMAGE_HW = (320, 240)
NUM_BINS = 120
PIXMM_W = wp.constant(PIXMM)

OBJ_NONE = wp.constant(0)
OBJ_MESH = wp.constant(1)
OBJ_BOX = wp.constant(2)
OBJ_CYLINDER = wp.constant(3)
OBJ_SPHERE = wp.constant(4)


@wp.func
def _shape_pose(body_q: wp.array(dtype=wp.transform), body: int, xf: wp.transform):
    if body < 0:
        return xf
    return wp.transform_multiply(body_q[body], xf)


@wp.kernel
def _pad_poses(body_q: wp.array(dtype=wp.transform), pad_body: wp.array(dtype=int),
               pad_xf: wp.array(dtype=wp.transform), obj_body: wp.array2d(dtype=int),
               obj_xf: wp.array2d(dtype=wp.transform), n_obj: int,
               pose: wp.array(dtype=wp.transform), obj_pose: wp.array2d(dtype=wp.transform),
               force: wp.array(dtype=wp.vec3), twist: wp.array(dtype=float), n_touch: wp.array(dtype=int),
               fn_sum: wp.array(dtype=float), fn_slip: wp.array(dtype=float)):
    p = wp.tid()
    pose[p] = _shape_pose(body_q, pad_body[p], pad_xf[p])
    for k in range(n_obj):
        obj_pose[p, k] = _shape_pose(body_q, obj_body[p, k], obj_xf[p, k])
    force[p] = wp.vec3(0.0)
    twist[p] = 0.0
    n_touch[p] = 0
    fn_sum[p] = 0.0
    fn_slip[p] = 0.0


@wp.kernel
def _pad_contacts(count: wp.array(dtype=int), shape0: wp.array(dtype=int), shape1: wp.array(dtype=int),
                  point0: wp.array(dtype=wp.vec3), point1: wp.array(dtype=wp.vec3),
                  cforce: wp.array(dtype=wp.spatial_vector), shape_body: wp.array(dtype=int),
                  body_q: wp.array(dtype=wp.transform), shape_to_pad: wp.array(dtype=int),
                  pose: wp.array(dtype=wp.transform), face_z: wp.array(dtype=float),
                  force: wp.array(dtype=wp.vec3), twist: wp.array(dtype=float)):
    i = wp.tid()
    if i >= count[0]:
        return
    f = wp.spatial_top(cforce[i])                       # on shape 0 by shape 1, world frame
    for side in range(2):
        s = shape0[i]
        pt = point0[i]
        fp = f
        if side == 1:
            s = shape1[i]
            pt = point1[i]
            fp = -f
        p = shape_to_pad[s]
        if p >= 0:
            b = shape_body[s]
            pw = pt
            if b >= 0:
                pw = wp.transform_point(body_q[b], pt)
            X = pose[p]
            c = wp.transform_point(X, wp.vec3(0.0, 0.0, face_z[p]))
            rl = wp.quat_rotate_inv(wp.transform_get_rotation(X), pw - c)
            fl = wp.quat_rotate_inv(wp.transform_get_rotation(X), fp)
            wp.atomic_add(force, p, fp)
            wp.atomic_add(twist, p, rl[0] * fl[1] - rl[1] * fl[0])


@wp.kernel
def _gel_surface(pose: wp.array(dtype=wp.transform), force: wp.array(dtype=wp.vec3), compliance: float,
                 delta: wp.array(dtype=float)):
    """Gel surface offset delta = F_n / gel_stiffness of each pad (its linear gel spring)."""
    p = wp.tid()
    nrm = wp.quat_rotate(wp.transform_get_rotation(pose[p]), wp.vec3(0.0, 0.0, 1.0))
    delta[p] = wp.max(-wp.dot(force[p], nrm), 0.0) * compliance


@wp.func
def _primitive_sdf(kind: int, size: wp.vec3, x: wp.vec3):
    """Signed distance to a box (half extents), a z-axis cylinder (radius, half height) or a sphere (radius)."""
    if kind == OBJ_BOX:
        q = wp.vec3(wp.abs(x[0]) - size[0], wp.abs(x[1]) - size[1], wp.abs(x[2]) - size[2])
        out = wp.vec3(wp.max(q[0], 0.0), wp.max(q[1], 0.0), wp.max(q[2], 0.0))
        return wp.length(out) + wp.min(wp.max(q[0], wp.max(q[1], q[2])), 0.0)
    if kind == OBJ_CYLINDER:
        a = wp.length(wp.vec2(x[0], x[1])) - size[0]
        b = wp.abs(x[2]) - size[1]
        return wp.length(wp.vec2(wp.max(a, 0.0), wp.max(b, 0.0))) + wp.min(wp.max(a, b), 0.0)
    return wp.length(x) - size[0]


@wp.func
def _object_sdf(xw: wp.vec3, p: int, obj_pose: wp.array2d(dtype=wp.transform), obj_kind: wp.array2d(dtype=int),
                obj_size: wp.array2d(dtype=wp.vec3), obj_mesh: wp.array2d(dtype=wp.uint64), n_obj: int,
                max_dist: float):
    """Signed distance from a world point to the nearest object pad p can touch (1e3 when farther than max_dist)."""
    best = float(1.0e3)
    for k in range(n_obj):
        kind = obj_kind[p, k]
        if kind != OBJ_NONE:
            xl = wp.transform_point(wp.transform_inverse(obj_pose[p, k]), xw)
            d = float(1.0e3)
            if kind == OBJ_MESH:
                m = obj_mesh[p, k]
                q = wp.mesh_query_point_sign_normal(m, xl, max_dist)
                if q.result:
                    d = wp.length(xl - wp.mesh_eval_position(m, q.face, q.u, q.v)) * q.sign
            else:
                d = _primitive_sdf(kind, obj_size[p, k], xl)
                if d > max_dist:
                    d = 1.0e3
            best = wp.min(best, d)
    return best


@wp.kernel
def _height(pose: wp.array(dtype=wp.transform), obj_pose: wp.array2d(dtype=wp.transform),
            obj_kind: wp.array2d(dtype=int), obj_size: wp.array2d(dtype=wp.vec3), obj_mesh: wp.array2d(dtype=wp.uint64),
            n_obj: int, face_z: wp.array(dtype=float), delta: wp.array(dtype=float), x0: float, y0: float, cw: float,
            ch: float, max_dist: float, height: wp.array3d(dtype=float)):
    """Indentation height max(0, -sdf_object) at each cell of the gel surface."""
    p, r, c = wp.tid()
    xw = wp.transform_point(pose[p], wp.vec3(x0 + (float(c) + 0.5) * cw, y0 + (float(r) + 0.5) * ch,
                                             face_z[p] + delta[p]))
    height[p, r, c] = wp.max(-_object_sdf(xw, p, obj_pose, obj_kind, obj_size, obj_mesh, n_obj, max_dist), 0.0)


@wp.kernel
def _marker_height(pose: wp.array(dtype=wp.transform), obj_pose: wp.array2d(dtype=wp.transform),
                   obj_kind: wp.array2d(dtype=int), obj_size: wp.array2d(dtype=wp.vec3),
                   obj_mesh: wp.array2d(dtype=wp.uint64), n_obj: int, face_z: wp.array(dtype=float),
                   delta: wp.array(dtype=float), markers: wp.array(dtype=wp.vec2), max_dist: float,
                   hm: wp.array2d(dtype=float)):
    """HydroShear get_marker_dilation: tactile-point height relu(-sdf_indenter)."""
    p, i = wp.tid()
    m = markers[i]
    xw = wp.transform_point(pose[p], wp.vec3(m[0], m[1], face_z[p] + delta[p]))
    hm[p, i] = wp.max(-_object_sdf(xw, p, obj_pose, obj_kind, obj_size, obj_mesh, n_obj, max_dist), 0.0)


@wp.kernel
def _dilation(markers: wp.array(dtype=wp.vec2), hm: wp.array2d(dtype=float), lambda_d: wp.array(dtype=float),
              dilate_scale: wp.array(dtype=float), m_dilate: wp.array2d(dtype=wp.vec2)):
    """HydroShear get_marker_dilation (dense form): s_d sum_j h_j (p_i - p_j) exp(-lambda_d |p_i - p_j|^2)."""
    p, i = wp.tid()
    pi = markers[i]
    acc = wp.vec2(0.0)
    for j in range(markers.shape[0]):
        h = hm[p, j]
        if h > 0.0:
            d = pi - markers[j]
            acc += h * d * wp.exp(-lambda_d[p] * wp.dot(d, d))
    m_dilate[p, i] = dilate_scale[p] * acc


@wp.kernel
def _stick_forces(pose: wp.array(dtype=wp.transform), obj_pose: wp.array2d(dtype=wp.transform),
                  pad_half: wp.array(dtype=wp.vec3), delta: wp.array(dtype=float), pts: wp.array(dtype=wp.vec3),
                  pt_start: wp.array2d(dtype=int),
                  pt_count: wp.array2d(dtype=int), n_obj: int, mu: wp.array(dtype=float), E: float, K: float,
                  A: float, started: wp.array(dtype=int), fbar: wp.array2d(dtype=wp.vec3),
                  pos: wp.array2d(dtype=wp.vec3), sdf: wp.array2d(dtype=float), touch: wp.array2d(dtype=int),
                  n_touch: wp.array(dtype=int), fn_sum: wp.array(dtype=float), fn_slip: wp.array(dtype=float)):
    """HydroShear step_hydrosoft_forces for every object point of every pad (one thread per point).

    Points are taken in the elastomer frame of HydroShear's convention (reverse_z): the pad frame with z mirrored, so
    the gel lies on +z of its surface and the elastomer SDF is the pad box's own SDF."""
    p, j = wp.tid()
    jj = j
    k = int(-1)
    for kk in range(n_obj):
        if k < 0:
            c = pt_count[p, kk]
            if jj < c:
                k = kk
            else:
                jj -= c
    if k < 0:
        return
    xw = wp.transform_point(obj_pose[p, k], pts[pt_start[p, k] + jj])
    q = wp.transform_point(wp.transform_inverse(pose[p]), xw) - wp.vec3(0.0, 0.0, delta[p])  # gel surface frame
    x = wp.vec3(q[0], q[1], -q[2])
    s = _primitive_sdf(OBJ_BOX, pad_half[p], q)
    prev_s = s
    prev_x = x
    f_prev = wp.vec3(0.0)
    if started[p] != 0:
        prev_s = sdf[p, j]
        prev_x = pos[p, j]
        f_prev = fbar[p, j]
    # displacement coefficient alpha_d; 0/0 (no change in sdf) -> -0.5 (sign(sdf) - 1)
    den = prev_s - s
    alpha = float(0.0)
    if den == 0.0:
        sg = float(0.0)
        if s > 0.0:
            sg = 1.0
        elif s < 0.0:
            sg = -1.0
        alpha = -0.5 * (sg - 1.0)
    else:
        alpha = -(wp.max(-prev_s, 0.0) - wp.max(-s, 0.0)) / den
    d = alpha * (prev_x - x)
    fn = f_prev[2] + E * A * d[2]
    ftx = f_prev[0] + K * A * d[0]
    fty = f_prev[1] + K * A * d[1]
    fn_bar = wp.max(-fn, 0.0)
    nt = wp.sqrt(ftx * ftx + fty * fty)
    lim = mu[p] * fn_bar
    scale = wp.min(lim, nt) / (nt + 1.0e-8)
    fb = wp.vec3(ftx * scale, fty * scale, -fn_bar)
    if not (s < 0.0):
        fb = wp.vec3(0.0)
    fbar[p, j] = fb
    pos[p, j] = x
    sdf[p, j] = s
    if s < 0.0 and fn_bar > 0.0:
        slot = wp.atomic_add(n_touch, p, 1)
        touch[p, slot] = j
        wp.atomic_add(fn_sum, p, fn_bar)
        if nt > lim:
            wp.atomic_add(fn_slip, p, fn_bar)


@wp.kernel
def _mark_started(started: wp.array(dtype=int)):
    started[wp.tid()] = 1


@wp.kernel
def _shear(markers: wp.array(dtype=wp.vec2), face_z: wp.array(dtype=float), touch: wp.array2d(dtype=int),
           n_touch: wp.array(dtype=int), fbar: wp.array2d(dtype=wp.vec3), pos: wp.array2d(dtype=wp.vec3),
           lambda_s: wp.array(dtype=float), shear_scale: wp.array(dtype=float), m_shear: wp.array2d(dtype=wp.vec2)):
    """HydroShear get_marker_shear (dense form) over the points in contact (all others have fbar = 0)."""
    p, i = wp.tid()
    m = markers[i]
    t = wp.vec3(m[0], m[1], -face_z[p])
    acc = wp.vec3(0.0)
    for n in range(n_touch[p]):
        j = touch[p, n]
        f = fbar[p, j]
        a = pos[p, j] + f
        g = wp.exp(-lambda_s[p] * wp.length_sq(t - a))
        acc += f[2] * f * g                      # shear_scale * h * -1 * fbar * g * -1 (reverse_z), h = fbar_n
    m_shear[p, i] = shear_scale[p] * wp.vec2(acc[0], acc[1])


@wp.kernel
def _pad_stats(height: wp.array3d(dtype=float), xc0: float, yc0: float, cw: float, ch: float,
               stats: wp.array2d(dtype=float)):
    """Per pad: [sum h, sum h x, sum h y, contact cell count]."""
    p = wp.tid()
    s = float(0.0)
    sx = float(0.0)
    sy = float(0.0)
    n = float(0.0)
    for r in range(height.shape[1]):
        for c in range(height.shape[2]):
            v = height[p, r, c]
            if v > 0.0:
                s += v
                sx += v * (xc0 + (float(c) + 0.5) * cw)
                sy += v * (yc0 + (float(r) + 0.5) * ch)
                n += 1.0
    stats[p, 0] = s
    stats[p, 1] = sx
    stats[p, 2] = sy
    stats[p, 3] = n


@wp.kernel
def _features(stats: wp.array2d(dtype=float), force: wp.array(dtype=wp.vec3), twist: wp.array(dtype=float),
              pose: wp.array(dtype=wp.transform), m_shear: wp.array2d(dtype=wp.vec2), fn_sum: wp.array(dtype=float),
              fn_slip: wp.array(dtype=float), A: float, feat: wp.array2d(dtype=float)):
    p = wp.tid()
    s = stats[p, 0]
    for j in range(11):
        feat[p, j] = 0.0
    R = wp.transform_get_rotation(pose[p])
    fl = wp.quat_rotate_inv(R, force[p])
    feat[p, 4] = wp.max(-fl[2], 0.0)                    # the object pushes the pad along -n
    feat[p, 5] = fl[0]
    feat[p, 6] = fl[1]
    feat[p, 7] = twist[p]
    if s <= 0.0:
        return
    feat[p, 0] = 1.0
    feat[p, 1] = stats[p, 3] * A * 1.0e6
    feat[p, 2] = stats[p, 1] / s * 1.0e3
    feat[p, 3] = stats[p, 2] / s * 1.0e3
    ex = float(0.0)
    ey = float(0.0)
    nm = m_shear.shape[1]
    for i in range(nm):
        ex += m_shear[p, i][0]
        ey += m_shear[p, i][1]
    feat[p, 8] = ex / float(nm) * PIXMM_W
    feat[p, 9] = ey / float(nm) * PIXMM_W
    if fn_sum[p] > 0.0:
        feat[p, 10] = fn_slip[p] / fn_sum[p]



# --------------------------------------------------------------------------------------------- object point sampling


def _poisson_thin(points, radius, rng):
    """Greedy Poisson-disk thinning (minimum spacing ``radius``) of a dense random surface sample."""
    order = rng.permutation(len(points))
    cell = radius / math.sqrt(3.0)
    grid = {}
    keep = []
    for i in order:
        x = points[i]
        key = tuple(np.floor(x / cell).astype(np.int64))
        ok = True
        for dx in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                for dz in (-2, -1, 0, 1, 2):
                    for j in grid.get((key[0] + dx, key[1] + dy, key[2] + dz), ()):
                        if np.sum((points[j] - x) ** 2) < radius * radius:
                            ok = False
                            break
                    if not ok:
                        break
                if not ok:
                    break
            if not ok:
                break
        if ok:
            grid.setdefault(key, []).append(i)
            keep.append(i)
    return points[np.sort(np.array(keep, np.int64))]


def sample_surface(kind, size=None, vertices=None, indices=None, radius=0.00075, seed=0):
    """Points on an object surface with Poisson spacing ``radius`` (HydroShear samples its indenters at 0.75 mm)."""
    rng = np.random.default_rng(seed)
    if kind == "mesh":
        v, t = np.asarray(vertices, np.float64), np.asarray(indices, np.int64).reshape(-1, 3)
        a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
        area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    elif kind == "box":
        hx, hy, hz = size
        area = np.array([hy * hz, hy * hz, hx * hz, hx * hz, hx * hy, hx * hy]) * 4
    elif kind == "cylinder":
        r, hh = size[0], size[1]
        area = np.array([2 * np.pi * r * 2 * hh, np.pi * r * r, np.pi * r * r])
    else:
        area = np.array([4 * np.pi * size[0] ** 2])
    n = int(math.ceil(area.sum() / (radius * radius) * 6))
    pick = rng.choice(len(area), size=n, p=area / area.sum())
    u, w = rng.random(n), rng.random(n)
    if kind == "mesh":
        flip = u + w > 1
        u[flip], w[flip] = 1 - u[flip], 1 - w[flip]
        x = a[pick] + u[:, None] * (b[pick] - a[pick]) + w[:, None] * (c[pick] - a[pick])
    elif kind == "box":
        h = np.array(size, np.float64)
        x = (np.stack([u, w, rng.random(n)], 1) * 2 - 1) * h
        axis, sign = pick // 2, np.where(pick % 2 == 0, -1.0, 1.0)
        x[np.arange(n), axis] = sign * h[axis]
    elif kind == "cylinder":
        phi = 2 * np.pi * u
        rr = np.where(pick == 0, r, r * np.sqrt(w))
        z = np.where(pick == 0, (2 * w - 1) * hh, np.where(pick == 1, -hh, hh))
        x = np.stack([rr * np.cos(phi), rr * np.sin(phi), z], 1)
    else:
        g = rng.normal(size=(n, 3))
        x = g / np.linalg.norm(g, axis=1, keepdims=True) * size[0]
    return _poisson_thin(x, radius, rng).astype(np.float32)


def marker_grid(width, height, rows=7, cols=9, margin=0.003):
    """Marker positions on the gel face, laid out as HydroShear's generate_tactile_points (pitch = smallest division)."""
    div = (np.array([width, height]) - 2 * margin) / (np.array([cols, rows]) + 1)
    dx = div.min()
    xs = np.linspace(-dx * (cols + 1) / 2, dx * (cols + 1) / 2, cols + 2)[1:-1]
    ys = np.linspace(-dx * (rows + 1) / 2, dx * (rows + 1) / 2, rows + 2)[1:-1]
    xv, yv = np.meshgrid(xs, ys)
    return np.stack([xv, yv], -1).reshape(-1, 2).astype(np.float32)


# ------------------------------------------------------------------------------------------------------------ sensor


class GelPadTactile:
    """All tactile pads of a (multi-world) model, updated together on the GPU.

    Args:
        model: The finalized model.
        pad_shapes: Shape indices of the pad boxes, ordered [L0, R0, L1, R1, ...]; each box's local +z face is the
            gel surface, and the box is the elastomer.
        object_shapes: Per pad, the shapes it can touch; ragged lists are padded.
        width, height: Imaged gel field [m] (centred on the face). rows, cols: height grid.
        marker_rows, marker_cols, marker_margin: HydroShear marker grid (GelSight Mini: 7 x 9).
        point_spacing: Poisson spacing of the object surface points [m].
        gel_stiffness: Linear gel spring per pad [N/m] that places the gel surface (None: the box face itself).
        mu, lambda_d, lambda_s, dilate_scale, shear_scale: HydroShear parameters (``HYDROSHEAR`` by default).
    """

    def __init__(self, model: newton.Model, pad_shapes, object_shapes, *, width=0.0186, height=0.0143, rows=42,
                 cols=32, marker_rows=7, marker_cols=9, marker_margin=0.003, point_spacing=0.00075, max_dist=0.01,
                 gel_stiffness=2.0e4, calib=None, **params):
        import newton  # here, so the kernels and their tests need only Warp

        P = len(pad_shapes)
        if P % 2:
            raise ValueError("pads come in (left, right) pairs per gripper")
        unknown = set(params) - set(HYDROSHEAR)
        if unknown:
            raise TypeError(f"unknown HydroShear parameter(s) {sorted(unknown)}")
        self.params = {**HYDROSHEAR, **params}
        self.model, self.device = model, model.device
        self.P, self.E = P, P // 2
        self.max_dist = max_dist
        self.gel_compliance = 0.0 if gel_stiffness is None else 1.0 / gel_stiffness
        self.rows, self.cols = rows, cols
        self.width, self.height = width, height
        self.cw, self.ch = width / cols, height / rows
        self.A = self.cw * self.ch
        self.x0, self.y0 = -width / 2, -height / 2
        self.markers_np = marker_grid(width, height, marker_rows, marker_cols, marker_margin)

        shape_body = model.shape_body.numpy()
        shape_xf = model.shape_transform.numpy()
        shape_scale = model.shape_scale.numpy()
        shape_type = model.shape_type.numpy()
        self._meshes, samples, table = {}, {}, []
        nk = max(len(o) for o in object_shapes)
        ob = np.full((P, nk), -1, np.int32)
        ox = np.zeros((P, nk, 7), np.float32)
        om = np.zeros((P, nk), np.uint64)
        okind = np.zeros((P, nk), np.int32)
        osize = np.zeros((P, nk, 3), np.float32)
        pstart = np.zeros((P, nk), np.int32)
        pcount = np.zeros((P, nk), np.int32)
        primitive = {int(newton.GeoType.BOX): (2, "box"), int(newton.GeoType.CYLINDER): (3, "cylinder"),
                     int(newton.GeoType.SPHERE): (4, "sphere")}
        offset = 0
        for p, objs in enumerate(object_shapes):
            for k, s in enumerate(objs):
                ob[p, k] = shape_body[s]
                ox[p, k] = shape_xf[s]
                gtype = int(shape_type[s])
                if gtype in primitive:
                    okind[p, k], osize[p, k] = primitive[gtype][0], shape_scale[s][:3]
                    key = (primitive[gtype][1], tuple(np.round(shape_scale[s][:3], 9)))
                elif gtype == int(newton.GeoType.MESH):
                    okind[p, k], om[p, k] = 1, self._mesh_id(s, shape_scale[s])
                    key = ("mesh", id(model.shape_source[s]), tuple(np.round(shape_scale[s][:3], 9)))
                else:
                    raise ValueError(f"shape {s}: object type {gtype} not supported (mesh, box, cylinder, sphere)")
                if key not in samples:
                    if key[0] == "mesh":
                        src = model.shape_source[s]
                        x = sample_surface("mesh", vertices=np.asarray(src.vertices) * shape_scale[s][:3],
                                           indices=src.indices, radius=point_spacing)
                    else:
                        x = sample_surface(key[0], size=shape_scale[s][:3], radius=point_spacing)
                    samples[key] = (offset, len(x))
                    table.append(x)
                    offset += len(x)
                pstart[p, k], pcount[p, k] = samples[key]
        self.n_points = int(pcount.sum(1).max())
        s2p = np.full(model.shape_count, -1, np.int32)
        s2p[list(pad_shapes)] = np.arange(P)
        d = self.device
        self.n_obj = nk
        self.pad_body = wp.array(shape_body[list(pad_shapes)].astype(np.int32), dtype=int, device=d)
        self.pad_xf = wp.array(shape_xf[list(pad_shapes)], dtype=wp.transform, device=d)
        self.face_z = wp.array(np.array([shape_scale[s][2] for s in pad_shapes], np.float32), dtype=float, device=d)
        self.pad_half = wp.array(np.array([shape_scale[s][:3] for s in pad_shapes], np.float32), dtype=wp.vec3,
                                 device=d)
        self.obj_body = wp.array(ob, dtype=int, device=d)
        self.obj_xf = wp.array(ox, dtype=wp.transform, device=d)
        self.obj_mesh = wp.array(om, dtype=wp.uint64, device=d)
        self.obj_kind = wp.array(okind, dtype=int, device=d)
        self.obj_size = wp.array(osize, dtype=wp.vec3, device=d)
        self.points = wp.array(np.concatenate(table), dtype=wp.vec3, device=d)
        self.pt_start = wp.array(pstart, dtype=int, device=d)
        self.pt_count = wp.array(pcount, dtype=int, device=d)
        self.shape_to_pad = wp.array(s2p, dtype=int, device=d)
        self.markers = wp.array(self.markers_np, dtype=wp.vec2, device=d)

        def z(*shape, dt=float):
            return wp.zeros(shape, dtype=dt, device=d)

        M, N = len(self.markers_np), self.n_points
        self.pose = z(P, dt=wp.transform)
        self.obj_pose = z(P, nk, dt=wp.transform)
        self.force, self.twist, self.delta = z(P, dt=wp.vec3), z(P), z(P)
        self.height_map = z(P, rows, cols)
        self.marker_height = z(P, M)
        self.m_dilate, self.m_shear = z(P, M, dt=wp.vec2), z(P, M, dt=wp.vec2)
        self.fbar, self.pos, self.sdf = z(P, N, dt=wp.vec3), z(P, N, dt=wp.vec3), z(P, N)
        self.touch, self.n_touch = z(P, N, dt=int), z(P, dt=int)
        self.fn_sum, self.fn_slip = z(P), z(P)
        self.started = z(P, dt=int)
        self.stats, self.features = z(P, 4), z(P, N_FEAT)
        self._param_arrays = {k: wp.full(P, float(v), dtype=float, device=d) for k, v in self.params.items()}
        self._renderer = None
        self._calib = calib

    # -- parameters

    def set_mu(self, mu_pad):
        """Per-pad gel-object friction coefficient of the stick/slip model, shape (P,)."""
        self._param_arrays["mu"].assign(np.asarray(mu_pad, np.float32))

    def randomize(self, seed, ranges=None):
        """Draw every HydroShear parameter per pad, uniformly in ``ranges`` (HydroShear's ``HYDROSHEAR_RANGES``)."""
        rng = np.random.default_rng(seed)
        for k, (lo, hi) in (ranges or HYDROSHEAR_RANGES).items():
            self._param_arrays[k].assign(rng.uniform(lo, hi, self.P).astype(np.float32))

    def reset(self, pads=None):
        """Forget the stick forces (all pads, or a boolean/int selection) before an episode starts again."""
        started = self.started.numpy()
        started[slice(None) if pads is None else pads] = 0
        self.started.assign(started)

    @property
    def markers_px(self):
        """Rest marker positions per pad [px] and the marker field M = M_dilate + M_shear [px], numpy."""
        return self.markers_np / (PIXMM * 1e-3), self.m_dilate.numpy() + self.m_shear.numpy()

    def _mesh_id(self, s, scale):
        if s not in self._meshes:
            src = self.model.shape_source[s]
            v = np.asarray(src.vertices, np.float32) * np.asarray(scale, np.float32)
            idx = np.asarray(src.indices, np.int32).reshape(-1)
            self._meshes[s] = wp.Mesh(points=wp.array(v, dtype=wp.vec3, device=self.device),
                                      indices=wp.array(idx, dtype=int, device=self.device))
        return self._meshes[s].id

    # -- update

    def update(self, state: newton.State, contacts: newton.Contacts, contact_f: wp.array):
        """One frame, after the solver step. ``contact_f``: the solver's CONTACT_F observable for ``contacts``."""
        P, d, prm = self.P, self.device, self._param_arrays
        obj = [self.obj_pose, self.obj_kind, self.obj_size, self.obj_mesh, self.n_obj, self.face_z]
        M = len(self.markers_np)
        wp.launch(_pad_poses, P, [state.body_q, self.pad_body, self.pad_xf, self.obj_body, self.obj_xf, self.n_obj],
                  [self.pose, self.obj_pose, self.force, self.twist, self.n_touch, self.fn_sum, self.fn_slip],
                  device=d)
        wp.launch(_pad_contacts, contacts.rigid_contact_max,
                  [contacts.rigid_contact_count, contacts.rigid_contact_shape0, contacts.rigid_contact_shape1,
                   contacts.rigid_contact_point0, contacts.rigid_contact_point1, contact_f,
                   self.model.shape_body, state.body_q, self.shape_to_pad, self.pose, self.face_z],
                  [self.force, self.twist], device=d)
        wp.launch(_gel_surface, P, [self.pose, self.force, self.gel_compliance], [self.delta], device=d)
        wp.launch(_height, (P, self.rows, self.cols),
                  [self.pose, *obj, self.delta, self.x0, self.y0, self.cw, self.ch, self.max_dist], [self.height_map], device=d)
        wp.launch(_marker_height, (P, M), [self.pose, *obj, self.delta, self.markers, self.max_dist], [self.marker_height],
                  device=d)
        wp.launch(_dilation, (P, M), [self.markers, self.marker_height, prm["lambda_d"], prm["dilate_scale"]],
                  [self.m_dilate], device=d)
        wp.launch(_stick_forces, (P, self.n_points),
                  [self.pose, self.obj_pose, self.pad_half, self.delta, self.points, self.pt_start, self.pt_count, self.n_obj,
                   prm["mu"], 1.0, 1.0, 1.0, self.started],
                  [self.fbar, self.pos, self.sdf, self.touch, self.n_touch, self.fn_sum, self.fn_slip], device=d)
        wp.launch(_mark_started, P, [self.started], device=d)
        wp.launch(_shear, (P, M), [self.markers, self.face_z, self.touch, self.n_touch, self.fbar, self.pos,
                                   prm["lambda_s"], prm["shear_scale"]], [self.m_shear], device=d)
        wp.launch(_pad_stats, P, [self.height_map, self.x0, self.y0, self.cw, self.ch], [self.stats], device=d)
        wp.launch(_features, P, [self.stats, self.force, self.twist, self.pose, self.m_shear, self.fn_sum,
                                 self.fn_slip, self.A], [self.features], device=d)

    # -- image

    def render_rgb(self, pads, markers=True, marker_gain=1.0):
        """GelSight Mini RGB images (len(pads), 320, 240, 3) uint8 of the chosen pads, Taxim-style, with markers.

        Image rows run along the pad's local x, columns along local y, 0.065 mm per pixel. ``marker_gain`` magnifies
        the marker motion for display (1 = true scale)."""
        if self._renderer is None:
            self._renderer = TaximRenderer(self.device, calib=self._calib)
        pads = np.atleast_1d(np.asarray(pads, np.int32))
        imgs = self._renderer.render(self, pads)
        if markers:
            rest, field = self.markers_px
            for n, p in enumerate(pads):
                draw_markers(imgs[n], rest, field[p], gain=marker_gain)
        return imgs


# --------------------------------------------------------------------------------------------------------- rendering


@wp.kernel
def _pixel_height(sel: wp.array(dtype=int), pose: wp.array(dtype=wp.transform),
                  obj_pose: wp.array2d(dtype=wp.transform), obj_kind: wp.array2d(dtype=int),
                  obj_size: wp.array2d(dtype=wp.vec3), obj_mesh: wp.array2d(dtype=wp.uint64), n_obj: int,
                  face_z: wp.array(dtype=float), delta: wp.array(dtype=float), pix: float, max_dist: float,
                  hpx: wp.array3d(dtype=float)):
    """Gel height map in pixels of a selected pad's image: indentation is negative, as Taxim's calibration expects."""
    n, r, c = wp.tid()
    p = sel[n]
    x = (float(r) + 0.5 - 0.5 * float(hpx.shape[1])) * pix
    y = (float(c) + 0.5 - 0.5 * float(hpx.shape[2])) * pix
    xw = wp.transform_point(pose[p], wp.vec3(x, y, face_z[p] + delta[p]))
    hpx[n, r, c] = wp.min(_object_sdf(xw, p, obj_pose, obj_kind, obj_size, obj_mesh, n_obj, max_dist), 0.0) / pix


@wp.kernel
def _blur5(src: wp.array3d(dtype=float), axis: int, dst: wp.array3d(dtype=float)):
    """One pass of the 5-tap binomial filter (1 4 6 4 1) / 16, edges reflected without repeating the edge pixel."""
    n, r, c = wp.tid()
    H = src.shape[1]
    W = src.shape[2]
    acc = float(0.0)
    for k in range(5):
        wgt = float(1.0)
        if k == 1 or k == 3:
            wgt = 4.0
        if k == 2:
            wgt = 6.0
        rr = r
        cc = c
        if axis == 0:
            rr = r + k - 2
            if rr < 0:
                rr = -rr
            if rr >= H:
                rr = 2 * H - 2 - rr
        else:
            cc = c + k - 2
            if cc < 0:
                cc = -cc
            if cc >= W:
                cc = 2 * W - 2 - cc
        acc += wgt * src[n, rr, cc]
    dst[n, r, c] = acc / 16.0


@wp.kernel
def _taxim(h: wp.array3d(dtype=float), coef: wp.array4d(dtype=wp.float64), bg: wp.array3d(dtype=float),
           mag_bin: float, dir_bin: float, img: wp.array4d(dtype=wp.uint8)):
    """Taxim lookup: per-pixel colour = polynomial in the pixel coordinates, chosen by the binned surface gradient.

    The polynomial is evaluated in float64: its terms reach 1e4 while the colour is O(100)."""
    n, r, c = wp.tid()
    H = h.shape[1]
    W = h.shape[2]
    rr = wp.clamp(r, 1, H - 2)                          # border pixels repeat their inner neighbour's gradient
    cc = wp.clamp(c, 1, W - 2)
    gx = 0.5 * (h[n, rr + 1, cc] - h[n, rr - 1, cc])    # along image rows
    gy = 0.5 * (h[n, rr, cc + 1] - h[n, rr, cc - 1])
    g = wp.sqrt(gx * gx + gy * gy)
    mag = wp.atan(g)
    ang = float(0.0)
    if g > 0.0:
        ang = wp.atan2(gx, gy)
    i = int(wp.floor(mag / mag_bin))
    j = wp.min(int(wp.floor((ang + wp.pi) / dir_bin)), coef.shape[2] - 1)
    xf = wp.float64(c)
    yf = wp.float64(r)
    for ch in range(3):
        v = coef[ch, i, j, 0] * xf * xf + coef[ch, i, j, 1] * yf * yf + coef[ch, i, j, 2] * xf * yf + \
            coef[ch, i, j, 3] * xf + coef[ch, i, j, 4] * yf + coef[ch, i, j, 5]
        img[n, r, c, ch] = wp.uint8(wp.clamp(float(v) + bg[r, c, ch], 0.0, 255.0))


# Three lights 120 degrees apart around the gel, 45 degrees above it, one per colour channel, as in a GelSight
# sensor. LIGHT_GAIN is the colour change in 8-bit levels for a fully lit facet.
LIGHT_AZIMUTH = (np.pi / 2, np.pi / 2 + 2 * np.pi / 3, np.pi / 2 + 4 * np.pi / 3)
LIGHT_ELEVATION = np.pi / 4
LIGHT_GAIN = 150.0


def light_table(num_bins=NUM_BINS):
    """A Taxim table (3, bins, bins, 6) from three coloured lights, with no measured calibration.

    Bin (i, j) holds a facet with slope angle i * mag_bin and gradient direction j * dir_bin - pi (as in ``_taxim``).
    Only the constant term is set: the Lambertian shading of each channel's light minus that of a flat facet, so a
    flat gel shows the background image unchanged."""
    binm = num_bins - 1
    theta = np.arange(num_bins) * (0.5 * np.pi / binm)
    ang = np.arange(num_bins) * (2 * np.pi / binm) - np.pi
    th, an = np.meshgrid(theta, ang, indexing="ij")
    # gx = g sin(ang) along rows, gy = g cos(ang) along columns; height normal (-gx, -gy, 1) normalised
    normal = np.stack([-np.sin(th) * np.sin(an), -np.sin(th) * np.cos(an), np.cos(th)], -1)
    table = np.zeros((3, num_bins, num_bins, 6))
    for ch, az in enumerate(LIGHT_AZIMUTH):
        light = np.array([np.cos(LIGHT_ELEVATION) * np.sin(az), np.cos(LIGHT_ELEVATION) * np.cos(az),
                          np.sin(LIGHT_ELEVATION)])
        table[ch, ..., 5] = LIGHT_GAIN * (np.maximum(normal @ light, 0.0) - np.sin(LIGHT_ELEVATION))
    return table


def load_calibration(path):
    """A measured Taxim calibration in the GelSight Mini polycalib.npz layout: grad_r, grad_g and grad_b, each
    (bins, bins, 6) polynomial coefficients in the pixel coordinates, for any number of bins (GelSight Mini files
    have 125). Not bundled; bring your own."""
    calib = np.load(path)
    table = np.stack([calib[k] for k in ("grad_r", "grad_g", "grad_b")]).astype(np.float64)
    bins = table.shape[1]
    if table.ndim != 4 or bins < 2 or table.shape[2:] != (bins, 6):
        raise ValueError(f"{path}: calibration is {table.shape[1:]} per channel, expected (bins, bins, 6)")
    return table


class TaximRenderer:
    """Taxim example-based RGB rendering of a GelSight Mini.

    ``calib`` is the path of a measured polycalib.npz (see ``load_calibration``); without it the table comes from
    ``light_table``. The background is HydroShear's GelSight Mini background image (data/gs_mini/bg.png, MIT)."""

    def __init__(self, device, calib=None, data=DATA):
        table = light_table() if calib is None else load_calibration(calib)
        self.coef = wp.array(table, dtype=wp.float64, device=device)
        bg = _read_png(data / "bg.png").astype(np.float32)
        if bg.shape[:2] != IMAGE_HW:
            raise ValueError(f"background image is {bg.shape[:2]}, expected {IMAGE_HW}")
        self.bg = wp.array(bg[..., :3], dtype=float, device=device)
        self.device = device
        binm = table.shape[1] - 1  # the bins of the table in use, so a measured table is read on its own grid
        self.mag_bin, self.dir_bin = 0.5 * np.pi / binm, 2 * np.pi / binm

    def render(self, sensor: GelPadTactile, pads):
        d, (H, W), n = self.device, IMAGE_HW, len(pads)
        sel = wp.array(pads, dtype=int, device=d)
        a, b = wp.zeros((n, H, W), dtype=float, device=d), wp.zeros((n, H, W), dtype=float, device=d)
        wp.launch(_pixel_height, (n, H, W),
                  [sel, sensor.pose, sensor.obj_pose, sensor.obj_kind, sensor.obj_size, sensor.obj_mesh,
                   sensor.n_obj, sensor.face_z, sensor.delta, PIXMM * 1e-3, sensor.max_dist], [a], device=d)
        wp.launch(_blur5, (n, H, W), [a, 0], [b], device=d)
        wp.launch(_blur5, (n, H, W), [b, 1], [a], device=d)
        img = wp.zeros((n, H, W, 3), dtype=wp.uint8, device=d)
        wp.launch(_taxim, (n, H, W), [a, self.coef, self.bg, self.mag_bin, self.dir_bin], [img], device=d)
        return img.numpy()


def _read_png(path):
    """Read an 8-bit RGB(A) PNG with the standard library only (no image dependency in the examples)."""
    import struct
    import zlib

    raw = Path(path).read_bytes()
    pos, chunks, width = 8, [], 0
    while pos < len(raw):
        n, kind = struct.unpack(">I4s", raw[pos:pos + 8])
        body = raw[pos + 8:pos + 8 + n]
        if kind == b"IHDR":
            width, height, depth, color = struct.unpack(">IIBB", body[:10])
            if depth != 8 or color not in (2, 6):
                raise ValueError(f"{path}: only 8-bit RGB/RGBA PNG is supported")
            ch = 3 if color == 2 else 4
        elif kind == b"IDAT":
            chunks.append(body)
        pos += 12 + n
    data = np.frombuffer(zlib.decompress(b"".join(chunks)), np.uint8)
    stride = width * ch
    out = np.zeros((height, stride), np.int32)
    prev = np.zeros(stride, np.int32)
    for r in range(height):
        f, line = data[r * (stride + 1)], data[r * (stride + 1) + 1:(r + 1) * (stride + 1)].astype(np.int32)
        cur = line.copy()
        if f == 1:
            for i in range(ch, stride):
                cur[i] = (cur[i] + cur[i - ch]) & 255
        elif f == 2:
            cur = (line + prev) & 255
        elif f == 3:
            for i in range(stride):
                left = cur[i - ch] if i >= ch else 0
                cur[i] = (line[i] + (left + prev[i]) // 2) & 255
        elif f == 4:
            for i in range(stride):
                a = cur[i - ch] if i >= ch else 0
                b, c = prev[i], prev[i - ch] if i >= ch else 0
                pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                cur[i] = (line[i] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        out[r], prev = cur, cur
    return out.reshape(height, width, ch).astype(np.uint8)


def draw_markers(img, rest_px, field_px, radius=5.0, gain=1.0):
    """Draw the markers (dark dots) at rest position + field, in place. ``rest_px``: (M, 2) pad x, y in pixels."""
    H, W = img.shape[:2]
    k = int(np.ceil(radius + 1.0))
    for (x, y), (dx, dy) in zip(rest_px, field_px * gain, strict=True):
        r0, c0 = H / 2 + x + dx - 0.5, W / 2 + y + dy - 0.5
        ra, rb = max(int(r0) - k, 0), min(int(r0) + k + 2, H)
        ca, cb = max(int(c0) - k, 0), min(int(c0) + k + 2, W)
        if ra >= rb or ca >= cb:
            continue
        rr, cc = np.mgrid[ra:rb, ca:cb]
        a = np.clip(radius + 0.5 - np.hypot(rr - r0, cc - c0), 0.0, 1.0)[..., None]
        win = img[ra:rb, ca:cb]
        win[:] = (win * (1 - 0.75 * a) + 25 * 0.75 * a).astype(np.uint8)
    return img
