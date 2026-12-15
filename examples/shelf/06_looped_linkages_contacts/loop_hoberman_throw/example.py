# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Hoberman Throw
#
# The Hoberman sphere of loop_hoberman_sphere (six rings of ten scissor units on an icosidodecahedron: 120 bars,
# 30 hub connectors, 240 revolute joints, 91 independent loops, one degree of freedom), here built at a scissor
# angle of 90 degrees with all 60 connector -> A-bar hub joints driven (PD, 0.5 N m/rad, 0.005 N m s/rad) to hold
# it, and thrown with spin onto the ground (--scenario throw: 0.3 m up, 1.5 m/s forward, 1 m/s up, (0, 6, 2) rad/s,
# 3 s at 50 fps): it bounces and rolls. --scenario drop drops it at rest with a five-fold axis straight down (a
# pentagon of outer nodes lands together; 1.2 s at 200 fps). The capsule bars and the connector spheres collide
# with the ground only (mu 0.5 on every pair, no restitution).
#
# Steel and MuJoCo take a free root, a spanning tree grown from connector 0 (the driven joints kept in the tree)
# and the other 91 hinges as REVOLUTE loop closures; SolverMuJoCo turns each closure into a pair of CONNECT
# equalities. Kamino takes every joint as a constraint (no articulation, no free joint). Contacts come from
# Newton's collision pipeline for all three. Every world starts at the same pose (spacing 0): worlds only meet the
# shared ground.
#
# check scores the run against a float64 reference of the same scene (reference_throw.npz, reference_drop.npz:
# per frame, the COM, its velocity, the mean scissor angle and the lowest clearance of a Kane's-method integration
# in 7 coordinates (6 base + phi), Moreau stepping at 12.5 us with equal-compliance Coulomb contact), with the
# many-closure scaling study's tier H: loop gap <= 0.1 mm, penetration <= 1 mm, and for the throw the COM
# velocity error while airborne after the first bounce (frames 22-23) <= 0.05 m/s horizontally and vertically;
# for the drop the COM error at 1 s <= 5 mm and the scissor angle within 1 degree, worst over the sampled worlds.
# The drop runs at 200 fps, so it has its own preset tables (`<solver>_drop`, same settings as `<solver>`).
# Both references are independent float64 solutions, not Steel runs; ground_truth.py next to this file regenerates
# both (the commands are in its docstring).
#
# Command: python -m shelf run loop_hoberman_throw --world-count 16
#
###########################################################################

import json
import math
import types
from pathlib import Path

import newton
import newton.examples
import numpy as np
import warp as wp

from common import presets

# the sphere: arm length, build angle, bar and connector sizes, drive, density and friction
PARAMS = types.SimpleNamespace(
    arm=0.05,  # [m] hub to the end of a bar
    phi0=90.0,  # [deg] scissor angle at build, held by the drives
    bar_radius=0.0025,  # [m]
    connector_radius=0.005,  # [m]
    density=1200.0,  # [kg/m^3] bars and connectors
    ke=0.5,  # [N m/rad] per driven hub joint
    kd=0.005,  # [N m s/rad]
    mu=0.5,
)

# initial clearance of the lowest point [m], orientation (rotation vector [rad]), COM velocity [m/s], angular
# velocity [rad/s], frame rate of the reference [Hz] and length [s]. The drop's orientation is set below.
SCENARIOS = {
    "throw": {
        "height": 0.3,
        "rotvec": (0.3, -0.5, 0.2),
        "v0": (1.5, 0.0, 1.0),
        "w0": (0.0, 6.0, 2.0),
        "fps": 50,
        "duration": 3.0,
    },
    "drop": {"height": 0.3, "rotvec": None, "v0": (0.0, 0.0, 0.0), "w0": (0.0, 0.0, 0.0), "fps": 200, "duration": 1.2},
}

# tier H of the many-closure scaling study's thrown-sphere row
LIMITS = {"gap_mm": 0.1, "pen_mm": 1.0, "flight_vxy": 0.05, "flight_vz": 0.05, "com_err_1s_mm": 5.0, "phi_err_deg": 1.0}

KIND_CONNECTOR, KIND_A, KIND_B = 0, 1, 2


# ----------------------------------------------------------------------------------------------- geometry


def ring_nodes(n: int, a: float, phi: float):
    """Hub, outer and inner node positions of one ring in its plane (2D), for scissor angle ``phi`` [rad]."""
    al = 2.0 * math.pi / n
    s, c = math.sin(al / 2), math.cos(al / 2)
    rho = a * math.cos(phi / 2) / s
    d = a * math.sin(phi / 2)  # half of the U-V diagonal
    th = np.arange(n) * al
    H = rho * np.stack([np.cos(th), np.sin(th)], axis=1)
    dm = np.stack([np.cos(th + al / 2), np.sin(th + al / 2)], axis=1)
    return H, (rho * c + d) * dm, (rho * c - d) * dm


def icosidodecahedron_rings():
    """Six great circles (unit normal, ordered unit hub directions, global vertex ids) of an icosidodecahedron."""
    g = (1 + 5**0.5) / 2
    ico = []
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            ico += [(0, s1, s2 * g), (s1, s2 * g, 0), (s2 * g, 0, s1)]
    ico = np.array(ico, dtype=float)
    ico /= np.linalg.norm(ico, axis=1, keepdims=True)
    verts = []
    for i in range(12):
        for j in range(i + 1, 12):
            if abs(np.dot(ico[i], ico[j]) - 1 / 5**0.5) < 1e-6:  # icosahedron edge
                m = ico[i] + ico[j]
                verts.append(m / np.linalg.norm(m))
    verts = np.array(verts)
    axes = [
        ico[i]
        for i in range(12)
        if all(np.dot(ico[i], x) < 1 - 1e-6 for x in ico[:i]) and all(np.dot(ico[i], -x) < 1 - 1e-6 for x in ico[:i])
    ]
    rings = []
    for nrm in axes[:6]:
        ids = [i for i in range(30) if abs(np.dot(verts[i], nrm)) < 1e-6]
        u = verts[ids[0]]
        v = np.cross(nrm, u)
        ids.sort(key=lambda i: (math.atan2(np.dot(verts[i], v), np.dot(verts[i], u)) + 1e-9) % (2 * math.pi))
        u = verts[ids[0]]  # the reference vertex must be hub 0 after sorting
        v = np.cross(nrm, u)
        rings.append((nrm, u, v, ids))
    return verts, rings


def rotvec_to_matrix(w) -> np.ndarray:
    w = np.asarray(w, float)
    t = float(np.linalg.norm(w))
    K = np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])
    if t < 1e-12:
        return np.eye(3) + K
    return np.eye(3) + math.sin(t) / t * K + (1 - math.cos(t)) / t**2 * (K @ K)


def face_down_rotvec(d) -> np.ndarray:
    """Rotation vector [rad] that turns the unit direction ``d`` (mechanism frame) straight down (-z)."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    ax = np.cross(d, [0.0, 0.0, -1.0])
    s, c = np.linalg.norm(ax), -d[2]
    if s < 1e-12:
        return np.zeros(3) if c > 0 else np.array([math.pi, 0.0, 0.0])
    return ax / s * math.atan2(s, c)


def matrix_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """Rotation matrices [..., 3, 3] -> quaternions (x, y, z, w) [..., 4], w >= 0."""
    R = np.asarray(R, float)
    tr = np.trace(R, axis1=-2, axis2=-1)
    q = np.empty(R.shape[:-2] + (4,))
    w = np.sqrt(np.maximum(0.0, 1 + tr)) / 2
    x = np.sqrt(np.maximum(0.0, 1 + R[..., 0, 0] - R[..., 1, 1] - R[..., 2, 2])) / 2
    y = np.sqrt(np.maximum(0.0, 1 - R[..., 0, 0] + R[..., 1, 1] - R[..., 2, 2])) / 2
    z = np.sqrt(np.maximum(0.0, 1 - R[..., 0, 0] - R[..., 1, 1] + R[..., 2, 2])) / 2
    q[..., 0] = np.copysign(x, R[..., 2, 1] - R[..., 1, 2])
    q[..., 1] = np.copysign(y, R[..., 0, 2] - R[..., 2, 0])
    q[..., 2] = np.copysign(z, R[..., 1, 0] - R[..., 0, 1])
    q[..., 3] = w
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def wquat(R: np.ndarray):
    return wp.quat(*matrix_to_quat_xyzw(R).tolist())


class Sphere:
    """Bodies, joints and contact spheres of the Hoberman sphere at its build angle, in the mechanism frame."""

    n = 10

    def __init__(self, p):
        n, a = self.n, p.arm
        self.phi0 = math.radians(p.phi0)
        verts, rings = icosidodecahedron_rings()
        self.rings = rings
        rho0 = a * math.cos(self.phi0 / 2) / math.sin(math.pi / n)
        H2, U2, V2 = ring_nodes(n, a, self.phi0)
        self.kind, self.pos0, self.R0, self.arms, self.ring_of = [], [], [], [], []
        self.joints = []  # dict(p, c, point, R, kind) at the build pose
        for i in range(30):
            self._body(KIND_CONNECTOR, rho0 * verts[i], np.eye(3), [], -1)
        ring_bodies = []
        for r, (nrm, u, v, ids) in enumerate(rings):
            R = np.column_stack([u, v, nrm])  # ring frame: x = u, y = v, z = normal
            to3 = lambda q2, u=u, v=v: q2[0] * u + q2[1] * v
            H, U, V = [to3(x) for x in H2], [to3(x) for x in U2], [to3(x) for x in V2]
            A, B = [], []
            for k in range(n):
                A.append(self._body(KIND_A, H[k], R, [R.T @ (U[k] - H[k]), R.T @ (V[(k - 1) % n] - H[k])], r))
                B.append(self._body(KIND_B, H[k], R, [R.T @ (V[k] - H[k]), R.T @ (U[(k - 1) % n] - H[k])], r))
            ring_bodies.append((A, B))
            for k in range(n):
                self.joints.append({"p": ids[k], "c": A[k], "point": H[k], "R": R, "kind": "hub"})
                self.joints.append({"p": ids[k], "c": B[k], "point": H[k], "R": R, "kind": "hub"})
                self.joints.append({"p": A[k], "c": B[(k + 1) % n], "point": U[k], "R": R, "kind": "outer"})
                self.joints.append({"p": B[k], "c": A[(k + 1) % n], "point": V[k], "R": R, "kind": "inner"})
        self.kind, self.pos0, self.R0 = np.array(self.kind), np.array(self.pos0), np.array(self.R0)
        self.body_count = len(self.kind)
        # scissor pairs (A_k, B_k) and their right-arm vectors (local), to measure phi from body poses
        self.scissors = [(A[k], B[k], self.arms[A[k]][0], self.arms[B[k]][0]) for A, B in ring_bodies for k in range(n)]
        # contact spheres (body, local centre, radius): the 30 connectors and both tips of every bar arm
        sph = [(i, np.zeros(3), p.connector_radius) for i in range(30)]
        for A, B in ring_bodies:
            for k in range(n):
                for b in (A[k], B[k]):
                    sph += [(b, self.arms[b][0], p.bar_radius), (b, self.arms[b][1], p.bar_radius)]
        self.sphere_body = np.array([s[0] for s in sph])
        self.sphere_local = np.array([s[1] for s in sph])
        self.sphere_radius = np.array([s[2] for s in sph])
        # drives: every connector -> A-bar hub joint (60)
        self.driven = [j for j, J in enumerate(self.joints) if J["kind"] == "hub" and self.kind[J["c"]] == KIND_A]

    def _body(self, kind, pos, R, arms, ring):
        self.kind.append(kind)
        self.pos0.append(np.asarray(pos, float))
        self.R0.append(np.asarray(R, float))
        self.arms.append([np.asarray(x, float) for x in arms])
        self.ring_of.append(ring)
        return len(self.kind) - 1

    def sphere_centres(self, pos, R):
        return pos[self.sphere_body] + np.einsum("bij,bj->bi", R[self.sphere_body], self.sphere_local)

    def mass_properties(self, p):
        """Per-body mass [kg] and local COM [m]: solid sphere connectors, solid-capsule arms (as Newton builds them)."""
        mass, com = np.zeros(self.body_count), np.zeros((self.body_count, 3))
        for b in range(self.body_count):
            if self.kind[b] == KIND_CONNECTOR:
                mass[b] = p.density * 4.0 / 3.0 * math.pi * p.connector_radius**3
                continue
            r = p.bar_radius
            parts = []
            for arm in self.arms[b]:
                L = float(np.linalg.norm(arm))
                parts.append((p.density * (4.0 / 3.0 * math.pi * r**3 + math.pi * r * r * L), arm / 2))
            mass[b] = sum(m for m, _ in parts)
            com[b] = sum(m * c for m, c in parts) / mass[b]
        return mass, com

    def initial_state(self, scenario: str):
        """World pose and twist of every body: the mechanism at phi0, lowest contact sphere ``height`` above z = 0,
        the COM moving at ``v0`` and the whole mechanism spinning at ``w0``."""
        sc = SCENARIOS[scenario]
        rotvec = sc["rotvec"] if sc["rotvec"] is not None else face_down_rotvec(self.rings[0][0])
        R = rotvec_to_matrix(rotvec)
        mass, com = self.mass_properties(PARAMS)
        c = self.sphere_centres(self.pos0, self.R0) @ R.T
        p = np.array([0.0, 0.0, sc["height"] - np.min(c[:, 2] - self.sphere_radius)])
        r_com = self.pos0 + np.einsum("bij,bj->bi", self.R0, com)  # body COMs, mechanism frame
        c_mech = (mass[:, None] * r_com).sum(0) / mass.sum()
        omega = np.asarray(sc["w0"], float)
        v_o = np.asarray(sc["v0"], float) - np.cross(omega, R @ c_mech)
        return {
            "body_pos": p + self.pos0 @ R.T,
            "body_R": R @ self.R0,
            "body_v": v_o + np.cross(omega, r_com @ R.T),  # COM velocity of every body
            "body_w": np.tile(omega, (self.body_count, 1)),
        }


# ----------------------------------------------------------------------------------------------- model


def shape_cfg(gap: float) -> newton.ModelBuilder.ShapeConfig:
    """Bars and connectors: mass from density, mu 0.5, no restitution; collision group -1, so they meet the
    ground (group 1) but never each other."""
    cfg = newton.ModelBuilder.ShapeConfig(
        density=PARAMS.density, mu=PARAMS.mu, restitution=0.0, mu_torsional=0.0, mu_rolling=0.0, margin=0.0, gap=gap
    )
    cfg.collision_group = -1
    cfg.has_particle_collision = False
    return cfg


def add_sphere(b: newton.ModelBuilder, G: Sphere, st: dict, gap: float, tree: bool) -> list[int]:
    """Add one sphere at the initial pose; returns the loop-closure joint ids (into ``G.joints``).

    ``tree``: free root + spanning tree grown greedily from connector 0 (lowest-index frontier joint first, driven
    joints first, so every drive is a tree joint) + REVOLUTE loop closures outside the articulation. Otherwise
    (Kamino) every joint is added parent -> child with no articulation and no free joint.
    """
    palette = [(0.23, 0.49, 0.63), (0.75, 0.38, 0.23), (0.42, 0.60, 0.24), (0.54, 0.36, 0.69), (0.77, 0.60, 0.17),
               (0.23, 0.60, 0.56)]  # fmt: skip
    ids = []
    for i in range(G.body_count):
        bi = b.add_link(
            xform=wp.transform(wp.vec3(*st["body_pos"][i].tolist()), wquat(st["body_R"][i])), label=f"body_{i}"
        )
        ids.append(bi)
        if G.kind[i] == KIND_CONNECTOR:
            b.add_shape_sphere(bi, radius=PARAMS.connector_radius, cfg=shape_cfg(gap), color=(0.55, 0.58, 0.61))
            continue
        for arm in G.arms[i]:
            L = float(np.linalg.norm(arm))
            z = arm / L
            axis = np.cross([0.0, 0.0, 1.0], z)
            ang = math.acos(max(-1.0, min(1.0, z[2])))
            na = np.linalg.norm(axis)
            qa = wp.quat_from_axis_angle(wp.vec3(*(axis / na if na > 1e-9 else [1.0, 0.0, 0.0])), ang)
            b.add_shape_capsule(
                bi,
                xform=wp.transform(wp.vec3(*(arm / 2)), qa),
                radius=PARAMS.bar_radius,
                half_height=L / 2,
                cfg=shape_cfg(gap),
                color=palette[G.ring_of[i] % 6],
            )
    drive = set(G.driven)

    def add_rev(j, flip=False, loop=False):
        J = G.joints[j]
        p, c = (J["c"], J["p"]) if flip else (J["p"], J["c"])
        xp = wp.transform(wp.vec3(*(G.R0[p].T @ (J["point"] - G.pos0[p])).tolist()), wquat(G.R0[p].T @ J["R"]))
        xc = wp.transform(wp.vec3(*(G.R0[c].T @ (J["point"] - G.pos0[c])).tolist()), wquat(G.R0[c].T @ J["R"]))
        driven = j in drive and not loop
        kw = {"target_q": 0.0, "target_ke": PARAMS.ke if driven else 0.0, "target_kd": PARAMS.kd if driven else 0.0}
        if driven:
            kw["actuator_mode"] = newton.JointTargetMode.POSITION
        return b.add_joint_revolute(
            parent=ids[p], child=ids[c], parent_xform=xp, child_xform=xc, axis=(0.0, 0.0, 1.0),
            label=f"j{j}_{J['kind']}{'_loop' if loop else ''}", **kw,
        )  # fmt: skip

    if not tree:
        for j in range(len(G.joints)):
            add_rev(j)
        return []
    nb = G.body_count
    in_tree, used, order = {0}, set(), []
    while len(in_tree) < nb:
        frontier = [j for j, J in enumerate(G.joints) if j not in used and ((J["p"] in in_tree) != (J["c"] in in_tree))]
        frontier.sort(key=lambda j: (j not in drive, j))
        j = frontier[0]
        used.add(j)
        flip = G.joints[j]["c"] in in_tree
        in_tree.add(G.joints[j]["p"] if flip else G.joints[j]["c"])
        order.append((j, flip))
    jid = [b.add_joint_free(child=ids[0], label="root")]
    for j, flip in order:
        jid.append(add_rev(j, flip))
    b.add_articulation(jid, label="hoberman")
    loops = [j for j in range(len(G.joints)) if j not in used]
    for j in loops:
        add_rev(j, loop=True)
    return loops


def quat_rot(q, v):
    u, w = q[..., :3], q[..., 3:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


class Metrics:
    """Per frame, from one world's body poses and twists: worst joint anchor gap over all 240 hinges [m], deepest
    contact-sphere penetration [m], mean scissor angle [rad], mechanism COM [m] and COM velocity [m/s]."""

    def __init__(self, G: Sphere, model):
        J = G.joints
        self.jp, self.jc = np.array([x["p"] for x in J]), np.array([x["c"] for x in J])
        pts = np.array([x["point"] for x in J])
        self.ap = np.einsum("bji,bj->bi", G.R0[self.jp], pts - G.pos0[self.jp])
        self.ac = np.einsum("bji,bj->bi", G.R0[self.jc], pts - G.pos0[self.jc])
        self.sa = np.array([s[0] for s in G.scissors])
        self.sb = np.array([s[1] for s in G.scissors])
        self.va = np.array([s[2] for s in G.scissors])
        self.vb = np.array([s[3] for s in G.scissors])
        self.G = G
        nb = G.body_count
        self.mass = model.body_mass.numpy()[:nb].astype(np.float64)
        self.com = model.body_com.numpy()[:nb].astype(np.float64)

    def __call__(self, bq, bqd):
        bq = bq.astype(np.float64)
        pos, q = bq[:, :3], bq[:, 3:7]
        q = q / np.linalg.norm(q, axis=1, keepdims=True)
        gap = np.linalg.norm(
            pos[self.jp] + quat_rot(q[self.jp], self.ap) - pos[self.jc] - quat_rot(q[self.jc], self.ac), axis=1
        )
        wa, wb = quat_rot(q[self.sa], self.va), quat_rot(q[self.sb], self.vb)
        phi = np.arccos(np.clip(np.sum(wa * wb, 1) / (np.linalg.norm(wa, axis=1) * np.linalg.norm(wb, axis=1)), -1, 1))
        G = self.G
        cen = pos[G.sphere_body] + quat_rot(q[G.sphere_body], G.sphere_local)
        bottom = cen[:, 2] - G.sphere_radius
        M = self.mass.sum()
        xc = pos + quat_rot(q, self.com)
        return {
            "gap": float(gap.max()),
            "pen": float(max(0.0, -bottom.min())),
            "phi": float(phi.mean()),
            "com": (self.mass[:, None] * xc).sum(0) / M,
            "vcom": (self.mass[:, None] * bqd[:, :3].astype(np.float64)).sum(0) / M,
            "finite": bool(np.isfinite(bq).all() and np.isfinite(bqd).all()),
        }


def sample_worlds(n: int, k: int = 9) -> list[int]:
    """World 0, ``k`` worlds spread over the interior and the last world (the study's sampled worlds)."""
    if n <= 1:
        return [0]
    inner = np.linspace(1, n - 2, k).round().astype(int) if n > 2 else np.array([], dtype=int)
    return sorted({0, n - 1, *[int(x) for x in inner if 0 < x < n - 1]})


class Example:
    def __init__(self, viewer, args=None):
        self.preset = presets.load(__file__)
        self.viewer = viewer
        self.test_mode = bool(getattr(args, "test", False))
        self.scenario = getattr(args, "scenario", None) or "throw"
        self.world_count = int(getattr(args, "world_count", None) or 1)
        self.fps = self.preset.fps
        self.frame_dt = 1.0 / self.fps
        self.sim_time = 0.0
        self.sim_substeps = self.preset.substeps
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.kamino = self.preset.kind == "kamino"

        G = self.sphere = Sphere(PARAMS)
        st = G.initial_state(self.scenario)
        gap = float(self.preset.model.need("rigid_gap"))  # contact detection distance of every shape [m]
        cls = {"steel": newton.solvers.SolverSteel, "kamino": newton.solvers.SolverKamino}.get(self.preset.kind)
        one = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
        if cls is not None:
            cls.register_custom_attributes(one)
        self.loops = add_sphere(one, G, st, gap, tree=not self.kamino)
        if self.world_count > 1:
            b = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
            if cls is not None:
                cls.register_custom_attributes(b)
            b.replicate(one, self.world_count, spacing=(0.0, 0.0, 0.0))  # every world at the same pose
        else:
            b = one
        ground = shape_cfg(gap)
        ground.collision_group = 1
        b.add_ground_plane(cfg=ground)
        self.model = b.finalize(skip_validation_joints=self.kamino)  # Kamino's form has no articulation
        if self.preset.kind == "steel":
            # Steel damps free bodies by 0.05 1/s by default; the reference has no damping
            self.model.steel.rigid_body_angular_damping.fill_(
                float(self.preset.model.need("rigid_body_angular_damping"))
            )
        self.contacts_per_world = int(self.preset.collision.need("rigid_contact_max_per_world"))
        self.model.rigid_contact_max = self.contacts_per_world * self.world_count

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        bqd = np.concatenate([st["body_v"], st["body_w"]], axis=1)
        self.state_0.body_qd.assign(np.tile(bqd, (self.world_count, 1)).astype(np.float32))
        if not self.kamino:
            newton.eval_ik(self.model, self.state_0, self.state_0.joint_q, self.state_0.joint_qd)
            q = self.state_0.joint_q.numpy().reshape(self.world_count, -1)
            q[:, 7:] = (q[:, 7:] + math.pi) % (2 * math.pi) - math.pi  # eval_ik may return 2 pi for a zero angle
            self.state_0.joint_q.assign(q.reshape(-1))
            newton.eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)
            self.model.joint_q.assign(self.state_0.joint_q)
            self.model.joint_qd.assign(self.state_0.joint_qd)
        self.state_1.assign(self.state_0)
        self.build_solver()

        self._metrics = Metrics(G, self.model)
        self._sample = sample_worlds(self.world_count)
        self._rows = {w: [] for w in self._sample}
        self._contacts_max = 0
        self._frame = 0
        if self.test_mode:
            self._measure()

        self.viewer.set_model(self.model)
        if self.world_count > 1 and hasattr(self.viewer, "set_world_offsets"):
            self.viewer.set_world_offsets((2.5, 0.5, 0.0))  # display only: the worlds overlap in the simulation
        if self.scenario == "throw":
            self.viewer.set_camera(pos=wp.vec3(0.65, -1.55, 0.38), pitch=-5.0, yaw=90.0)
        else:
            self.viewer.set_camera(pos=wp.vec3(0.0, -0.9, 0.35), pitch=-15.0, yaw=90.0)
        self.capture()

    def build_solver(self):
        """Build the solver and everything bound to its instance; the tuner calls this again to swap it."""
        self.solver = self.preset.make_solver(self.model)
        if self.preset.kind == "mujoco":
            # stiffer loop closures and the contact law: the same value on every CONNECT equality / every geom
            m, cfg = self.solver.mjw_model, self.preset.model
            for name in ("eq_solref", "eq_solimp", "geom_solref", "geom_solimp"):
                if name in cfg:
                    arr = getattr(m, name)
                    a = arr.numpy()
                    a[...] = np.asarray(cfg[name], dtype=a.dtype)
                    arr.assign(a)
        if self.kamino:
            # keep the thrown state: Kamino's default reset restores the build pose with zero velocity
            keep = newton.solvers.SolverKamino.ResetConfig.preserve()
            self.solver.reset(state=self.state_0, config=keep)
            self.solver.reset(state=self.state_1, config=keep)
        self.pipeline = newton.CollisionPipeline(self.model, rigid_contact_max=self.model.rigid_contact_max)
        self.contacts = self.pipeline.contacts()

    def capture(self):
        if wp.get_device().is_cuda and not wp.config.verify_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph
        else:
            self.graph = None

    def simulate(self):
        for substep in range(self.sim_substeps):
            self.state_0.clear_forces()
            self.viewer.apply_forces(self.state_0)
            self.pipeline.collide(self.state_0, self.contacts)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            if self.sim_substeps % 2 == 1 and substep == self.sim_substeps - 1:
                # the graph starts from state_0 every frame: with an odd count, copy the last result back
                self.state_0.assign(self.state_1)
            else:
                self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self):
        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()
        self.sim_time += self.frame_dt
        self._frame += 1
        if self.test_mode:
            self._measure()

    def _measure(self):
        nb = self.sphere.body_count
        for w in self._sample:
            bq = self.state_0.body_q[w * nb : (w + 1) * nb].numpy()
            bqd = self.state_0.body_qd[w * nb : (w + 1) * nb].numpy()
            self._rows[w].append(self._metrics(bq, bqd))
        self._contacts_max = max(self._contacts_max, int(self.contacts.rigid_contact_count.numpy()[0]))

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.log_contacts(self.contacts, self.state_0)
        self.viewer.end_frame()

    def scores(self) -> dict:
        """Tier-H metrics of the recorded frames, worst over the sampled worlds, against the shipped reference."""
        ref = np.load(Path(__file__).with_name(f"reference_{self.scenario}.npz"))
        if int(ref["fps"]) != round(self.fps):
            raise AssertionError(
                f"the {self.scenario} reference is at {int(ref['fps'])} fps, this preset runs {self.fps}: "
                f"use {'the [<solver>_drop] presets' if self.scenario == 'drop' else 'the [<solver>] presets'}"
            )
        land = int(np.flatnonzero(ref["min_gap"] < 1e-4)[0])  # the reference's first touch
        out = {
            "gap_mm": 0.0,
            "pen_mm": 0.0,
            "flight_vxy": 0.0,
            "flight_vz": 0.0,
            "com_err_1s_mm": 0.0,
            "phi_err_deg": 0.0,
        }
        for rows in self._rows.values():
            n = min(len(rows), len(ref["com"]))
            out["gap_mm"] = max(out["gap_mm"], 1e3 * max(r["gap"] for r in rows))
            out["pen_mm"] = max(out["pen_mm"], 1e3 * max(r["pen"] for r in rows))
            com = np.array([r["com"] for r in rows[:n]])
            vcom = np.array([r["vcom"] for r in rows[:n]])
            phi = np.array([r["phi"] for r in rows[:n]])
            if self.scenario == "throw":
                for k in (land + 3, land + 4):  # airborne after the first bounce (reference lands again at 0.485 s)
                    if k < n:
                        out["flight_vxy"] = max(
                            out["flight_vxy"], float(np.linalg.norm(vcom[k, :2] - ref["vcom"][k, :2]))
                        )
                        out["flight_vz"] = max(out["flight_vz"], float(abs(vcom[k, 2] - ref["vcom"][k, 2])))
            else:
                i1 = min(n - 1, int(ref["fps"]))  # 1 s
                out["com_err_1s_mm"] = max(out["com_err_1s_mm"], 1e3 * float(np.linalg.norm(com[i1] - ref["com"][i1])))
                out["phi_err_deg"] = max(out["phi_err_deg"], float(np.degrees(np.abs(phi - ref["phi"][:n]).max())))
        out["frames"] = self._frame
        out["complete"] = self.scenario != "throw" or self._frame >= land + 4
        out["contacts_max_per_world"] = self._contacts_max / self.world_count
        return out

    def test_final(self):
        """Finite state in every world, no contact-buffer overflow, and tier H against the float64 reference."""
        names = ("body_q", "body_qd") if self.kamino else ("body_q", "body_qd", "joint_q", "joint_qd")
        for name in names:
            assert np.isfinite(getattr(self.state_0, name).numpy()).all(), f"{name} has non-finite entries"
        assert all(r["finite"] for rows in self._rows.values() for r in rows), "non-finite state in a sampled world"
        assert self._contacts_max < self.model.rigid_contact_max, (
            f"contact buffer full: {self._contacts_max} of {self.model.rigid_contact_max} contacts"
        )
        s = self.scores()
        print(f"{self.scenario} metrics: " + json.dumps({k: round(v, 5) for k, v in s.items()}))
        keys = ("gap_mm", "pen_mm") + (
            ("flight_vxy", "flight_vz") if self.scenario == "throw" else ("com_err_1s_mm", "phi_err_deg")
        )
        ratio = max(s[k] / LIMITS[k] for k in keys)
        print(f"{self.scenario} tier-H ratio {ratio:.3f}")
        fails = [f"{k} {s[k]:.4g} > {LIMITS[k]}" for k in keys if s[k] > LIMITS[k]]
        assert not fails, f"tier H ({self.scenario}): " + ", ".join(fails)
        assert s["complete"], "run at least 23 frames to score the throw's first bounce"

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        newton.examples.add_world_count_arg(parser)
        parser.add_argument(
            "--scenario", choices=sorted(SCENARIOS), default="throw", help="throw (50 fps) or drop (200 fps)"
        )
        parser.set_defaults(world_count=1)
        return parser


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
