# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-FileCopyrightText: Copyright (c) 2026 MMintLab
# SPDX-License-Identifier: Apache-2.0 AND MIT
#
# _Reference re-states the dense formulas of HydroShear's HydroFotsSensor (rl/hydroshear_sensors/hydroshear_sensors.py,
# https://github.com/MMintLab/hydroshear @ f815b82, Copyright (c) 2026 MMintLab, MIT License; full text in
# licenses/hydroshear-LICENSE.txt)
# in numpy, line for line, so CI checks the Warp port in common/tactile.py against the paper's code on CPU.

"""The HydroShear port in common/tactile.py matches HydroShear's own formulas and simple closed forms."""

import numpy as np
import warp as wp

from common import tactile as T

DEV = "cpu"


class _Reference:
    """HydroFotsSensor.step_hydrosoft_forces / get_marker_shear / get_marker_dilation (dense paths), numpy."""

    def __init__(self, mu, lambda_d, lambda_s, dilate_scale, shear_scale, E=1.0, K=1.0, A=1.0):
        self.mu, self.lambda_d, self.lambda_s = mu, lambda_d, lambda_s
        self.dilate_scale, self.shear_scale, self.E, self.K, self.A = dilate_scale, shear_scale, E, K, A
        self.forces, self.prev_sdf, self.prev_pts = None, None, None

    def step_hydrosoft_forces(self, sdf, pts, normal_axis=2, tangent_axes=(0, 1), reverse_z=True):
        if self.prev_sdf is None:
            self.prev_sdf, self.prev_pts, self.forces = sdf, pts, np.zeros_like(pts)
        relu = lambda v: np.maximum(v, 0.0)  # noqa: E731
        with np.errstate(divide="ignore", invalid="ignore"):
            alpha = -np.divide(relu(-self.prev_sdf) - relu(-sdf), self.prev_sdf - sdf)
        nan = np.isnan(alpha)
        alpha[nan] = -0.5 * (np.sign(sdf[nan]) - 1)
        disp = alpha[..., None] * (self.prev_pts - pts)
        ta = list(tangent_axes)
        fn = self.forces[..., normal_axis] + self.E * self.A * disp[..., normal_axis]
        ft = self.forces[..., ta] + self.K * self.A * disp[..., ta]
        fn_bar = relu(fn * (-1 if reverse_z else 1))
        nft = np.linalg.norm(ft, axis=-1)
        ft_bar = np.minimum(self.mu * fn_bar, nft)[..., None] * ft / (nft[..., None] + 1e-8)
        fbar = np.concatenate([ft_bar, (fn_bar * (-1 if reverse_z else 1))[..., None]], -1)
        return (sdf < 0)[..., None] * fbar

    def get_marker_shear(self, tactile, sdf, pts, normal_axis=2, reverse_z=True):
        fbar = self.step_hydrosoft_forces(sdf, pts)
        self.forces, self.prev_pts, self.prev_sdf = fbar, pts, sdf
        affected = pts + fbar                                                    # (P, 3)
        h = fbar[:, normal_axis]
        dist = np.linalg.norm(tactile[None, :, :] - affected[:, None, :], axis=-1)  # (P, N)
        g = np.exp(-self.lambda_s * dist**2)
        return np.sum(self.shear_scale * h[:, None, None] * -1 * fbar[:, None, :] * g[..., None] * (-1 if reverse_z else 1),
                      axis=0)

    def get_marker_dilation(self, tactile, height):
        dvec = tactile[:, None, :] - tactile[None, :, :]
        g = np.exp(-self.lambda_d * np.sum(dvec**2, -1))[..., None]
        return (self.dilate_scale * height[None, :, None] * dvec * g).sum(1)


def _sensor(obj_kind, obj_size, points, half=(0.0153, 0.00715, 0.004), mu=0.5):
    """A one-pad sensor with the pad at the origin (gel face at z = half[2]) and a given object point set."""
    s = T.GelPadTactile.__new__(T.GelPadTactile)
    s.device, s.P, s.n_obj, s.max_dist = DEV, 1, 1, 0.01
    s.markers_np = T.marker_grid(0.0186, 0.0143)
    s.n_points = len(points)
    f = lambda a, dt: wp.array(a, dtype=dt, device=DEV)  # noqa: E731
    s.face_z, s.pad_half, s.delta = f([half[2]], float), f([half], wp.vec3), f([0.0], float)
    s.obj_kind, s.obj_size = f([[obj_kind]], int), f([[obj_size]], wp.vec3)
    s.obj_mesh = f(np.zeros((1, 1), np.uint64), wp.uint64)
    s.points, s.pt_start, s.pt_count = f(points, wp.vec3), f([[0]], int), f([[len(points)]], int)
    s.markers = f(s.markers_np, wp.vec2)
    M, N = len(s.markers_np), len(points)
    z = lambda *sh, dt=float: wp.zeros(sh, dtype=dt, device=DEV)  # noqa: E731
    s.pose, s.obj_pose = f([wp.transform_identity()], wp.transform), z(1, 1, dt=wp.transform)
    s.marker_height, s.m_dilate, s.m_shear = z(1, M), z(1, M, dt=wp.vec2), z(1, M, dt=wp.vec2)
    s.fbar, s.pos, s.sdf, s.touch = z(1, N, dt=wp.vec3), z(1, N, dt=wp.vec3), z(1, N), z(1, N, dt=int)
    s.n_touch, s.fn_sum, s.fn_slip, s.started = z(1, dt=int), z(1), z(1), z(1, dt=int)
    s._param_arrays = {k: wp.full(1, float(v), dtype=float, device=DEV) for k, v in {**T.HYDROSHEAR, "mu": mu}.items()}
    return s


def _step(s, obj_xf):
    """The sensor's marker kernels for one frame with the object at pose obj_xf (pad frame)."""
    s.obj_pose.assign(np.array([[obj_xf]], np.float32))
    for a in (s.n_touch, s.fn_sum, s.fn_slip):
        a.zero_()
    prm = s._param_arrays
    obj = [s.obj_pose, s.obj_kind, s.obj_size, s.obj_mesh, s.n_obj, s.face_z]
    M = len(s.markers_np)
    wp.launch(T._marker_height, (1, M), [s.pose, *obj, s.delta, s.markers, s.max_dist], [s.marker_height], device=DEV)
    wp.launch(T._dilation, (1, M), [s.markers, s.marker_height, prm["lambda_d"], prm["dilate_scale"]], [s.m_dilate],
              device=DEV)
    wp.launch(T._stick_forces, (1, s.n_points),
              [s.pose, s.obj_pose, s.pad_half, s.delta, s.points, s.pt_start, s.pt_count, s.n_obj, prm["mu"], 1.0, 1.0, 1.0,
               s.started], [s.fbar, s.pos, s.sdf, s.touch, s.n_touch, s.fn_sum, s.fn_slip], device=DEV)
    wp.launch(T._mark_started, 1, [s.started], device=DEV)
    wp.launch(T._shear, (1, M), [s.markers, s.face_z, s.touch, s.n_touch, s.fbar, s.pos, prm["lambda_s"],
                                 prm["shear_scale"]], [s.m_shear], device=DEV)


def _box_sdf(h, q):
    d = np.abs(q) - h
    return np.linalg.norm(np.maximum(d, 0), axis=-1) + np.minimum(d.max(-1), 0)


def _xf(t, angle=0.0):
    q = wp.quat_from_axis_angle(wp.vec3(0, 0, 1), float(angle))
    return [*t, q[0], q[1], q[2], q[3]]


def _rot(t, angle):
    c, s = np.cos(angle), np.sin(angle)
    return lambda x: x @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T + np.asarray(t)


def test_shear_matches_hydroshear_on_random_motion():
    rng = np.random.default_rng(0)
    half = np.array([0.0153, 0.00715, 0.004])
    pts = np.stack([rng.uniform(-0.006, 0.006, 300), rng.uniform(-0.004, 0.004, 300), np.zeros(300)], 1)
    s = _sensor(4, (1.0, 0, 0), pts.astype(np.float32), half=tuple(half))  # object kind unused by the shear path
    ref = _Reference(**T.HYDROSHEAR)
    tactile = np.concatenate([s.markers_np, np.full((len(s.markers_np), 1), -half[2])], 1).astype(np.float64)
    t, a = np.array([0.0, 0.0, half[2] + 0.0004]), 0.0
    for _ in range(40):  # approach, press, slide and twist with random increments
        t = t + np.array([rng.normal(0, 3e-4), rng.normal(0, 3e-4), -abs(rng.normal(0, 1.5e-4)) + 4e-5])
        a += rng.normal(0, 0.02)
        _step(s, _xf(t, a))
        q = _rot(t, a)(pts.astype(np.float32).astype(np.float64))
        x = q * np.array([1, 1, -1])
        ms = ref.get_marker_shear(tactile, _box_sdf(half, q), x)
        np.testing.assert_allclose(s.m_shear.numpy()[0], ms[:, :2], rtol=2e-3, atol=2e-6)
    assert np.abs(ref.forces[:, :2]).max() > 0, "the motion must load the stick springs"


def test_dilation_matches_hydroshear():
    rng = np.random.default_rng(1)
    s = _sensor(4, (1.0, 0, 0), np.zeros((1, 3), np.float32))
    h = np.maximum(rng.normal(0.0, 4e-4, len(s.markers_np)), 0).astype(np.float32)
    s.marker_height.assign(h[None])
    prm = s._param_arrays
    wp.launch(T._dilation, (1, len(h)), [s.markers, s.marker_height, prm["lambda_d"], prm["dilate_scale"]],
              [s.m_dilate], device=DEV)
    ref = _Reference(**T.HYDROSHEAR).get_marker_dilation(s.markers_np.astype(np.float64), h.astype(np.float64))
    np.testing.assert_allclose(s.m_dilate.numpy()[0], ref, rtol=1e-4, atol=1e-7)


def test_sphere_press_height_and_dilation():
    """A rigid sphere pressed delta into the gel: height is the sphere's depth -sdf = R - sqrt(r^2 + (R - delta)^2) at
    each marker (HydroShear's height is a signed distance, not the vertical cap depth); markers dilate outward."""
    R, delta, half = 0.01, 0.0008, (0.0153, 0.00715, 0.004)
    s = _sensor(4, (R, 0, 0), np.zeros((1, 3), np.float32), half=half)
    _step(s, _xf((0.0, 0.0, half[2] + R - delta)))
    r = np.linalg.norm(s.markers_np, axis=1)
    cap = np.maximum(R - np.sqrt(r * r + (R - delta) ** 2), 0)
    np.testing.assert_allclose(s.marker_height.numpy()[0], cap, atol=2e-7)
    m = s.m_dilate.numpy()[0]
    np.testing.assert_allclose(m.sum(0), 0.0, atol=1e-4)                  # symmetric press: no net shift
    out = (m * s.markers_np).sum(1)
    assert (out[r > 0] >= -1e-9).all() and out.max() > 0                  # every marker moves outward


def test_flat_press_then_slide_follows_the_friction_cone():
    """Press a flat face delta, then slide it u: every contact point carries |f_t| = min(u, mu delta); slip at u > mu delta."""
    half, delta, mu = (0.0153, 0.00715, 0.004), 0.0005, 0.5
    g = np.linspace(-0.003, 0.003, 7)
    pts = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    pts = np.concatenate([pts, np.zeros((len(pts), 1))], 1).astype(np.float32)
    s = _sensor(2, (0.004, 0.004, 0.0), pts, half=half, mu=mu)
    z = half[2] - delta
    _step(s, _xf((0.0, 0.0, half[2] + 1e-4)))
    for k in range(1, 11):
        _step(s, _xf((0.0, 0.0, half[2] + 1e-4 - k * (delta + 1e-4) / 10)))
    fb = s.fbar.numpy()[0]
    np.testing.assert_allclose(-fb[:, 2], delta, rtol=1e-4)
    np.testing.assert_allclose(s.m_shear.numpy()[0], 0.0, atol=1e-9)      # a pure press shears nothing
    for u in (0.1e-3, 0.2e-3, 0.3e-3, 0.4e-3):
        _step(s, _xf((u, 0.0, z)))
        ft = np.linalg.norm(s.fbar.numpy()[0][:, :2], axis=1)
        np.testing.assert_allclose(ft, min(u, mu * delta), rtol=1e-3)
        slip = s.fn_slip.numpy()[0] / s.fn_sum.numpy()[0]
        assert slip == (1.0 if u > mu * delta + 1e-9 else 0.0), (u, slip)


def test_marker_grid_is_hydroshears():
    m = T.marker_grid(0.0186, 0.0143)
    assert m.shape == (63, 2)
    dx = min((0.0186 - 0.006) / 10, (0.0143 - 0.006) / 8)
    np.testing.assert_allclose(np.diff(np.unique(m[:, 0])), dx, rtol=1e-5)
    np.testing.assert_allclose(m.mean(0), 0.0, atol=1e-7)


def test_surface_sampling_spacing():
    x = T.sample_surface("cylinder", size=(0.015, 0.005, 0.0), radius=0.00075)
    d = np.linalg.norm(x[:, None] - x[None], axis=-1) + np.eye(len(x))
    assert d.min() >= 0.00075 * 0.999
    r = np.hypot(x[:, 0], x[:, 1])
    assert np.all((np.abs(r - 0.015) < 1e-6) | (np.abs(np.abs(x[:, 2]) - 0.005) < 1e-6))


def _flat_image(renderer):
    H, W = T.IMAGE_HW
    h = wp.zeros((1, H, W), dtype=float, device=DEV)
    img = wp.zeros((1, H, W, 3), dtype=wp.uint8, device=DEV)
    wp.launch(T._taxim, (1, H, W), [h, renderer.coef, renderer.bg, renderer.mag_bin, renderer.dir_bin], [img],
              device=DEV)
    return img.numpy()[0]


def test_taxim_flat_gel_is_the_background():
    """Without a calibration, a flat gel shows the background image unchanged."""
    bg = T._read_png(T.DATA / "bg.png")[..., :3]
    np.testing.assert_array_equal(_flat_image(T.TaximRenderer(DEV)), bg)


def test_light_table_shades_toward_each_light():
    """A facet tilted toward a channel's light is brighter in that channel and darker in the other two."""
    table, binm = T.light_table(), T.NUM_BINS - 1
    assert np.all(table[:, 0, :, 5] == 0.0)  # flat
    i = binm // 4  # 22.5 degree slope
    for ch, az in enumerate(T.LIGHT_AZIMUTH):
        # the normal's horizontal part (-sin ang, -cos ang) points at the light when ang = az + pi, i.e. j = az / dir_bin
        j = int(round((az % (2 * np.pi)) / (2 * np.pi / binm)))
        row = table[:, i, j, 5]
        assert row[ch] > 0.0 and np.all(np.delete(row, ch) < row[ch])


def test_taxim_supplied_calibration(tmp_path):
    """With a calibration file, a flat gel takes its zero-gradient polynomial (bin 0, direction bin of angle 0).

    125 bins, as in GelSight Mini calibration files, so the table is read on its own grid, not on NUM_BINS."""
    rng = np.random.default_rng(0)
    shape = (125, 125, 6)
    scale = np.array([1e-4, 1e-4, 1e-4, 1e-2, 1e-2, 1.0])
    cal = {k: rng.uniform(-20, 20, shape) * scale for k in ("grad_r", "grad_g", "grad_b")}
    np.savez(tmp_path / "polycalib.npz", **cal)
    r = T.TaximRenderer(DEV, calib=tmp_path / "polycalib.npz")
    assert np.isclose(r.dir_bin, 2 * np.pi / 124)
    H, W = T.IMAGE_HW
    j = int(np.floor(np.pi / r.dir_bin))
    rr, cc = np.mgrid[0:H, 0:W].astype(np.float64)
    A = np.stack([cc * cc, rr * rr, cc * rr, cc, rr, np.ones_like(rr)], -1)
    bg = T._read_png(T.DATA / "bg.png")[..., :3].astype(np.float64)
    ref = np.stack([A @ cal[k][0, j] for k in ("grad_r", "grad_g", "grad_b")], -1) + bg
    np.testing.assert_allclose(_flat_image(r), np.floor(np.clip(ref, 0, 255)), atol=1.0)
    np.savez(tmp_path / "bad.npz", **{k: v[:10] for k, v in cal.items()})  # not square
    try:
        T.TaximRenderer(DEV, calib=tmp_path / "bad.npz")
    except ValueError as e:
        assert "expected" in str(e)
    else:
        raise AssertionError("a calibration of the wrong shape was accepted")
