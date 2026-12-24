# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""The Technic kit of the Steel for Kids examples: its geometry, its messages and the Newton model it builds.

No GPU and no simulation: the examples' own checks (``shelf check``) run Steel."""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from common.technic_kit import BATTERY_MASS, FOOT_RADIUS, HOLE, LAYER, MOTOR_MASS, Hole, Kit, TechnicError

SECTION = Path(__file__).parents[1] / "shelf" / "11_steel_for_kids"
# example -> (moving parts, loops, gear meshes)
EXAMPLES = {
    "technic_wiper": (3, 1, 0),
    "technic_pumpjack": (4, 1, 1),
    "technic_twin_pump": (6, 2, 1),  # two cranks, geared together
    "technic_reindeer": (49, 24, 0),  # 84 beams, 8 Jansen legs, pulling a sleigh
    "technic_chebyshev": (3, 1, 0),
    "technic_peaucellier": (9, 4, 0),
    "technic_schmidt": (9, 5, 0),  # three discs, six links, two of them redundant
    "technic_shaper": (5, 2, 0),  # a block slides along the lever, the ram through the frame
    "technic_oldham": (3, 1, 0),  # a cross block slides along two rods
}


def example_kit(name: str) -> Kit:
    spec = importlib.util.spec_from_file_location(f"technic_{name}", SECTION / name / "example.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Example.make_kit()


def wiper(side="up") -> Kit:
    kit = Kit("wiper")
    motor = kit.motor(0, 0)
    crank = motor.hole(2, angle=90, name="crank_pin")
    pivot = kit.pivot(6, 0, name="arm_pivot")
    elbow = kit.join(crank, 6, pivot, 4, side=side, name="elbow")
    kit.beam(motor.center, crank, name="crank")
    kit.beam(crank, elbow, name="push_beam")
    kit.beam(pivot, elbow, name="wiper_arm")
    return kit


@pytest.mark.parametrize("name", sorted(EXAMPLES))
def test_examples_check(name):
    """Every example turns a whole revolution of its slowest axle with one way to move and whole-hole beams."""
    kit = example_kit(name)
    report = kit.check()
    parts, loops, meshes = EXAMPLES[name]
    assert report["ways_to_move"] == 1
    assert report["bodies"] == parts
    assert report["loops"] == loops
    assert report["gears"] == 2 * meshes
    assert report["tightest_angle_deg"] > 10.0
    ref = kit.pose(0.0)
    for beam in kit.beams:
        assert 1 <= beam.length <= 14
        for hole in beam.holes[1:]:
            d = float(np.linalg.norm(ref[hole.index] - ref[beam.holes[0].index]))
            assert abs(d - round(d)) < 1e-9, f"{beam.name}: {d} holes"


def test_wiper_matches_closed_form():
    """The kit's four-bar against the law of cosines, written without the kit's construction code."""
    kit = wiper()
    kit.check()
    names = {p.name: i for i, p in enumerate(kit.points)}
    crank, ground, coupler, rocker = 2.0, 6.0, 6.0, 4.0
    for deg in range(0, 360, 5):
        th = math.pi / 2 + math.radians(deg)  # the crank starts straight up and turns counter-clockwise
        a = np.array([crank * math.cos(th), crank * math.sin(th)])
        to_pivot = np.array([ground, 0.0]) - a
        r = float(np.linalg.norm(to_pivot))
        # angle at the crank pin between the line to the pivot and the coupler (law of cosines), elbow above the line
        gamma = math.acos((coupler**2 + r**2 - rocker**2) / (2.0 * coupler * r))
        base = math.atan2(to_pivot[1], to_pivot[0])
        expect = a + coupler * np.array([math.cos(base + gamma), math.sin(base + gamma)])
        got = kit.pose(math.radians(deg))[names["elbow"]]
        assert np.linalg.norm(got - expect) < 1e-9, f"{deg} deg: {got} vs {expect}"


def test_pumpjack_gear_ratio():
    kit = example_kit("technic_pumpjack")
    kit.check()
    crank = kit.axles[1]
    assert kit._axle_ratios() == [1.0, pytest.approx(-1.0 / 3.0)]
    pin = next(i for i, p in enumerate(kit.points) if p.name == "crank_pin")
    start, after = kit.pose(0.0)[pin], kit.pose(math.radians(270.0))[pin]  # three quarters of a motor turn
    c = kit.pose(0.0)[crank.center.index]
    turned = math.atan2(*(after - c)[::-1]) - math.atan2(*(start - c)[::-1])
    assert math.degrees(turned) == pytest.approx(-90.0)  # the crank turned a quarter, the other way


@pytest.mark.parametrize(
    "build, words",
    [
        (lambda k, m: k.beam(m.hole(2, 90), k.pivot(5, 1)), "Beams come in whole holes"),
        (lambda k, m: k.join(m.hole(2, 90), 2, k.pivot(9, 0), 3), "too far for a 3-hole and a 4-hole beam"),
        (lambda k, m: k.join(m.hole(1, 0), 9, k.pivot(2, 0), 3), "too close for a 10-hole and a 4-hole beam"),
        (lambda k, m: k.mesh(m.gear(8), k.axle(3, 0).gear(24)), "they mesh at 2 holes"),
        (lambda k, m: m.gear(12), "no 12-tooth gear"),
        (lambda k, m: k.beam(k.pivot(0, 5), k.pivot(16, 5)), "longest beam is 15 holes"),
        (lambda k, m: k.beam(m.center, m.hole(2, 0), k.pivot(1, 1)), "off the line of the beam"),
        (lambda k, m: k.pivot(0.5, 0), "whole holes"),
        (lambda k, m: k.beam(m.center, m.hole(3, 0)), "no 4-hole beam.*Make it 3 or 5 holes"),
        (lambda k, m: k.motor(1, 1), "one motor"),
    ],
)
def test_messages_when_building(build, words):
    kit = Kit("oops")
    motor = kit.motor(0, 0)
    with pytest.raises(TechnicError, match=words):
        build(kit, motor)


def test_messages_when_checking():
    # the crank is too long for the beams: the motor cannot go all the way round (Grashof)
    kit = Kit("jam")
    motor = kit.motor(0, 0)
    a = motor.hole(2, angle=90)
    p = kit.pivot(3, 0)
    b = kit.join(a, 2, p, 2)
    kit.beam(motor.center, a)
    kit.beam(a, b)
    kit.beam(p, b)
    with pytest.raises(TechnicError, match="too far for a 3-hole and a 3-hole beam.*cannot turn all the way round"):
        kit.check()

    # the same beams with the pivot nearer: now the holes come too close together, and the message says so
    kit = Kit("pinch")
    motor = kit.motor(0, 0)
    a = motor.hole(2, angle=90)
    p = kit.pivot(2, 0)
    b = kit.join(a, 2, p, 4)
    kit.beam(motor.center, a)
    kit.beam(a, b)
    kit.beam(p, b)
    with pytest.raises(TechnicError, match="too close for a 3-hole and a 5-hole beam"):
        kit.check()

    # a 5-hole crank on the wiper: the crank and push beam line up flat, where the arm could flip either way
    kit = Kit("flat")
    motor = kit.motor(0, 0)
    a = motor.hole(4, angle=90)
    p = kit.pivot(6, 0)
    elbow = kit.join(a, 6, p, 4, side="up", name="elbow")
    kit.beam(motor.center, a)
    kit.beam(a, elbow)
    kit.beam(p, elbow, kit.along(p, elbow, 10))
    with pytest.raises(TechnicError, match="beams at elbow fold flat"):
        kit.check()

    # one beam short of a four-bar: floppy
    kit = Kit("floppy")
    motor = kit.motor(0, 0)
    a = motor.hole(2, angle=90)
    b = kit.join(a, 6, kit.pivot(6, 0), 4)
    kit.beam(motor.center, a)
    kit.beam(a, b, name="flap")
    with pytest.raises(TechnicError, match="floppy.*flap can still move while the motor holds still"):
        kit.check()

    # a beam from the crank pin straight to the frame would have to stretch as the crank turns
    kit = Kit("stretch")
    motor = kit.motor(0, 0)
    a = motor.hole(2, angle=90)
    kit.beam(motor.center, a)
    kit.beam(a, kit.pivot(0, 6))
    with pytest.raises(TechnicError, match="would have to stretch"):
        kit.check()

    # a gear on an axle that nothing turns
    kit = Kit("idle")
    motor = kit.motor(0, 0)
    kit.axle(5, 0).gear(24)
    with pytest.raises(TechnicError, match="Nothing turns"):
        kit.check()

    # a hole on the motor's arm with no arm
    kit = Kit("armless")
    motor = kit.motor(0, 0)
    a = motor.hole(2, angle=90)
    b = kit.join(a, 6, kit.pivot(6, 0), 4)
    kit.beam(a, b)
    with pytest.raises(TechnicError, match="there is no arm"):
        kit.check()


def test_twin_pump_pistons_take_turns():
    """The two axles slide along their guides only, half a turn apart, and match the slider-crank formula. The second
    crank turns the other way (two gears), so its pin starts at -90 degrees and goes clockwise."""
    kit = example_kit("technic_twin_pump")
    kit.check()
    names = {p.name: i for i, p in enumerate(kit.points)}
    for deg in range(0, 360, 15):
        pts = kit.pose(math.radians(deg))
        for side, centre, th in (("left", 0.0, math.radians(90 + deg)), ("right", 5.0, math.radians(-90 - deg))):
            x_pin, z_pin = centre + 2.0 * math.cos(th), 2.0 * math.sin(th)
            line_x = centre - 1.0 if side == "left" else centre + 1.0  # the cross block's pin hole, one hole out
            expect = z_pin + math.sqrt(6.0**2 - (line_x - x_pin) ** 2)  # rod of 6 holes (a 7-hole beam)
            got = pts[names[f"{side}_connector"]]
            assert got[0] == pytest.approx(line_x, abs=1e-12)
            assert got[1] == pytest.approx(expect, abs=1e-9)
    start = kit.pose(0.0)
    assert start[names["left_connector"]][1] - start[names["right_connector"]][1] == pytest.approx(
        4.0
    )  # one up, one down


def test_piston_messages():
    kit = Kit("far")
    pin = kit.motor(0, 0).hole(2, angle=180)
    with pytest.raises(TechnicError, match="cannot reach the line"):
        kit.slide(pin, 2, kit.guide(8, 0, direction="up"))

    kit = Kit("pump")
    motor = kit.motor(0, 0)
    pin = motor.hole(2, angle=0)
    kit.beam(motor.center, pin)
    guide = kit.guide(2, 10)
    connector = kit.slide(pin, 4, guide)
    kit.beam(pin, connector)
    kit.piston(guide, connector, length=3)  # too short: at the bottom of the stroke the axle drops out of the guide
    with pytest.raises(TechnicError, match="slides out of"):
        kit.check()


def test_side_words_pick_mirror_holes():
    up, down = wiper("up"), wiper("down")
    i = next(k for k, p in enumerate(up.points) if p.name == "elbow")
    assert up.pose(0.0)[i][1] > 0.0 > down.pose(0.0)[i][1]


@pytest.mark.parametrize("name", sorted(EXAMPLES))
def test_newton_model(name):
    """The model Steel gets: one articulation, the loops outside it with their anchors together, gears as mimics."""
    newton = pytest.importorskip("newton")
    import warp as wp

    wp.config.quiet = True
    kit = example_kit(name)
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    built = kit.build(builder)
    model = builder.finalize(device="cpu")
    parts, loops, meshes = EXAMPLES[name]
    assert model.body_count == parts + 1  # and the frame
    assert len(built.loop_joints) == loops
    assert model.articulation_count == 1
    in_tree = set(np.flatnonzero(model.joint_articulation.numpy() >= 0))
    assert not in_tree & set(built.loop_joints)
    assert built.motor_joint in in_tree and set(built.axle_joints) <= in_tree
    leader = model.joint_mimic_joint.numpy()  # -1: not a follower
    followers = np.flatnonzero(leader >= 0)
    assert len(followers) == meshes
    for j in followers:  # every geared axle follows the motor itself (Newton has no mimic chains)
        assert leader[j] == built.motor_joint
        k = built.axle_joints.index(int(j))
        assert model.joint_mimic_coeffs.numpy()[j, 1] == pytest.approx(built.axle_ratios[k])
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    body_q = state.body_q.numpy()
    np.testing.assert_allclose(body_q[:, :3], built.body_centers, atol=1e-6)
    for anchor, parent, child in built.loop_anchors:
        a = body_q[parent, :3] + (anchor - built.body_centers[parent])
        b = body_q[child, :3] + (anchor - built.body_centers[child])
        assert np.linalg.norm(a - b) < 1e-6
    # the kinematics put every part where the model starts
    np.testing.assert_allclose(kit.body_poses(built, 0.0), built.body_centers, atol=1e-12)
    # a quarter turn of the slowest axle moves the parts by a hole or more, so the check can tell a wrong pose
    moved = kit.body_poses(built, 0.5 * math.pi / min(abs(r) for r in built.axle_ratios))
    assert np.abs(moved[1:] - built.body_centers[1:]).max() > HOLE
    # every hole of every part is where the kinematics put it at the start, and far from where they put it later
    assert kit.hole_error(built, body_q[built.body_ids], 0.0) < 1e-6
    assert kit.hole_error(built, body_q[built.body_ids], 0.5 * math.pi / min(abs(r) for r in built.axle_ratios)) > HOLE


def test_hole_check_sees_a_part_turned_about_its_centre():
    """A crank through the motor axle with a hole either side is symmetric: turned half a turn about the axle, its
    centre stays put and only its holes move. Comparing centres would miss it; comparing holes must not."""
    newton = pytest.importorskip("newton")
    import warp as wp

    wp.config.quiet = True
    kit = Kit("symmetric_crank")
    motor = kit.motor(0, 0)
    crank = motor.hole(2, angle=90, name="crank_pin")
    pivot = kit.pivot(6, 0)
    elbow = kit.join(crank, 6, pivot, 4, side="up", name="elbow")
    kit.beam(crank, motor.center, motor.hole(2, angle=270), name="crank")
    kit.beam(crank, elbow)
    kit.beam(pivot, elbow)
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    built = kit.build(builder)
    model = builder.finalize(device="cpu")
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    body_q = state.body_q.numpy()[built.body_ids].copy()
    crank = 1 + kit.motor_axle.index  # the crank beam rides on the motor's axle
    x, y, z, w = body_q[crank, 3:]
    body_q[crank, 3:] = (z, w, -x, -y)  # half a turn about the axle (world y) on top of how it sits: (0, 1, 0, 0) * q
    assert np.linalg.norm(body_q[crank, :3] - kit.body_poses(built, 0.0)[crank]) < 1e-6
    assert kit.hole_error(built, body_q, 0.0) == pytest.approx(4 * HOLE, rel=1e-4)  # its crank pin swapped sides


def test_ldraw_reader(tmp_path):
    """Subfiles are placed by their matrix, quads split in two, and a mirrored subfile keeps its outside out."""
    from common import ldraw

    (tmp_path / "parts" / "s").mkdir(parents=True)
    (tmp_path / "p").mkdir()
    (tmp_path / "p" / "tri.dat").write_text("0 BFC CERTIFY CCW\n3 16 0 0 0 1 0 0 0 1 0\n")
    (tmp_path / "p" / "quad.dat").write_text("0 BFC CERTIFY CW\n4 16 0 0 0 0 1 0 1 1 0 1 0 0\n")
    (tmp_path / "parts" / "s" / "half.dat").write_text("1 16 0 0 0 1 0 0 0 1 0 0 0 1 tri.dat\n")
    (tmp_path / "parts" / "demo.dat").write_text(
        "0 BFC CERTIFY CCW\n"
        "1 16 10 0 0 1 0 0 0 1 0 0 0 1 s\\half.dat\n"  # moved 10 along x
        "1 16 0 0 0 -1 0 0 0 1 0 0 0 1 tri.dat\n"  # mirrored in x: wound the other way
        "1 16 0 0 5 1 0 0 0 1 0 0 0 1 quad.dat\n"
    )
    v, f = ldraw.load("DEMO.dat", tmp_path)
    tris = v[f]
    assert tris.shape == (4, 3, 3)
    np.testing.assert_allclose(tris[0], [[10, 0, 0], [11, 0, 0], [10, 1, 0]])
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    np.testing.assert_allclose(normals[:2], [[0, 0, 1], [0, 0, 1]])  # the mirror image still faces +z
    np.testing.assert_allclose(normals[2:], [[0, 0, 1], [0, 0, 1]])  # the CW quad, turned round to face +z
    assert np.all(tris[2:, :, 2] == 5)
    with pytest.raises(FileNotFoundError, match="missing.dat"):
        ldraw.load("missing.dat", tmp_path)

    # INVERTNEXT turns the next subfile inside out; a mirror inside an inverted subfile turns it back
    (tmp_path / "parts" / "s" / "mirror.dat").write_text("1 16 0 0 0 -1 0 0 0 1 0 0 0 1 tri.dat\n")
    (tmp_path / "parts" / "inv.dat").write_text(
        "0 BFC CERTIFY CCW\n"
        "0 BFC INVERTNEXT\n1 16 0 0 0 1 0 0 0 1 0 0 0 1 tri.dat\n"  # inverted: faces -z
        "1 16 0 0 0 1 0 0 0 1 0 0 0 1 tri.dat\n"  # only the next one: faces +z
        "0 BFC INVERTNEXT\n1 16 0 0 0 1 0 0 0 1 0 0 0 1 s\\mirror.dat\n"  # mirrored and inverted: faces -z
    )
    v, f = ldraw.load("inv.dat", tmp_path)
    tris = v[f]
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    np.testing.assert_allclose(normals[:, 2], [-1, 1, -1])


def test_frame_beams_with_axles_sliding_through_sit_with_the_axles():
    """The teal beam and both axles sliding through it are in one layer, so both axles pass through its holes."""
    kit = example_kit("technic_twin_pump")
    kit.check()
    teal = next(b for b in kit.beams if b.name == "teal_beam")
    assert [q.layer for q in kit.pistons] == [teal.layer, teal.layer]
    for q in kit.pistons:  # and in front of the rods that push them
        assert all(q.layer > b.layer for b in kit.beams if q.pin in b.holes)


@pytest.mark.parametrize("name", sorted(EXAMPLES))
def test_real_parts_change_only_the_drawing(name):
    """Drawn with real parts, the machines have the same bodies and joints as with simple shapes."""
    from common import ldraw

    root = ldraw.library()
    newton = pytest.importorskip("newton")
    import warp as wp

    wp.config.quiet = True
    models = []
    for parts in (None, root):
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        example_kit(name).build(builder, parts=parts)
        models.append(builder.finalize(device="cpu"))
    simple, real = models
    assert real.shape_count > 0
    for attr in ("body_mass", "body_inertia", "body_q", "joint_type", "joint_X_p", "joint_X_c", "joint_axis"):
        np.testing.assert_array_equal(getattr(simple, attr).numpy(), getattr(real, attr).numpy(), err_msg=attr)


def test_real_parts_for_a_tall_frame():
    """A post taller than two 15-hole beams is built from as many overlapping beams as it needs."""
    from common import ldraw

    root = ldraw.library()
    newton = pytest.importorskip("newton")
    kit = wiper("up")
    kit.beam(kit.pivot(0, 40), kit.pivot(0, 42))
    kit.check()
    kit.build(newton.ModelBuilder(up_axis=newton.Axis.Z), parts=root)


def test_triangles_are_one_part():
    """Three beams pinned corner to corner cannot change shape: the kit makes them one part, with no loop to solve."""
    kit = Kit("triangle")
    motor = kit.motor(0, 0)
    a = motor.hole(2, angle=90)
    p = kit.pivot(6, 0)
    elbow = kit.join(a, 6, p, 4, side="up", name="elbow")
    tip = kit.join(p, 4, elbow, 4, side="up", name="tip")  # a triangle on the arm: p, elbow, tip
    kit.beam(motor.center, a, name="crank")
    kit.beam(a, elbow, name="push")
    kit.beam(p, elbow, name="arm")
    kit.beam(elbow, tip, name="brace")
    kit.beam(p, tip, name="strut")
    report = kit.check()
    assert report["bodies"] == 3  # the axle, the push beam, the triangle
    assert report["loops"] == 1
    assert report["ways_to_move"] == 1
    comp = kit._compile()
    triangle = comp.body_of_beam[[b.name for b in kit.beams].index("arm")]
    assert sorted(kit.beams[k].name for k in comp.bodies[triangle]["beams"]) == ["arm", "brace", "strut"]


def test_turned_reads_side_words_with_the_motor_turned_back():
    """A leg on a crank pin half a turn on, described inside kit.turned(180) with the same words, is the same leg
    half a turn later; without turned it is the other way of putting the leg together."""

    def leg(kit, pin, pivot, tag):
        knee = kit.join(pin, 14, pivot, 10, side="up", name=f"{tag}_knee")
        shin = kit.join(pin, 12, pivot, 8, side="down", name=f"{tag}_shin")
        return knee, shin

    kit = Kit("legs")
    motor = kit.motor(0, 0)
    pivot = kit.pivot(-9, -1)
    up, down = motor.hole(4, angle=90, name="up"), motor.hole(4, angle=270, name="down")
    first = leg(kit, up, pivot, "first")
    with kit.turned(180):
        second = leg(kit, down, pivot, "second")
    other = leg(kit, down, pivot, "other")
    for deg in range(0, 360, 15):
        now, later = kit.pose(math.radians(deg)), kit.pose(math.radians(deg + 180))
        for a, b in zip(first, second, strict=True):
            np.testing.assert_allclose(now[a.index], later[b.index], atol=1e-9)
    ref = kit.pose(math.pi)
    assert np.linalg.norm(ref[first[0].index] - ref[other[0].index]) > 1.0


def test_walker_messages():
    kit = Kit("feet")
    motor = kit.motor(0, 0)
    p = kit.pivot(6, 0)
    with pytest.raises(TechnicError, match="hole in the frame"):
        kit.foot(p)
    a = motor.hole(2, angle=90)
    kit.foot(a)
    with pytest.raises(TechnicError, match="a foot already"):
        kit.foot(a)
    with kit.back(), pytest.raises(TechnicError, match="Pistons go on the front"):
        kit.piston(kit.guide(0, 3), a)


def test_walker_model():
    """A machine with feet: a free frame carrying the motor and battery box, legs on both faces, the lowest foot on
    the floor, and feet that touch only the floor."""
    newton = pytest.importorskip("newton")
    import warp as wp

    wp.config.quiet = True
    kit = example_kit("technic_reindeer")
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    built = kit.build(builder)
    model = builder.finalize(device="cpu")
    assert built.free and len(built.feet) == 8
    assert model.joint_type.numpy()[0] == int(newton.JointType.FREE)
    assert model.body_mass.numpy()[built.body_ids[0]] == pytest.approx(MOTOR_MASS + BATTERY_MASS)
    groups = model.shape_collision_group.numpy()
    colliding = np.flatnonzero(model.shape_flags.numpy() & int(newton.ShapeFlags.COLLIDE_SHAPES))
    assert len(colliding) == 8 and len(set(groups[colliding])) == 8  # each foot alone in its group
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    body_q = state.body_q.numpy()
    bottoms = [body_q[slot, 2] + offset[2] - FOOT_RADIUS for slot, offset in built.feet]
    assert min(bottoms) == pytest.approx(0.0, abs=1e-7)  # float32 poses
    # the back legs are behind the frame plates and the front ones in front of them
    plates = kit._plates()
    assert len(plates) == 2
    for k, b in enumerate(kit.beams):
        y = kit._y(b)
        assert (y > plates[1]) if b.face else (y < plates[0]), b.name
    assert {b.face for b in kit.beams} == {0, 1}


def test_parts_are_scored_where_they_sit_on_the_frame():
    """A walker's parts are checked against the kinematics with the frame's own motion taken out."""
    from types import SimpleNamespace

    from common.technic_example import TechnicExample, quat_multiply
    from common.technic_kit import quat_rotate

    rng = np.random.default_rng(1)
    centers = rng.normal(size=(5, 3))
    poses = np.zeros((1, 5, 7))
    poses[0, :, :3] = centers
    poses[0, :, 3:] = rng.normal(size=(5, 4))
    poses[0, :, 3:] /= np.linalg.norm(poses[0, :, 3:], axis=1, keepdims=True)
    poses[0, 0, 3:] = (0.0, 0.0, 0.0, 1.0)  # the frame at its build pose
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    shift = rng.normal(size=3)
    moved = poses.copy()  # the whole machine carried somewhere else
    moved[0, :, :3] = shift + quat_rotate(np.broadcast_to(q, (5, 4)), centers - centers[0]) + centers[0]
    moved[0, :, 3:] = quat_multiply(np.broadcast_to(q, (5, 4)), poses[0, :, 3:])
    example = SimpleNamespace(built=SimpleNamespace(body_centers=centers))
    back = TechnicExample._on_frame(example, moved)
    np.testing.assert_allclose(back[..., :3], poses[..., :3], atol=1e-12)
    np.testing.assert_allclose(np.abs(np.einsum("wbk,wbk->wb", back[..., 3:], poses[..., 3:])), 1.0, atol=1e-12)


def test_a_beam_has_one_hole_in_one_place():
    """Two holes in the same place on one beam would pin two parts together at a single point as if at two."""
    kit = Kit("twice")
    motor = kit.motor(0, 0)
    a = motor.hole(2, angle=90)
    p = kit.pivot(6, 0)
    elbow = kit.join(a, 6, p, 4, name="elbow")
    again = kit.join(a, 6, p, 4, name="again")
    with pytest.raises(TechnicError, match="elbow and again are in the same place"):
        kit.beam(a, elbow, again)


def test_hole_check_sees_a_part_tip_out_of_the_board():
    """A part that tips about its centre moves the holes in its front and back layers most; the check measures them
    where they are, at the depth of each beam."""
    newton = pytest.importorskip("newton")
    import warp as wp

    from common.technic_kit import quat_rotate

    wp.config.quiet = True
    kit = example_kit("technic_reindeer")
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    built = kit.build(builder)
    model = builder.finalize(device="cpu")
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    body_q = state.body_q.numpy()[built.body_ids].copy()
    k = 1 + kit.motor_axle.index  # the motor's axle: a crank on each face, 9 layers apart
    angle = math.radians(1.0)
    q = np.array([math.sin(0.5 * angle), 0.0, 0.0, math.cos(0.5 * angle)])  # a tip about x through its centre
    body_q[k, 3:] = q
    comp = kit._compile()
    c0 = built.body_centers[k]
    worst = 0.0
    for j in comp.bodies[k]["beams"]:
        for h in kit.beams[j].holes:
            p = kit.world(kit.pose(0.0)[h.index], kit._y(kit.beams[j]))
            worst = max(worst, float(np.linalg.norm(quat_rotate(q, p - c0) - (p - c0))))
    assert worst > 0.5e-3  # the back crank's holes move more than the bound
    assert kit.hole_error(built, body_q, 0.0) == pytest.approx(worst, rel=1e-4)  # float32 poses


def test_walk_scores():
    """How far the frame walked (the worst world), how far it tipped and how deep a foot went into the floor."""
    from types import SimpleNamespace

    from common.technic_example import TechnicExample

    tilt = math.radians(30.0)
    body_q = np.zeros((2, 2, 7))
    body_q[:, :, 6] = 1.0
    body_q[0, 0, :3] = (0.5, 0.0, 0.1)
    body_q[1, 0, :3] = (-0.2, 0.0, 0.1)  # the other world walked the other way, and less far
    body_q[1, 0, 3:] = (math.sin(0.5 * tilt), 0.0, 0.0, math.cos(0.5 * tilt))
    body_q[:, 1, :3] = (0.0, 0.0, FOOT_RADIUS - 0.003)  # a foot 3 mm into the floor
    example = SimpleNamespace(
        world_count=2,
        built=SimpleNamespace(feet=[(1, np.zeros(3))]),
        _start=np.zeros((2, 3)),
        _scores={"walk": 0.0, "tilt": 0.0, "sink": 0.0},
    )
    TechnicExample._score_walk(example, body_q)
    s = example._scores
    assert s["walk"] == pytest.approx(0.2)
    assert s["tilt"] == pytest.approx(30.0)
    assert s["sink"] == pytest.approx(0.003)


def test_reindeer_sleigh_hangs_from_the_frame():
    """The tow bar and the sleigh are tree joints in the reindeer's articulation (a ball at the hitch, a hinge at the
    sleigh), so they add no loops; the presents are free bodies after them. The machine's bodies stay first."""
    newton = pytest.importorskip("newton")
    import types

    import warp as wp

    wp.config.quiet = True
    spec = importlib.util.spec_from_file_location("technic_reindeer", SECTION / "technic_reindeer" / "example.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    example = module.Example(newton.viewer.ViewerNull(), types.SimpleNamespace(test=True, world_count=2))
    model, built = example.model, example.built
    n = len(built.body_ids)
    assert built.body_ids == list(range(n))
    assert example.body_count == n + 2 + 3  # the bar, the sleigh, three presents
    labels = list(model.joint_label)[: example.joint_count]
    hitch, hinge = labels.index("hitch"), labels.index("sleigh_hinge")
    types_ = model.joint_type.numpy()
    assert types_[hitch] == int(newton.JointType.BALL) and types_[hinge] == int(newton.JointType.REVOLUTE)
    art = model.joint_articulation.numpy()
    assert art[hitch] == art[hinge] == art[built.motor_joint]  # in the reindeer's tree, not a loop
    assert len(built.loop_anchors) == EXAMPLES["technic_reindeer"][1]
    q = example.state_0.body_q.numpy().reshape(2, -1, 7).copy()  # on a CPU, numpy() is a live view
    sleigh = q[:, example._sleigh_slot]
    for k in example._present_slots:  # every present starts in the tray, above its floor
        assert np.all(np.abs(q[:, k, :2] - sleigh[:, :2]) < np.array([module.LONG, module.WIDE]) * module.HOLE)
        assert np.all(q[:, k, 2] > sleigh[:, 2])
    example._score()
    assert example._scores["present_out"] == 0.0
    for dz in (-0.1, 0.1):  # through the floor, or flown up out of the tray: either way it fell out
        moved = example.state_0.body_q.numpy().copy()
        moved.reshape(2, -1, 7)[1, example._present_slots[0], 2] += dz
        example.state_0.body_q.assign(moved)
        example._scores["present_out"] = 0.0
        example._score()
        assert example._scores["present_out"] > 0.05
        example.state_0.body_q.assign(q.reshape(-1, 7))


def test_parts_draws_only_real_beams():
    """Parts draws a beam only between end holes a whole number of holes apart, in a size Technic makes."""
    newton = pytest.importorskip("newton")
    from common.technic_kit import Parts

    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    body = builder.add_body(mass=0.01)
    parts = Parts(builder)
    origin = np.zeros(3)
    parts.beam(body, origin, (0.0, 0.0, 0.0), (4 * HOLE, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0))  # 5 holes
    assert builder.shape_count == 1
    with pytest.raises(TechnicError, match="3.50 holes apart"):
        parts.beam(body, origin, (0.0, 0.0, 0.0), (3.5 * HOLE, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0))
    with pytest.raises(TechnicError, match="a 4-hole beam"):  # a 5-hole beam, but no 4-hole one
        parts.beam(body, origin, (0.0, 0.0, 0.0), (3 * HOLE, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0))
    with pytest.raises(TechnicError, match="longest Technic axle is 16 holes"):
        parts.axle(body, origin, (0.0, 0.0, 0.0), (0.0, 16 * LAYER, 0.0))  # 17 holes


@pytest.mark.parametrize("name", sorted(EXAMPLES))
def test_no_two_parts_pass_through_each_other(name):
    """Real parts can build every example: over a whole turn of the motor, no beam, pin, axle or gear passes through
    another, with each at the depth the kit stacks it."""
    assert example_kit(name).clashes() == []


def test_a_clash_no_stacking_can_fix_is_an_error():
    """A crank through the motor axle with a pin either side, and a rod on each pin that swings across the axle and
    the other pin: the axle and both pins reach the crank, so some rod always hits one. The kit says which two hit."""
    kit = Kit("crossing_rods")
    motor = kit.motor(0, 0)
    left, right = motor.hole(2, angle=180, name="left_crank_pin"), motor.hole(2, angle=0, name="right_crank_pin")
    kit.beam(left, motor.center, right, name="crank")
    for side, pin, x, beside in (("left", left, -2, 1), ("right", right, 2, -1)):
        guide = kit.guide(x, 10, direction="up", name=f"{side}_guide")
        block = kit.slide(pin, 6, guide, side="up", beside=beside, name=f"{side}_block")
        kit.beam(pin, block, name=f"{side}_rod")
        kit.piston(guide, block, length=9, name=f"{side}_axle")
    with pytest.raises(TechnicError, match=r"_rod and (the pin at \w+_crank_pin|motor's axle) pass through each other"):
        kit.check()


def test_gears_sit_behind_the_beams_on_their_axle():
    """A gear takes the layer between the frame and the beams on its axle, the same layer as the gear it meshes
    with, and the axle reaches from the frame to the front of its front-most beam."""
    kit = example_kit("technic_pumpjack")
    comp = kit._compile()
    gears, fronts = kit._gear_centres(comp), kit._gear_planes(comp)
    assert len(set(gears.values())) == 1  # the two meshed gears, in one layer
    for ax in kit.axles:
        on = [kit.beams[k] for k in kit._on_axle(comp.bodies, ax)]
        if on:
            assert gears[ax.index] > max(kit._y(b) for b in on)  # behind every beam on it (+y is away from the viewer)
            assert fronts[ax.index] == pytest.approx(min(kit._y(b) for b in on) - 0.5 * LAYER)


def test_a_crank_web_turns_with_the_axle_but_does_not_hold_it():
    """The reindeer's crankshaft: an arm on the axle to one crank pin, a web from it across to the other. The web is part
    of the crank, and the axle stops at the arm, so the links on the first pin swing across its line."""
    kit = example_kit("technic_reindeer")
    comp = kit._compile()
    names = [b.name for b in kit.beams]
    motor = kit.motor_axle
    on = {names[k] for k in kit._on_axle(comp.bodies, motor)}
    assert {"front_web", "back_web"} <= {names[k] for k in comp.bodies[1 + motor.index]["beams"]}
    assert on == {"front_crank", "back_crank"}


def pumpjack(extra_gear: int | None = None, big: int = 24, small: int = 8) -> Kit:
    """The pumpjack's gearbox and crank, with ``extra_gear`` teeth more on the motor's axle."""
    kit = Kit("gearbox")
    motor = kit.motor(0, -(small + big) // 16)
    crank = kit.axle(0, 0, name="crank_axle")
    kit.mesh(motor.gear(small), crank.gear(big))
    if extra_gear:
        motor.gear(extra_gear)
    crank_pin = crank.hole(2, angle=90, name="crank_pin")
    post = kit.pivot(-4, 8, name="post")
    tail = kit.join(crank_pin, 8, post, 5, side="right", name="tail")
    kit.beam(crank.center, crank_pin, name="crank")
    kit.beam(crank_pin, tail, name="pitman")
    kit.beam(tail, post, kit.along(post, tail, -5), name="walking_beam")
    return kit


def test_beams_of_one_part_sit_in_different_layers():
    """Beams pinned into one stiff part still meet at their holes: a triangle's three beams take three layers, and
    two beams from the motor's axle to one crank pin take two."""
    kit = example_kit("technic_reindeer")
    kit.check()
    layer = {b.name: (b.face, b.layer) for b in kit.beams}
    for leg in ("front0_left", "front180_right", "back0_right", "back180_left"):
        for triangle in ("bde", "ghi"):
            assert len({layer[f"{leg}_{x}"] for x in triangle}) == 3
    kit = Kit("double_crank")
    motor = kit.motor(0, 0)
    crank = motor.hole(2, angle=90, name="crank_pin")
    pivot = kit.pivot(6, 0)
    elbow = kit.join(crank, 6, pivot, 4, side="up", name="elbow")
    kit.beam(motor.center, crank, name="crank")
    kit.beam(crank, elbow)
    kit.beam(pivot, elbow)
    kit.beam(motor.center, crank, name="second_crank")
    kit.check()
    assert kit.beams[0].layer != kit.beams[-1].layer
    assert kit.clashes() == []


def test_only_the_two_gears_of_a_mesh_may_overlap():
    """A 16-tooth gear added on the motor's axle sits in the plane of the 24-tooth gear it does not mesh with, and
    reaches into it: that is a clash, even though the motor's 8-tooth gear meshes with the 24."""
    pumpjack().check()
    with pytest.raises(TechnicError, match="16-tooth gear on motor"):
        pumpjack(extra_gear=16).check()


def test_a_clash_with_no_beam_to_move_is_still_named():
    """Gears are not stacked by the search: a 40-tooth gear on the motor that reaches the other axle is an error
    naming both, not a crash."""
    with pytest.raises(TechnicError, match="40-tooth gear on motor.*pass through each other"):
        pumpjack(extra_gear=40, big=16, small=16).check()


def test_the_clearance_check_puts_the_frame_where_build_does():
    """The search sets the frame's depth from every layer, as build does, so asking for the clashes after building
    moves nothing (here a wiper built on the back of the frame)."""
    newton = pytest.importorskip("newton")
    kit = Kit("back_wiper")
    with kit.back():
        motor = kit.motor(0, 0)
        crank = motor.hole(2, angle=90, name="crank_pin")
        pivot = kit.pivot(6, 0, name="arm_pivot")
        elbow = kit.join(crank, 6, pivot, 4, side="up", name="elbow")
        kit.beam(motor.center, crank)
        kit.beam(crank, elbow)
        kit.beam(pivot, elbow)
    kit.build(newton.ModelBuilder(up_axis=newton.Axis.Z))
    built_at = kit._frame_y
    assert kit.clashes() == []
    assert kit._frame_y == built_at


@pytest.mark.parametrize("name", sorted(EXAMPLES))
def test_axles_are_checked_as_long_as_the_real_part(name):
    """The clearance check and the real-parts drawing use one axle: a real length, flush with the front of its
    front-most beam, long enough to reach the back of every beam on it."""
    from common.technic_kit import AXLE_PARTS

    kit = example_kit(name)
    comp = kit._compile()
    clear = kit._clearance
    lo, hi = clear.depths()
    for part, ax in zip(clear.axles, kit.axles, strict=True):
        front, back, holes = kit._axle_extent(comp.bodies, ax, kit._frame_y)
        assert holes in AXLE_PARTS
        assert (lo[part], hi[part]) == (front, back)
        assert back - front == pytest.approx(holes * LAYER)
        assert back >= kit._axle_back(comp, ax, kit._frame_y) - 1e-9


def test_a_flat_guide_beam_is_held_at_both_ends():
    """The twin pump's teal beam lies flat (its holes along the sliding axles), so no frame pin can hold it. Under
    each end hole that no axle slides through, a cross block on an axle from a frame post holds it with an upright
    pin, outward where it can be, never under a sliding axle; and the clearance check includes those parts."""
    kit = example_kit("technic_twin_pump")
    comp = kit._compile()
    supports = kit._guide_supports(comp.sweep[0])
    assert [(h.tolist(), b.tolist(), p.tolist()) for _, h, b, p in supports] == [
        ([-1.0, 10.0], [-1.0, 9.0], [-2.0, 9.0]),  # the beam's left end, its post one hole further out
        ([4.0, 10.0], [4.0, 9.0], [3.0, 9.0]),  # the right end is a guide: the last free hole, its post inward
    ]
    names = {p.name: i for i, p in enumerate(kit.points)}
    assert kit._on_flat_guide_beam(names["teal_end"], comp.sweep[0])  # no post of its own
    assert len(kit._clearance.supports) == 3 * len(supports) and kit.clashes() == []


def flat_guide_kit(motor_at, holes) -> Kit:
    """A crank on a motor at ``motor_at``, and a flat frame beam along the frame holes ``holes``: (x, z, kind)."""
    kit = Kit("flat_guide")
    motor = kit.motor(*motor_at)
    kit.beam(motor.center, motor.hole(2, angle=-90), name="crank")
    points = [kit.guide(x, z) if kind == "guide" else kit.pivot(x, z) for x, z, kind in holes]
    kit.beam(*points, name="flat_beam")
    return kit


def test_a_support_is_checked_against_moving_axles():
    """A flat beam's support is part of the frame, but a motor's axle turns in the frame: a support axle on the motor
    axle's line is a clash, not a pin in its hole."""
    flat_guide_kit((-6, 0), [(-1, 10, "pivot"), (0, 10, "guide"), (1, 10, "pivot")]).check()
    with pytest.raises(TechnicError, match="support under flat_beam"):
        flat_guide_kit((-2, 9), [(-1, 10, "pivot"), (0, 10, "guide"), (1, 10, "pivot")]).check()


def test_a_flat_beam_with_no_room_for_a_support_is_an_error():
    """The only free hole is between two sliding axles: a support under it would sit under one of them."""
    with pytest.raises(TechnicError, match="flat_beam lies flat.*Make it a hole longer"):
        flat_guide_kit((-6, 0), [(-1, 10, "guide"), (0, 10, "pivot"), (1, 10, "guide")]).check()


def test_a_support_axle_reaches_through_both_layers_of_a_post():
    """A frame post is beams overlapping front and back, so the support's axle reaches through both, and it is a real
    axle: flush with the cross block's front."""
    from common.technic_kit import AXLE_PARTS, BEAM

    kit = example_kit("technic_twin_pump")
    kit.check()
    for k, *_ in kit._guide_supports(kit._compile().sweep[0]):
        y = kit._y(kit.beams[k])
        front, back, holes = kit._support_axle(y, kit._frame_y)
        assert holes in AXLE_PARTS and back - front == pytest.approx(holes * LAYER)
        assert front == pytest.approx(y - 0.5 * LAYER) and back >= kit._frame_y + LAYER + 0.5 * BEAM


def test_parts_sizes_an_axle_up_between_holes():
    """An axle across 15.25 layers needs 17 holes to reach both ends: more than the longest axle."""
    newton = pytest.importorskip("newton")
    from common.technic_kit import Parts

    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    body = builder.add_body(mass=0.01)
    parts = Parts(builder)
    parts.axle(body, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 15.0 * LAYER, 0.0))  # 16 holes: fine
    with pytest.raises(TechnicError, match="A 17-hole axle"):
        parts.axle(body, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 15.25 * LAYER, 0.0))


def test_the_bundled_ldraw_parts_are_every_part_the_kit_draws(monkeypatch):
    """Every part the kit can draw loads from the bundled LDraw files, and each bundled file is used by one."""
    from common import ldraw
    from common.technic_kit import AXLE_PARTS, BEAM_PARTS, BRICK_PARTS, GEAR_PARTS

    monkeypatch.delenv("LDRAWDIR", raising=False)
    assert ldraw.library() == ldraw.BUNDLED
    used = set()
    find = ldraw._find

    def recording(name, root):
        path = find(name, root)
        used.add(path.relative_to(ldraw.BUNDLED).as_posix())
        return path

    monkeypatch.setattr(ldraw, "_find", recording)
    ldraw._triangles.cache_clear()
    numbers = {*BEAM_PARTS.values(), *AXLE_PARTS.values(), *GEAR_PARTS.values(), *BRICK_PARTS.values()}
    # pins, a cross block, a pin with a cross hole and an axle with a pin hole (blocks and rods), motor, battery
    for number in sorted(numbers | {"2780", "6558", "6536", "15100", "22961", "58119", "58120"}):
        _, faces = ldraw.load(f"{number}.dat", ldraw.BUNDLED)
        assert len(faces) > 0, number
    ldraw._triangles.cache_clear()
    bundled = {p.relative_to(ldraw.BUNDLED).as_posix() for p in ldraw.BUNDLED.rglob("*.dat")}
    assert used == bundled


def test_ldrawdir_must_name_a_library(monkeypatch, tmp_path):
    from common import ldraw

    monkeypatch.setenv("LDRAWDIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="has no 'parts' folder"):
        ldraw.library()
    (tmp_path / "parts").mkdir()
    assert ldraw.library() == tmp_path


def test_the_skild_mark_on_a_present_covers_its_outline():
    """The mark's triangles cover each outline exactly, and the slab sits just outside the present's side."""
    spec = importlib.util.spec_from_file_location("technic_reindeer", SECTION / "technic_reindeer" / "example.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    outlines = module._mark_outlines()
    assert len(outlines) == 2
    height = max(p[:, 1].max() for p in outlines) - min(p[:, 1].min() for p in outlines)
    assert height == pytest.approx(module.MARK_HEIGHT)
    for poly in outlines:
        tris = module._ear_clip(poly)
        assert len(tris) == len(poly) - 2
        covered = sum(module._area(poly[list(t)]) for t in tris)
        assert covered == pytest.approx(module._area(poly), rel=1e-9)
    pytest.importorskip("newton")
    for side in (-1.0, 1.0):
        y = side * module._mark_mesh(side).vertices[:, 1]
        assert y.min() > module.PRESENT - 0.0002 and y.max() < module.PRESENT + 0.0005


def pose_of(kit: Kit, name: str, motor_angle: float) -> np.ndarray:
    return kit.pose(motor_angle)[next(i for i, p in enumerate(kit.points) if p.name == name)]


def test_chebyshev_foot_runs_straight_for_half_a_turn():
    """Chebyshev's lambda linkage: the foot stays on one line for half of every turn, and leaves it for the rest."""
    kit = example_kit("technic_chebyshev")
    z = np.array([pose_of(kit, "foot", th)[1] for th in np.linspace(0.0, 2.0 * math.pi, 361)])
    flat = np.abs(z - z.max()) < 0.03  # [holes] within 0.24 mm of the top line
    assert 0.45 < flat.mean() < 0.6
    assert z.max() - z.min() > 1.5  # and the foot lifts well away from it on the way back


def test_peaucellier_pen_draws_a_straight_line():
    """The Peaucellier-Lipkin inversor turns the inner corner's circle (through the anchor) into a straight line:
    the pen stays at x = (8 * 8 - 4 * 4) / (2 * 3) = 8 holes while it goes up and down by several holes."""
    kit = example_kit("technic_peaucellier")
    pen = np.array([pose_of(kit, "pen", th) for th in np.linspace(0.0, 2.0 * math.pi, 361)])
    np.testing.assert_allclose(pen[:, 0], 8.0, atol=1e-9)
    assert np.ptp(pen[:, 1]) > 6.0


def disc_angle(kit, a, b, th):
    u = pose_of(kit, b, th) - pose_of(kit, a, th)
    return math.atan2(u[1], u[0])


@pytest.mark.parametrize(
    ("name", "input_pair", "output_pair"),
    [
        ("technic_schmidt", ("in_a", "in_b"), ("out_a", "out_b")),
        ("technic_oldham", ("in_0", "in_180"), ("out_a", "out_b")),
    ],
)
def test_couplings_turn_the_output_with_the_input(name, input_pair, output_pair):
    """A Schmidt and an Oldham coupling turn the output shaft exactly with the input, though they are not in line."""
    kit = example_kit(name)
    kit.check()
    for th in np.linspace(0.0, 2.0 * math.pi, 73):
        turn = disc_angle(kit, *output_pair, th) - disc_angle(kit, *output_pair, 0.0)
        expect = disc_angle(kit, *input_pair, th) - disc_angle(kit, *input_pair, 0.0)
        assert math.remainder(turn - expect, 2.0 * math.pi) == pytest.approx(0.0, abs=1e-9)


def test_oldham_block_runs_round_its_circle_twice_a_turn():
    """The cross block sits where the rods cross: on the circle whose diameter joins the two shafts."""
    kit = example_kit("technic_oldham")
    ths = np.linspace(0.0, 2.0 * math.pi, 361)
    block = np.array([pose_of(kit, "block", th) for th in ths])
    centre = 0.5 * (pose_of(kit, "output", 0.0) + np.zeros(2))
    np.testing.assert_allclose(np.linalg.norm(block - centre, axis=1), 0.5 * math.hypot(3, 1), atol=1e-9)
    turns = np.unwrap(np.arctan2(*(block - centre)[:, ::-1].T))
    assert abs(turns[-1] - turns[0]) == pytest.approx(4.0 * math.pi, abs=1e-6)


def test_shaper_returns_faster_than_it_pushes():
    """The quick return: the lever turns back while the crank's pin is on the near side of its circle, which is
    2 acos(r / d) of a turn (crank r = 2 holes, the lever's pivot d = 5 holes from the motor), and the ram with it."""
    kit = example_kit("technic_shaper")
    ths = np.linspace(0.0, 2.0 * math.pi, 3601)
    x = np.array([pose_of(kit, "ram_pin", th)[0] for th in ths])
    push = (np.diff(x) < 0).mean()
    assert push == pytest.approx(1.0 - math.acos(2.0 / 5.0) / math.pi, abs=0.002)
    assert push / (1.0 - push) == pytest.approx(1.71, abs=0.02)


def test_parallel_is_the_fourth_corner():
    kit = Kit("p")
    motor = kit.motor(0, 0)
    a = motor.hole(2, angle=30, name="a")
    c = kit.pivot(5, 1, name="c")
    d = kit.parallel(motor.center, a, c, name="d")
    for th in (0.0, 1.0, 2.5):
        np.testing.assert_allclose(pose_of(kit, d.name, th), pose_of(kit, "c", th) + pose_of(kit, "a", th), atol=1e-12)


def test_a_front_pin_reaches_the_front_frame():
    """A pivot from the front frame: its pin reaches forward to a bar in front of every layer, not back to the frame,
    and other parts may pass behind it but not in front."""
    kit = example_kit("technic_schmidt")
    comp = kit._compile()
    front = kit._front_frame_y()
    assert front < min(kit._y(b) for b in kit.beams)
    i = next(i for i, p in enumerate(kit.points) if p.name == "output")
    joint = next(j for j in comp.joints if j[0] == i)
    lo, hi = kit._pin_span(*joint, comp, kit._frame_y)
    assert lo == pytest.approx(front)
    assert hi == pytest.approx(max(kit._y(b) for b in kit.beams if Hole(i, "output") in b.holes))
    assert not kit.clashes()


def test_front_pin_messages():
    kit = Kit("f")
    kit.motor(0, 0)
    with kit.back(), pytest.raises(TechnicError, match="outside kit.back"):
        kit.pivot(3, 0, front=True)
    kit = wiper()
    out = kit.pivot(-4, 0, name="out", front=True)
    with kit.back():
        kit.beam(out, kit.pivot(-4, 2, name="up"), name="behind")
    with pytest.raises(TechnicError, match="beams go on the front"):
        kit.check()


def shaper_like(top: int = 10) -> Kit:
    kit = Kit("s")
    motor = kit.motor(0, 0)
    crank = motor.hole(2, angle=90, name="crank_pin")
    pivot = kit.pivot(0, -5, name="pivot")
    top = kit.along(pivot, crank, top, name="top")
    kit.beam(motor.center, crank, name="crank")
    lever = kit.rod(pivot, top, name="lever")
    kit.sleeve(lever, crank, name="block")
    return kit


def test_rod_and_block_messages():
    kit = Kit("r")
    with pytest.raises(TechnicError, match="an axle 13 holes long between its ends"):
        kit.rod(kit.pivot(0, 0, name="a"), kit.pivot(14, 0, name="b"))
    kit.rod(kit.pivot(0, 1, name="c"), kit.pivot(13, 1, name="d"))  # a 12-hole axle between its ends' pieces
    kit = Kit("r")
    a, b = kit.pivot(0, 0, name="a"), kit.pivot(1, 1, name="b")
    with pytest.raises(TechnicError, match="whole holes"):
        kit.rod(a, b)
    kit = Kit("r")
    beam = kit.beam(kit.pivot(0, 0, name="a"), kit.pivot(2, 0, name="b"))
    with pytest.raises(TechnicError, match="slides along a rod"):
        kit.sleeve(beam, kit.pivot(1, 0, name="c"))
    kit = Kit("r")
    a, b = kit.pivot(0, 0, name="a"), kit.pivot(2, 0, name="b")
    rod = kit.rod(a, b)
    with pytest.raises(TechnicError, match="an end of"):
        kit.sleeve(rod, a)
    # the block's hole must stay on the rod's line, and inside its ends
    with pytest.raises(TechnicError, match="slides into an end"):
        shaper_like(top=6).check()
    kit = Kit("m")
    motor = kit.motor(0, 0)
    a, b = motor.hole(2, 0, name="a"), motor.hole(2, 180, name="b")
    c, d = kit.pivot(0, 3, name="c"), kit.pivot(4, 3, name="d")
    kit.meet(a, b, c, d, name="x")
    with pytest.raises(TechnicError, match="never meet"):
        kit.pose(0.0)


def test_a_block_off_its_rod_is_an_error():
    kit = Kit("off")
    motor = kit.motor(0, 0)
    crank = motor.hole(2, angle=90, name="crank_pin")
    other = motor.hole(2, angle=0, name="other_pin")
    pivot = kit.pivot(0, -5, name="pivot")
    top = kit.along(pivot, other, 10, name="top")  # the lever points at the other pin: the block leaves its line
    kit.beam(motor.center, crank, name="crank")
    kit.beam(motor.center, other, name="other_crank")
    rod = kit.rod(pivot, top, name="lever")
    kit.sleeve(rod, crank, name="block")
    with pytest.raises(TechnicError, match="off lever's line"):
        kit.check()
    kit = Kit("fixed")
    kit.motor(0, 0)
    a, b = kit.pivot(0, -5, name="a"), kit.pivot(0, 5, name="b")
    kit.sleeve(kit.rod(a, b, name="upright"), kit.pivot(0, 1, name="c"), name="block")
    with pytest.raises(TechnicError, match="held by the frame"):
        kit.check()


def test_every_slide_is_a_tree_joint():
    """Steel closes loops at pins only: a block's slide along a rod, and a piston's in the frame, are in the tree."""
    newton = pytest.importorskip("newton")
    import warp as wp

    wp.config.quiet = True
    for name in ("technic_shaper", "technic_oldham"):
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        built = example_kit(name).build(builder)
        model = builder.finalize(device="cpu")
        kinds = model.joint_type.numpy()
        in_tree = set(np.flatnonzero(model.joint_articulation.numpy() >= 0))
        slides = set(np.flatnonzero(kinds == int(newton.JointType.PRISMATIC)))
        assert set(built.sleeve_joints) <= slides <= in_tree
        assert all(kinds[j] == int(newton.JointType.REVOLUTE) for j in built.loop_joints)


def test_real_blocks_fit_their_layers():
    """A pin with a cross hole reaches one layer, from its beam to its rod; a cross block's rods are a layer apart."""
    for name in ("technic_shaper", "technic_oldham"):
        kit = example_kit(name)
        kit.check()
        assert kit._clearance.misfits() == []
    kit = example_kit("technic_oldham")
    kit.check()
    rods = [b for b in kit.beams if b.rod]
    rods[0].layer = rods[1].layer + 2
    assert kit._clearance.misfits() == ["the cross block at block needs its two rods one layer apart"]


def test_a_pen_draws_from_its_hole_or_block():
    """A pen sits in front of the part its hole is on, or of a block; a frame hole cannot draw."""
    newton = pytest.importorskip("newton")
    import warp as wp

    wp.config.quiet = True
    kit = example_kit("technic_oldham")
    built = kit.build(newton.ModelBuilder(up_axis=newton.Axis.Z))
    slot, local = kit.hole_anchor(built, "block")
    block = next(k for k, b in enumerate(kit._compile().bodies) if b.get("block") is not None)
    assert slot == built.body_ids[block]
    np.testing.assert_allclose(local[[0, 2]], 0.0, atol=1e-12)  # at the block's centre, in front of it
    shaper = example_kit("technic_shaper")
    with pytest.raises(TechnicError, match="not on a moving part"):  # the top of the ram's fixed bearing
        shaper.hole_anchor(shaper.build(newton.ModelBuilder(up_axis=newton.Axis.Z)), "bearing_top")
    with pytest.raises(TechnicError, match="no hole called"):
        kit.hole_anchor(built, "nowhere")


def test_a_cross_block_holds_its_rods_square():
    """The Oldham coupling with its output rod at 60 degrees to the input's: no cross block holds rods so."""
    kit = Kit("skew")
    motor = kit.motor(0, 0)
    red = [motor.hole(4, angle=a, name=f"in_{a}") for a in (0, 180)]
    tilt = [motor.hole(4, angle=a, name=f"tilt_{a}") for a in (60, 240)]
    out = kit.pivot(3, 1, name="output", front=True)
    blue = [kit.parallel(motor.center, h, out, name=f"out_{k}") for k, h in enumerate(tilt)]
    block = kit.meet(*red, *blue, name="block")
    kit.beam(red[0], motor.center, red[1], name="input_bar")
    kit.beam(tilt[0], motor.center, tilt[1], name="input_tilt")
    kit.beam(blue[0], out, blue[1], name="output_bar")
    kit.sleeve(kit.rod(*red, name="input_rod"), block)
    kit.sleeve(kit.rod(*blue, name="output_rod"), block)
    with pytest.raises(TechnicError, match="cross at 60 degrees"):
        kit.check()
