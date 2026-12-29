"""Draw the recorded pour using collision-free geometry in a separate replay world."""

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
from nominal_scene import GOLD, INK, TEAL, WHITE, camera, detail, load_tabletop, tabletop
from nominal_video import ACCENTS, FPS, MUTED, PAPER, TEXT, WIDTH, font, movie_writer
from nominal_video import HEIGHT as VIDEO_HEIGHT
from PIL import Image, ImageDraw
from pour import AREA, CAPACITY, DEPTH, DT, GLASS, HEIGHT, JET_DOWN, JET_Y, ML, RADIUS, RATE, RELEASE, SIDE, G, R, rx

STREAM = ".04 .51 .9 1"
WATER = ".04 .44 .88 .67"
SURFACE = ".15 .78 .99 .78"
GLINT = ".70 .94 1 .85"
SILVER = ".65 .76 .81 1"
ICE = ".70 .93 1 .98"
SEGMENTS = 36
TRAILS = 3
DROPS = 22
IDENTITY = np.eye(3)


def vessel(parent):
    # Opaque, straight-sided pitcher with a handle and an ice pocket at the mouth.
    detail(parent, "cylinder", (0, 0, 0), (RADIUS, HEIGHT / 2), TEAL)
    detail(parent, "cylinder", (0, 0, -0.043), (0.031, 0.004), INK)
    detail(parent, "cylinder", (0, 0, -0.032), (0.0304, 0.001), GOLD)
    detail(parent, "cylinder", (0, 0, 0.043), (0.031, 0.003), SILVER)
    detail(parent, "cylinder", (0, 0, 0.046), (0.028, 0.0004), INK)
    detail(parent, "cylinder", (0, 0, 0.033), (0.0303, 0.001), WHITE)
    detail(parent, "box", (-0.065, 0, 0), (0.007, 0.011, 0.037), INK)
    for z in [-0.031, 0.031]:
        detail(parent, "box", (-0.048, 0, z), (0.021, 0.009, 0.005), TEAL)
        detail(parent, "box", (-0.061, 0, z), (0.003, 0.0095, 0.0054), GOLD)
    for sign in (-1, 1):
        detail(parent, "box", (sign * 0.018, 0.006, 0.066), (0.0015, 0.024, 0.023), ".50 .71 .8 .40")
        detail(parent, "box", (sign * 0.018, 0.006, 0.088), (0.00165, 0.024, 0.0015), SILVER)
        detail(parent, "box", (sign * 0.018, -0.017, 0.066), (0.00165, 0.0015, 0.023), SILVER)
    detail(parent, "box", (0, 0.005, 0.051), (0.019, 0.011, 0.005), SILVER)
    detail(parent, "box", (-0.0195, 0.024, 0.045), (0.008, 0.009, 0.0015), SILVER)
    detail(parent, "box", (0, -0.017, 0.065), (0.018, 0.0015, 0.022), TEAL)


def ice_cube(parent):
    half = SIDE / 2
    detail(parent, "box", (0, 0, 0), (half, half, half), ICE)
    for sign in (-1, 1):
        for edge in (-1, 1):
            for axis in range(3):
                size = np.full(3, 0.00063)
                size[axis] = half
                pos = np.roll([0, sign * half, edge * half], axis)
                detail(parent, "box", pos, size, ".39 .79 .93 1")
    for x, y, z, r in [(0.012, -0.004, 0.004, 0.002), (0.014, 0.006, -0.003, 0.0012), (0.004, -0.012, -0.009, 0.0016)]:
        detail(parent, "sphere", (x, y, z), (r,), WHITE)


def glass(world):
    detail(world, "cylinder", GLASS - [0, 0, 0.0025], (R + 0.002, 0.0025), ".56 .8 .88 .8")
    detail(world, "cylinder", GLASS + [0, 0, DEPTH / 2], (R + 0.0015, DEPTH / 2), ".56 .85 1 .13")
    for z in [0.0, DEPTH]:
        for i in range(48):
            phi = (i + 0.5) * math.pi / 24
            r = R + 0.0006
            p = GLASS + np.array([r * math.cos(phi), r * math.sin(phi), z])
            detail(world, "box", p, (0.0009, 0.00195, 0.0009), GLINT, euler=f"0 0 {phi}")
    for phi in (-1.90, 0.68, 0.52):
        p = GLASS + [(R + 0.0018) * math.cos(phi), (R + 0.0018) * math.sin(phi), DEPTH / 2]
        detail(world, "capsule", p, (0.00055, DEPTH / 2 - 0.003), ".83 .98 1 .5")
    for ml in range(20, 161, 20):
        p = GLASS + [0.020, -0.019, ml / ML / AREA]
        detail(world, "box", p, (0.0006, 0.004 if ml % 40 == 0 else 0.002, 0.00055), INK, euler="0 0 -.77")


def replay_world():
    root = tabletop()
    world = root.find("worldbody")
    camera(world, (0.788, -0.237, 0.222), (0.37, 0.030, 0.151), 41.5)
    camera(world, (0.571, -0.09, 0.160), (0.398, 0.072, 0.068), 41, name="close")
    glass(world)
    vessel(ET.SubElement(world, "body", name="jug"))
    ice_cube(ET.SubElement(world, "body", name="cube"))
    detail(world, "cylinder", GLASS, (R, 0.001), WATER, name="water")
    detail(world, "cylinder", GLASS, (R, 0.00065), SURFACE, name="surface")
    for i in range(SEGMENTS):
        detail(world, "cylinder", GLASS, (0.002, 0.002), STREAM, name=f"jet{i}")
    for i in range(TRAILS):
        for j in range(DROPS):
            detail(world, "ellipsoid", GLASS, (0.002, 0.002, 0.004), ".09 .59 .96 .78", name=f"run{i}_{j}")
        detail(world, "ellipsoid", GLASS, (0.003, 0.003, 0.001), WATER, name=f"pool{i}")
    return load_tabletop(ET.ElementTree(root), "pour_replay")


class Replay:
    def __init__(self, sim):
        self.sim = sim
        self.d = sim.datas[0]
        m = sim.model
        self.parts = {}
        for name in ("jug", "cube"):
            ids = np.flatnonzero(m.geom_bodyid == m.body(name).id)
            self.parts[name] = (ids, m.geom_pos[ids].copy(), m.geom_rgba[ids, 3].copy())
        self.shapes = {m.geom(i).name: i for i in range(m.ngeom)}
        self.m = m

    def part(self, name, position, rotation, show=True):
        ids, local, alpha = self.parts[name]
        self.d.geom_xpos[ids] = position + local @ rotation.T
        self.d.geom_xmat[ids] = rotation.reshape(9)
        self.m.geom_rgba[ids, 3] = alpha if show else 0

    def shape(self, name, p, size, rotation=IDENTITY):
        k = self.shapes[name]
        self.d.geom_xpos[k] = p
        self.d.geom_xmat[k] = rotation.reshape(9)
        self.m.geom_size[k, : len(size)] = size

    def stream(self, data, i, surface):
        # Ballistic centreline with area set by the local flow and fall speed.
        for j in range(SEGMENTS):
            age = j * 3
            idx = i - age
            key = f"jet{j}"
            if idx < 0 or data["flow_ml_s"][idx] < 0.1:
                self.hide(key)
                continue
            t = age * DT
            point = data["lip"][idx] + [0, JET_Y * t, -JET_DOWN * t - G * t * t / 2]
            speed = JET_DOWN + G * t
            if point[2] < surface:
                self.hide(key)
                continue
            r = math.sqrt(data["flow_ml_s"][idx] / ML / math.pi / speed)
            self.shape(key, point, (r, speed * DT * 1.56), rx(math.atan2(JET_Y, speed)))

    def hide(self, key):
        self.d.geom_xpos[self.shapes[key]] = (0, 0, -1)

    def overflow(self, data, i):
        """Illustrate measured overflow as rivulets falling from one side of the rim."""
        spill = data["spill_ml"]
        for j, (phi, speed) in enumerate(((0.53, 0.115), (0.24, 0.065), (0.88, 0.158))):
            axis = np.array([math.cos(phi), math.sin(phi), 0.0])
            for k in range(DROPS):
                age = 2.5 * k
                idx = i - round(age)
                name = f"run{j}_{k}"
                if idx < 5 or spill[idx] <= j * 0.45:
                    self.hide(name)
                    continue
                t = age * DT
                flow = (spill[idx] - spill[idx - 5]) / (DT * 5)
                vy = speed + 0.015 * math.sin(idx * 0.073 + j)
                vz = 0.025 + G * t
                radius = math.sqrt(flow / ML / TRAILS / math.pi / math.hypot(vy, vz))
                if radius < 0.0002:
                    self.hide(name)
                    continue
                delta = (R + 0.001 + vy * t) * axis
                delta[2] = DEPTH - 0.025 * t - G * t * t / 2
                if delta[2] < -GLASS[2]:
                    self.hide(name)
                    continue
                self.shape(name, GLASS + delta, (radius, radius, radius + 0.004 * vz))
            pool = max(0, spill[max(0, i - 52)] - j * 0.45)
            if pool == 0:
                self.hide(f"pool{j}")
            else:
                scale = math.sqrt(pool / 18)
                centre = GLASS + (0.027 + 0.13 * speed) * axis - [0, 0, 0.0049]
                self.shape(f"pool{j}", centre, ((0.037 - 0.005 * j) * scale, (0.032 - 0.003 * j) * scale, 0.0018))

    def frame(self, data, i, ice, close=False):
        q = torch.from_numpy(data["joints"][i : i + 1])
        self.sim.set_joint_state(torch.tensor([0]), q, q * 0)
        self.sim.frame_pos("gripper_frame_link")
        f = data["frame"][i]
        self.part("jug", data["origin"][i], f)
        self.part("cube", data["cube"][i], IDENTITY if data["released"][i] else f @ rx(RELEASE - math.pi / 2), ice)
        depth = (data["glass_ml"][i] + data["ice_ml"][i]) / ML / AREA
        if depth > 1e-5:
            self.shape("water", GLASS + [0, 0, depth / 2], (R, depth / 2))
            self.shape("surface", GLASS + [0, 0, depth], (R, 0.0006))
        else:
            self.hide("water")
            self.hide("surface")
        self.stream(data, i, GLASS[2] + depth)
        self.overflow(data, i)
        return self.sim.render("close" if close else "main", width=760, height=560)[0].numpy()


def timeline(start_s, end_s, slow):
    step = round(start_s * RATE)
    end = round(end_s * RATE)
    while step < end:
        factor = slow if 5.2 <= step / RATE < 6.32 else 1
        step = min(end, step + RATE // (FPS * factor))
        yield step - 1, factor


def caption(data, i, case, command):
    if case == "rollback" and (i + 1) / RATE >= command:
        if data["air_ml"][i] < 0.01:
            return "Flow stopped with space to spare"
        return "Rolling back   ·   Water still in flight"
    if data["spill_ml"][i] > 0:
        return "Overflow   ·   Water on the table"
    if data["ice_ml"][i] > 0:
        return "Ice displaces water   ·   Level rises"
    if data["released"][i]:
        return "Ice breaks free"
    if data["pitcher_ml"][i] > 199.99:
        return "Tilt the pitcher"
    if data["air_ml"][i] < 0.01:
        return "Pour complete   ·   No spill"
    return "Following the planned pour"


def layout(views, traces, cases, i, slow, command):
    comparison = cases[1] == "rollback"
    header = "02    /    SCRIPTED RESPONSE" if comparison else "01    /    NOMINAL MOTION"
    title = "Can a wrist reversal prevent the spill?" if comparison else "Pour the same amount with and without ice"
    subtitle = (
        "Same ice release   /   Scripted reversal triggered by immersion"
        if comparison
        else "Identical wrist plan   /   No reactive correction"
    )
    image = Image.new("RGB", (WIDTH, VIDEO_HEIGHT), PAPER)
    draw = ImageDraw.Draw(image)
    draw.text((32, 16), "SO-101    /    " + header, font=font(21, True), fill=MUTED)
    draw.text((30, 43), title, font=font(46, True), fill=TEXT)
    draw.text((1568, 26), f"{(i + 1) / RATE:05.2f} s", anchor="rt", font=font(32, True), fill=TEXT)
    speed = f"1/{slow} SPEED" if slow > 1 else "REAL TIME"
    draw.text((1568, 71), speed, anchor="rt", font=font(20, True), fill="#ffe19e" if slow > 1 else MUTED)
    contact = np.flatnonzero(traces["ice"]["ice_ml"] > 0)[0]
    delay = (command - (contact + 1) / RATE) * 1000
    labels = {
        "plain": "Water only",
        "ice": "Ice   /   Continue pouring",
        "rollback": f"Ice   /   Roll back {delay:.0f} ms after entry",
    }
    for side, (case, panel) in enumerate(zip(cases, views, strict=True)):
        x = 32 + side * 776
        data = traces[case]
        accent = ACCENTS[int(case == "ice")]
        draw.rectangle((x, 118, x + 759, 178), fill="#1b2a39")
        draw.rectangle((x, 118, x + 5, 178), fill=accent)
        draw.text((x + 21, 147), labels[case], font=font(28, True), anchor="lm", fill=TEXT)
        draw.text((x + 737, 147), f"Wrist  {max(0, data['angle_deg'][i]):.0f}°", font=font(23), anchor="rm", fill=MUTED)
        image.paste(Image.fromarray(panel), (x, 179))
        draw.text((x, 750), caption(data, i, case, command), font=font(26, True), fill=accent)
        # The occupied length is the sum of retained water and submerged ice.
        draw.rectangle((x, 803, x + 759, 816), fill="#354960")
        water = data["glass_ml"][i]
        submerged = data["ice_ml"][i]
        start = x
        for amount, color in ((water, "#469df6"), (submerged, "#bef0fc")):
            stop = start + 759 * amount / (CAPACITY * ML)
            if stop > start:
                draw.rectangle((start, 803, stop, 816), fill=color)
            start = stop
        for j, (name, key, color) in enumerate(
            [
                ("Water", "glass_ml", "#68b1ff"),
                ("Displacement", "ice_ml", "#bef0fc"),
                ("Free space", "free_ml", TEXT),
                ("Spilled", "spill_ml", accent),
            ]
        ):
            px = x + 193 * j
            draw.text((px, 831), name, font=font(21, True), fill=MUTED)
            draw.text((px, 859), f"{data[key][i]:.1f} mL", font=font(30, True), fill=color)
    draw.line((32, 921, 1568, 921), fill="#384958", width=2)
    draw.text((32, 942), subtitle, font=font(22), fill=MUTED)
    draw.text((1568, 948), f"{CAPACITY * ML:.1f} mL glass    ·    Volume model", font=font(21), anchor="rt", fill=MUTED)
    return image


def video(path: Path, traces: dict, command: float) -> None:
    sim = replay_world()
    replay = Replay(sim)
    writer = movie_writer(path)
    writer.send(None)
    try:
        for cases, times in [(("plain", "ice"), timeline(0, 9.36, 4)), (("ice", "rollback"), timeline(4.6, 8.8, 2))]:
            for i, slow in times:
                close = cases[0] == "plain" and 5.45 <= (i + 1) / RATE < 7.24
                views = [replay.frame(traces[case], i, case != "plain", close) for case in cases]
                raw = layout(views, traces, cases, i, slow, command).tobytes()
                writer.send(raw)
            for _ in range(FPS):
                writer.send(raw)
            print("Rendered", cases, flush=True)
    finally:
        writer.close()
        sim.close()
