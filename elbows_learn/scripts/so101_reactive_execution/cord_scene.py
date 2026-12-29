"""A roller shutter with a weighted pull cord and a passive over-centre spring."""

import xml.etree.ElementTree as ET

from nominal_scene import CORAL, GOLD, INK, STEEL, TEAL, WHITE, camera, detail, load_tabletop, tabletop, vec

OPEN = 0.446
SILL = 0.052
CORD = 0.170
LINKS = 8
PITCH = 0.019
SLATS = 24
HEADER = 0.515


def pull_cord(rail, length: float):
    """Hinged, colliding links let the cord bend under compression or pool on the table."""
    link = rail
    length /= LINKS
    for j in range(LINKS):
        pos = (-0.069, -0.006, 0.002) if j == 0 else (0, 0, -length)
        link = ET.SubElement(link, "body", name=f"link{j}", pos=vec(pos))
        ET.SubElement(link, "joint", type="ball", damping=".00002", armature=".0000007")
        ET.SubElement(
            link,
            "geom",
            name=f"string{j}",
            type="capsule",
            fromto=vec([0, 0, 0, 0, 0, -length]),
            size=".0026",
            mass=".0006",
            rgba=CORAL,
            solref=".008 1",
        )
    ET.SubElement(
        link,
        "geom",
        name="knob",
        type="cylinder",
        size=".017 .009",
        pos=vec([0, 0, -length]),
        mass=".009",
        rgba=CORAL,
        solref=".009 1",
    )
    detail(link, "cylinder", (0, 0, -length), (0.0172, 0.002), WHITE)
    detail(link, "cylinder", (0, 0, -length + 0.009), (0.006, 0.002), INK)


def housing(world):
    for side in (-1, 1):
        y = 0.134 * side
        ET.SubElement(
            world, "geom", name=f"guide{side}", type="box", size=".02 .014 .263", pos=vec([0.361, y, 0.263]), rgba=INK
        )
        detail(world, "box", (0.34, y, 0.28), (0.002, 0.004, 0.226), STEEL)
        detail(world, "box", (0.364, y, 0.006), (0.067, 0.024, 0.006), INK)
    detail(world, "box", (0.36, 0, 0.538), (0.034, 0.154, 0.027), INK)
    detail(world, "box", (0.325, 0, 0.518), (0.002, 0.152, 0.003), STEEL)
    detail(world, "box", (0.325, -0.116, 0.539), (0.002, 0.018, 0.004), GOLD)
    ET.SubElement(world, "geom", name="sill", type="box", pos=".366 0 .026", size=".024 .122 .026", rgba=INK)
    detail(world, "box", (0.342, 0, 0.045), (0.001, 0.115, 0.002), STEEL)


def scene(damping: float, *, mass: float = 0.087, stiffness: float = 5.6, cord: float = CORD):
    root = tabletop()
    world = root.find("worldbody")
    camera(world, (-0.31, 0.78, 0.40), (0.21, 0, 0.260), 42)
    camera(world, (0.18, 0.58, 0.22), (0.258, 0, 0.166), 38, "close")
    housing(world)
    rail = ET.SubElement(world, "body", name="rail", pos=vec([0.38, 0, OPEN]))
    ET.SubElement(
        rail,
        "joint",
        name="down",
        type="slide",
        axis="0 0 -1",
        limited="true",
        range="0 .40",
        damping=str(damping),
        solreflimit=".008 1",
    )
    ET.SubElement(
        rail,
        "geom",
        name="bar",
        type="box",
        pos="-.047 0 .012",
        size=".031 .118 .012",
        mass=str(mass),
        rgba=GOLD,
        solref=".009 1",
        friction=".45 .003 .0001",
    )
    detail(rail, "box", (-0.078, 0, 0.007), (0.001, 0.116, 0.002), INK)
    detail(rail, "box", (-0.069, -0.006, 0.0005), (0.008, 0.009, 0.002), INK)
    # Compressing this spring stores energy. As its lug passes the wall anchor,
    # its vertical force changes from opposing the pull to helping the rail descend.
    ET.SubElement(world, "site", name="anchor", pos=".38 -.168 .346", size=".005", rgba="0 0 0 0")
    ET.SubElement(rail, "site", name="lug", pos="0 -.118 .012", size=".005", rgba="0 0 0 0")
    spring = ET.SubElement(
        ET.SubElement(root, "tendon"), "spatial", stiffness=str(stiffness), springlength=".38", rgba="0 0 0 0"
    )
    for name in ("anchor", "lug"):
        ET.SubElement(spring, "site", site=name)
    pull_cord(rail, cord)
    # Only the bottom rail carries the mass. The fabric above it is visual.
    for i in range(SLATS):
        detail(
            rail,
            "box",
            (-0.023, 0, 0.024 + (i + 0.5) * PITCH),
            (0.006, 0.121, 0.5 * PITCH - 0.00024),
            TEAL,
            name=f"slat{i}",
        )
    return load_tabletop(ET.ElementTree(root), "cord_shutter", ("rail",))


def render(sim, close=False):
    """Wind the visual slats into the cassette without moving any collision geometry."""
    d = sim.datas[0]
    first = sim.model.geom("slat0").id
    for idx in range(first, first + SLATS):
        if d.geom_xpos[idx, 2] > HEADER + PITCH / 2:
            d.geom_xpos[idx, 2] = -1
    return sim.render("close" if close else "main", width=760, height=560)[0].numpy()
