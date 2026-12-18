# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

# Conversion sequence adapted from supermimic_vibed tools/{urdf_to_mjcf,mjcf_to_usd}.py,
# a1508d42 (MIT; see triview/training/SUPERMIMIC_LICENSE).
"""Convert the G1 URDF to MJCF and USD for Newton.

Isaac Lab 3's standalone MJCF converter prepares the Newton physics variant.
All generated files stay in the workspace; original robot assets are read-only.
"""

import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--sonic-root", type=Path, default=ROOT / ".local/dependencies/GEAR_SONIC")
parser.add_argument("--output", type=Path, default=ROOT / ".cache/scene/current_g1_usd")
args = parser.parse_args()
package = args.sonic_root / "gear_sonic/data/assets/unitree_description"
urdf = package / "urdf/g1/main_nodex.urdf"
args.output.mkdir(parents=True, exist_ok=True)

import mujoco

xml = ET.fromstring(urdf.read_bytes())
for mesh in xml.iter("mesh"):
    file = mesh.attrib["filename"]
    if file.startswith("package://unitree_description/"):
        mesh.attrib["filename"] = str(package / file.removeprefix("package://unitree_description/"))
for node in list(xml.findall("mujoco")):
    xml.remove(node)
extra = ET.SubElement(xml, "mujoco")
ET.SubElement(
    extra,
    "compiler",
    {"balanceinertia": "true", "discardvisual": "false", "fusestatic": "false", "strippath": "false"},
)
normalized = args.output / "triview_g1.urdf"
normalized.write_bytes(ET.tostring(xml))
model = mujoco.MjModel.from_xml_path(str(normalized))
mjcf = args.output / "triview_g1.xml"
mujoco.mj_saveLastXML(str(mjcf), model)
tree = ET.parse(mjcf)
pelvis = tree.find(".//body[@name='pelvis']")
if pelvis is None:
    raise RuntimeError("Compiled G1 URDF lost pelvis frame")
ET.SubElement(pelvis, "freejoint", {"name": "floating_base_joint"})
capsules = 0
for geom in tree.iter("geom"):
    if geom.get("type") == "cylinder" and not (geom.get("contype") == "0" and geom.get("conaffinity") == "0"):
        # Preserve the G1 collision capsules.
        geom.set("type", "capsule")
        capsules += 1
tree.write(mjcf)
# The G1 URDF importer uses merge_fixed_joints=True. The
# reference asset preserves fixed frames, but blindly keeping its choice here
# creates near-zero-inertia LL_FOOT/LR_FOOT bodies absent from the merged articulation.
# Fuse only fixed joints AFTER adding the floating root; retain all collisions.
tree.find("compiler").set("fusestatic", "true")
tree.write(mjcf)
fused = mujoco.MjModel.from_xml_path(str(mjcf))
mujoco.mj_saveLastXML(str(mjcf), fused)
converted = mujoco.MjModel.from_xml_path(str(mjcf))
if abs(float(converted.body_mass.sum() - model.body_mass.sum())) > 1e-7 or converted.ngeom != model.ngeom:
    raise RuntimeError("Asset conversion changed total mass or dropped geometry")
print(
    f"[asset] G1 nq={converted.nq}, nv={converted.nv}, nbody={converted.nbody}, capsule conversions={capsules}",
    flush=True,
)

# Let Isaac Lab configure schema discovery and the standalone importer.
from isaaclab.sim.converters import MjcfConverter, MjcfConverterCfg

converter = MjcfConverter(
    MjcfConverterCfg(
        asset_path=str(mjcf.resolve()),
        usd_dir=str(args.output.resolve()),
        physics_variant="mujoco",
        force_usd_conversion=True,
    )
)
usd = converter.usd_path
if not Path(usd).is_file():
    raise RuntimeError(f"Isaac Lab 3 MJCF converter did not produce a USD asset: {usd}")
manifest = {
    "urdf": str(urdf),
    "urdf_sha256": hashlib.sha256(urdf.read_bytes()).hexdigest(),
    "mjcf": str(mjcf),
    "usd": str(usd),
    "moving_joints": converted.nv - 6,
    "body_count": converted.nbody - 1,
    "cylinders_replaced_by_capsules": capsules,
    "fixed_links_merged": True,
    "physics_variant": "mujoco",
    "total_mass": float(converted.body_mass.sum()),
    "geometry_count": converted.ngeom,
    "source_reference": "supermimic_vibed tools/urdf_to_mjcf.py + tools/mjcf_to_usd.py @ a1508d42",
}
(args.output / "asset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(f"[asset] {args.output/'asset_manifest.json'}", flush=True)
