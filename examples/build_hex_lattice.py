"""Build and compile a small hexagonal pin assembly without transport-code dependencies."""
from math import sqrt
from minigeom import CSGCompiler, Cylinder, HexagonalPrism, Scene


pitch = 1.26
height = 40.0
rings = 3
cell_radius = pitch / sqrt(3.0)
assembly_radius = (rings - 0.5) * pitch / (sqrt(3.0) / 2.0)


scene = Scene("hex_pin_assembly")
assembly = scene.define(
    "assembly", HexagonalPrism(assembly_radius, height), material="water"
)


fuel_tile = scene.define(
    "fuel_tile", HexagonalPrism(cell_radius, height), material="water"
)
fuel = scene.define("fuel", Cylinder(outer_radius=0.40, height=height), material="uo2")
cladding = scene.define(
    "cladding", Cylinder(outer_radius=0.46, inner_radius=0.42, height=height),
    material="zircaloy"
)
cladding.place(fuel, priority=100)
fuel_tile.place(cladding, priority=10)


guide_tile = scene.define(
    "guide_tile", HexagonalPrism(cell_radius, height), material="water"
)
guide_wall = scene.define(
    "guide_wall", Cylinder(outer_radius=0.58, inner_radius=0.50, height=height),
    material="zircaloy"
)
guide_tile.place(guide_wall, priority=10)

hex_lattice = assembly.place_hex_lattice(
    fuel_tile, rings=rings, pitch=pitch, axial_pitch=height,
    name="pin_array",
)
# Six positions in the outer ring are replaced with guide-tube universes.
for q, r in ((2, -1), (2, 0), (1, 1), (-1, 2), (-2, 1), (-2, 0)):
    hex_lattice[q, r, 0] = guide_tile

scene.set_top(assembly)
model = CSGCompiler().compile(scene)
print(f"Analytical surfaces: {len(model.surfaces)}")
print(f"Expanded cells: {len(model.cells)}")
print(f"Hexagonal pin positions: {len(list(hex_lattice.coordinates()))}")
print(f"Sparse substitutions: {len(hex_lattice.replacements)}")
