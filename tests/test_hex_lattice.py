import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from minigeom import Box, HexagonalPrism, Scene, CSGCompiler, save_volume, load_volume
import minigeom.openmc_exporter as openmc_module
import minigeom.tripoli5_exporter as tripoli_module
from minigeom import OpenMCHierarchyExporter, Tripoli5Exporter


class FakeRegion:
    def __init__(self, value="region"):
        self.value = value
    def __and__(self, other): return FakeRegion(f"({self.value}&{other.value})")
    def __or__(self, other): return FakeRegion(f"({self.value}|{other.value})")
    def __neg__(self): return FakeRegion("-" + self.value)
    def __pos__(self): return FakeRegion("+" + self.value)
    def __invert__(self): return FakeRegion("~" + self.value)


class FakeSurface:
    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs
        self.name = kwargs.get("name", "surface")
    def __neg__(self): return FakeRegion("-" + self.name)
    def __pos__(self): return FakeRegion("+" + self.name)


class FakeCell:
    _next_id = 1
    def __init__(self, name="", fill=None, region=None):
        self.id = FakeCell._next_id; FakeCell._next_id += 1
        self.name, self.fill, self.region = name, fill, region
        self.translation = None
        self.rotation = None


class FakeUniverse:
    def __init__(self, name=""):
        self.name, self.cells = name, []
    def add_cells(self, cells): self.cells.extend(cells)
    def add_cell(self, cell): self.cells.append(cell)


class FakeRectLattice:
    def __init__(self, name=""):
        self.name = name
        self.lower_left = self.pitch = self.universes = self.outer = None


class FakeHexLattice:
    def __init__(self, name=""):
        self.name = name
        self.center = self.pitch = self.universes = self.outer = self.orientation = None


class FakeGeometry:
    def __init__(self, root, **kwargs): self.root_universe, self.kwargs = root, kwargs


class FakeMaterials(list): pass


@pytest.fixture
def fake_openmc(monkeypatch):
    fake = SimpleNamespace(
        Material=type("Material", (), {}), Materials=FakeMaterials,
        Sphere=FakeSurface, Plane=FakeSurface, Quadric=FakeSurface,
        XTorus=FakeSurface, YTorus=FakeSurface, ZTorus=FakeSurface,
        Cell=FakeCell, Universe=FakeUniverse, RectLattice=FakeRectLattice,
        HexLattice=FakeHexLattice, Geometry=FakeGeometry,
    )
    monkeypatch.setattr(openmc_module, "openmc", fake)
    return fake



def _hex_scene(rings=2, layers=1):
    pitch, axial = 1.2, 10.0
    tile = Scene("tile").define("tile", HexagonalPrism(pitch/math.sqrt(3), axial), material="coolant")
    parent_radius = (rings-1)*pitch + pitch/math.sqrt(3)
    scene = Scene("hex")
    root = scene.define("assembly", HexagonalPrism(parent_radius, layers*axial), material="coolant")
    lattice = root.place_hex_lattice(tile, rings=rings, pitch=pitch, axial_pitch=axial,
                                    axial_layers=layers, center=(0,0,0), name="fuel_hex")
    return scene, root, lattice


def test_hexagonal_prism_compiles_to_8_planes_and_bounds():
    scene = Scene("prism")
    prism = scene.define("prism", HexagonalPrism(2.0, 3.0), material="mat")
    model = CSGCompiler().compile(scene)
    assert len(model.surfaces) == 8
    lo, hi = prism.shape.local_bounds()
    assert np.allclose(lo, [-2,-math.sqrt(3),-1.5])
    assert np.allclose(hi, [2,math.sqrt(3),1.5])


def test_hex_lattice_ring_counts_coordinates_and_pitch():
    scene, root, lattice = _hex_scene(rings=3, layers=2)
    coords = list(lattice.coordinates())
    assert len(coords) == 19*2
    assert len({(q,r) for q,r,k in coords}) == 19
    centers = [np.array(lattice.center_of(q,r,k)) for q,r,k in coords if k == 0]
    assert np.allclose(lattice.center_of(0,0,0), (0,0,-5))
    neighbor_distances = sorted(np.linalg.norm(a-b) for a in centers for b in centers
                              if 1e-8 < np.linalg.norm(a-b) < 1.21)
    assert neighbor_distances and all(abs(d-1.2) < 1e-9 for d in neighbor_distances)


def test_hex_sparse_replacements_and_index_validation():
    scene, root, lattice = _hex_scene(rings=2)
    replacement = scene.define("replacement", HexagonalPrism(1.2/math.sqrt(3), 10), material="steel")
    lattice[1, 0, 0] = replacement
    assert lattice[1, 0, 0] is replacement
    assert lattice.get_element(0,0,0) is lattice.child
    lattice.clear_element(1,0,0)
    assert lattice[1,0,0] is lattice.child
    with pytest.raises(IndexError): lattice[2,0,0]
    with pytest.raises(IndexError): lattice[0,0,1]
    with pytest.raises(TypeError): lattice[0.5,0,0]


def test_hex_lattice_scene_expansion_and_csg():
    scene, root, lattice = _hex_scene(rings=2)
    instances = list(scene.iter_instances())
    assert len(instances) == 8  # assembly plus seven hexagonal elements
    assert sum(1 for item in instances if item.lattice_name == "fuel_hex") == 7
    model = CSGCompiler().compile(scene)
    assert len(model.cells) == 8  # seven tile cells plus assembly residual
    assert sum("fuel_hex[" in cell.path for cell in model.cells) == 7


def test_hex_lattice_replacement_rejects_definition_cycle():
    scene, root, lattice = _hex_scene(rings=1)
    with pytest.raises(ValueError, match="cycle"):
        lattice[0, 0, 0] = root



def test_hex_lattice_archive_round_trip(tmp_path):
    scene, root, lattice = _hex_scene(rings=2)
    spare = scene.define("spare", HexagonalPrism(1.2/math.sqrt(3), 10), material="steel")
    lattice[1, 0, 0] = spare
    path = save_volume(root, tmp_path / "hex_archive.mgz")
    restored = load_volume(path)
    assert len(restored.hex_lattices) == 1
    saved_lattice = restored.hex_lattices[0]
    assert saved_lattice.rings == 2
    assert saved_lattice.pitch == 1.2
    assert saved_lattice[1,0,0].name == "spare"
    assert len(list(Scene("loaded", restored).iter_instances())) == 8


def test_openmc_hex_lattice_sparse_mapping_and_axial_layers(fake_openmc):
    scene, root, lattice_spec = _hex_scene(rings=2, layers=2)
    guide = scene.define("guide_tile", HexagonalPrism(1.2/math.sqrt(3), 10.0))
    lattice_spec[1, 0, 0] = guide
    exporter = OpenMCHierarchyExporter(scene)
    exporter.build()
    native = next(obj for obj in exporter.lattices.values() if isinstance(obj, FakeHexLattice))
    assert len(native.universes) == 2  # axial slices
    assert len(native.universes[0]) == 2  # outer ring and center
    # For this basis, (q=1,r=0) is the upper-right neighbor, second in
    # OpenMC's top-starting clockwise ring order.
    assert native.universes[0][0][1].name == "u_guide_tile"
    assert native.universes[1][0][1].name == "u_tile"



def test_openmc_hierarchy_uses_native_hex_lattice(fake_openmc):
    scene, root, lattice_spec = _hex_scene(rings=2)
    exporter = OpenMCHierarchyExporter(scene)
    geometry = exporter.build()
    assert isinstance(geometry, FakeGeometry)
    hex_objects = [obj for obj in exporter.lattices.values() if isinstance(obj, FakeHexLattice)]
    assert len(hex_objects) == 1
    lattice = hex_objects[0]
    assert lattice.pitch == (1.2,)
    assert lattice.orientation == "y"
    assert len(lattice.universes) == 2  # outer ring and center ring
    assert len(lattice.universes[0]) == 6
    assert len(lattice.universes[1]) == 1


# Small fake AGORA surface/geometry API for verifying hex-lattice expansion.
class FakeAgoraShape:
    def __init__(self, region): self.region = region
class FakeAgoraVolume:
    def __init__(self, shape, material, label=""): self.shape, self.material, self.label = shape, material, label
class FakeAgoraHexLattice:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.replacements = {}
    def __setitem__(self, index, universe):
        self.replacements[tuple(index)] = universe


class FakeAgoraComposite:
    def __init__(self, shape, filler, affinetransformation=None, label=""):
        self.shape, self.filler, self.affinetransformation, self.label = shape, filler, affinetransformation, label
class FakeAgoraUniverse:
    def __init__(self, volumes, label=""): self.volumes, self.label = list(volumes), label
class FakePoint:
    def __init__(self, *xyz): self.xyz=xyz
class FakeVector:
    def __init__(self, *xyz): self.xyz=xyz
class FakeTranslation:
    def __init__(self, v): self.vector=v
class FakeRotation:
    def __init__(self, v): self.vector=v
class FakeAffine:
    def __init__(self, translation, rotation): self.translation, self.rotation=translation,rotation
class FakeBoundary:
    def __init__(self, *args, **kwargs): self.conditions = []
    def add(self, surface, condition): self.conditions.append((surface, condition))
class FakeAgoraGeometry:
    def __init__(self, **kwargs): self.kwargs=kwargs


def test_tripoli_hierarchy_uses_native_hex_lattice_for_homogeneous_array(monkeypatch):
    agora = SimpleNamespace(Plane=FakeSurface, Sphere=FakeSurface, Quadric=FakeSurface,
                         Shape=FakeAgoraShape, Volume=FakeAgoraVolume,
                         CompositeVolume=FakeAgoraComposite, Universe=FakeAgoraUniverse,
                         RectLattice=FakeRectLattice, HexLattice=FakeAgoraHexLattice, Geometry=FakeAgoraGeometry,
                         BoundaryConditions=FakeBoundary, LeakageBoundaryCondition=FakeBoundary,
                         ReflectionBoundaryCondition=FakeBoundary)
    monkeypatch.setattr(tripoli_module, "agora", agora)
    monkeypatch.setattr(tripoli_module, "Point", FakePoint)
    monkeypatch.setattr(tripoli_module, "Vector", FakeVector)
    monkeypatch.setattr(tripoli_module, "Translation", FakeTranslation)
    monkeypatch.setattr(tripoli_module, "Rotation", FakeRotation)
    monkeypatch.setattr(tripoli_module, "AffineTransformation", FakeAffine)
    scene, _, _ = _hex_scene(rings=2)
    exporter = Tripoli5Exporter(scene, mode="hierarchy")
    geometry = exporter.build()
    assert isinstance(geometry, FakeAgoraGeometry)
    root_universe = exporter.root_universe
    composites = [v for v in root_universe.volumes if isinstance(v, FakeAgoraComposite)]
    assert len(composites) == 1
    assert composites[0].label == "fuel_hex"
    assert isinstance(composites[0].filler, FakeAgoraHexLattice)
    assert composites[0].filler.kwargs["nb_rings"] == 2




def test_tripoli_hex_lattice_sparse_replacements_stay_native(monkeypatch):
    agora = SimpleNamespace(Plane=FakeSurface, Sphere=FakeSurface, Quadric=FakeSurface,
                         Shape=FakeAgoraShape, Volume=FakeAgoraVolume,
                         CompositeVolume=FakeAgoraComposite, Universe=FakeAgoraUniverse,
                         RectLattice=FakeRectLattice, HexLattice=FakeAgoraHexLattice, Geometry=FakeAgoraGeometry,
                         BoundaryConditions=FakeBoundary, LeakageBoundaryCondition=FakeBoundary,
                         ReflectionBoundaryCondition=FakeBoundary)
    monkeypatch.setattr(tripoli_module, "agora", agora)
    monkeypatch.setattr(tripoli_module, "Point", FakePoint)
    monkeypatch.setattr(tripoli_module, "Vector", FakeVector)
    monkeypatch.setattr(tripoli_module, "Translation", FakeTranslation)
    monkeypatch.setattr(tripoli_module, "Rotation", FakeRotation)
    monkeypatch.setattr(tripoli_module, "AffineTransformation", FakeAffine)

    scene, _, lattice_spec = _hex_scene(rings=2, layers=2)
    replacement = scene.define(
        "guide_tile",
        HexagonalPrism(lattice_spec.pitch / math.sqrt(3.0), lattice_spec.axial_pitch),
        material="STEEL",
    )
    lattice_spec[1, -1, 1] = replacement

    exporter = Tripoli5Exporter(scene, mode="hierarchy")
    exporter.build()

    native = exporter.lattices["fuel_hex"]
    assert isinstance(native, FakeAgoraHexLattice)
    assert set(native.replacements) == {(1, -1, 1)}
    assert native.replacements[(1, -1, 1)].label == "u_guide_tile"
    composites = [
        volume for volume in exporter.root_universe.volumes
        if isinstance(volume, FakeAgoraComposite)
    ]
    assert len(composites) == 1
    assert composites[0].filler is native


def test_hex_prism_point_membership_is_exact():
    scene = Scene("point_membership")
    prism = scene.define("prism", HexagonalPrism(1.0, 2.0), material="mat")
    model = CSGCompiler().compile(scene)
    assert len(model.find_cells((0.0, 0.0, 0.0))) == 1
    assert len(model.find_cells((0.0, 0.0, 0.99))) == 1
    assert len(model.find_cells((0.0, 0.0, 1.01))) == 0
    assert len(model.find_cells((1.01, 0.0, 0.0))) == 0


def test_hex_prism_preview_mesh_is_closed_and_positive_volume():
    pytest.importorskip("trimesh")
    mesh = HexagonalPrism(1.0, 2.0).mesh()
    assert mesh.is_watertight
    assert mesh.is_winding_consistent
    assert mesh.volume > 0.0


def test_openmc_one_layer_hex_lattice_with_nonzero_z_uses_3d_form(fake_openmc):
    pitch, axial = 1.2, 10.0
    tile = Scene("tile").define("tile", HexagonalPrism(pitch/math.sqrt(3), axial))
    radius = 0.5*pitch/math.cos(math.pi/6)
    scene = Scene("offset_hex")
    root = scene.define("assembly", HexagonalPrism(radius, axial), material="coolant")
    root.place_hex_lattice(tile, rings=1, pitch=pitch, axial_pitch=axial,
                           center=(0.0, 0.0, 3.5), name="offset_lattice")
    exporter = OpenMCHierarchyExporter(scene)
    exporter.build()
    native = next(obj for obj in exporter.lattices.values() if isinstance(obj, FakeHexLattice))
    assert native.center == (0.0, 0.0, 3.5)
    assert native.pitch == (1.2, 10.0)
    assert len(native.universes) == 1 and len(native.universes[0]) == 1



def test_openmc_flat_mode_expands_hex_lattice(fake_openmc):
    scene, _, _ = _hex_scene(rings=2)
    exporter = OpenMCHierarchyExporter(scene, mode="flat")
    exporter.build()
    assert len(exporter.cells) == 8
    assert not exporter.lattices
