"""
syned <-> wofryimpl: wofryimpl.util.json_upgrade (syned -> wofry) and syned.util.downgrade (wofry -> syned).

For the classes wofry supports, upgrade followed by downgrade gives back the original syned object;
the others become placeholders (WOScreen / WOScreen1D with the same name), reported.
"""
import json

import numpy
import pytest

from syned.beamline.beamline import Beamline
from syned.beamline.beamline_element import BeamlineElement
from syned.beamline.element_coordinates import ElementCoordinates
from syned.beamline.shape import Rectangle, Ellipse, Plane, Sphere, SphericalCylinder, Ellipsoid, EllipticalCylinder, \
    Paraboloid, ParabolicCylinder, Side, Convexity, Direction
from syned.beamline.optical_elements.ideal_elements.screen import Screen
from syned.beamline.optical_elements.ideal_elements.ideal_lens import IdealLens
from syned.beamline.optical_elements.absorbers.slit import Slit
from syned.beamline.optical_elements.absorbers.beam_stopper import BeamStopper
from syned.beamline.optical_elements.absorbers.filter import Filter
from syned.beamline.optical_elements.mirrors.mirror import Mirror
from syned.beamline.optical_elements.gratings.grating import Grating
from syned.beamline.optical_elements.crystals.crystal import Crystal, DiffractionGeometry
from syned.storage_ring.electron_beam import ElectronBeam
from syned.storage_ring.light_source import LightSource
from syned.storage_ring.magnetic_structures.undulator import Undulator
from syned.util.downgrade import downgrade, main as downgrade_main
from syned.util.json_tools import load_from_json_file, load_from_json_text

from wofryimpl.util.json_upgrade import upgrade, upgrade_file, main as upgrade_main
from wofryimpl.beamline.beamline import WOBeamline
from wofryimpl.propagator.light_source import WOLightSource
from wofryimpl.beamline.optical_elements.ideal_elements.screen import WOScreen, WOScreen1D
from wofryimpl.beamline.optical_elements.ideal_elements.ideal_lens import WOIdealLens, WOIdealLens1D
from wofryimpl.beamline.optical_elements.absorbers.slit import WOSlit, WOSlit1D
from wofryimpl.beamline.optical_elements.absorbers.beam_stopper import WOBeamStopper, WOBeamStopper1D
from wofryimpl.beamline.optical_elements.mirrors.mirror import WOMirror1D
from wofryimpl.beamline.optical_elements.crystals.laue_crystal import WOLaueCrystal1D
from wofryimpl.beamline.optical_elements.ideal_elements.toolbox import WOToolbox1D

GRAZING = 0.003
COORD = ElementCoordinates(p=10.0, q=2.0)
COORD_MIRROR = ElementCoordinates(p=10.0, q=2.0, angle_radial=numpy.pi / 2 - GRAZING, angle_azimuthal=numpy.pi / 2)


def as_dict(obj):
    return json.loads(obj.to_json())


def element(optical_element, coordinates=COORD):
    return BeamlineElement(optical_element=optical_element, coordinates=coordinates)


def round_trip(obj, dimension):
    upgraded, report_up = upgrade(obj, dimension=dimension)
    back, report_down = downgrade(upgraded)
    return upgraded, back, report_up, report_down


def ellipsoid(cls=Ellipsoid):
    surface = cls(convexity=Convexity.UPWARD)
    surface.initialize_from_p_q(10.0, 2.0, GRAZING)
    return surface


def paraboloid(at_infinity, cls=Paraboloid):
    surface = cls(convexity=Convexity.UPWARD)
    surface.initialize_from_p_q(10.0, 2.0, GRAZING, at_infinity=at_infinity)
    return surface


SUPPORTED = {  # (syned optical element, dimension, expected wofry class)
    "Screen_1D":       (lambda: Screen(name="scr"), 1, WOScreen1D),
    "Screen_2D":       (lambda: Screen(name="scr"), 2, WOScreen),
    "Slit_1D":         (lambda: Slit(name="s", boundary_shape=Rectangle(-1e-4, 2e-4, -3e-4, 4e-4)), 1, WOSlit1D),
    "Slit_2D_ellipse": (lambda: Slit(name="s", boundary_shape=Ellipse(-1e-4, 1e-4, -3e-4, 3e-4)), 2, WOSlit),
    "BeamStopper_1D":  (lambda: BeamStopper(name="bs", boundary_shape=Rectangle(-1e-5, 1e-5, -1e-5, 1e-5)), 1, WOBeamStopper1D),
    "BeamStopper_2D":  (lambda: BeamStopper(name="bs", boundary_shape=Rectangle(-1e-5, 1e-5, -1e-5, 1e-5)), 2, WOBeamStopper),
    "IdealLens_2D":    (lambda: IdealLens(name="l", focal_x=3.0, focal_y=4.0), 2, WOIdealLens),
    "IdealLens_1D_h":  (lambda: IdealLens(name="l", focal_x=3.0, focal_y=None), 1, WOIdealLens1D),
    "IdealLens_1D_v":  (lambda: IdealLens(name="l", focal_x=None, focal_y=4.0), 1, WOIdealLens1D),
}

MIRRORS_1D = {
    "Plane":              lambda: Plane(),
    "Sphere":             lambda: Sphere(radius=1000.0, convexity=Convexity.UPWARD),
    "SphericalCylinder":  lambda: SphericalCylinder(radius=1000.0, convexity=Convexity.UPWARD, cylinder_direction=Direction.TANGENTIAL),
    "Ellipsoid":          lambda: ellipsoid(),
    "EllipticalCylinder": lambda: ellipsoid(EllipticalCylinder),
    "Paraboloid_source":  lambda: paraboloid(Side.SOURCE),
    "Paraboloid_image":   lambda: paraboloid(Side.IMAGE, ParabolicCylinder),
}


@pytest.mark.parametrize("make, dimension, wofry_class", SUPPORTED.values(), ids=SUPPORTED.keys())
def test_supported_round_trip(make, dimension, wofry_class):
    original = element(make())
    upgraded, back, report_up, _ = round_trip(original, dimension)
    assert type(upgraded.get_optical_element()) is wofry_class
    assert report_up == []
    assert as_dict(back) == as_dict(original)


@pytest.mark.parametrize("make_surface", MIRRORS_1D.values(), ids=MIRRORS_1D.keys())
def test_mirror_1d_round_trip(make_surface):
    original = element(Mirror(name="m", surface_shape=make_surface(), boundary_shape=Rectangle(-0.01, 0.01, -0.1, 0.1),
                              coating="Rh", coating_thickness=5e-8), COORD_MIRROR)
    upgraded, back, report_up, _ = round_trip(original, 1)
    mirror = upgraded.get_optical_element()
    assert type(mirror) is WOMirror1D
    # wofry 1D mirrors propagate p and q themselves: placed at p = q = 0 in the beamline
    assert (upgraded.get_coordinates().p(), upgraded.get_coordinates().q()) == (0.0, 0.0)
    assert (mirror._keywords_at_creation["p_distance"], mirror._keywords_at_creation["q_distance"]) == (10.0, 2.0)
    assert mirror._keywords_at_creation["mirror_length"] == pytest.approx(0.2)
    assert mirror._keywords_at_creation["grazing_angle_in"] == pytest.approx(GRAZING)
    assert as_dict(back) == as_dict(original)


@pytest.mark.parametrize("shape, make_surface", [(1, MIRRORS_1D["Sphere"]), (2, MIRRORS_1D["Ellipsoid"]),
                                                 (3, MIRRORS_1D["Paraboloid_source"]), (3, MIRRORS_1D["Paraboloid_image"])],
                         ids=["sphere", "ellipse", "parabola_source", "parabola_image"])
def test_mirror_1d_upgraded_profile(shape, make_surface):
    """The upgraded mirror has the height profile of the syned surface (compared with a mirror built directly)."""
    surface = make_surface()
    mirror = upgrade(element(Mirror(name="m", surface_shape=surface, boundary_shape=Rectangle(-0.01, 0.01, -0.1, 0.1)),
                             COORD_MIRROR), 1)[0].get_optical_element()
    assert mirror._keywords_at_creation["shape"] == shape
    if shape == 1:
        p = q = 1000.0 * numpy.sin(GRAZING)
    elif shape == 2:
        p, q = 10.0, 2.0
    else:
        p, q = (1e6, 2.0) if surface._at_infinity == Side.SOURCE else (10.0, 1e6)
    direct = WOMirror1D.create_from_keywords(shape=shape, p_focus=p, q_focus=q, grazing_angle_in=GRAZING,
                                             mirror_length=0.2, verbose=0)
    x1, h1 = mirror.get_height_profile(None)
    x2, h2 = direct.get_height_profile(None)
    numpy.testing.assert_allclose(h1, h2, atol=1e-12 + 1e-6 * numpy.abs(h2).max())


def test_laue_crystal_1d():
    original = element(Crystal(name="laue", material="Si", miller_index_h=2, miller_index_k=2, miller_index_l=0,
                               diffraction_geometry=DiffractionGeometry.LAUE, asymmetry_angle=numpy.radians(85.0),
                               thickness=5e-4))
    upgraded, back, report_up, _ = round_trip(original, 1)
    crystal = upgraded.get_optical_element()
    assert type(crystal) is WOLaueCrystal1D
    assert (crystal._LaueCrystalFocusing._crystal_descriptor, list(crystal._LaueCrystalFocusing._hkl)) == ("Si", [2, 2, 0])
    assert (crystal._alfa_deg, crystal._p, crystal._q) == (pytest.approx(5.0), 10.0, 2.0)
    assert any("WOLaueCrystal1D" in line for line in report_up)
    a, b = as_dict(original), as_dict(back)
    assert b["optical_element"].pop("asymmetry_angle") == pytest.approx(a["optical_element"].pop("asymmetry_angle"))
    assert a == b


PLACEHOLDERS = {
    "Grating":       (lambda: Grating(name="g"), 1),
    "Filter":        (lambda: Filter(name="f", material="Al", thickness=1e-5), 1),
    "Bragg_crystal": (lambda: Crystal(name="dcm", diffraction_geometry=DiffractionGeometry.BRAGG), 1),
    "Mirror_2D":     (lambda: Mirror(name="m", surface_shape=Plane()), 2),
    "Laue_2D":       (lambda: Crystal(name="laue", diffraction_geometry=DiffractionGeometry.LAUE), 2),
}


@pytest.mark.parametrize("make, dimension", PLACEHOLDERS.values(), ids=PLACEHOLDERS.keys())
def test_placeholders(make, dimension):
    original = element(make())
    upgraded, report = upgrade(original, dimension=dimension)
    placeholder = upgraded.get_optical_element()
    assert type(placeholder) is (WOScreen1D if dimension == 1 else WOScreen)
    assert placeholder.get_name() == original.get_optical_element().get_name()
    assert len(report) == 1 and "replaced by a" in report[0]
    assert upgraded.get_coordinates() is original.get_coordinates()


def test_light_source_and_beamline():
    source = LightSource(name="U42", electron_beam=ElectronBeam(energy_in_GeV=6.0, current=0.2),
                         magnetic_structure=Undulator(K_vertical=2.4, period_length=0.042, number_of_periods=38))
    beamline = Beamline(light_source=source)
    beamline.append_beamline_element(element(Slit(name="s", boundary_shape=Rectangle(-1e-4, 1e-4, -1e-4, 1e-4))))
    beamline.append_beamline_element(element(Grating(name="g")))

    upgraded, report = upgrade(beamline, dimension=1, light_source_parameters={"energy": 2057.0, "number_of_points_h": 501})
    assert type(upgraded) is WOBeamline
    wofry_source = upgraded.get_light_source()
    assert type(wofry_source) is WOLightSource
    assert (wofry_source.get_dimension(), wofry_source._energy, wofry_source._number_of_points_h) == (1, 2057.0, 501)
    assert any("energy=2057.0" in line for line in report)
    assert any("Propagation settings" in line for line in report)
    assert upgraded.get_propagation_info_list() == [{}, {}]

    back, _ = downgrade(upgraded)
    a, b = as_dict(beamline), as_dict(back)
    assert a["light_source"] == b["light_source"]
    assert a["beamline_elements_list"][0] == b["beamline_elements_list"][0]  # the grating became a placeholder


def test_empty_light_source_is_kept():
    from syned.storage_ring.empty_light_source import EmptyLightSource
    beamline = Beamline(light_source=EmptyLightSource())
    upgraded, report = upgrade(beamline, dimension=2)
    assert type(upgraded.get_light_source()) is EmptyLightSource
    assert not any("LightSource" in line for line in report)


def test_wofry_objects_are_kept():
    beamline = WOBeamline(light_source=WOLightSource(name="src", dimension=1, energy=9000.0))
    beamline.append_beamline_element(element(WOToolbox1D(name="tb", shift_center=1e-6)),
                                     propagation_info={"propagator_class_name": "FresnelZoom1D"})
    upgraded, report = upgrade(beamline, dimension=1)
    assert upgraded.get_light_source() is beamline.get_light_source()
    assert upgraded.get_beamline_element_at(0) is beamline.get_beamline_element_at(0)
    assert upgraded.get_propagation_info_list() == beamline.get_propagation_info_list()
    assert report == []


def test_downgraded_wofry_file_is_plain_syned(tmp_path):
    beamline = WOBeamline(light_source=WOLightSource(name="src", dimension=1))
    beamline.append_beamline_element(element(WOSlit1D(name="s", boundary_shape=Rectangle(-1e-4, 1e-4, -1e-4, 1e-4))))
    beamline.append_beamline_element(element(WOMirror1D.create_from_keywords(name="m", shape=2, p_focus=10.0, q_focus=2.0,
                                                                             p_distance=10.0, q_distance=2.0, verbose=0),
                                             ElementCoordinates(p=0.0, q=0.0, angle_radial=numpy.pi / 2 - GRAZING)))
    beamline.append_beamline_element(element(WOToolbox1D(name="tb")))
    file_in, file_out = str(tmp_path / "wofry.json"), str(tmp_path / "syned.json")
    beamline.to_json(file_in)
    assert downgrade_main([file_in, file_out, "--import", "wofryimpl"]) == 0

    text = open(file_out).read()
    assert "wofry" not in text and "propagation_info_list" not in text
    syned_beamline = load_from_json_text(text)
    mirror_element = syned_beamline.get_beamline_element_at(1)
    assert type(mirror_element.get_optical_element()) is Mirror
    assert type(mirror_element.get_optical_element().get_surface_shape()) is EllipticalCylinder
    assert (mirror_element.get_coordinates().p(), mirror_element.get_coordinates().q()) == (10.0, 2.0)  # hook
    assert type(syned_beamline.get_beamline_element_at(2).get_optical_element()) is Screen


def test_upgrade_command_line(tmp_path):
    beamline = Beamline(light_source=LightSource(name="src"))
    beamline.append_beamline_element(element(IdealLens(name="l", focal_x=3.0, focal_y=4.0)))
    file_in, file_out = str(tmp_path / "syned.json"), str(tmp_path / "wofry.json")
    beamline.to_json(file_in)
    assert upgrade_main([file_in, file_out, "--dimension", "2"]) == 0
    upgraded = load_from_json_file(file_out)
    assert type(upgraded) is WOBeamline and type(upgraded.get_beamline_element_at(0).get_optical_element()) is WOIdealLens
    assert upgrade_file(file_in, str(tmp_path / "w1.json"), dimension=1)  # report not empty: 1D uses focal_x only
