"""
Upgrade: convert plain syned objects (e.g. read from a syned json file) into wofryimpl objects that can be
propagated. The inverse is syned.util.downgrade.

    syned               1D (dimension=1)            2D (dimension=2)
    LightSource         WOLightSource               WOLightSource       (wavefront settings from arguments)
    Screen              WOScreen1D                  WOScreen
    Slit                WOSlit1D                    WOSlit
    BeamStopper         WOBeamStopper1D             WOBeamStopper
    IdealLens           WOIdealLens1D               WOIdealLens
    Mirror              WOMirror1D                  WOScreen placeholder
    Crystal (Laue)      WOLaueCrystal1D             WOScreen placeholder
    anything else       WOScreen1D placeholder      WOScreen placeholder (same name, reported)

The syned description is kept (name, boundary, surface shape, coating...), so upgrade followed by downgrade
gives back the original for the supported classes. Objects that are already wofryimpl objects are kept.
The propagation settings of the beamline (propagator, magnifications) are not in a syned file: they are set
afterwards (WOBeamline.get_propagation_info_list()).

Command line:

    python -m wofryimpl.util.json_upgrade in.json out.json --dimension 1
"""
import argparse
import sys

import numpy

from syned.syned_object import SynedObject
from syned.beamline.beamline import Beamline
from syned.beamline.beamline_element import BeamlineElement
from syned.beamline.element_coordinates import ElementCoordinates
from syned.beamline.shape import Rectangle, Plane, Sphere, Ellipsoid, Paraboloid, Side
from syned.beamline.optical_elements.ideal_elements.screen import Screen
from syned.beamline.optical_elements.ideal_elements.ideal_lens import IdealLens
from syned.beamline.optical_elements.absorbers.slit import Slit
from syned.beamline.optical_elements.absorbers.beam_stopper import BeamStopper
from syned.beamline.optical_elements.mirrors.mirror import Mirror
from syned.beamline.optical_elements.crystals.crystal import Crystal, DiffractionGeometry
from syned.storage_ring.light_source import LightSource
from syned.util.json_tools import load_from_json_file

from wofryimpl.propagator.light_source import WOLightSource
from wofryimpl.beamline.beamline import WOBeamline
from wofryimpl.beamline.optical_elements.ideal_elements.screen import WOScreen, WOScreen1D
from wofryimpl.beamline.optical_elements.ideal_elements.ideal_lens import WOIdealLens, WOIdealLens1D
from wofryimpl.beamline.optical_elements.absorbers.slit import WOSlit, WOSlit1D
from wofryimpl.beamline.optical_elements.absorbers.beam_stopper import WOBeamStopper, WOBeamStopper1D
from wofryimpl.beamline.optical_elements.mirrors.mirror import WOMirror1D
from wofryimpl.beamline.optical_elements.crystals.laue_crystal import WOLaueCrystal1D


def _is_wofry(obj):
    return type(obj).__module__.split(".")[0] in ("wofry", "wofryimpl")


def _placeholder(optical_element, dimension, report, why):
    report.append("%s '%s': %s, replaced by a %s" % (type(optical_element).__name__, optical_element.get_name(), why,
                                                       "WOScreen1D" if dimension == 1 else "WOScreen"))
    return (WOScreen1D if dimension == 1 else WOScreen)(name=optical_element.get_name())


def _mirror_1d(mirror, coordinates, report):
    """WOMirror1D placed at p = q = 0, propagating p and q itself (as the OASYS wofry mirror widget)."""
    surface = mirror.get_surface_shape()
    grazing = numpy.pi / 2 - coordinates.angle_radial()
    p, q = coordinates.p(), coordinates.q()
    if   type(surface).__name__ in ("Plane", "SurfaceShape"):
        shape, p_focus, q_focus = 0, p, q
    elif isinstance(surface, Sphere):  # any p, q with R = 2 p q / ((p + q) sin(grazing)): p = q = R sin(grazing)
        shape, p_focus = 1, surface.get_radius() * numpy.sin(grazing)
        q_focus = p_focus
    elif isinstance(surface, Ellipsoid):
        shape, (p_focus, q_focus) = 2, surface.get_p_q(grazing)
    elif isinstance(surface, Paraboloid):
        shape = 3
        focus = surface._pole_to_focus
        p_focus, q_focus = (1e10 * focus, focus) if surface._at_infinity == Side.SOURCE else (focus, 1e10 * focus)
    else:
        return None
    boundary = mirror.get_boundary_shape()
    if isinstance(boundary, Rectangle):
        mirror_length = boundary._y_top - boundary._y_bottom
    else:
        mirror_length = 1.0
        report.append("Mirror '%s': no rectangular boundary, mirror length 1 m" % mirror.get_name())
    new = WOMirror1D.create_from_keywords(name=mirror.get_name(), shape=shape, p_focus=p_focus, q_focus=q_focus,
                                          grazing_angle_in=grazing, p_distance=p, q_distance=q,
                                          mirror_length=mirror_length, verbose=0)
    for key in ("surface_shape", "boundary_shape", "coating", "coating_thickness"):  # keep the syned description
        new.set_value_from_key_name(key, mirror.get_value_from_key_name(key))
    report.append("Mirror '%s' -> WOMirror1D (distances p, q moved into the element, placed at p = q = 0)" % mirror.get_name())
    return new


def _laue_crystal_1d(crystal, coordinates):
    asymmetry = crystal._asymmetry_angle
    new = WOLaueCrystal1D(name=crystal.get_name(), crystal_descriptor=crystal._material,
                          hkl=[crystal._miller_index_h, crystal._miller_index_k, crystal._miller_index_l],
                          thickness=crystal._thickness, p=coordinates.p(), q=coordinates.q(),
                          alfa_deg=90.0 if asymmetry is None else 90.0 - numpy.degrees(asymmetry))
    for key in ("boundary_shape", "surface_shape"):
        new.set_value_from_key_name(key, crystal.get_value_from_key_name(key))
    return new


def _upgrade_element(beamline_element, dimension, report):
    """Returns the upgraded BeamlineElement."""
    optical_element, coordinates = beamline_element.get_optical_element(), beamline_element.get_coordinates()
    if _is_wofry(optical_element): return beamline_element

    name = optical_element.get_name()
    if   type(optical_element) is Screen:
        new = (WOScreen1D if dimension == 1 else WOScreen)(name=name)
        new._boundary_shape = optical_element.get_boundary_shape()
    elif type(optical_element) is Slit:
        new = (WOSlit1D if dimension == 1 else WOSlit)(name=name, boundary_shape=optical_element.get_boundary_shape())
    elif type(optical_element) is BeamStopper:
        new = (WOBeamStopper1D if dimension == 1 else WOBeamStopper)(name=name, boundary_shape=optical_element.get_boundary_shape())
    elif type(optical_element) is IdealLens:
        focal_x, focal_y = optical_element.focal_x(), optical_element.focal_y()
        if dimension == 2:
            new = WOIdealLens(name=name, focal_x=focal_x, focal_y=focal_y)
        else:
            plane = "horizontal" if focal_x is not None else "vertical"
            new = WOIdealLens1D(name=name, focal_length=focal_x if focal_x is not None else focal_y, plane=plane)
            if focal_x is not None and focal_y is not None:
                report.append("IdealLens '%s': 1D, only the horizontal focal length is used" % name)
        new._boundary_shape = optical_element.get_boundary_shape()
    elif type(optical_element) is Mirror and dimension == 1:
        new = _mirror_1d(optical_element, coordinates, report)
        if new is None:
            new = _placeholder(optical_element, dimension, report, "surface shape not available in wofry")
        else:
            coordinates = ElementCoordinates(p=0.0, q=0.0, angle_radial=coordinates.angle_radial(),
                                             angle_azimuthal=coordinates.angle_azimuthal(),
                                             angle_radial_out=coordinates._angle_radial_out)  # None = same as angle_radial
    elif type(optical_element) is Crystal and dimension == 1 and \
            optical_element._diffraction_geometry == DiffractionGeometry.LAUE:
        new = _laue_crystal_1d(optical_element, coordinates)
        report.append("Crystal '%s' -> WOLaueCrystal1D (bending radius, energy... set to defaults)" % name)
    else:
        new = _placeholder(optical_element, dimension, report, "no wofry %dD equivalent" % dimension)
    return BeamlineElement(optical_element=new, coordinates=coordinates)


def _upgrade_light_source(light_source, dimension, light_source_parameters, report):
    if light_source is None or _is_wofry(light_source): return light_source
    if type(light_source).__name__ == "EmptyLightSource": return light_source  # nothing to upgrade
    parameters = dict(light_source_parameters or {})
    parameters.setdefault("dimension", dimension)
    report.append("LightSource '%s' -> WOLightSource (%dD; wavefront settings: %s)" %
                  (light_source.get_name(), parameters["dimension"],
                   ", ".join("%s=%s" % kv for kv in parameters.items() if kv[0] != "dimension") or "defaults"))
    return WOLightSource(name=light_source.get_name(), electron_beam=light_source.get_electron_beam(),
                         magnetic_structure=light_source.get_magnetic_structure(), **parameters)


def upgrade(obj, dimension=1, light_source_parameters=None):
    """
    Convert a syned object into wofryimpl objects.

    Parameters
    ----------
    obj : Beamline, BeamlineElement or LightSource
    dimension : int, optional
        1 or 2: the wofry elements created.
    light_source_parameters : dict, optional
        Arguments of WOLightSource for the wavefront (energy, number_of_points_h, kind_of_wave...).

    Returns
    -------
    tuple
        (wofryimpl object, report): the report is a list of strings.
    """
    if dimension not in (1, 2): raise ValueError("dimension must be 1 or 2")
    report = []
    if isinstance(obj, Beamline):
        new = WOBeamline(light_source=_upgrade_light_source(obj.get_light_source(), dimension, light_source_parameters, report))
        infos = obj.get_propagation_info_list() if isinstance(obj, WOBeamline) else None
        for i, element in enumerate(obj.get_beamline_elements()):
            new.append_beamline_element(_upgrade_element(element, dimension, report),
                                        propagation_info=None if infos is None else infos[i])
        if infos is None:
            report.append("Propagation settings (propagator, magnifications) are not in a syned file: set them in "
                          "get_propagation_info_list()")
        return new, report
    if isinstance(obj, BeamlineElement): return _upgrade_element(obj, dimension, report), report
    if isinstance(obj, LightSource):     return _upgrade_light_source(obj, dimension, light_source_parameters, report), report
    if isinstance(obj, SynedObject):
        element = _upgrade_element(BeamlineElement(optical_element=obj, coordinates=ElementCoordinates()), dimension, report)
        return element.get_optical_element(), report
    raise TypeError("cannot upgrade %s" % type(obj).__name__)


def upgrade_file(file_in, file_out, dimension=1, light_source_parameters=None):
    """Load a syned json file, upgrade it and write it. Returns the report."""
    wofry_obj, report = upgrade(load_from_json_file(file_in), dimension=dimension,
                                light_source_parameters=light_source_parameters)
    wofry_obj.to_json(file_out)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m wofryimpl.util.json_upgrade",
                                     description="Convert a syned json file into a wofryimpl json file.")
    parser.add_argument("file_in")
    parser.add_argument("file_out")
    parser.add_argument("--dimension", type=int, default=1, choices=(1, 2))
    args = parser.parse_args(argv)
    for line in upgrade_file(args.file_in, args.file_out, dimension=args.dimension): print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
