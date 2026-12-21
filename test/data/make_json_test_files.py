"""
Writes json beamlines for trying the json loading in OASYS (menu Wofry or Syned > Load ... beamline from JSON file(s)...):

    wofry_1d_full.json   1D: Gaussian source, slit, mirror (ellipse), CRL, toolbox, screen
    wofry_2d.json        2D: Gaussian source, double slit, CRL, screen
    plain_syned_1d.json  1D source, slit, ideal lens, screen, downgraded to plain syned (no wofry classes,
                         no propagation settings): the Wofry menu asks 1D or 2D and upgrades it

Run from any folder: the files are written next to this script.
"""
import os

from syned.beamline.beamline_element import BeamlineElement
from syned.beamline.element_coordinates import ElementCoordinates
from syned.beamline.shape import Rectangle, DoubleRectangle
from syned.util.downgrade import downgrade

from wofryimpl.beamline.beamline import WOBeamline
from wofryimpl.propagator.light_source import WOLightSource
from wofryimpl.beamline.optical_elements.absorbers.slit import WOSlit, WOSlit1D
from wofryimpl.beamline.optical_elements.mirrors.mirror import WOMirror1D
from wofryimpl.beamline.optical_elements.refractors.lens import WOLens, WOLens1D
from wofryimpl.beamline.optical_elements.ideal_elements.ideal_lens import WOIdealLens1D
from wofryimpl.beamline.optical_elements.ideal_elements.toolbox import WOToolbox1D
from wofryimpl.beamline.optical_elements.ideal_elements.screen import WOScreen, WOScreen1D

HERE = os.path.dirname(os.path.abspath(__file__))


def zoom_1d(magnification):
    return {"propagator_class_name": "FresnelZoom1D", "propagator_handler_name": "FRESNEL_ZOOM_1D",
            "propagator_additional_parameters_names": ["magnification_x"],
            "propagator_additional_parameters_values": [magnification]}


def zoom_2d(magnification):
    return {"propagator_class_name": "FresnelZoomXY2D", "propagator_handler_name": "FRESNEL_ZOOM_XY_2D",
            "propagator_additional_parameters_names": ["shift_half_pixel", "magnification_x", "magnification_y"],
            "propagator_additional_parameters_values": [1, magnification, magnification]}


def beamline_1d_full():
    beamline = WOBeamline(light_source=WOLightSource(name="Generic Wavefront 1D", dimension=1, range_from_h=-5e-4,
                                                     range_to_h=5e-4, number_of_points_h=1000, energy=10000.0,
                                                     kind_of_wave=2, sigma_h=1e-4))
    beamline.append_beamline_element(BeamlineElement(WOSlit1D(name="slit", boundary_shape=Rectangle(-2e-4, 2e-4, -2e-4, 2e-4)),
                                                     ElementCoordinates(p=10.0)), propagation_info=zoom_1d(2.0))
    # the mirror propagates p and q itself (as the OASYS widget): coordinates p = q = 0, no propagation settings
    beamline.append_beamline_element(BeamlineElement(WOMirror1D.create_from_keywords(
        name="mirror", shape=2, p_focus=20.0, q_focus=10.0, grazing_angle_in=3e-3, p_distance=10.0, q_distance=5.0,
        zoom_factor=0.5, mirror_length=0.4, mirror_points=800), ElementCoordinates(p=0.0, q=0.0)), propagation_info={})
    beamline.append_beamline_element(BeamlineElement(WOLens1D.create_from_keywords(name="crl", radius=2e-4, n_lenses=3,
                                                                                   material="Be"),
                                                     ElementCoordinates(p=1.0)), propagation_info=zoom_1d(1.0))
    beamline.append_beamline_element(BeamlineElement(WOToolbox1D(name="toolbox", crop_factor=0.8, shift_center=1e-6),
                                                     ElementCoordinates(p=0.0)), propagation_info=zoom_1d(1.0))
    beamline.append_beamline_element(BeamlineElement(WOScreen1D(name="screen"), ElementCoordinates(p=4.0)),
                                     propagation_info=zoom_1d(0.5))
    return beamline


def beamline_2d():
    beamline = WOBeamline(light_source=WOLightSource(name="Generic Wavefront 2D", dimension=2, range_from_h=-5e-4,
                                                     range_to_h=5e-4, range_from_v=-5e-4, range_to_v=5e-4,
                                                     number_of_points_h=200, number_of_points_v=200, energy=10000.0,
                                                     kind_of_wave=2, sigma_h=1e-4, sigma_v=1e-4))
    beamline.append_beamline_element(BeamlineElement(WOSlit(name="double slit", boundary_shape=DoubleRectangle(
        -1e-4, -2e-5, -1e-4, 1e-4, 2e-5, 1e-4, -1e-4, 1e-4)), ElementCoordinates(p=10.0)), propagation_info=zoom_2d(1.0))
    beamline.append_beamline_element(BeamlineElement(WOLens.create_from_keywords(
        name="crl", lens_radius=2e-4, n_lenses=3, material="Be", aperture_dimension_h=1e-3, aperture_dimension_v=1e-3),
        ElementCoordinates(p=1.0)), propagation_info=zoom_2d(1.0))
    beamline.append_beamline_element(BeamlineElement(WOScreen(name="screen"), ElementCoordinates(p=5.0)),
                                     propagation_info=zoom_2d(0.5))
    return beamline


def beamline_plain_syned_1d():
    beamline = WOBeamline(light_source=WOLightSource(name="Generic Wavefront 1D", dimension=1, range_from_h=-5e-4,
                                                     range_to_h=5e-4, number_of_points_h=1000, energy=10000.0,
                                                     kind_of_wave=2, sigma_h=1e-4))
    beamline.append_beamline_element(BeamlineElement(WOSlit1D(name="slit", boundary_shape=Rectangle(-5e-5, 5e-5, -5e-5, 5e-5)),
                                                     ElementCoordinates(p=10.0)), propagation_info=zoom_1d(1.0))
    beamline.append_beamline_element(BeamlineElement(WOIdealLens1D(name="lens", focal_length=5.0), ElementCoordinates(p=1.0)),
                                     propagation_info=zoom_1d(1.0))
    beamline.append_beamline_element(BeamlineElement(WOScreen1D(name="screen"), ElementCoordinates(p=5.0)),
                                     propagation_info=zoom_1d(0.1))
    plain, report = downgrade(beamline)
    return plain


if __name__ == "__main__":
    for file_name, beamline in (("wofry_1d_full.json", beamline_1d_full()), ("wofry_2d.json", beamline_2d()),
                                ("plain_syned_1d.json", beamline_plain_syned_1d())):
        beamline.to_json(os.path.join(HERE, file_name))
