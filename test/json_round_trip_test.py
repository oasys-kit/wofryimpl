"""
json round trip of the wofryimpl classes: save with to_json(), reload with syned's loader, compare.

Two levels:
  * parameters: every constructor argument kept by the object (attribute "_<argument>") must come back;
  * behaviour: a wavefront propagated through the original and the reloaded element must be identical
    (sources: the wavefront they create).

Known failures are marked xfail(strict=True): a fix turns them into XPASS, which fails the run until the
mark is removed (see plan-for-review.md, step 2).
"""
import inspect
import json
import warnings

import numpy
import pytest

from syned.util.json_tools import load_from_json_text
from syned.beamline.beamline_element import BeamlineElement
from syned.beamline.element_coordinates import ElementCoordinates
from syned.beamline.shape import Rectangle, Ellipse
from syned.storage_ring.electron_beam import ElectronBeam
from syned.storage_ring.magnetic_structures.undulator import Undulator

from wofry.propagator.wavefront1D.generic_wavefront import GenericWavefront1D
from wofry.propagator.wavefront2D.generic_wavefront import GenericWavefront2D
from wofry.propagator.propagator import PropagationManager, PropagationElements, PropagationParameters

from wofryimpl.propagator.propagators1D.fresnel_zoom import FresnelZoom1D
from wofryimpl.propagator.propagators2D.fresnel_zoom_xy import FresnelZoomXY2D
from wofryimpl.propagator.light_source import WOLightSource
from wofryimpl.propagator.light_source_h5file import WOH5FileLightSource
from wofryimpl.beamline.beamline import WOBeamline
from wofryimpl.beamline.optical_elements.absorbers.slit import WOSlit, WOSlit1D, WOGaussianSlit, WOGaussianSlit1D
from wofryimpl.beamline.optical_elements.absorbers.beam_stopper import WOBeamStopper, WOBeamStopper1D
from wofryimpl.beamline.optical_elements.ideal_elements.screen import WOScreen, WOScreen1D
from wofryimpl.beamline.optical_elements.ideal_elements.ideal_lens import WOIdealLens, WOIdealLens1D
from wofryimpl.beamline.optical_elements.ideal_elements.toolbox import WOToolbox1D
from wofryimpl.beamline.optical_elements.mirrors.mirror import WOMirror1D
from wofryimpl.beamline.optical_elements.refractors.lens import WOLens, WOLens1D
from wofryimpl.beamline.optical_elements.refractors.thin_object import WOThinObject, WOThinObject1D
from wofryimpl.beamline.optical_elements.refractors.thin_object_corrector import WOThinObjectCorrector, WOThinObjectCorrector1D
from wofryimpl.beamline.optical_elements.crystals.laue_crystal import WOLaueCrystal1D

KNOWN = "known bug, fixed in step 2 of plan-for-review.md"


def round_trip(obj):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return load_from_json_text(obj.to_json())


def canonical(value):
    """Comparable form: syned objects by their json content, numpy values as lists."""
    def default(v):
        if hasattr(v, "to_dictionary"): return v.to_dictionary()
        if isinstance(v, numpy.ndarray): return v.tolist()
        if isinstance(v, numpy.generic): return v.item()
        return repr(v)
    return json.dumps(value, default=default, sort_keys=True)


def lost_arguments(obj, reloaded):
    """Constructor arguments stored by obj as "_<argument>" that do not come back equal."""
    lost = []
    for argument in inspect.signature(type(obj).__init__).parameters:
        attribute = "_" + argument
        if argument == "self" or not hasattr(obj, attribute): continue
        a, b = getattr(obj, attribute), getattr(reloaded, attribute, "<missing>")
        same = canonical(a) == canonical(b)
        if not same: lost.append(argument)
    return lost


# ----------------------------------------------------------------------------------------------------
# objects with non-default values
# ----------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def profile_1d(tmp_path_factory):
    x = numpy.linspace(-5e-4, 5e-4, 201)
    file_name = tmp_path_factory.mktemp("profiles") / "profile_1d.dat"
    numpy.savetxt(file_name, numpy.column_stack((x, 1e-3 * (x / 5e-4) ** 2)))
    return str(file_name)


@pytest.fixture(scope="module")
def wavefront_h5(tmp_path_factory):
    file_name = str(tmp_path_factory.mktemp("h5") / "wavefront.h5")
    wavefront = GenericWavefront1D.initialize_wavefront_from_range(-1e-4, 1e-4, 300, wavelength=1e-10)
    wavefront.set_gaussian(2e-5)
    wavefront.save_h5_file(file_name, subgroupname="wfr", intensity=True, phase=False, overwrite=True, verbose=False)
    return file_name


def electron_beam():
    return ElectronBeam(energy_in_GeV=6.0, energy_spread=0.001, current=0.2)


def undulator():
    return Undulator(K_vertical=1.5, period_length=0.02, number_of_periods=100)


SOURCES = {
    "WOLightSource_1D": pytest.param(
        lambda: WOLightSource(name="gauss 1D", electron_beam=electron_beam(), magnetic_structure=undulator(),
                              dimension=1, initialize_from=0, range_from_h=-2e-5, range_to_h=3e-5,
                              number_of_points_h=321, energy=12345.0, kind_of_wave=2, sigma_h=4e-6),
        marks=pytest.mark.xfail(strict=True, reason=KNOWN + ": only 'dimension' saved")),
    "WOLightSource_2D": pytest.param(
        lambda: WOLightSource(name="spherical 2D", dimension=2, initialize_from=0, range_from_h=-2e-5, range_to_h=2e-5,
                              range_from_v=-1e-5, range_to_v=1e-5, number_of_points_h=101, number_of_points_v=51,
                              energy=8000.0, kind_of_wave=1, radius=30.0),
        marks=pytest.mark.xfail(strict=True, reason=KNOWN + ": only 'dimension' saved")),
}


def sources_h5(wavefront_h5):
    return WOH5FileLightSource(name="from file", electron_beam=electron_beam(), magnetic_structure=undulator(),
                               h5file=wavefront_h5, filepath="wfr")


ELEMENTS_1D = {
    "WOSlit1D": lambda p: WOSlit1D(name="slit", boundary_shape=Rectangle(-5e-5, 6e-5, -5e-5, 5e-5)),
    "WOGaussianSlit1D": lambda p: WOGaussianSlit1D(name="gslit", boundary_shape=Rectangle(-5e-5, 5e-5, -5e-5, 5e-5)),
    "WOBeamStopper1D": lambda p: WOBeamStopper1D(name="stop", boundary_shape=Rectangle(-2e-5, 2e-5, -2e-5, 2e-5)),
    "WOScreen1D": lambda p: WOScreen1D(name="screen"),
    "WOIdealLens1D": lambda p: WOIdealLens1D(name="lens", focal_length=2.0),
    "WOToolbox1D": lambda p: WOToolbox1D(name="toolbox", shift_center=1e-5, angular_shift=1e-6, crop_factor=0.8),
    "WOMirror1D": pytest.param(
        lambda p: WOMirror1D.create_from_keywords(name="mirror", shape=1, p_focus=10.0, q_focus=2.0,
                                                  grazing_angle_in=0.003, verbose=0),
        marks=pytest.mark.xfail(strict=True, reason=KNOWN + ": keywords_at_creation not saved")),
    "WOLens1D": pytest.param(
        lambda p: WOLens1D.create_from_keywords(name="crl", shape=1, radius=50e-6, lens_aperture=4e-4,
                                                number_of_curved_surfaces=2, n_lenses=5, material="Be", verbose=0),
        marks=pytest.mark.xfail(strict=True, reason=KNOWN + ": keywords_at_creation not saved")),
    "WOThinObject1D": pytest.param(
        lambda p: WOThinObject1D(name="thin", file_with_thickness_mesh=p, material="External",
                                 refraction_index_delta=3e-6, att_coefficient=50.0, verbose=0),
        marks=pytest.mark.xfail(strict=True, reason=KNOWN + ": refraction_index_delta, att_coefficient not saved")),
}

ELEMENTS_2D = {
    "WOSlit": lambda: WOSlit(name="slit", boundary_shape=Rectangle(-1e-5, 1.2e-5, -5e-6, 6e-6)),
    "WOSlit_ellipse": lambda: WOSlit(name="slit", boundary_shape=Ellipse(-1e-5, 1e-5, -5e-6, 5e-6)),
    "WOGaussianSlit": lambda: WOGaussianSlit(name="gslit", boundary_shape=Rectangle(-1e-5, 1e-5, -5e-6, 5e-6)),
    "WOBeamStopper": lambda: WOBeamStopper(name="stop", boundary_shape=Rectangle(-3e-6, 3e-6, -2e-6, 2e-6)),
    "WOScreen": lambda: WOScreen(name="screen"),
    "WOIdealLens": lambda: WOIdealLens(name="lens", focal_x=3.0, focal_y=2.0),
    "WOLens": pytest.param(
        lambda: WOLens.create_from_keywords(name="crl", number_of_curved_surfaces=2, two_d_lens=0, lens_radius=50e-6,
                                            n_lenses=3, aperture_dimension_h=1e-4, aperture_dimension_v=1e-4, verbose=0),
        marks=pytest.mark.xfail(strict=True, reason=KNOWN + ": keywords_at_creation not saved")),
}

PARAMETERS_ONLY = {  # too heavy, or needing data, to propagate in a unit test: constructor arguments compared
    "WOThinObject": pytest.param(
        lambda: WOThinObject(name="thin", file_with_thickness_mesh="mesh.h5", material="External",
                             refraction_index_delta=3e-6, att_coefficient=50.0, verbose=0),
        marks=pytest.mark.xfail(strict=True, reason=KNOWN)),
    "WOThinObjectCorrector": pytest.param(
        lambda: WOThinObjectCorrector(name="corr", material="Al", correction_method=2, focus_at=7.0,
                                      wall_thickness=1e-5, apply_correction_to_wavefront=1, verbose=0),
        marks=pytest.mark.xfail(strict=True, reason=KNOWN)),
    "WOThinObjectCorrector1D": pytest.param(
        lambda: WOThinObjectCorrector1D(name="corr", material="Al", correction_method=2, focus_at=7.0,
                                        wall_thickness=1e-5, fit_fraction_in_length=0.3, fit_filename="fit.txt", verbose=0),
        marks=pytest.mark.xfail(strict=True, reason=KNOWN)),
    "WOLaueCrystal1D": pytest.param(
        lambda: WOLaueCrystal1D(name="laue", crystal_descriptor="Si", hkl=[2, 2, 0], R=3.0, photon_energy=30000.0,
                                thickness=5e-4, p=5.0, q=1.0, alfa_deg=5.0, npoints_x=150, flag_x_window=1,
                                x_half_width=5e-5),
        marks=pytest.mark.xfail(strict=True, reason=KNOWN + ": only the syned Crystal part saved")),
}


# ----------------------------------------------------------------------------------------------------
# propagation helpers
# ----------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def manager():
    manager = PropagationManager.Instance()
    for propagator in (FresnelZoom1D(), FresnelZoomXY2D()):
        try: manager.add_propagator(propagator)
        except Exception: pass  # already registered
    return manager


def propagate(manager, optical_element, wavefront, handler, parameters):
    elements = PropagationElements()
    elements.add_beamline_element(BeamlineElement(optical_element=optical_element,
                                                  coordinates=ElementCoordinates(p=0.0, q=1.0)),
                                  element_parameters=parameters)
    return manager.do_propagation(propagation_parameters=PropagationParameters(wavefront=wavefront,
                                                                               propagation_elements=elements),
                                  handler_name=handler).get_intensity()


def wavefront_1d():
    wavefront = GenericWavefront1D.initialize_wavefront_from_range(-5e-4, 5e-4, 1000, wavelength=1e-10)
    wavefront.set_gaussian(2e-4)
    return wavefront


def wavefront_2d():
    wavefront = GenericWavefront2D.initialize_wavefront_from_range(-5e-5, 5e-5, -5e-5, 5e-5, (200, 200), wavelength=1e-10)
    wavefront.set_gaussian(2e-5, 2e-5)
    return wavefront


# ----------------------------------------------------------------------------------------------------
# tests
# ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("make", ELEMENTS_1D.values(), ids=ELEMENTS_1D.keys())
def test_element_1d_propagates_identically(make, manager, profile_1d):
    original = make(profile_1d)
    reloaded = round_trip(original)
    assert type(reloaded) is type(original)
    assert lost_arguments(original, reloaded) == []
    a = propagate(manager, original, wavefront_1d(), FresnelZoom1D.HANDLER_NAME, {"magnification_x": 1.0})
    b = propagate(manager, reloaded, wavefront_1d(), FresnelZoom1D.HANDLER_NAME, {"magnification_x": 1.0})
    numpy.testing.assert_allclose(b, a, rtol=1e-10, atol=1e-12 * a.max())


@pytest.mark.parametrize("make", ELEMENTS_2D.values(), ids=ELEMENTS_2D.keys())
def test_element_2d_propagates_identically(make, manager):
    original = make()
    reloaded = round_trip(original)
    assert type(reloaded) is type(original)
    assert lost_arguments(original, reloaded) == []
    parameters = {"shift_half_pixel": 1, "magnification_x": 1.0, "magnification_y": 1.0}
    a = propagate(manager, original, wavefront_2d(), FresnelZoomXY2D.HANDLER_NAME, parameters)
    b = propagate(manager, reloaded, wavefront_2d(), FresnelZoomXY2D.HANDLER_NAME, parameters)
    numpy.testing.assert_allclose(b, a, rtol=1e-10, atol=1e-12 * a.max())


@pytest.mark.parametrize("make", PARAMETERS_ONLY.values(), ids=PARAMETERS_ONLY.keys())
def test_element_parameters_kept(make):
    original = make()
    reloaded = round_trip(original)
    assert type(reloaded) is type(original)
    assert lost_arguments(original, reloaded) == []


@pytest.mark.parametrize("make", SOURCES.values(), ids=SOURCES.keys())
def test_light_source_wavefront_identical(make):
    original = make()
    reloaded = round_trip(original)
    assert type(reloaded) is type(original)
    assert reloaded.get_name() == original.get_name()
    assert lost_arguments(original, reloaded) == []
    numpy.testing.assert_allclose(reloaded.get_wavefront().get_intensity(), original.get_wavefront().get_intensity())


@pytest.mark.xfail(strict=True, reason=KNOWN + ": name, electron beam, magnetic structure not saved")
def test_h5file_light_source(wavefront_h5):
    original = sources_h5(wavefront_h5)
    reloaded = round_trip(original)
    numpy.testing.assert_allclose(reloaded.get_wavefront().get_intensity(), original.get_wavefront().get_intensity())
    assert lost_arguments(original, reloaded) == []
    assert reloaded.get_electron_beam() is not None and reloaded.get_magnetic_structure() is not None


@pytest.mark.xfail(strict=True, reason=KNOWN + ": cannot be created without arguments")
def test_cmd_light_source_can_be_reloaded():
    from wofryimpl.propagator.light_source_cmd import WOLightSourceCMD
    WOLightSourceCMD()


@pytest.mark.xfail(strict=True, reason=KNOWN + ": propagation_info_list not saved")
def test_beamline_keeps_propagation_settings():
    beamline = WOBeamline(light_source=WOLightSource(dimension=1))
    beamline.append_beamline_element(BeamlineElement(WOSlit1D(name="slit", boundary_shape=Rectangle(-1e-5, 1e-5, -1e-5, 1e-5)),
                                                     ElementCoordinates(p=10.0, q=0.0)),
                                     propagation_info={"propagator_class_name": "FresnelZoom1D",
                                                       "propagator_handler_name": FresnelZoom1D.HANDLER_NAME,
                                                       "propagator_additional_parameters_names": ["magnification_x"],
                                                       "propagator_additional_parameters_values": [2.5]})
    reloaded = round_trip(beamline)
    assert type(reloaded) is WOBeamline
    assert reloaded.get_propagation_info_list() == beamline.get_propagation_info_list()


def test_reload_needs_no_extra_packages():
    """CLASS_MODULE: a wofryimpl file reloads as wofryimpl classes without extra_packages, and without warnings."""
    beamline = WOBeamline()
    beamline.append_beamline_element(BeamlineElement(WOSlit1D(name="slit"), ElementCoordinates(p=1.0)))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        reloaded = load_from_json_text(beamline.to_json())
    assert type(reloaded.get_beamline_element_at(0).get_optical_element()) is WOSlit1D
