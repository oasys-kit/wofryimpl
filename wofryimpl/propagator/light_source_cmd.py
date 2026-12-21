"""
WOLightSourceCMD — wofry undulator light source using pySRU for on-axis spectral calculations.
"""
import numpy
from syned.storage_ring.light_source import LightSource
from syned.storage_ring.electron_beam import ElectronBeam
from syned.storage_ring.magnetic_structures.undulator import Undulator

from wofry.beamline.decorators import LightSourceDecorator
from wofryimpl.propagator.util.undulator_coherent_mode_decomposition_1d import UndulatorCoherentModeDecomposition1D

class WOLightSourceCMD(LightSource, LightSourceDecorator, UndulatorCoherentModeDecomposition1D):
    def __init__(self,
                 name                = "Undefined",
                 # electron_beam       = None,
                 # magnetic_structure  = None,
                 undulator_coherent_mode_decomposition_1d = None,
                 dimension           = 1,
                 ):

        if undulator_coherent_mode_decomposition_1d is None:
            undulator_coherent_mode_decomposition_1d = UndulatorCoherentModeDecomposition1D()

        electron_beam = ElectronBeam(energy_in_GeV=undulator_coherent_mode_decomposition_1d.electron_energy,
                                     current=undulator_coherent_mode_decomposition_1d.electron_current)
        magnetic_structure = Undulator(K_vertical=undulator_coherent_mode_decomposition_1d.K,
                                       period_length=undulator_coherent_mode_decomposition_1d.undulator_period,
                                       number_of_periods=undulator_coherent_mode_decomposition_1d.undulator_nperiods)

        LightSource.__init__(self, name=name, electron_beam=electron_beam, magnetic_structure=magnetic_structure)
        UndulatorCoherentModeDecomposition1D.__init__(self,
                 electron_energy      = undulator_coherent_mode_decomposition_1d.electron_energy     ,
                 electron_current     = undulator_coherent_mode_decomposition_1d.electron_current    ,
                 undulator_period     = undulator_coherent_mode_decomposition_1d.undulator_period    ,
                 undulator_nperiods   = undulator_coherent_mode_decomposition_1d.undulator_nperiods  ,
                 K                    = undulator_coherent_mode_decomposition_1d.K                   ,
                 photon_energy        = undulator_coherent_mode_decomposition_1d.photon_energy       ,
                 abscissas_interval   = undulator_coherent_mode_decomposition_1d.abscissas_interval  ,
                 number_of_points     = undulator_coherent_mode_decomposition_1d.number_of_points    ,
                 distance_to_screen   = undulator_coherent_mode_decomposition_1d.distance_to_screen  ,
                 scan_direction       = undulator_coherent_mode_decomposition_1d.scan_direction      ,
                 magnification_x_forward = undulator_coherent_mode_decomposition_1d.magnification_x_forward,
                 magnification_x_backward = undulator_coherent_mode_decomposition_1d.magnification_x_backward,
                 sigmaxx              = 1.0 / numpy.sqrt(undulator_coherent_mode_decomposition_1d.mxx)  ,
                 sigmaxpxp            = 1.0 / numpy.sqrt(undulator_coherent_mode_decomposition_1d.mxpxp),
                 useGSMapproximation  = undulator_coherent_mode_decomposition_1d.useGSMapproximation ,
                 e_energy_dispersion_flag                    = undulator_coherent_mode_decomposition_1d.e_energy_dispersion_flag,
                 e_energy_dispersion_sigma_relative          = undulator_coherent_mode_decomposition_1d.e_energy_dispersion_sigma_relative,
                 e_energy_dispersion_interval_in_sigma_units = undulator_coherent_mode_decomposition_1d.e_energy_dispersion_interval_in_sigma_units,
                 e_energy_dispersion_points                  = undulator_coherent_mode_decomposition_1d.e_energy_dispersion_points,
                )

        self._dimension =  dimension
        self._set_support_text([
                    ("name",       "Name", ""),
                    ("dimension",  "dimension", ""),
                    ("cmd_inputs", "inputs of the coherent mode decomposition", ""),
            ] )

    @property
    def dimension(self):  # same value as the saved "_dimension" (kept in step after a json reload)
        return self._dimension

    @dimension.setter
    def dimension(self, value):
        self._dimension = value

    # inputs of the coherent mode decomposition, saved in json as one dictionary
    CMD_INPUTS = ("electron_energy", "electron_current", "undulator_period", "undulator_nperiods", "K", "photon_energy",
                  "abscissas_interval", "number_of_points", "distance_to_screen", "scan_direction",
                  "magnification_x_forward", "magnification_x_backward", "sigmaxx", "sigmaxpxp", "useGSMapproximation",
                  "e_energy_dispersion_flag", "e_energy_dispersion_sigma_relative",
                  "e_energy_dispersion_interval_in_sigma_units", "e_energy_dispersion_points")

    @property
    def _cmd_inputs(self):
        inputs = {}
        for key in self.CMD_INPUTS:
            if   key == "sigmaxx":   inputs[key] = float(1.0 / numpy.sqrt(self.mxx))
            elif key == "sigmaxpxp": inputs[key] = float(1.0 / numpy.sqrt(self.mxpxp))
            else:                    inputs[key] = getattr(self, key)
        return inputs

    @classmethod
    def from_json_dictionary(cls, dictionary, decode):
        """Rebuilt with the constructor (the modes are not saved: they are recalculated with calculate())."""
        return cls(name=decode(dictionary.get("name", "Undefined")),
                   dimension=decode(dictionary.get("dimension", 1)),
                   undulator_coherent_mode_decomposition_1d=UndulatorCoherentModeDecomposition1D(
                       **decode(dictionary.get("cmd_inputs", {}))))

    def get_dimension(self):
        return self._dimension

    # from Wofry Decorator
    def get_wavefront(self):
        self.get_eigenvector_wavefront(mode=0)

    def to_python_code(self, do_plot=True, add_import_section=False):

        txt = ""

        txt += "#"
        txt += "\n# create output_wavefront\n#"
        txt += "\n#"

        if self._dimension == 1:
            txt += "\nfrom wofryimpl.propagator.util.undulator_coherent_mode_decomposition_1d import UndulatorCoherentModeDecomposition1D"

        else:
            raise Exception("Not implemented")

        txt += "\ncoherent_mode_decomposition = UndulatorCoherentModeDecomposition1D("
        txt += "\n    electron_energy=%g," % self.electron_energy
        txt += "\n    electron_current=%g," % self.electron_current
        txt += "\n    undulator_period=%g," % self.undulator_period
        txt += "\n    undulator_nperiods=%g," % self.undulator_nperiods
        txt += "\n    K=%g," % self.K
        txt += "\n    photon_energy=%g," % self.photon_energy
        txt += "\n    abscissas_interval=%g," % self.abscissas_interval
        txt += "\n    number_of_points=%g," % self.number_of_points
        txt += "\n    distance_to_screen=%g," % self.distance_to_screen
        txt += "\n    magnification_x_forward=%g," % self.magnification_x_forward
        txt += "\n    magnification_x_backward=%g," % self.magnification_x_backward
        txt += "\n    scan_direction='%s'," % self.scan_direction
        txt += "\n    sigmaxx=%g,"   % (1.0 / numpy.sqrt(self.mxx))
        txt += "\n    sigmaxpxp=%g," % (1.0 / numpy.sqrt(self.mxpxp))
        if self.useGSMapproximation:
            txt += "\n    useGSMapproximation=True,"
        else:
            txt += "\n    useGSMapproximation=False,"

        txt += "\n    e_energy_dispersion_flag=%d," % (self.e_energy_dispersion_flag)
        txt += "\n    e_energy_dispersion_sigma_relative=%g," % (self.e_energy_dispersion_sigma_relative)
        txt += "\n    e_energy_dispersion_interval_in_sigma_units=%g," % (self.e_energy_dispersion_interval_in_sigma_units)
        txt += "\n    e_energy_dispersion_points=%g)" % (self.e_energy_dispersion_points)

        txt += "\n\n# make calculation"
        txt += "\ncoherent_mode_decomposition_results = coherent_mode_decomposition.calculate()"

        txt += "\n\nmode_index = 0"
        txt += "\noutput_wavefront = coherent_mode_decomposition.get_eigenvector_wavefront(mode_index)"

        return txt


if __name__ == "__main__":
    # u = UndulatorCoherentModeDecomposition1D()
    # tmp = WOLightSourceCMD(name="",undulator_coherent_mode_decomposition_1d=u)
    pass
