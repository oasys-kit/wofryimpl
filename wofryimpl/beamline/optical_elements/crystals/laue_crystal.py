import numpy

from syned.beamline.optical_elements.crystals.crystal import Crystal, DiffractionGeometry
from wofry.beamline.decorators import OpticalElementDecorator
from wofry.propagator.wavefront1D.generic_wavefront import GenericWavefront1D
from wofryimpl.beamline.optical_elements.util.laue_crystal_focusing import LaueCrystalFocusing

class WOLaueCrystal1D(Crystal, OpticalElementDecorator):
    # wofry arguments saved in json in addition to the syned Crystal keys (name, material, miller indices,
    # thickness, asymmetry angle...). materials_library is not saved (the default library is used on reload).
    LAUE_KEYS = ("R", "poisson_ratio", "photon_energy", "p", "q", "alfa_deg", "integration_points", "npoints_x",
                 "a_factor", "flag_x_window", "x_half_width", "flag_x_centered", "use_fast_hyp1f1", "apply_absorption",
                 "chih2", "source_flag", "verbose")

    @classmethod
    def from_json_dictionary(cls, dictionary, decode):
        """Rebuilt with the constructor, which creates the internal LaueCrystalFocusing calculator."""
        values = {key: decode(value) for key, value in dictionary.items()}
        kwargs = {key: values[key] for key in cls.LAUE_KEYS + ("name", "thickness") if key in values}
        if "material" in values: kwargs["crystal_descriptor"] = values["material"]
        if all(("miller_index_" + i) in values for i in "hkl"):
            kwargs["hkl"] = [values["miller_index_h"], values["miller_index_k"], values["miller_index_l"]]
        if "alfa_deg" not in kwargs and values.get("asymmetry_angle") is not None:  # e.g. from a syned Crystal
            kwargs["alfa_deg"] = 90.0 - numpy.degrees(values["asymmetry_angle"])
        if kwargs.get("chih2") is not None: kwargs["chih2"] = complex(*kwargs["chih2"])
        obj = cls(**kwargs)
        if values.get("boundary_shape") is not None: obj._boundary_shape = values["boundary_shape"]
        return obj

    def __init__(self, name="",
                 crystal_descriptor="Si",
                 hkl=[1, 1, 1],
                 R=2.0, # m
                 poisson_ratio=0.2201,
                 photon_energy=20000.0,
                 thickness=250e-6,  # m
                 p=2.0,  # m
                 q=0.0,  # m
                 alfa_deg=2.0,  # CAN BE POSITIVE OR NEGATIVE)
                 integration_points=500,
                 npoints_x=100,
                 a_factor=1.0,
                 flag_x_window=0,  # x window: 0 = [-a*a_factor, a*a_factor], 1 = [-x_half_width, x_half_width]
                 x_half_width=100e-6,  # m, used if flag_x_window == 1
                 flag_x_centered=0,  # 0: true coordinate x; 1: window centred on the pattern, abscissas x - x_c (point source only)
                 use_fast_hyp1f1=2,  # 2026-11: default = exact Kummer computed once per grid (was 0)
                 apply_absorption=True,  # FEATURE (2026): pass-through; False reproduces paper2013.py (attsym=1)
                 chih2=None,  # FEATURE (2026): pass-through; if not None, overrides the computed chi_h*chi_hbar
                 source_flag=1,
                 verbose=0,
                 materials_library=None,
                 ):
        Crystal.__init__(self,
                         name,
                         material=crystal_descriptor,
                         diffraction_geometry=DiffractionGeometry.LAUE,
                         miller_index_h=int(hkl[0]),
                         miller_index_k=int(hkl[1]),
                         miller_index_l=int(hkl[2]),
                         asymmetry_angle=numpy.radians(90 - alfa_deg),
                         thickness=thickness,
                         )
        self._LaueCrystalFocusing = LaueCrystalFocusing(
            crystal_descriptor=crystal_descriptor,
            hkl=hkl,
            R=R*1e3, # mm
            poisson_ratio=poisson_ratio,
            photon_energy_in_keV=photon_energy*1e-3,
            thickness=thickness*1e3,  # mm
            p=p*1e3,  # mm
            alfa_deg=alfa_deg,  # CAN BE POSITIVE OR NEGATIVE)
            integration_points=integration_points,
            use_fast_hyp1f1=use_fast_hyp1f1,
            apply_absorption=apply_absorption,  # FEATURE (2026)
            chih2=chih2,  # FEATURE (2026)
            verbose=verbose,
            materials_library=materials_library,
        )
        if verbose: print(self._LaueCrystalFocusing.info())

        self._q_mm = q*1e3 # mm (used in the calculations)

        # constructor arguments, in the constructor units, saved in json (with the syned Crystal keys)
        self._R = R
        self._poisson_ratio = poisson_ratio
        self._photon_energy = photon_energy
        self._p = p
        self._q = q
        self._alfa_deg = alfa_deg
        self._integration_points = integration_points
        self._use_fast_hyp1f1 = use_fast_hyp1f1
        self._apply_absorption = apply_absorption
        self._chih2 = None if chih2 is None else [float(numpy.real(chih2)), float(numpy.imag(chih2))]  # json: [re, im]
        self._verbose = verbose
        self._add_support_text([(key, key.replace("_", " "), "") for key in self.LAUE_KEYS])
        self._npoints_x = npoints_x
        self._a_factor  = a_factor
        self._flag_x_window = flag_x_window
        self._x_half_width = x_half_width  # m
        self._flag_x_centered = flag_x_centered
        self._source_flag  = source_flag

    def applyOpticalElement(self, wavefront_in, parameters=None, element_index=None):
        if self._source_flag == 0: # external wavefront
            xx, yy_amplitude, wavefront = self._LaueCrystalFocusing.xscan_for_external_wavefront(
                                                                            Phi=wavefront_in.get_complex_amplitude(),
                                                                            Phi_tau=wavefront_in.get_abscissas() * 1e3,
                                                                            npoints_x=self._npoints_x,
                                                                            a_factor=self._a_factor,
                                                                            a_center=0.0,
                                                                            filename="",
                                                                            flag_x_window=self._flag_x_window,
                                                                            x_half_width=self._x_half_width * 1e3)
        elif self._source_flag == 1: # point source
            # flag_x_centered == 1: the window is centred on the centre x_c of the diffracted pattern
            # (lateral shift, GF2016 eqs. 25 and 32) and the abscissas are given as x - x_c.
            xc = self._LaueCrystalFocusing.lateral_shift(self._q_mm) if self._flag_x_centered else 0.0  # mm
            xx, yy_amplitude, wavefront = self._LaueCrystalFocusing.xscan(self._q_mm,
                                                                          npoints_x=self._npoints_x,
                                                                          a_factor=self._a_factor,
                                                                          a_center=-xc,
                                                                          filename="",
                                                                          flag_x_window=self._flag_x_window,
                                                                          x_half_width=self._x_half_width * 1e3)
            if self._flag_x_centered:
                wavefront = GenericWavefront1D.initialize_wavefront_from_arrays(
                    (xx - xc) * 1e-3, yy_amplitude, wavelength=wavefront.get_wavelength())
        return wavefront

    def qscan(self, qmin=0.0, qmax=10.0, qpoints=100):
        qq, amplitude = self._LaueCrystalFocusing.qscan(qmin=qmin*1e3, qmax=qmax*1e3, npoints=qpoints)
        return qq * 1e-3, amplitude

    def diffraction_profile_angle_scan(self, angle_min=0.0, angle_max=10.0, angle_points=100):
        THETA = numpy.linspace(angle_min, angle_max, angle_points)
        AMPLITUDE = self._LaueCrystalFocusing.diffraction_profile_angle_scan(THETA)
        return THETA, AMPLITUDE

    def to_python_code(self, do_plot=False, add_import_section=False):
        txt  = ""
        txt += "\n"
        txt += "\ntry:"
        txt += "\n    import xraylib as materials_library"
        txt += "\nexcept:"
        txt += "\n    from dabax.dabax_xraylib import DabaxXraylib"
        txt += "\n    materials_library = DabaxXraylib()"
        txt += "\n"
        txt += "\nfrom wofryimpl.beamline.optical_elements.crystals.laue_crystal import WOLaueCrystal1D"
        txt += "\n"
        txt += "\noptical_element = WOLaueCrystal1D(name='%s',"         % self.get_name()
        txt += "\n    crystal_descriptor = '%s',"                     % self._LaueCrystalFocusing._crystal_descriptor
        txt += "\n    hkl = %s,"                                      % self._LaueCrystalFocusing._hkl
        txt += "\n    R = %f, # m"                                    % (self._LaueCrystalFocusing._R * 1e-3)
        txt += "\n    poisson_ratio = %f,"                            % self._LaueCrystalFocusing._poisson_ratio
        txt += "\n    photon_energy = %f,"                            % (self._LaueCrystalFocusing._photon_energy_in_keV * 1e3)
        txt += "\n    thickness = %g,  # m,"                          % (self._LaueCrystalFocusing._thickness * 1e-3)
        txt += "\n    p = %f,  # m"                                   % (self._LaueCrystalFocusing._p * 1e-3)
        txt += "\n    q = %f,  # m"                                   % self._q
        txt += "\n    alfa_deg = %f,  # CAN BE POSITIVE OR NEGATIVE)" % self._LaueCrystalFocusing._alfa_deg
        txt += "\n    integration_points = %d,"                       % self._LaueCrystalFocusing._integration_points
        txt += "\n    npoints_x = %d,"                                % self._npoints_x
        txt += "\n    a_factor = %g,"                                 % self._a_factor
        txt += "\n    flag_x_window = %d,  # 0: window +-a*a_factor, 1: window +-x_half_width" % self._flag_x_window
        txt += "\n    x_half_width = %g,  # m"                         % self._x_half_width
        txt += "\n    flag_x_centered = %d,  # 1: window centred on the pattern, abscissas x - x_c" % self._flag_x_centered
        txt += "\n    use_fast_hyp1f1 = %d,"                          % self._LaueCrystalFocusing._use_fast_hyp1f1
        txt += "\n    apply_absorption = %s,"                         % self._LaueCrystalFocusing._apply_absorption
        txt += "\n    chih2 = %s,"                                    % repr(self._LaueCrystalFocusing._chih2)
        txt += "\n    source_flag = %d,"                              % self._source_flag
        txt += "\n    verbose = %d,"                                  % self._LaueCrystalFocusing._verbose
        txt += "\n    materials_library = materials_library)"

        txt += "\n"
        # the call to applyOpticalElement is written by the beamline (as for the other elements), not here
        if self._source_flag == 1:
            txt += "\ninput_wavefront = None  # point source: the crystal builds its own incident wave"

        txt += "\n\n# qq, amplitude = optical_element.qscan(qmin=0.01, qmax=5, qpoints=500)"
        txt += "\n# plot(qq, numpy.abs(amplitude) ** 2, title='q [m]')"

        txt += "\n\n# angle, angle_amplitude = optical_element.diffraction_profile_angle_scan(angle_min=-50e-6, angle_max=50e-6, angle_points=1000)"
        txt += "\n# plot(angle, numpy.abs(angle_amplitude) ** 2, title='Diffraction Profile', xtitle='angle [rad]', ytitle='Intensity [a.u.]')"

        txt += "\n"
        return txt

    #
    # added
    #
    def get_dimension(self):
        return 1
