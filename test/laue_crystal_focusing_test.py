"""
Unit tests of LaueCrystalFocusing (bent Laue crystal propagator of Guigay & Ferrero 2016).

Run with:  python -m unittest test.laue_crystal_focusing_test   (from the wofryimpl root; about 10 s)
"""
import io
import contextlib
import unittest

import numpy

from wofryimpl.beamline.optical_elements.util.laue_crystal_focusing import LaueCrystalFocusing


def crystal(**kw):
    """Si 111, 20 keV, 250 um, R = 2 m, p = 29 m, symmetric: the 20 keV case of Guigay & Ferrero (2016)."""
    d = dict(crystal_descriptor="Si", hkl=[1, 1, 1], poisson_ratio=0.2201, photon_energy_in_keV=20.0,
             thickness=0.25, R=2000.0, p=29000.0, alfa_deg=0.0, integration_points=2000, verbose=0)
    d.update(kw)
    return LaueCrystalFocusing(**d)


def peaks(q, y, n=2):
    from scipy.signal import find_peaks
    ip, _ = find_peaks(y, prominence=0.1 * y.max())
    ip = ip[numpy.argsort(y[ip])[::-1][:n]]
    return numpy.sort(q[ip])


class LaueCrystalFocusingTest(unittest.TestCase):

    def test_constants(self):
        """the three historical constants dicts: eqs. 23 and 31 identical, eq. 30 without pe, acmax, kiny."""
        for alfa in (0.0, 2.0):
            l = crystal(alfa_deg=alfa)
            k23 = l._calculate_constats_for_equation23_2016()
            k30 = l._calculate_constats_for_equation30_2016()
            k31 = l._calculate_constats_for_equation31_2016()
            self.assertEqual(set(k23), set(k31))
            self.assertEqual(set(k31) - set(k30), {"pe", "acmax", "kiny"})
            for key in k30:
                self.assertEqual(numpy.asarray(k30[key]).tolist(), numpy.asarray(k31[key]).tolist())

    def test_focal_positions(self):
        """symmetric 20 keV case: the two dynamical foci at 0.555 and 3.58 m (paper, Fig. 9 and Table S4)."""
        l = crystal()
        q, y = l.qscan(qmin=100.0, qmax=5000.0, npoints=981)
        f = peaks(q, numpy.abs(y) ** 2)
        numpy.testing.assert_allclose(f, [555.0, 3580.0], atol=5.0)

    def test_symmetric_limit(self):
        """alfa -> 0: the Kummer form tends to the Bessel form of the symmetric crystal."""
        q0, y0 = crystal(alfa_deg=0.0).qscan(qmin=200.0, qmax=4000.0, npoints=39)
        qe, ye = crystal(alfa_deg=1e-3).qscan(qmin=200.0, qmax=4000.0, npoints=39)
        i0, ie = numpy.abs(y0) ** 2, numpy.abs(ye) ** 2
        self.assertLess(numpy.abs(i0 - ie).max() / i0.max(), 2e-3)

    def test_kummer_modes(self):
        """use_fast_hyp1f1 = 1 (approximations) and 2 (exact, cached grid) give the same q-scan."""
        out = []
        for mode in (1, 2):
            q, y = crystal(alfa_deg=1.0, use_fast_hyp1f1=mode, integration_points=1000).qscan(
                qmin=200.0, qmax=4000.0, npoints=39)
            out.append(numpy.abs(y) ** 2)
        self.assertLess(numpy.abs(out[0] - out[1]).max() / out[1].max(), 1e-3)

    def test_profile_sign_and_parseval(self):
        """diffraction profile: theta has the sign of x/q (as the WOFRY Fraunhofer propagator), and
        int |D_h(theta)|^2 dtheta = lambda int |D_h(x)|^2 dx (Parseval)."""
        from wofry.propagator.wavefront1D.generic_wavefront import GenericWavefront1D
        from wofryimpl.propagator.propagators1D.fraunhofer import Fraunhofer1D
        l = crystal(photon_energy_in_keV=17.0, thickness=0.155, R=1000.0, p=0.0, alfa_deg=10.0,
                    integration_points=4000)
        lam = l._calculate_constants()["lambda1"]                         # mm
        x, D, _ = l.xscan(q=0.0, npoints_x=2 ** 14, a_factor=60)          # exit field, mm
        wf = GenericWavefront1D.initialize_wavefront_from_arrays(x * 1e-3, D, wavelength=lam * 1e-3)
        with contextlib.redirect_stdout(io.StringIO()):
            wo = Fraunhofer1D.propagate_wavefront(wf, 1000.0)                # 1 km, SI units
        th = wo.get_abscissas() / 1000.0
        m = numpy.abs(th) < 300e-6
        th, I_far = th[m], numpy.abs(wo.get_complex_amplitude()[m]) ** 2
        I_ft = numpy.abs(l.diffraction_profile_angle_scan(th)) ** 2
        centroid = lambda y: (th * y).sum() / y.sum()
        self.assertLess(centroid(I_far), -10e-6)                          # the band is at theta < 0 here
        self.assertLess(abs(centroid(I_ft) - centroid(I_far)), 1e-6)
        # Parseval
        xx, DD, _ = l.xscan(q=0.0, npoints_x=4001, a_factor=1.0)
        t = numpy.linspace(-600e-6, 600e-6, 6001)
        FF = numpy.abs(l.diffraction_profile_angle_scan(t)) ** 2
        ratio = numpy.trapezoid(FF, t) / (lam * numpy.trapezoid(numpy.abs(DD) ** 2, xx))
        self.assertAlmostEqual(ratio, 1.0, delta=5e-3)

    def test_verbose(self):
        """verbose = 0: no output at all."""
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            l = crystal(alfa_deg=1.0, integration_points=200)
            l.xscan(q=0.0, npoints_x=11)
            l.xscan(q=1000.0, npoints_x=11)
            l.qscan(qmin=100.0, qmax=1000.0, npoints=5)
            l.diffraction_profile_angle_scan(numpy.linspace(-1e-5, 1e-5, 5))
            l.xscan_for_external_wavefront(npoints_x=11)
        self.assertEqual(buf.getvalue(), "")

    def test_external_wavefront_edges(self):
        """an incident field given exactly over the Borrmann fan keeps its end points (rounding of tau at the edges):
        same result as the field given on a wider grid. Flat diamond 111, 17 keV, 155 um, alpha = 10 deg."""
        l = crystal(crystal_descriptor="Diamond", photon_energy_in_keV=17.0, thickness=0.155, R=1e15, p=0.0,
                    alfa_deg=10.0, poisson_ratio=0.05)
        theta_B = l.get_crystal_data()[0]
        al = numpy.radians(10.0)
        t1 = 0.155 / numpy.cos(al + theta_B)
        gamma = numpy.cos(al + theta_B) / numpy.cos(al - theta_B)   # as a user computes it (Table 1 of the paper)
        a = 0.5 * t1 * numpy.sin(2 * theta_B)
        k = l._calculate_constants()["k"]
        out = []
        for tau in (numpy.linspace(-gamma * a, gamma * a, 2000), numpy.linspace(-1.01 * gamma * a, 1.01 * gamma * a, 20001)):
            x, D, _ = l.xscan_for_external_wavefront(Phi=numpy.exp(1j * k * 3e-6 * tau), Phi_tau=tau, npoints_x=3,
                                                     flag_x_window=1, x_half_width=1e-6)
            out.append(abs(D[1]) ** 2)
        self.assertAlmostEqual(out[0] / out[1], 1.0, delta=1e-4)

    def test_external_wavefront_function(self):
        """incident field given as a function (f_input_wave=1): same result as the sampled field (f_input_wave=0) on a
        fine grid, and, for the matched wave of a bent crystal, independent of the exit point x."""
        l = crystal(crystal_descriptor="Diamond", photon_energy_in_keV=17.0, thickness=0.155, R=1000.0, p=0.0,
                    alfa_deg=10.0, poisson_ratio=0.05)
        kw = l._calculate_constants()
        k, a, gamma = kw["k"], kw["a"], kw["gamma"]
        p_R = gamma ** 2 * 1000.0 / (gamma ** 2 * kw["mu2"] + kw["g"])            # Rowland condition (mm)
        wave = lambda t: numpy.exp(1j * k * (t ** 2 / (2 * p_R) + 5e-6 * t))
        x, D1, _ = l.xscan_for_external_wavefront(Phi=wave, npoints_x=3, flag_x_window=1, x_half_width=0.5 * a,
                                                  f_input_wave=1)
        tau = numpy.linspace(-1.6 * gamma * a, 1.6 * gamma * a, 200001)
        x, D0, _ = l.xscan_for_external_wavefront(Phi=wave(tau), Phi_tau=tau, npoints_x=3, flag_x_window=1,
                                                  x_half_width=0.5 * a, f_input_wave=0)
        numpy.testing.assert_allclose(abs(D1) ** 2, abs(D0) ** 2, rtol=1e-5)
        self.assertLess(numpy.ptp(abs(D1) ** 2) / abs(D1[1]) ** 2, 1e-10)               # x-independence
        with self.assertRaises(ValueError):
            l.xscan_for_external_wavefront(Phi=wave(tau), npoints_x=3, f_input_wave=1)    # an array with flag 1

    def test_virtual_focus_phase(self):
        """the single-integral fields at q < 0 (virtual foci) equal, in modulus and phase, the exit field propagated
        with the Fresnel kernel exp(ikq) exp(ik(x-u)^2/2q) / sqrt(i lambda q), q < 0 (principal root)."""
        for p in (0.0, 29000.0):
            l = crystal(p=p, integration_points=1000)
            k, a = l._calculate_constants()["k"], l._calculate_constants()["a"]
            lam = 2 * numpy.pi / k
            q = -800.0
            u, D0, _ = l.xscan(q=0.0, npoints_x=12001, a_factor=1.0 + 0.06 / a, a_center=-l.lateral_shift(0.0))
            xc = l.lateral_shift(q)
            x, Dq, _ = l.xscan(q=q, npoints_x=31, a_factor=0.015 / a, a_center=-xc)
            kern = numpy.exp(1j * k * q) * numpy.exp(1j * k * (x[:, None] - u[None, :]) ** 2 / (2 * q)) \
                / numpy.sqrt(1j * lam * q + 0j)
            prop = kern @ D0 * (u[1] - u[0])
            i = numpy.argmax(numpy.abs(Dq))
            self.assertAlmostEqual(abs(prop[i] / Dq[i]), 1.0, delta=1e-2)
            self.assertAlmostEqual(numpy.angle(prop[i] / Dq[i]), 0.0, delta=0.02)

    def test_cache_bound(self):
        """the influence-function cache is bounded, and results do not depend on evictions."""
        l = crystal(alfa_deg=1.0, integration_points=200)
        kw = l._calculate_constants()
        a = kw["a"]
        grids = [numpy.linspace(-a, a, 50 + i) for i in range(l._INFLUENCE_CACHE_MAX + 5)]
        first = l._influence_on_grid(grids[0], **kw).copy()
        for g in grids[1:]:
            l._influence_on_grid(g, **kw)
        self.assertLessEqual(len(l._influence_cache), l._INFLUENCE_CACHE_MAX)
        numpy.testing.assert_array_equal(l._influence_on_grid(grids[0], **kw), first)   # recomputed


if __name__ == "__main__":
    unittest.main()
