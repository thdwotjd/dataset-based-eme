"""Physics regression tests. No MODE license is required."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.constants import c, epsilon_0

import em_simulation as sim
from em_simulation.roughness.boundary import tau
from em_simulation.roughness.cascade import combine, reduce_cells
from em_simulation.geometry.geometry import Geometry


class Sweep:
    def __init__(self):
        x = np.linspace(-1e-6, 1e-6, 21)
        self.values = dict(x={"x": x[:, None]}, y={"y": x[:, None]})
        for i in (1, 2):
            e = np.zeros((len(x), len(x), 1, 1, 3), complex)
            e[..., 0] = (1 if i == 1 else x[:, None, None, None]*1e6)
            e *= np.exp(0.7j*i)
            h = np.roll(e, 1, axis=-1) / 250
            key = f"mode{i}_"
            self.values[key+"E"] = {"E": e}
            self.values[key+"H"] = {"H": h}
            self.values[key+"neff"] = {"neff": np.array([2.5 - 0.2*i])}
            self.values[key+"TEpol"] = {"TE polarization fraction": np.array([1.])}

    def getsweepresult(self, sweep, key):
        return self.values[key]


def walls(params):
    x = params["top_width"]/2
    return {name: sim.Sidewall((sign*x, -0.4e-6), (sign*x, 0.4e-6),
                               (sign, 0), 4., 2., 0.11e-6)
            for name, sign in zip(("left", "right"), (-1, 1))}


def radiation(params, q, beta, sources):
    assert sources["left"].current.shape == (64, 2, 3)
    return np.tile(np.eye(2)*1e10, (len(q), len(beta), 1, 1))


class Step(Geometry):
    def calc_simulation_parameters(self):
        return [(1e-6, 0.), (1.1e-6, 0.), (1.1e-6, 0.)], [0.2e-6, 0.25e-6]


class RoughnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.temp.name)
        sample = Path(__file__).resolve().parents[1]/"sample_datasets/Si_rectangular_single_waveguide"
        info = (sample/"dataset_info.py").read_text()
        info += """
    def __init__(self):
        self.mode_numbers = 2
        self.parameter_names = ["top_width", "curvature"]
        self.parameters = {"top_width": np.array([1e-6]), "curvature": np.array([0.])}
        self.parameter_types = {"top_width": "Length", "curvature": "Number"}
        self.FDE_crosssection = {"crosssection_x":"x", "crosssection_y":"y"}
        self.wavelength = 1.55e-6
        self.cladding_index = 1.44
"""
        (cls.folder/"dataset_info.py").write_text(info)
        cls.config = sim.RoughnessDatasetConfig(
            boundaries=walls, include_backscatter=True, q=np.linspace(-1e8, 1e8, 101),
            radiation_solver=radiation)
        updater = sim.DataUpdater(cls.folder, is_testmode=True, roughness=cls.config)
        updater._is_testmode = False
        updater.mode = Sweep()
        p = (1e-6, 0.)
        neff, pol, overlap = updater.post_process_sweep_data_modified(p, [])
        updater.neff, updater.TE_pol, updater.overlap = neff, pol, overlap
        updater.save_data()

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.data = sim.DataUpdater(self.folder, is_testmode=True)
        self.point = (1e-6, 0.)
        self.rec = self.data.couplings.records[self.point]
        self.length = 0.75e-6
        self.geo = sim.SingleStraightWaveguide(self.data, np.float64(1e-6), self.length)
        self.geo._verbose = False
        self.psd = sim.RoughnessPSD.exponential(1e-9, 50e-9)

    def simulate(self, **kw):
        run = sim.RoughnessRun(**kw)
        return sim.Runner(sim.EME(self.geo, roughness=run)).mode_power_matrix()

    def test_tensor_shape_derivative(self):
        eps = np.array([[5., 0.3, 0.5], [0.3, 4., -0.2], [0.5, -0.2, 3.]])
        delta = np.array([[1., -2., 0.], [-2., 0.2, 0.], [0., 0., 1.]])
        f = np.array([1.2j, 0.1, -1.+0.7j])
        e = f.copy()
        e[0] = (f[0]-eps[0, 1:]@f[1:])/eps[0, 0]
        dt = (tau(eps+1e-6*delta)-tau(eps-1e-6*delta))/(2e-6)
        np.testing.assert_allclose(f.conj()@dt@f, e.conj()@delta@e, rtol=1e-8)

    def test_sidewall_isotropic_normal_and_tangent(self):
        x = np.linspace(-1e-6, 1e-6, 31)
        field = np.ones((1, 3, 31, 31), complex)
        g, b, _ = walls({"top_width": 1e-6})["left"].evaluate(field, (0,1), (x,x), 1.55e-6)
        exact = 2*np.pi*c/1.55e-6/4 * epsilon_0*0.8e-6*(2*(4-2) - (1/4-1/2)*4**2)
        np.testing.assert_allclose(g, exact)
        np.testing.assert_allclose(b, exact)

    def test_roundtrip_and_symmetric_width(self):
        g = self.rec["G_forward"]
        np.testing.assert_allclose(g, g.conj().transpose(0, 2, 1))
        self.assertGreater(abs(g[0, 1, 0]), 1e8)
        self.assertAlmostEqual((g[0, 1, 0]/g[1, 1, 0]).real, -1., places=5)
        p = sim.RoughnessPSD.exponential(1e-9, 50e-9, 1.)
        out = self.simulate(psd=p, seed=5)
        self.assertLess(out.forward_power[1, 0], 1e-16)

    def test_zero_csv_and_seed(self):
        path = self.folder/"measured.csv"
        path.write_text("s_m,left_m,right_m\n0,0,0\n1e-6,0,0\n")
        res = self.simulate(profile=sim.RoughnessProfile.from_csv(path))
        np.testing.assert_allclose(res.forward_power, np.eye(2))
        self.assertIsNone(res.radiated_power)
        a = self.simulate(psd=self.psd, seed=7, include_backscatter=True)
        b = self.simulate(psd=self.psd, seed=7, include_backscatter=True)
        np.testing.assert_array_equal(a.forward_power, b.forward_power)
        self.assertGreater(a.reflected_power.sum(), 0.)
        np.testing.assert_allclose((a.forward_power+a.reflected_power).sum(0), 1., atol=1e-12)

    def test_radiation_power_balance(self):
        a = self.simulate(psd=self.psd, seed=1, include_backscatter=True, include_radiation=True)
        self.assertTrue(np.all(a.radiated_power > 0))
        np.testing.assert_allclose((a.forward_power+a.reflected_power).sum(0)+a.radiated_power,
                                   1., atol=1e-11, rtol=0)

    def test_finite_length_covariance(self):
        result = sim.roughness_statistics(self.geo, self.psd, include_backscatter=True, max_step=1e-9)
        b = self.geo.output_data["beta"][0, :2].real.astype(float)
        for key, power, q in [
            ("G_forward", result.mean_roughness_xt, b[0]-b[1]),
            ("G_backward", result.mean_roughness_reflection, b[0]+b[1]),
        ]:
            z = 1/50e-9 - 1j*q
            integral = 2*(self.length/z + np.expm1(-self.length*z)/z**2).real
            expected = np.sum(abs(self.rec[key][:, 1, 0])**2)*1e-18*integral
            np.testing.assert_allclose(power[1, 0], expected, rtol=2e-4)

    def test_gaussian_mc(self):
        psd = sim.RoughnessPSD.gaussian([0., 0.1e-9], 50e-9)
        pred = sim.roughness_statistics(self.geo, psd).mean_roughness_xt[1, 0]
        out = sim.roughness_statistics(self.geo, psd, method="monte_carlo", samples=120, seed=3)
        np.testing.assert_allclose(out.mean_total_xt[1, 0], pred, rtol=0.32)
        self.assertGreater(out.quantile_total_xt[0.95][1, 0], out.mean_total_xt[1, 0])

    def test_bragg_phase_matching(self):
        self.rec["G_forward"][:] = 0.
        g = 2e12
        self.rec["G_backward"][:] = 0.
        self.rec["G_backward"][0, 0, 0] = g
        beta = self.geo.calc_output_data()["beta"][0, 0].real
        s = np.linspace(0, self.length, 601)
        h = 1e-10*np.cos(2*beta*s)
        profile = sim.RoughnessProfile(s, {"left":h, "right":0*s})
        a = self.simulate(profile=profile, include_backscatter=True)
        expected = 1j*1e-10*g/2*(self.length+np.expm1(4j*beta*self.length)/(4j*beta))
        np.testing.assert_allclose(a.reflected_amplitude[0, 0], expected, rtol=2e-4)

    def test_phase_and_tracking_invariance(self):
        p, q = self.point, (1.1e-6, 0.)
        d = self.data
        d.parameter_grid["top_width"] = np.array([p[0], q[0]])
        order = [1, 0, 3, 2]
        d.neff[q], d.TE_pol[q] = d.neff[p][order], d.TE_pol[p][order]
        ref = np.block([[np.eye(2), -np.eye(2)], [np.eye(2), -np.eye(2)]])
        outputs = []
        for theta in (0., 1.3):
            u = np.exp(1j*np.array([theta, -theta/3]))
            w = np.r_[u, u.conj()]
            d.overlap[p] = {p:ref, q:ref[:,order]*w}
            d.overlap[q] = {p:ref[order]*w[:,None], q:ref[order][:,order]*w[:,None]*w}
            d.couplings.records[q] = {
                "G_forward":self.rec["G_forward"][:,::-1,::-1]*u.conj()[:,None]*u,
                "G_backward":self.rec["G_backward"][:,::-1,::-1]*u[:,None]*u,
            }
            self.geo = Step(d, verbose=False)
            a = self.simulate(psd=self.psd, seed=7, include_backscatter=True)
            b = sim.roughness_statistics(self.geo, self.psd, include_backscatter=True)
            outputs.append((a.forward_power, a.reflected_power, b.mean_roughness_xt))
            np.testing.assert_array_equal(self.geo._tracking_mode_names[1], [1,0])
        np.testing.assert_allclose(outputs[0], outputs[1], atol=1e-12, rtol=1e-8)

    def test_odd_tree(self):
        rng = np.random.default_rng(2)
        s = np.eye(4) + 0.01*rng.normal(size=(15,4,4))
        ref = np.eye(4), None
        for item in s:
            ref = combine(ref, (item, None))
        np.testing.assert_allclose(reduce_cells(s, None)[0], ref[0])

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            self.simulate(psd=sim.RoughnessPSD.exponential(1e-9, 50e-9, 1.1))
        with self.assertRaises(ValueError):
            self.simulate(psd=self.psd, profile=sim.RoughnessProfile([0,1], {"left":[0,1]}))
        with self.assertRaisesRegex(ValueError, "G_backward|backscatter"):
            self.rec.pop("G_backward")
            self.simulate(psd=self.psd, include_backscatter=True)

    def test_radiation_light_cone(self):
        solver = sim.HomogeneousRadiation(1.55e-6, 1.44, azimuths=8)
        grid = np.linspace(-1e-6, 1e-6, 21)
        field = np.ones((1,3,21,21), complex)
        source = walls({"top_width":1e-6})["left"].evaluate(
            field, (0,1), (grid, grid), 1.55e-6)[2]
        amps = solver({}, np.array([-1e7, 0]), [1e7], {"left":source})
        self.assertGreater(np.linalg.norm(amps[0]), 0)
        self.assertEqual(np.linalg.norm(amps[1]), 0)

    def test_directional_fast_path(self):
        from em_simulation.roughness.cascade import propagate_cells, blocks
        f = self.rec["G_forward"]
        z = np.zeros_like(f)
        g = blocks(f, z, z, f.conj())
        h = self.psd.sample(25, 1e-8, 2, 88)
        widths = np.full(25, 1e-8)
        beta = np.array([1.5e7+100j,1.45e7])
        a = propagate_cells(beta, g, h, widths)
        b = propagate_cells(beta, g, h, widths, np.zeros(2))
        np.testing.assert_allclose(a[0], b[0], atol=1e-13)

    def test_missing_sidecar(self):
        self.data.couplings.records.clear()
        with self.assertRaisesRegex(ValueError, "roughness_coupling"):
            self.simulate(psd=self.psd)

    def test_covariance_mixed_sections(self):
        # A smooth reflecting junction plus an independent first-order
        # finite-difference check of the full internal-feedback derivative.
        p, q = self.point, (1.1e-6, 0.)
        d = self.data
        d.parameter_grid["top_width"] = np.array([p[0], q[0]])
        d.neff[q], d.TE_pol[q] = d.neff[p], d.TE_pol[p]
        self_o = d.same_mode_overlap_matrix()
        d.overlap[p] = {p:self_o, q:1.1*self_o}
        d.overlap[q] = {p:self_o/1.1, q:self_o}
        d.couplings.records[q] = self.rec
        self.geo = Step(d, verbose=False)
        sigma = 1e-12
        # Effectively a constant signed displacement of one wall.
        model = sim.RoughnessPSD.exponential([sigma,0.], 1e3)
        estimate = sim.roughness_statistics(self.geo, model, include_backscatter=True)
        actual = []
        for sign in (1,-1):
            profile = sim.RoughnessProfile([0.,1e-6], {"left":[sign*sigma]*2, "right":[0.]*2})
            actual.append(self.simulate(profile=profile, include_backscatter=True))
        for key, target in (("forward_amplitude", estimate.mean_roughness_xt),
                            ("reflected_amplitude", estimate.mean_roughness_reflection)):
            delta = (getattr(actual[0], key)-getattr(actual[1], key))/2
            np.testing.assert_allclose(abs(delta)**2, target, rtol=1e-5, atol=1e-22)
