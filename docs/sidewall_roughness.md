# Sidewall roughness in dataset-based EME

## Reproduce a silicon example

From the repository root with the project dependencies and an installed MODE API, run

```powershell
python -m examples.roughness_si ../roughness-si-demo --acquire
python -m examples.roughness_si ../roughness-si-demo
```

The first invocation creates a fresh directory, copies the packaged Si model and solves a single 1 µm by 200 nm cross section. The second reads the saved results offline. The four modes in this example are indexed by the solver. Check their polarization and spatial symmetry before assigning names such as TE0 and TE1.

## Build another dataset

Work in a fresh directory with the model and its matching `dataset_info.py`. Add the following method to `DatasetInfo`. These values illustrate the packaged straight silicon model propagating along x. Replace them with the actual cross section and relative permittivities at the simulated wavelength.

```python
def roughness_walls(self, params):
    from em_simulation import Sidewall
    half = params["top_width"] / 2
    return {
        name: Sidewall(
            start=(sign*half, 0.), end=(sign*half, 200e-9),
            normal=(sign, 0.), eps_inside=3.47637955**2,
            eps_outside=1.44400230**2, offset=10e-9, samples=80,
        )
        for name, sign in (("left", -1), ("right", 1))
    }
```

Each segment is specified in the ordered transverse coordinates of the FDE grid, here (y,z). Its outward unit normal sets positive displacement. A scalar displacement is shared along that segment. Use more segment names and a wall correlation matrix if needed. For sloped walls, specify the sloped edge and its true normal. For a bend parameterized by centerline length, set `metric` to the ratio of local wall radius to reference radius, for example `metric=lambda yz: 1 + curvature*yz[:,0]` **only** when positive y points radially outwards and the reference is at y = 0. Use the same reference radius for beta, correlation length and distance.

For a reciprocal anisotropic core, pass a real symmetric positive definite 3 by 3 tensor in global solver XYZ coordinates. For uniaxial LN with a unit optic axis `u` expressed in that frame, use
`eps_inside = no**2*np.eye(3) + (ne**2-no**2)*np.outer(u,u)`.
Compute `u` for each point from the same crystal rotation used in the FDE model. In an x-cut bend this can vary even at fixed curvature. Set the correct rotation parameter in the grid. An X-cut label alone cannot determine the azimuth. The implementation rotates tensors into each wall frame internally. Complex material tensors, nonreciprocal media and exact leaky-mode adjoints are outside this model.

```python
import numpy as np
import em_simulation as sim

cfg = sim.RoughnessDatasetConfig(
    walls=("left", "right"), include_backscatter=True,
)
data = sim.DataUpdater("datasets/my_guide", roughness=cfg)
try:
    data.populate_dataframe(
        parameter_names=["top_width", "curvature"],
        parameter_ranges=[[1.0e-6, 1.2e-6], [0., 0.]],
    )
finally:
    data.mode.close()
```

The dataset grid must contain these values. Unspecified axes use their full range. The updater also acquires neighbor points for junctions. An optional `boundaries=params_to_walls` callable in the config overrides the metadata method. Keep the model, mesh, wall definitions and optional radiation backend fixed when extending a dataset.

* `neff.pkl`, `TE_pol.pkl` and `overlap.pkl` keep the original container format. New roughness datasets use 1 W modes and include self overlaps. Always use the new EME path with them. Keep the three files with their sidecars.
* `roughness_coupling.npz` contains `G_forward` and optionally `G_backward` in m⁻², ordered by point, wall, output mode and input mode. It also stores point coordinates, a phase anchor per mode, grid identifiers, mode normalization and a checksum for the overlap and index data. The fields are discarded. A repeat solve with inconsistent phase, order or wall response fails. Resolve actual degeneracies before acquisition.
* `roughness_radiation.npz` is optional. It stores `q` in rad/m and `W[point,q,mode,wall,wall]`.

Legacy overlaps alone cannot determine boundary fields. Existing datasets keep their original simulation path. Recompute from the FDE model in a new folder to add roughness. Never load untrusted pickle files or dataset metadata.

## Simulate all guided pairs

```python
data = sim.DataUpdater("../roughness-si-demo", is_testmode=True)
wg = sim.SingleStraightWaveguide(data, np.float64(1e-6), length=10e-6)
psd = sim.RoughnessPSD.exponential(
    sigma=1e-9, correlation_length=50e-9, wall_correlation=0.,
)
run = sim.RoughnessRun(psd=psd, seed=7, include_backscatter=True)
eme = sim.EME(wg, roughness=run)
out = sim.Runner(eme).mode_power_matrix()
print(out.input_modes, out.output_modes)
print(out.forward_power, out.reflected_power)
print(eme.propagator.positions, eme.propagator.heights)
smooth = sim.Runner(sim.EME(wg)).mode_power_matrix()
```

Both matrices are **linear power fractions** for independent launches from the left. Columns follow `input_modes`. Rows follow `output_modes` for transmission, and `input_modes` for reflection. Tracked labels are zero based. The through diagonal includes the original transmitted signal. To isolate conversion, select pairs with distinct tracked labels. Convert power fractions to dB using `10*np.log10(power)`. If XT is defined relative to through power, divide by through power first. Roughness is applied only to present guided modes according to DREME's existing cladding and loss masks. Inspect these masks for your platform.

For a measured wall profile use

```python
profile = sim.RoughnessProfile.from_csv("measured_sidewalls.csv")
run = sim.RoughnessRun(profile=profile, include_backscatter=True)
out = sim.Runner(sim.EME(wg, roughness=run)).mode_power_matrix()
```

Use header `s_m,left_m,right_m`, strictly increasing distance covering the entire device, and signed displacements in meters. Equal positive displacements widen a rectangular core. Opposite displacements translate it. Match the signs of any measured correlation to this convention. Profiles use linear interpolation with their DC component retained.

## Statistical estimates and optimization

```python
born = sim.roughness_statistics(wg, psd, include_backscatter=True)
print(born.mean_roughness_xt, born.mean_roughness_reflection)
mc = sim.roughness_statistics(
    wg, psd, method="monte_carlo", samples=256, seed=7,
    include_backscatter=True, quantiles=(0.95,),
)
print(mc.mean_total_xt, mc.quantile_total_xt[0.95])
```

The covariance method differentiates the smooth bidirectional S cascade at each longitudinal cell. For each input/output pair the response kernel K includes both smooth propagation directions, junctions and cell length. The result is the finite-length quadratic form K C K† with the sampled process covariance C. Its diagonal measures first-order amplitude variance including phase noise. It cannot predict depletion. For a uniform guide and independent walls the expression reduces to

    sum_j |G_nm,j|² integral[-L,L] (L-|u|) R_j(u) exp(i Δβ u) du.

Forward conversion uses the propagation constant difference. Reflection uses the sum. For L much greater than Lc the integral approaches L S(Δβ) for an even real autocorrelation. The two-sided PSD integrates to the variance with measure dq/(2π). Exponential and Gaussian models use exp(-|u|/Lc) and exp(-(u/Lc)²). Supply a vector for per-wall RMS and a positive semidefinite correlation matrix for multiple walls. One stationary correlation length applies to the entire run. Use a measured or externally generated profile for position-dependent statistics.

Monte Carlo returns the mean of |S(h)-S(0)|² as well as total power statistics from |S(h)|². The latter includes interference, multiple scattering and optional attenuation. The two estimators agree to leading order for weak disorder. Check sample convergence before reporting tails. For uncertain process data, vary the PSD family, RMS, wall correlation and Lc without regenerating the dataset. Evaluate the worst off-diagonal pair over scenarios alongside nominal transmission and reflection.

## Numerical model and limitations

With time dependence exp(-iωt), normalize using the real longitudinal flux Re integral(E × H*)/2. For f = (D_normal, E_t1, E_t2), the forward overlap is

    G_nm = (ω/4) integral f_n† [tau(eps_in) - tau(eps_out)] f_m metric dl.

The tensor transform follows [Kottke, Farjadpour and Johnson (2008)](https://math.mit.edu/~stevenj/papers/KottkeFa08.pdf). In isotropic media it reduces to the [moving-boundary formula](https://math.mit.edu/~stevenj/papers/JohnsonIb02.pdf). For the reciprocal backward partner E− = E+*, H− = −H+*, use the transpose of f_n in place of the conjugate transpose. The full generator has blocks [[F,B*],[B,F*]] with F Hermitian and B symmetric. A reciprocal scattering sheet exp(i sum_j G_j h_j ds) sits between two smooth half steps. Cascading sheets preserves power for lossless guided propagation. The local boundary perturbation is first order in displacement. Repeated propagation does not recover omitted higher-order shape derivatives.

Use a single dataset-backed geometry, including tapers or bends. The S path uses Lorentz junctions with self and cross overlaps in the saved basis even for a smooth comparison. Composite and direct geometries, T matrices, forced projections and length rescaling are unsupported. Construct another geometry for a length change. The roughness grid is independent of the EME grid. Reduce `max_step` and refine both grids until powers converge. For long devices covariance memory scales with sample count times wall count times guided mode pairs.

One-sided linear extrapolation uses E at one and two offsets inward. Ensure both interpolation stencils lie inside the core and check corner, mesh and offset convergence. For the sample fundamental Si mode at 1550 nm, central differencing widths 0.98 and 1.02 µm gave dβ/dw = 8.3951e11 m⁻². The predicted (G_left + G_right)/2 at 1 µm was 8.4915e11 for 5 nm offset and 8.5137e11 for 10 nm. This checks a single diagonal sensitivity. Off-diagonal elements and LN bends need independent device validation.

## Radiation is a separate approximation

For a roughness-enabled acquisition, set both `q` and `radiation_solver` in the dataset config. The silicon example uses `HomogeneousRadiation`. Use `include_radiation=True` in a PSD run for local mean excess attenuation. Without that flag, `radiated_power` is None. The code accumulates only the modeled roughness radiation dissipated by each propagation cell, including local backward waves. Absorption, bend loss already in Im(beta), and discarded ports are separate. This calculation uses ensemble mean rates within each realization. It does not predict coherent far fields or the realization-specific loss from a CSV.

Following the [corrected volume-current approach](https://math.mit.edu/~stevenj/papers/JohnsonPo05.pdf), place a sheet on the exterior trace. If F_out maps exterior E to f in the wall frame, the current per unit displacement is -iω F_out† Δtau f, rotated to XYZ. The built-in solver integrates the transverse far-field projection of this current with the homogeneous Green function. It uses k_z = beta + q along the propagation axis and dP/dΩ = k² Z |J_transverse|²/(32π²). It omits rescattering of radiation by the smooth core, substrate, other interfaces and curvature. Treat absolute values for high contrast, LN and bends as estimates requiring calibration.

For a full-wave backend supply `solver(parameters, q, beta, sources)`. It receives a dictionary of unit-displacement wall sources with XYZ current, transverse positions, axes and quadrature weights. Integrate with those weights once. Return complex outgoing amplitudes A with shape [q, forward input mode, radiation channel, wall]. Normalize to unit guided launch and outgoing power in the same channel basis across walls. Exclude guided modes and include angular quadrature in A. The stored response W = A† A gives the power attenuation rate

    alpha_m = integral trace(W_m(q) S_h(q)) dq/(2π).

Choose q covering all relevant radiating channels and check quadrature convergence. The analytic model uses the cladding light cone. Backward attenuation uses reciprocity and an even real wall spectrum. Rates are diagonal in guided mode space. This approximation omits radiation interference between modes and distant sections. The demo RMS and correlation length are illustrative.

## Example regression values

At 10 µm length with 1 nm RMS, independent walls and exponential Lc = 50 nm, the four-mode sample gave mean Born power from tracked mode 0 to 1 of −51.982 dB. Halving the maximum step from 6.25 to 3.125 nm gave −51.986 dB. For 256 forward-only realizations with seed 7331, the mean total power was −52.203 dB and the 95th percentile was −47.638 dB. These values describe one numerical model with illustrative process inputs. They are not measurements.

For a separate bidirectional realization with radiation enabled and seed 7, the largest missing power fraction was 1.77e-5. This matched the smooth propagation loss from the imaginary effective index. Setting the smooth attenuation to zero in a diagnostic copy reduced the largest power balance residual below 4.1e-13. This tests bookkeeping independently of the accuracy of the radiation approximation.

## Tests

Run `python -m unittest discover -s em_simulation -p "test_*.py"`. The suite uses synthetic field data so the numerical checks do not require a MODE license. Set the environment variable `DREME_AUTO_INIT_RAY=0` before import to skip the eager local Ray startup for the serial S-matrix path.
