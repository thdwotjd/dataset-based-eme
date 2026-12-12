"""Finite-length Born statistics and nonlinear propagation ensembles."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import matmul_toeplitz

from ..runner.runner import Runner
from .cascade import connect
from .eme import RoughEME, mode_power
from .process import RoughnessRun


@dataclass(frozen=True)
class Statistics:
    input_modes: np.ndarray
    output_modes: np.ndarray
    mean_roughness_xt: np.ndarray
    mean_roughness_reflection: np.ndarray
    mean_total_xt: object = None
    quantile_total_xt: object = None
    mean_total_reflection: object = None
    mean_radiated_power: object = None


def _variance(kernel, psd, ds):
    # kernel[process cell, wall, output, input] includes integration weights.
    n, w, rows, cols = kernel.shape
    k = kernel.reshape(n, w, -1)
    weighted = np.einsum("twi,wv->tvi", k, psd.covariance(w)).reshape(n, -1)
    if n > 1:
        weighted = matmul_toeplitz(psd.correlation(ds*np.arange(n)), weighted)
    power = np.sum((weighted.reshape(k.shape) * k.conj()).real, axis=(0, 1))
    return np.maximum(power.reshape(rows, cols), 0.)


def _covariance(eme, run, smooth):
    """Differentiate each smooth phase block including all smooth reflections."""
    eme.run = run
    count, ds, cells = eme.grid()
    n = eme.mode_count
    src, dst = smooth.input_modes, smooth.output_modes
    rows = np.r_[dst, n + src]
    kernel = np.zeros((count, len(eme.store.walls), len(rows), len(src)), complex)
    eye = np.eye(2*n)
    suffix = [eye]
    for layer in eme.smatrix[::-1]:
        suffix.append(connect(layer, suffix[-1])[0])
    prefix = eye
    for i, (z, widths, ids) in enumerate(cells):
        phase, interface = eme.smatrix[2*i:2*i+2]
        first, _, u, _, v = connect(prefix, phase, derivatives=True)
        _, x, _, y, _ = connect(first, suffix[-(2*i+2)], derivatives=True)
        prefix = connect(first, interface)[0]
        lab, g, _ = eme.coupling(i)
        if len(lab) == 0:
            continue
        both = np.r_[lab, n + lab]
        incoming = (u @ x)[np.ix_(both, src)]
        outgoing = (y @ v)[np.ix_(rows, both)]
        beta = eme.beta_forward[i, lab]
        for first_cell in range(0, len(z), 2048):
            sl = slice(first_cell, first_cell+2048)
            left = np.exp(1j*z[sl, None] * beta)
            right = np.exp(1j*(eme.lengths[i] - z[sl, None]) * beta)
            p = np.concatenate((left, right), axis=1)
            q = np.concatenate((right, left), axis=1)
            a = p[:, :, None] * incoming
            b = outgoing * q[:, None, :]
            response = b[:, None] @ (g @ a[:, None])
            np.add.at(kernel, ids[sl], 1j*widths[sl, None, None, None] * response)
    power = _variance(kernel, run.psd, ds)
    return Statistics(src, dst, power[:len(dst)], power[len(dst):])


def roughness_statistics(geometry, psd, method="covariance", *, samples=256,
                         seed=None, quantiles=(0.95,), include_backscatter=False,
                         include_radiation=False, max_step=None, **eme_options):
    """Power per unit incident power. Arrays include the through diagonal.

    Covariance returns E|delta S^(1)|². Monte Carlo reports total powers
    and E|S(h) - S(0)|². Subtract amplitudes before taking absolute squares.
    """
    from ..propagator.eme import EME

    if method not in ("covariance", "monte_carlo"):
        raise ValueError("Expected covariance or monte_carlo.")
    if method == "covariance" and include_radiation:
        raise ValueError("Use monte_carlo for mean attenuation plus mode mixing.")
    options = dict(psd=psd, include_backscatter=include_backscatter,
                   include_radiation=include_radiation, max_step=max_step)
    run = RoughnessRun(**options)
    eme = RoughEME(geometry, roughness=run, **eme_options)
    eme.run = None
    eme.calc_Smatrix()
    total = np.eye(2*eme.mode_count)
    for layer in eme.smatrix:
        total = connect(total, layer)[0]
    smooth = mode_power(eme, total)
    if method == "covariance":
        return _covariance(eme, run, smooth)

    if not isinstance(samples, int) or samples < 1 or any(not 0 <= q <= 1 for q in quantiles):
        raise ValueError("Use positive samples and quantiles in [0,1].")
    f, r, rad = [], [], []
    for stream in np.random.SeedSequence(seed).spawn(samples):
        run = RoughnessRun(seed=stream, **options)
        result = Runner(EME(geometry, roughness=run, **eme_options)).mode_power_matrix()
        f.append(result.forward_amplitude)
        r.append(result.reflected_amplitude)
        rad.append(result.radiated_power)
    f, r = np.asarray(f), np.asarray(r)
    power = abs(f)**2
    return Statistics(
        smooth.input_modes, smooth.output_modes,
        np.mean(abs(f - smooth.forward_amplitude)**2, axis=0),
        np.mean(abs(r - smooth.reflected_amplitude)**2, axis=0),
        power.mean(axis=0), {q: np.quantile(power, q, axis=0) for q in quantiles},
        np.mean(abs(r)**2, axis=0), np.mean(rad, axis=0) if include_radiation else None,
    )
