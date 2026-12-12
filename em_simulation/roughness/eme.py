"""Power-normalized dataset-backed single-geometry EME."""
from dataclasses import dataclass

import numpy as np
from scipy.integrate import trapezoid

from ..geometry.geometry import Geometry
from ..propagator.single_propagator.single_eme import SingleEME
from ..propagator.stability import stabilized_inverse
from .cascade import blocks, combine, propagate_cells
from .process import RoughnessRun


@dataclass(frozen=True)
class ModePower:
    input_modes: np.ndarray
    output_modes: np.ndarray
    forward_power: np.ndarray
    reflected_power: np.ndarray
    radiated_power: object
    forward_amplitude: np.ndarray
    reflected_amplitude: np.ndarray


def mode_power(eme, s, radiated=None):
    n = eme.mode_count
    guided = eme.mode_present & ~eme.output_data["radiation_mode_mask"][:, :n]
    src, dst = np.flatnonzero(guided[0]), np.flatnonzero(guided[-1])
    f = s[np.ix_(dst, src)]
    r = s[np.ix_(n + src, src)]
    rad = None if radiated is None else radiated.diagonal().real[src]
    return ModePower(src, dst, abs(f)**2, abs(r)**2, rad, f, r)


class RoughEME(SingleEME):
    """Use raw reciprocal basis for both junctions and perturbations."""

    def __init__(self, geometry, force_passive=False, force_unitary=False,
                 stability_config=None, neff_interpolation=False, *, roughness=None):
        if not isinstance(geometry, Geometry):
            raise ValueError("Roughness requires a dataset-backed single geometry.")
        if force_passive or force_unitary:
            raise ValueError("Projection would change the physical roughness and loss channels.")
        if roughness is not None and not isinstance(roughness, RoughnessRun):
            raise TypeError("roughness must be a RoughnessRun.")
        self.data = geometry.data
        self.store = getattr(self.data, "couplings", None)
        if not self.store or not (self.store.records or self.store.config):
            raise ValueError("Missing roughness_coupling.npz. Acquire a fresh roughness dataset.")
        super().__init__(geometry, stability_config=stability_config,
                         neff_interpolation=neff_interpolation)
        self.run = roughness
        self.path = list(map(tuple, self.output_data["EME_path"]))
        self.labels = geometry._tracking_mode_names.copy()
        self.guided = self.mode_present & ~self.output_data["radiation_mode_mask"][:, :self.mode_count]
        if not self.guided[0].any() or not self.guided[-1].any():
            raise ValueError("No guided modes at a port. Check the cladding and loss masks.")
        self.lengths = np.asarray(self.output_data["EME_delta_zs"], float)
        if (not np.isfinite(self.lengths).all() or np.any(self.lengths < 0)
                or not self.lengths.sum() > 0):
            raise ValueError("Expected nonnegative EME lengths and positive total length.")
        if roughness and roughness.include_radiation and self.store.q is None:
            raise ValueError("Missing roughness_radiation.npz. Acquire a radiation response first.")
        if roughness and roughness.include_backscatter and any(
                "G_backward" not in self.store.records[p] for p in self.path):
            raise ValueError("Reacquire with include_backscatter=True.")
        self.radiated = None

    def _calc_interface_Smatrix(self):
        """Project tangential continuity with unconjugated Lorentz products.

        Use measured self overlaps and both propagation directions. All four
        blocks are permuted together without legacy per-overlap sign changes.
        """
        n, raw = self.mode_count, self.data.mode_numbers
        m = self.labels.shape[1]
        ids = np.r_[0:m, raw:raw+m]
        result = np.zeros((len(self.lengths), 2*n, 2*n), complex)
        for i, (p, q) in enumerate(zip(self.path, self.path[1:])):
            left, right = self.labels[i:i+2]
            rows, cols = np.r_[right, n+left], np.r_[left, n+right]
            if p == q:
                result[i][np.ix_(rows, cols)] = np.eye(2*m)
                continue

            def overlap(x, y):
                return self.data.overlap[x][y][np.ix_(ids, ids)]

            ll, rr = overlap(p, p), overlap(q, q)
            lr = overlap(p, q) - overlap(q, p).T
            # W(test, left) a = W(test, right) b, testing against
            # left forward and right backward modes.
            a = np.vstack(((ll - ll.T)[:m], -lr.T[m:]))
            b = np.vstack((lr[:m], (rr - rr.T)[m:]))
            outgoing = np.column_stack((b[:, :m], -a[:, m:]))
            incoming = np.column_stack((a[:, :m], -b[:, m:]))
            wl, wr = self._mode_weights[i, left], self._mode_weights[i+1, right]
            inv = stabilized_inverse(outgoing, np.r_[wr, wl], np.r_[wl, wr],
                                     self.stability_config, self.stability_diagnostics, i, "roughness")
            result[i][np.ix_(rows, cols)] = inv @ incoming
        self._interface_Smatrix = result
        self._is_interface_Smatrix_calculated = True
        return result

    def coupling(self, i):
        """Return tracked indices, directional G and raw mode indices."""
        lab = self.labels[i]
        raw = np.flatnonzero(self.guided[i, lab])
        record = self.store.records[self.path[i]]
        idx = np.ix_(np.arange(len(self.store.walls)), raw, raw)
        f = record["G_forward"][idx]
        b = record["G_backward"][idx] if self.run.include_backscatter else np.zeros_like(f)
        return lab[raw], blocks(f, b.conj(), b, f.conj()), raw

    def _alpha(self, i, raw):
        if not self.run.include_radiation:
            return None
        q = self.store.q
        w = self.store.records[self.path[i]]["W"][:, raw]
        psd = self.run.psd.spectrum(q, len(self.store.walls))
        density = np.einsum("qmij,qji->qm", w, psd).real
        return np.maximum(0., trapezoid(density, q, axis=0)/(2*np.pi))

    def grid(self):
        """Uniform process grid, split at exact EME interfaces."""
        run = self.run
        total = self.lengths.sum()
        beta = np.max(np.abs(self.beta_forward.real))
        step = np.pi/(16 * beta) if beta else total
        if run.psd:
            step = min(step, run.psd.correlation_length / 8)
        else:
            s = run.profile.s
            if s[0] > 0 or s[-1] < total*(1-1e-12):
                raise ValueError("Measured profile must span the entire propagation length.")
            step = min(step, np.min(np.diff(s))/2)
        count = max(1, int(np.ceil(total/min(step, run.max_step or step))))
        edges = np.linspace(0, total, count+1)
        borders = np.r_[0., np.cumsum(self.lengths)]
        borders[-1] = total
        cells = []
        for a, b in zip(borders, borders[1:]):
            begin, end = np.searchsorted(edges, a, "right"), np.searchsorted(edges, b)
            cuts = np.r_[a, edges[begin:end], b]
            widths = np.diff(cuts)
            mids = cuts[:-1] + widths/2
            ids = np.searchsorted(edges, mids, "right") - 1
            cells.append((mids-a, widths, ids.clip(0, count-1)))
        return count, total/count, cells

    def _calc_phase_propagation_Smatrix(self, length_ratio=1.):
        if length_ratio != 1.:
            raise ValueError("Build a new geometry for a different roughness length.")
        result = super()._calc_phase_propagation_Smatrix()
        n = self.mode_count
        for i, present in enumerate(self.mode_present[:-1]):
            result[i, ~np.tile(present, 2)] = 0
        self.losses = [None] * len(result)
        if self.run is None:
            return result
        count, ds, cells = self.grid()
        walls = self.store.walls
        s = (np.arange(count) + 0.5) * ds
        self.positions = s
        self.heights = (self.run.psd.sample(count, ds, len(walls), self.run.seed)
                        if self.run.psd else self.run.profile.values(s, walls))
        for i, (_, widths, ids) in enumerate(cells):
            labels, g, raw = self.coupling(i)
            if not len(raw) or self.lengths[i] == 0:
                continue
            sel = np.r_[labels, n+labels]
            alpha = self._alpha(i, raw)
            h = self.heights[ids]
            if not h.any() and alpha is None:
                continue
            sm, loss = propagate_cells(self.beta_forward[i, labels], g, h, widths, alpha)
            result[i][np.ix_(sel, sel)] = sm
            if loss is not None:
                self.losses[i] = np.zeros_like(result[i])
                self.losses[i][np.ix_(sel, sel)] = loss
        return result

    def calc_Smatrix(self):
        result = super().calc_Smatrix()
        if self.run and self.run.include_radiation:
            pair = np.eye(2*self.mode_count), np.zeros((2*self.mode_count,)*2, complex)
            for j, layer in enumerate(result):
                pair = combine(pair, (layer, None if j%2 else self.losses[j//2]))
            self.radiated = pair[1]
        return result

    def calc_Tmatrix(self):
        raise NotImplementedError("Use S-matrix propagation with power-normalized datasets.")

    def _find_Smatrix_new_length(self, new_length):
        raise NotImplementedError("Create a new geometry to resample roughness for a new length.")

    change_strucutre_length = _find_Smatrix_new_length
