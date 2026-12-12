"""Sidecars for datasets acquired in the same power-normalized mode basis."""
from hashlib import sha256
from pathlib import Path

import numpy as np


def _signature(data):
    # Reject a sidecar copied onto a different sweep, even at identical neff.
    h = sha256()
    for point in sorted(data.neff):
        h.update(np.asarray(point, '<f8').tobytes())
        h.update(np.asarray(data.neff[point], '<c16').tobytes())
        for neighbor, overlap in sorted(data.overlap[point].items()):
            h.update(np.asarray(neighbor, '<f8').tobytes())
            h.update(np.asarray(overlap, '<c16').tobytes())
    return h.hexdigest()


def _save(path, **arrays):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as file:
        np.savez(file, **arrays)
    tmp.replace(path)


class Couplings:
    def __init__(self, data, config):
        self.config = config
        self.path = Path(data.data_directory) / "roughness_coupling.npz"
        self.rad_path = self.path.with_name("roughness_radiation.npz")
        self.records = {}
        self.q = None
        self.walls = tuple(config.walls) if config else ()
        if not self.path.exists():
            if self.rad_path.exists() or (config and (data.neff or data.overlap or data.TE_pol)):
                raise ValueError("Start a fresh roughness dataset. Legacy overlaps lack the wall basis.")
            if config:
                self.q = config.q
            return
        with np.load(self.path, allow_pickle=False) as file:
            if (file["version"] != 1 or file["wavelength"] != data.wavelength
                    or list(file["parameters"]) != list(data.parameter_names)
                    or file["signature"] != _signature(data)):
                raise ValueError("Inconsistent roughness dataset or modal basis.")
            self.walls = tuple(file["walls"].tolist())
            points = list(map(tuple, file["points"]))
            if set(points) != set(data.neff) or file["G_forward"].shape != (
                    len(points), len(self.walls), data.mode_numbers, data.mode_numbers):
                raise ValueError("Roughness points or modes do not match the dataset.")
            for point in points:
                self.records[point] = {}
            for key in ("G_forward", "G_backward", "anchor", "grid"):
                if key in file:
                    for p, value in zip(points, file[key]):
                        self.records[p][key] = value
            back = "G_backward" in file
            radiation = bool(file["radiation"])
            signature = str(file["signature"])
        if radiation:
            with np.load(self.rad_path, allow_pickle=False) as rad:
                self.q = rad["q"]
                if (rad["signature"] != signature or not np.array_equal(rad["points"], points)
                        or not np.array_equal(rad["walls"], self.walls)):
                    raise ValueError("Radiation response does not match coupling dataset.")
                for p, value in zip(points, rad["W"]):
                    self.records[p]["W"] = value
        if config and (tuple(config.walls) != self.walls or config.include_backscatter != back
                       or not np.array_equal(config.q, self.q)):
            raise ValueError("Use the original wall, backscatter and radiation configuration.")

    def save(self, data):
        if not self.records or not self.config:
            return
        points = sorted(self.records)
        if set(points) != set(data.neff):
            raise ValueError("Incomplete roughness data.")
        columns = {k: np.stack([self.records[p][k] for p in points])
                   for k in self.records[points[0]]}
        common = dict(points=points, walls=self.walls, signature=_signature(data))
        if self.q is not None:
            _save(self.rad_path, **common, q=self.q, W=columns.pop("W"))
        _save(self.path, **common, **columns, version=1, wavelength=data.wavelength,
              parameters=data.parameter_names, normalization="1 W, E-=E+*, H-=-H+*",
              radiation=self.q is not None)

    def acquire(self, data, points, e, h, x, y, axis, neff):
        """Normalize only solved modes. Reuse a complex phase reference on repeat solves."""
        cfg = self.config
        if not cfg:
            raise ValueError("Reopen with RoughnessDatasetConfig to extend a roughness dataset.")
        walls = cfg.boundaries or getattr(data.data_info, "roughness_walls", None)
        if not callable(walls):
            raise ValueError("Define DatasetInfo.roughness_walls(parameters) or config.boundaries.")
        axes = tuple("xyz".index(a) for a in (data.crosssection_x, data.crosssection_y))
        grid_id = sha256(np.asarray(x, '<f8').tobytes() + np.asarray(y, '<f8').tobytes()).hexdigest()
        weight = np.outer(np.r_[np.diff(x), x[-1]-x[-2]], np.r_[np.diff(y), y[-1]-y[-2]])
        if np.any(np.diff(x) <= 0) or np.any(np.diff(y) <= 0):
            raise ValueError("Expected increasing FDE coordinates.")
        a, b = (axis + 1) % 3, (axis + 2) % 3
        new = {}
        for k, point in enumerate(points):
            E, H = e[k, :data.mode_numbers], h[k, :data.mode_numbers]
            flux = E[:, a] * H[:, b].conj() - E[:, b] * H[:, a].conj()
            power = 0.5 * np.einsum("mij,ij->m", flux.real, weight)
            if not np.all(np.isfinite(power) & (power > 0)):
                raise ValueError("Expected positive forward power. Check propagation axis and modes.")
            old = self.records.get(point)
            flat = E.reshape(len(E), -1)
            anchor = np.abs(flat).argmax(axis=1)
            if old:
                if old["grid"] != grid_id or not np.allclose(
                        data.neff[point][:len(E)], neff[k, :len(E)], rtol=2e-6):
                    raise ValueError("FDE grid or mode order changed between sweeps.")
                anchor = old["anchor"]
            ref = flat[np.arange(len(E)), anchor]
            if np.any(abs(ref) < 0.1 * np.max(abs(flat), axis=1)):
                raise ValueError("Unstable modal phase anchor. Check for a degenerate subspace.")
            scale = (np.exp(-1j*np.angle(ref)) / np.sqrt(power))[:, None, None, None]
            E *= scale
            H *= scale
            params = dict(zip(data.parameter_names, point))
            model = walls(params)
            results = [model[w].evaluate(E, axes, (x, y), data.wavelength) for w in self.walls]
            forward, backward, sources = zip(*results)
            rec = dict(G_forward=np.stack(forward), anchor=anchor, grid=grid_id)
            if cfg.include_backscatter:
                rec["G_backward"] = np.stack(backward)
            if old:
                for key in ("G_forward", "G_backward"):
                    if key in rec:
                        scale_g = np.max(abs(old[key]))
                        if not np.allclose(old[key], rec[key], rtol=1e-4, atol=1e-6*scale_g):
                            raise ValueError("Inconsistent wall sensitivities on repeated FDE solve.")
                continue
            if cfg.radiation_solver:
                # Columns correspond to independent wall excitations. Rows are
                # outgoing radiation channels in a common power basis.
                amps = np.asarray(cfg.radiation_solver(
                    params, np.asarray(self.q), 2*np.pi*neff[k, :len(E)].real/data.wavelength,
                    dict(zip(self.walls, sources))))
                if (amps.ndim != 4 or amps.shape[:2] != (len(self.q), len(E))
                        or amps.shape[-1] != len(self.walls) or not np.isfinite(amps).all()):
                    raise ValueError("Expected radiation amplitudes [q,mode,channel,wall].")
                rec["W"] = amps.conj().swapaxes(-1, -2) @ amps
            new[point] = rec
        self.records.update(new)
