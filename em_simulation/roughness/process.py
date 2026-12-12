"""Stationary sidewall statistics and measured outward normal displacements."""
import csv
from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter


@dataclass(frozen=True)
class RoughnessPSD:
    sigma: object
    correlation_length: float
    wall_correlation: object = 0.
    kind: str = "exponential"

    @classmethod
    def exponential(cls, sigma, correlation_length, wall_correlation=0.):
        return cls(sigma, correlation_length, wall_correlation)

    @classmethod
    def gaussian(cls, sigma, correlation_length, wall_correlation=0.):
        return cls(sigma, correlation_length, wall_correlation, "gaussian")

    def __post_init__(self):
        if self.kind not in ("exponential", "gaussian"):
            raise ValueError("Expected exponential or gaussian.")
        if not np.isfinite(self.correlation_length) or self.correlation_length <= 0:
            raise ValueError("correlation_length must be positive.")
        if (np.iscomplexobj(self.sigma) or not np.all(np.isfinite(self.sigma))
                or np.any(np.asarray(self.sigma) < 0)):
            raise ValueError("sigma must be finite and nonnegative.")

    def covariance(self, walls):
        sigma = np.broadcast_to(self.sigma, (walls,))
        if np.iscomplexobj(self.wall_correlation):
            raise ValueError("Wall correlations must be real.")
        rho = np.asarray(self.wall_correlation, float)
        if rho.ndim == 0:
            if not abs(rho) <= 1:
                raise ValueError("Scalar wall correlation must be in [-1, 1].")
            rho = np.full((walls, walls), float(rho))
            np.fill_diagonal(rho, 1.)
        if (rho.shape != (walls, walls) or not np.isfinite(rho).all()
                or not np.allclose(rho, rho.T, atol=1e-13, rtol=0)
                or not np.allclose(rho.diagonal(), 1., atol=1e-13, rtol=0)
                or np.linalg.eigvalsh(rho).min() < -1e-12):
            raise ValueError("Invalid wall correlation matrix.")
        return rho * np.outer(sigma, sigma)

    def correlation(self, lag):
        u = np.abs(lag) / self.correlation_length
        return np.exp(-u if self.kind == "exponential" else -u**2)

    def spectrum(self, q, walls=2):
        """Two-sided cross PSD, integral S(q) dq/(2 pi) = covariance."""
        u = np.asarray(q) * self.correlation_length
        density = 2 / (1 + u**2) if self.kind == "exponential" else np.sqrt(np.pi)*np.exp(-u**2/4)
        return (density * self.correlation_length)[..., None, None] * self.covariance(walls)

    def sample(self, count, ds, walls, seed):
        rng = np.random.default_rng(seed)
        d, v = np.linalg.eigh(self.covariance(walls))
        root = v * np.sqrt(np.maximum(d, 0))
        if self.kind == "exponential":
            z = rng.normal(size=(count, walls))
            z[1:] *= np.sqrt(-np.expm1(-2 * ds/self.correlation_length))
            z = lfilter([1], [1, -self.correlation(ds)], z, axis=0)
        else:
            # Linear Gaussian covariance via a padded circulant embedding.
            size = max(count, int(np.ceil(7*self.correlation_length/ds)))
            if size > 8*count and count < 1024:
                i = np.arange(count)
                eig, vec = np.linalg.eigh(self.correlation(ds * (i[:, None] - i)))
                z = (vec * np.sqrt(eig.clip(0))) @ rng.normal(size=(count, walls))
            else:
                row = self.correlation(ds*np.arange(size+1))
                spec = np.fft.rfft(np.r_[row, row[-2:0:-1]]).real
                white = np.fft.rfft(rng.normal(size=(2*size, walls)), axis=0)
                z = np.fft.irfft(white * np.sqrt(spec.clip(0))[:, None], axis=0)[:count]
        return z @ root.T


@dataclass(frozen=True)
class RoughnessProfile:
    s: object
    displacement: dict

    def __post_init__(self):
        s = np.asarray(self.s)
        if (s.ndim != 1 or len(s) < 2 or np.any(np.diff(s) <= 0)
                or not np.isfinite(s).all() or not self.displacement):
            raise ValueError("Use at least two strictly increasing profile coordinates in m.")
        for h in self.displacement.values():
            if np.shape(h) != s.shape or not np.isfinite(h).all() or np.iscomplexobj(h):
                raise ValueError("Each wall needs one finite real displacement per coordinate.")

    @classmethod
    def from_csv(cls, path):
        with open(path, encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            rows = list(reader)
            if not reader.fieldnames or "s_m" not in reader.fieldnames:
                raise ValueError("Expected CSV header s_m,<wall>_m,...")
            columns = {k[:-2]: np.array([float(r[k]) for r in rows])
                       for k in reader.fieldnames if k.endswith("_m")}
        return cls(columns.pop("s"), columns)

    def values(self, s, walls):
        if set(self.displacement) != set(walls):
            raise ValueError("Measured wall names must match the dataset.")
        return np.column_stack([np.interp(s, self.s, self.displacement[w]) for w in walls])


@dataclass(frozen=True)
class RoughnessRun:
    psd: RoughnessPSD = None
    profile: RoughnessProfile = None
    seed: int = None
    include_backscatter: bool = False
    include_radiation: bool = False
    max_step: float = None

    def __post_init__(self):
        if (self.psd is None) == (self.profile is None):
            raise ValueError("Supply exactly one of psd or profile.")
        if self.include_radiation and self.psd is None:
            raise ValueError("Mean radiation attenuation requires a PSD.")
        if self.max_step is not None and (not np.isfinite(self.max_step) or self.max_step <= 0):
            raise ValueError("max_step must be positive.")
