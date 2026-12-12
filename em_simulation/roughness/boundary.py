"""Moving dielectric boundaries in the FDE laboratory frame (SI units)."""
from dataclasses import dataclass

import numpy as np
from scipy.constants import c, epsilon_0
from scipy.interpolate import RegularGridInterpolator


def dielectric(relative):
    """Real reciprocal dielectric. The return value is absolute permittivity."""
    a = np.asarray(relative)
    if a.ndim == 0:
        a = a * np.eye(3)
    if (a.shape != (3, 3) or np.iscomplexobj(a) or not np.isfinite(a).all()
            or not np.allclose(a, a.T, atol=1e-12, rtol=1e-12)
            or np.linalg.eigvalsh(a).min() <= 0):
        raise ValueError("Use a real positive scalar or symmetric positive definite eps_r.")
    return a * epsilon_0


def tau(eps):
    """Kottke et al. (2008), normal component first."""
    a, b = eps[0, 0], eps[0, 1:]
    result = np.empty((3, 3))
    result[0, 0] = -1 / a
    result[0, 1:] = result[1:, 0] = b / a
    result[1:, 1:] = eps[1:, 1:] - np.outer(b, b) / a
    return result


@dataclass(frozen=True)
class Sidewall:
    """One straight segment in (crosssection_x, crosssection_y) coordinates.

    Normal points from inside to outside. Tensors use global XYZ components.
    offset is the inward distance of the first one-sided E sample.
    metric is dA/(ds dl), scalar or callable taking quadrature positions.
    """
    start: tuple
    end: tuple
    normal: tuple
    eps_inside: object
    eps_outside: object
    offset: float
    samples: int = 64
    metric: object = 1.0

    def evaluate(self, field, axes, grid, wavelength):
        edge = np.subtract(self.end, self.start)
        length = np.linalg.norm(edge)
        normal = np.asarray(self.normal, float)
        if (not np.isfinite(length) or length <= 0 or not np.isfinite(self.offset)
                or self.offset <= 0 or self.samples < 1 or not isinstance(self.samples, int)
                or not np.isclose(normal @ normal, 1, rtol=1e-10, atol=1e-12)
                or abs(normal @ edge) > 1e-9 * length):
            raise ValueError("Check sidewall endpoints, outward unit normal, offset and samples.")
        frame = np.eye(3)[list(axes)]
        basis = np.stack((normal @ frame, (edge / length) @ frame,
                          np.eye(3)[3 - sum(axes)]))
        inside, outside = (basis @ dielectric(e) @ basis.T
                           for e in (self.eps_inside, self.eps_outside))
        t = (np.arange(self.samples) + 0.5) / self.samples
        pos = self.start + t[:, None] * edge
        metric = self.metric(pos) if callable(self.metric) else self.metric
        weights = np.broadcast_to(metric, t.shape) * length / self.samples
        if not np.all(np.isfinite(weights) & (weights > 0)):
            raise ValueError("Sidewall area metric must be positive.")
        # Do not interpolate E_normal across a discontinuity. Both interpolation
        # stencils must be in the core (the model author controls offset).
        sample = RegularGridInterpolator(grid, field.transpose(2, 3, 0, 1))
        delta = self.offset * normal
        e = (2 * sample(pos - delta) - sample(pos - 2 * delta)) @ basis.T
        f = e.copy()
        f[..., 0] = e @ inside[0]
        jump = f @ (tau(inside) - tau(outside)).T
        omega = 2 * np.pi * c / wavelength
        weighted = jump * weights[:, None, None] * (omega / 4)
        forward = np.einsum("tni,tmi->nm", f.conj(), weighted)
        backward = np.einsum("tni,tmi->nm", f, weighted)
        # Equivalent exterior sheet current per unit displacement. For a test
        # field on the exterior side, f_test = F_out @ E_test.
        exterior = np.eye(3)
        exterior[0] = outside[0]
        current = -1j * omega * (jump @ exterior @ basis)
        return forward, backward, WallSource(pos, weights, current, axes)


@dataclass(frozen=True)
class WallSource:
    positions: np.ndarray
    weights: np.ndarray
    current: np.ndarray  # [sample, input mode, XYZ], exterior trace
    axes: tuple


@dataclass(frozen=True)
class RoughnessDatasetConfig:
    walls: tuple = ("left", "right")
    include_backscatter: bool = False
    boundaries: object = None  # callable(parameters) -> {name: Sidewall}
    radiation_solver: object = None
    q: object = None

    def __post_init__(self):
        if not self.walls or len(set(self.walls)) != len(self.walls):
            raise ValueError("Specify distinct wall names.")
        if (self.radiation_solver is None) != (self.q is None):
            raise ValueError("Radiation acquisition needs both q and radiation_solver.")
        if self.q is not None:
            q = np.asarray(self.q)
            if (q.ndim != 1 or len(q) < 2 or not np.isfinite(q).all()
                    or np.any(np.diff(q) <= 0)):
                raise ValueError("q must increase strictly, in rad/m.")
