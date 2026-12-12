"""A homogeneous-exterior estimate of the radiation continuum."""
from dataclasses import dataclass

import numpy as np
from scipy.constants import c, mu_0


@dataclass(frozen=True)
class HomogeneousRadiation:
    """Plane-wave Green function in an infinite homogeneous cladding.

    Omits radiation rescattering by the core, substrate, and other interfaces.
    Use a calibrated outgoing-wave solver for absolute high-contrast loss.
    """
    wavelength: float
    cladding_index: float
    azimuths: int = 32

    def __post_init__(self):
        if not np.isfinite([self.wavelength, self.cladding_index]).all() or min(
                self.wavelength, self.cladding_index) <= 0 or self.azimuths < 4:
            raise ValueError("Expected positive wavelength, index, and at least 4 azimuths.")

    def __call__(self, parameters, q, beta, sources):
        k = 2*np.pi*self.cladding_index/self.wavelength
        impedance = mu_0*c/self.cladding_index
        phi = 2*np.pi*np.arange(self.azimuths)/self.azimuths
        xy = np.stack((np.cos(phi), np.sin(phi)), axis=-1)
        amps = np.zeros((len(q), len(beta), self.azimuths*3, len(sources)), complex)
        # k^2 Z/(32 pi^2) dOmega, dOmega = dphi dq / k.
        # W is integrated against S_h(q) dq/(2 pi).
        factor = np.sqrt(k*impedance/(8*self.azimuths))
        for m, b in enumerate(beta):
            cosine = (b + q) / k
            emit = abs(cosine) < 1
            if not emit.any():
                continue
            z = cosine[emit]
            transverse = np.sqrt(1-z**2)[:, None, None] * xy
            for j, source in enumerate(sources.values()):
                unit = np.empty((*transverse.shape[:2], 3))
                unit[..., list(source.axes)] = transverse
                unit[..., 3-sum(source.axes)] = z[:, None]
                phase = np.exp(-1j*k * (transverse @ source.positions.T))
                current = phase @ (source.weights[:, None]*source.current[:, m])
                proj = current - unit * (unit*current).sum(axis=-1, keepdims=True)
                amps[emit, m, :, j] = factor * proj.reshape(len(z), -1)
        return amps
