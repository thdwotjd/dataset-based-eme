"""Bidirectional power waves in DREME order [forward, backward]."""
import numpy as np


def blocks(a, b, c, d):
    return np.concatenate((np.concatenate((a, b), -1), np.concatenate((c, d), -1)), -2)


def adjoint(a):
    return a.conj().swapaxes(-2, -1)


def connect(a, b, derivatives=False):
    """Redheffer product. Return maps from external to both local inputs.

    With derivatives, also map independent additive output sources to ports.
    All leading axes are batch dimensions.
    """
    n = a.shape[-1] // 2
    af, ar, al, ab = a[..., :n, :n], a[..., :n, n:], a[..., n:, :n], a[..., n:, n:]
    bf, br, bl, bb = b[..., :n, :n], b[..., :n, n:], b[..., n:, :n], b[..., n:, n:]
    eye = np.broadcast_to(np.eye(n), af.shape)
    zero = np.zeros_like(af)
    inv = np.linalg.solve(eye - ar @ bl, eye)
    ux, uy = inv @ af, inv @ ar @ bb
    vx, vy = bl @ ux, bl @ uy + bb
    total = blocks(bf @ ux, br + bf @ uy, al + ab @ vx, ab @ vy)
    left, right = blocks(eye, zero, vx, vy), blocks(ux, uy, zero, eye)
    if not derivatives:
        return total, left, right
    left_out = blocks(bf @ inv, zero, ab @ bl @ inv, eye)
    right_out = blocks(eye, bf @ inv @ ar, zero, ab @ (eye + bl @ inv @ ar))
    return total, left, right, left_out, right_out


def combine(a, b):
    """Also cascade the radiation-only quadratic form on incident waves."""
    sa, qa = a
    sb, qb = b
    s, l, r = connect(sa, sb)
    if qa is None and qb is None:
        return s, None
    loss = 0
    if qa is not None:
        loss = adjoint(l) @ qa @ l
    if qb is not None:
        loss = loss + adjoint(r) @ qb @ r
    return s, loss


def reduce_cells(s, loss):
    """Balanced tree keeps longitudinal order and batches small solves."""
    tail = None
    while len(s) > 1:
        if len(s) % 2:
            last = (s[-1], None if loss is None else loss[-1])
            tail = last if tail is None else combine(last, tail)
        a, b = s[0:len(s)-1:2], s[1::2]
        if loss is None:
            s = connect(a, b)[0]
        else:
            s, loss = combine((a, loss[0:len(s)-1:2]), (b, loss[1::2]))
    pair = s[0], None if loss is None else loss[0]
    return pair if tail is None else combine(pair, tail)


def _forward_only(beta, g, h, widths):
    """Without distributed reflection the reverse transmission is T.T."""
    n = len(beta)
    t = np.eye(n, dtype=complex)
    batch = max(1, 500000 // n**2)
    for start in range(0, len(widths), batch):
        sl = slice(start, start+batch)
        dz = widths[sl, None]
        k = np.einsum("tw,wij->tij", h[sl]*dz, g)
        vals, vec = np.linalg.eigh(k)
        phase = np.exp(0.5j*dz*beta)
        step = (vec * np.exp(1j*vals)[:, None, :]) @ adjoint(vec)
        step *= phase[:, None, :] * phase[:, :, None]
        tail = np.eye(n)
        while len(step) > 1:
            if len(step) % 2:
                tail = tail @ step[-1]
            step = step[1::2] @ step[:len(step)-1:2]
        t = tail @ step[0] @ t
    zero = np.zeros_like(t)
    return blocks(t, zero, zero, t.T), None


def propagate_cells(beta, g, h, widths, alpha=None):
    """Strang split with a reciprocal, unitary thin scattering sheet.

    Each kick has the moving-boundary first variation i G h ds. The
    exponential preserves flux at finite step for Hermitian G.
    """
    n = len(beta)
    if alpha is None and not np.any(g[:, n:, :n]):
        return _forward_only(beta, g[:, :n, :n], h, widths)
    rad = np.zeros(n) if alpha is None else alpha
    attenuation = 2*beta.imag + rad
    rate = 1j*beta.real - attenuation/2
    result = None
    # Cap working memory for long devices with many guided modes.
    batch = max(1, 500000 // (2*n)**2)
    for start in range(0, len(widths), batch):
        sl = slice(start, start + batch)
        dz = widths[sl, None]
        phase = np.exp(dz * np.tile(rate, 2) / 2)
        k = np.einsum("tw,wij->tij", h[sl] * dz, g)
        vals, vec = np.linalg.eigh(k)
        kick = (vec * np.exp(1j*vals)[:, None, :]) @ adjoint(vec)
        mid = kick * phase[:, None, :]
        s = phase[:, :, None] * mid
        loss = None
        if alpha is not None:
            share = np.divide(alpha, attenuation, out=np.zeros(n), where=attenuation > 0)
            dissipated = -np.expm1(-dz * attenuation / 2) * share
            fraction = np.tile(dissipated, 2)[:, :, None]
            loss = fraction * np.eye(2*n) + adjoint(mid) @ (fraction * mid)
        pair = reduce_cells(s, loss)
        result = pair if result is None else combine(result, pair)
    return result
