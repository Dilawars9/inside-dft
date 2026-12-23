"""Finite-basis and finite-grid quantum mechanics from Q01–Q05."""
import numpy as np


def two_state(theta, phase):
    """Normalized amplitudes in an orthonormal pair. Angles in radians."""
    theta, phase = np.broadcast_arrays(theta, phase)
    return np.stack([np.cos(theta/2), np.exp(1j*phase)*np.sin(theta/2)], axis=-1)


def metric_projector(B, S):
    """Coefficient map onto independent columns of B in positive metric S."""
    bra = B.conj().T @ S
    return B @ np.linalg.solve(bra @ B, bra)


def spectral_moments(values, amplitudes):
    """Mean and standard deviation of a normalized discrete measurement."""
    x = np.asarray(values, float)
    p = np.abs(np.asarray(amplitudes))**2
    if x.ndim != 1 or x.shape != p.shape or not np.isclose(p.sum(),1,rtol=0,atol=1e-10):
        raise ValueError("Give one normalized amplitude per outcome")
    mean = p @ x
    return mean, np.sqrt(p @ (x-mean)**2)


def radial_diagonals(r, potential, mass=1., ell=0):
    """Interior diagonals of a uniform-grid radial Hamiltonian in atomic units."""
    r = np.asarray(r,float)
    V = np.asarray(potential,float)
    if r.ndim != 1 or r.size < 2 or r.shape != V.shape or np.any(r <= 0):
        raise ValueError("Supply at least two positive interior radii and matching values")
    h = r[1]-r[0]
    if h <= 0 or not np.allclose(np.diff(r),h,rtol=1e-10,atol=1e-13):
        raise ValueError("Use a uniform increasing grid")
    if mass <= 0 or ell < 0 or int(ell) != ell:
        raise ValueError("Use positive mass and nonnegative integer angular momentum")
    k = 1/(2*mass*h*h)
    diagonal = 2*k + V + ell*(ell+1)/(2*mass*r*r)
    return diagonal, np.full(len(r)-1,-k)


def angular_momentum(j):
    """Return Jx, Jy, Jz in descending m order with hbar=1."""
    if j < 0 or not float(2*j).is_integer():
        raise ValueError("j must be a nonnegative integer or half-integer")
    m = j-np.arange(int(2*j)+1)
    raising = np.zeros((len(m),len(m)),complex)
    for col in range(1,len(m)):
        raising[col-1,col] = np.sqrt((j-m[col])*(j+m[col]+1))
    lowering = raising.conj().T
    return (raising+lowering)/2, (raising-lowering)/(2j), np.diag(m)
