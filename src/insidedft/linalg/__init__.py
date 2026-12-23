"""Numerical kernels used verbatim in M01–M05."""
import numpy as np


def bond_angle(a, b):
    """Angle in radians between two nonzero real Cartesian displacements."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != (3,) or b.shape != (3,):
        raise ValueError("Expected two Cartesian vectors")
    if min(np.linalg.norm(a), np.linalg.norm(b)) == 0:
        raise ValueError("A zero bond has no direction")
    return np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b)


def phase_pair(phi, overlap):
    """Normalized coefficients for two unit functions with real overlap."""
    if abs(overlap) >= 1:
        raise ValueError("The two functions must be independent")
    return np.array([1, np.exp(1j*phi)]) / np.sqrt(2 + 2*overlap*np.cos(phi))


def project_basis(gram, cross, target):
    """Project target coefficients using S_small and <small|large>."""
    rhs = cross @ target
    return np.linalg.solve(gram, rhs)


def rotate_density(coeff, occupations, rotation):
    """Rotate orbital columns with fixed occupations and form an AO density."""
    rotated = coeff @ rotation
    return (rotated * np.asarray(occupations)) @ rotated.conj().T


def huckel(n, ring=False, beta=-1.0, alpha=0.0, closing=1.0):
    """Nearest-neighbor chain or ring. closing scales only the last link."""
    if n < 2 or (ring and n < 3):
        raise ValueError("Need two sites for a chain or three for a ring")
    h = np.eye(n)*alpha
    i = np.arange(n-1)
    h[i, i+1] = h[i+1, i] = beta
    if ring:
        h[0, -1] = h[-1, 0] = beta*closing
    return h
