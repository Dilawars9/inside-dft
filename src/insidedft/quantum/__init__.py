"""Finite-basis and finite-grid quantum mechanics from Q01–Q10."""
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


def gaussian_hydrogen(exponents, charge=1.):
    """Overlap and Hamiltonian for normalized, concentric s Gaussians."""
    a = np.asarray(exponents,float)
    if a.ndim != 1 or not a.size or not np.all(np.isfinite(a) & (a > 0)):
        raise ValueError("Supply a list of positive finite exponents")
    p = a[:,None]+a[None,:]
    product = a[:,None]*a[None,:]
    S = (2*np.sqrt(product)/p)**1.5
    T = S*3*product/p
    V = -2*charge*S*np.sqrt(p/np.pi)
    return S,T+V


def h2plus_1s(distance):
    """Analytic H2+ overlap, diagonal and off-diagonal h in unscaled 1s functions."""
    R = np.asarray(distance,float)
    if not np.all(np.isfinite(R) & (R > 0)):
        raise ValueError("The internuclear distance must be positive and finite")
    S = np.exp(-R)*(1+R+R**2/3)
    J = 1/R-(1+1/R)*np.exp(-2*R)
    K = (1+R)*np.exp(-R)
    return S,-.5-J,-.5*S-K


def slater_amplitude(values):
    """Leibniz expansion for small Slater determinants of orthonormal spin orbitals."""
    from itertools import permutations
    from math import factorial
    M = np.asarray(values)
    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError("Use one coordinate row for every occupied spin orbital")
    n = len(M)
    result = 0.
    for perm in permutations(range(n)):
        inversions = sum(perm[i] > perm[j] for i in range(n) for j in range(i+1,n))
        result += (-1)**inversions * np.prod(M[np.arange(n),list(perm)])
    return result/np.sqrt(factorial(n))


def slater_condon(bra, ket, h, g):
    """Electronic matrix element for sorted tuples. g[p,q,r,s] = <pq||rs>."""
    if len(bra) != len(ket) or any(tuple(sorted(set(d))) != d for d in (bra,ket)):
        raise ValueError("Expected equal-length increasing tuples of occupied indices")
    left = [i for i in bra if i not in ket]
    right = [i for i in ket if i not in bra]
    common = [i for i in ket if i in bra]
    rank = len(left)
    if rank > 2:
        return 0.
    moves = sum(bra.index(i)-k for k,i in enumerate(left))
    moves += sum(ket.index(i)-k for k,i in enumerate(right))
    phase = (-1)**moves
    if rank == 0:
        one = sum(h[i,i] for i in common)
        return one + .5*sum(g[i,j,i,j] for i in common for j in common)
    if rank == 1:
        a,i = left[0],right[0]
        return phase*(h[a,i]+sum(g[a,j,i,j] for j in common))
    a,b = left
    i,j = right
    return phase*g[a,b,i,j]


def ci_rdms(ci, n, electrons):
    """Spin-summed 1- and 2-RDMs for small CI arrays in PySCF string order."""
    from itertools import combinations
    def masks(k):
        return sorted(sum(1 << p for p in occ) for occ in combinations(range(n),k))
    na,nb = electrons
    if not (0 <= na <= n and 0 <= nb <= n):
        raise ValueError("Invalid spin populations")
    basis = [a | (b << n) for a in masks(na) for b in masks(nb)]
    address = {bits:i for i,bits in enumerate(basis)}
    c = np.asarray(ci).ravel()
    if c.size != len(basis) or not np.isclose(np.vdot(c,c),1.,atol=1e-9,rtol=0):
        raise ValueError("Expected a normalized CI array of the full sector size")
    action = np.zeros((n,n,c.size),dtype=np.result_type(float,c))
    for j,ket in enumerate(basis):
        for offset in (0,n):
            for q in range(n):
                hole = 1 << (q+offset)
                if not ket & hole:
                    continue
                rest = ket ^ hole
                before = (ket & (hole-1)).bit_count()
                for p in range(n):
                    part = 1 << (p+offset)
                    if rest & part:
                        continue
                    moves = before + (rest & (part-1)).bit_count()
                    row = address[rest | part]
                    action[p,q,row] += (-1)**moves * c[j]
    dm1 = np.einsum("i,qpi->pq",c.conj(),action)
    gram = np.einsum("qpi,rsi->pqrs",action.conj(),action,optimize=True)
    dm2 = gram - np.einsum("qr,sp->pqrs",np.eye(n),dm1)
    return dm1,dm2
