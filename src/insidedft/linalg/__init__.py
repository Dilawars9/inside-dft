"""Numerical kernels used verbatim in M01–M10."""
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


def gram_schmidt(A, passes=1, tol=1e-13):
    """Thin modified Gram–Schmidt QR with an optional second pass."""
    A = np.asarray(A)
    m,n = A.shape
    if m < n or passes not in (1,2) or tol < 0:
        raise ValueError("Need a tall matrix, one or two passes and nonnegative tolerance")
    Q = np.zeros_like(A,dtype=np.result_type(A,float))
    R = np.zeros((n,n),dtype=Q.dtype)
    scale = np.linalg.norm(A,axis=0).max()
    for j in range(n):
        v = A[:,j].astype(Q.dtype,copy=True)
        for sweep in range(passes):
            for i in range(j):
                correction = np.vdot(Q[:,i],v)
                R[i,j] += correction
                v -= correction*Q[:,i]
        length = np.linalg.norm(v)
        if length <= tol*scale:
            raise ValueError(f"Dependent column {j} at this threshold")
        R[j,j] = length
        Q[:,j] = v/length
    return Q,R


def jacobi_svd(A, tol=1e-13, sweeps=60):
    """One-sided Jacobi SVD for small real, full-column-rank matrices."""
    if np.iscomplexobj(A) or A.shape[0] < A.shape[1]:
        raise ValueError("Expected a real tall or square matrix")
    B = np.array(A,dtype=float,copy=True)
    n = B.shape[1]
    V = np.eye(n)
    for sweep in range(sweeps):
        changed = False
        for p in range(n-1):
            for q in range(p+1,n):
                x,y = B[:,p],B[:,q]
                a,b,d = x@x,x@y,y@y
                if abs(b) <= tol*np.sqrt(a*d):
                    continue
                tau = (d-a)/(2*b)
                t = np.copysign(1.,tau)/(abs(tau)+np.hypot(1.,tau))
                J = np.array([[1.,t],[-t,1.]])/np.hypot(1.,t)
                for M in (B,V):
                    M[:,[p,q]] = M[:,[p,q]] @ J
                changed = True
        if not changed:
            break
    else:
        raise ArithmeticError("Jacobi iteration did not converge")
    sigma = np.linalg.norm(B,axis=0)
    if np.any(sigma == 0):
        raise ValueError("A zero singular value needs a null-space convention")
    order = np.argsort(-sigma)
    return B[:,order]/sigma[order], sigma[order], V[:,order].T


def canonical_eigh(H, S, rtol=1e-10):
    """Solve a Hermitian problem in the retained overlap eigenspace."""
    if not 0 <= rtol < 1:
        raise ValueError("Expected a relative cutoff in [0,1)")
    s,U = np.linalg.eigh(S)
    if s[-1] <= 0 or s[0] < -1e-12*s[-1]:
        raise ValueError("Expected a positive semidefinite overlap")
    keep = s > rtol*s[-1]
    X = U[:,keep]/np.sqrt(s[keep])
    e,Y = np.linalg.eigh(X.conj().T@H@X)
    return e, X@Y, X


def simpson(values, h):
    """Integrate equally spaced samples over an even number of panels."""
    y = np.asarray(values)
    if y.ndim != 1 or y.size < 3 or y.size % 2 == 0 or h <= 0:
        raise ValueError("Need an odd sample count ≥ 3 and positive spacing")
    return h*(y[0]+y[-1]+4*y[1:-1:2].sum()+2*y[2:-1:2].sum())/3


def density_derivatives(ao, D):
    """Density, Cartesian gradient and Laplacian for real AOs and symmetric D."""
    f,df = ao[0],ao[1:4]
    lap = ao[4]+ao[7]+ao[9]
    weighted = f@D
    rho = (weighted*f).sum(axis=1)
    grad = 2*np.einsum("gi,kgi->kg",weighted,df)
    cross = np.einsum("kgi,ij,kgj->g",df,D,df)
    return rho,grad,2*((weighted*lap).sum(axis=1)+cross)


def central_model(energy, q, steps):
    """Central gradient and symmetric Hessian of a real scalar function."""
    q = np.asarray(q,dtype=float)
    h = np.asarray(steps,dtype=float)
    if q.ndim != 1 or h.shape != q.shape or np.any(h <= 0):
        raise ValueError("Give one positive step per coordinate")
    delta = np.diag(h)
    g = np.zeros_like(q)
    H = np.zeros((len(q),len(q)))
    E = energy(q)
    for i,u in enumerate(delta):
        plus,minus = energy(q+u),energy(q-u)
        g[i] = (plus-minus)/(2*h[i])
        H[i,i] = (plus-2*E+minus)/h[i]**2
        for j in range(i):
            v = delta[j]
            mixed = energy(q+u+v)-energy(q+u-v)-energy(q-u+v)+energy(q-u-v)
            H[i,j] = H[j,i] = mixed/(4*h[i]*h[j])
    return E,g,H


def transform_eri(eri, C1, C2, C3, C4):
    """Four successive contractions of real AO integrals in chemists' order."""
    a = np.einsum("up,uvwx->pvwx",C1.conj(),eri,optimize=True)
    b = np.einsum("vq,pvwx->pqwx",C2,a,optimize=True)
    c = np.einsum("wr,pqwx->pqrx",C3.conj(),b,optimize=True)
    return np.einsum("xs,pqrx->pqrs",C4,c,optimize=True)
