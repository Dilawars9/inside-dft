"""Small, inspectable DFT theory calculations for T01–T10."""
import numpy as np


def ci_one_body(ci, n, electrons):
    """Spin sum D[p,q] = <a†_q a_p> from alpha-by-beta CI coefficients."""
    from itertools import combinations
    def strings(k):
        return sorted(sum(1 << i for i in occ) for occ in combinations(range(n),k))
    na,nb = electrons
    if not (0 <= na <= n and 0 <= nb <= n):
        raise ValueError("Spin populations must fit the orbital space")
    alpha,beta = strings(na),strings(nb)
    C = np.asarray(ci)
    if C.shape != (len(alpha),len(beta)) or not np.isclose(np.vdot(C,C),1,rtol=0,atol=1e-9):
        raise ValueError("Use a normalized CI matrix in alpha-by-beta order")
    holes = {}
    for i,a in enumerate(alpha):
        for j,b in enumerate(beta):
            ket = a | (b << n)
            for k in range(2*n):
                bit = 1 << k
                if ket & bit:
                    sign = (-1)**(ket & (bit-1)).bit_count()
                    row = holes.setdefault(ket ^ bit,np.zeros(n,dtype=C.dtype))
                    row[k % n] += sign*C[i,j]
    if not holes:
        return np.zeros((n,n))
    B = np.stack(list(holes.values()))
    return B.T @ B.conj()


def pbe_x_partials(rho, sigma):
    """Spin-unpolarized PBE exchange per volume and partials at positive density."""
    r,s = np.broadcast_arrays(np.asarray(rho,float),np.asarray(sigma,float))
    if not np.all((r > 0) & (s >= 0) & np.isfinite(r) & np.isfinite(s)):
        raise ValueError("Require positive density and nonnegative gradient square")
    cx = .75*(3/np.pi)**(1/3)
    mu,k = .2195149727645171,.804
    b = 1/(4*(3*np.pi**2)**(2/3))
    u = b*s/r**(8/3)
    t = 1+mu*u/k
    F = 1+k-k/t
    dF = mu/t**2
    f = -cx*r**(4/3)*F
    fr = -cx*r**(1/3)*(4*F-8*u*dF)/3
    fs = -cx*b*r**(-4/3)*dF
    return f,fr,fs


def two_electron_matrix(h, eri):
    """One alpha and one beta in real orthonormal orbitals, chemists' ERIs."""
    h,eri = np.asarray(h),np.asarray(eri)
    n = len(h)
    if h.shape != (n,n) or eri.shape != (n,)*4:
        raise ValueError("Incompatible orbital dimensions")
    I = np.eye(n)
    return np.kron(h,I)+np.kron(I,h)+eri.transpose(0,2,1,3).reshape(n*n,n*n)


def singlet_search(p, A, B, K, odd):
    """Sharp singlet bound for inversion-even densities under the T04 conditions."""
    p = np.asarray(p,float)
    if not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Half-occupation must lie in [0,1]")
    if K < 0 or odd < .5*(A+B):
        raise ValueError("The proof requires a nonnegative coupling and odd-state cost")
    return (1-p)*A+p*B-2*K*np.sqrt(p*(1-p))


def lda_pw92(rho):
    """Unpolarized LDA_X + LDA_C_PW_MOD per electron and local potential."""
    n = np.asarray(rho,float)
    if not np.all((n > 0) & np.isfinite(n)):
        raise ValueError("Evaluate at positive finite densities")
    ex = -.75*(3*n/np.pi)**(1/3)
    a,alpha = .0310907,.21370
    b,c,d,e = 7.5957,3.5876,1.6382,.49294
    x = (3/(4*np.pi*n))**(1/6)
    P = x*(b+x*(c+x*(d+x*e)))
    dP = b+x*(2*c+x*(3*d+4*e*x))
    L = np.log1p(1/(2*a*P))
    dL = -dP/(P*(1+2*a*P))
    ec = -2*a*(1+alpha*x*x)*L
    dec = -2*a*(2*alpha*x*L+(1+alpha*x*x)*dL)
    return ex+ec,4*ex/3+ec-x*dec/6


def singlet_hole(ci, anchor, orbitals):
    """Conditional density, KS exchange and physical correlation holes, two electrons."""
    C,phi,X = map(np.asarray,(ci,anchor,orbitals))
    if C.ndim != 2 or C.shape != (phi.size,phi.size) or phi.ndim != 1:
        raise ValueError("Match the CI matrix to one vector of orbital values")
    if not np.allclose(C,C.T,atol=1e-9,rtol=0) or abs(np.vdot(C,C)-1) > 1e-9:
        raise ValueError("Use normalized symmetric singlet coefficients")
    b = phi@C
    norm = np.vdot(b,b).real
    if not norm > 1e-20:
        raise ValueError("Choose a reference electron inside the density")
    n = 2*np.sum(abs(X@C)**2,axis=1)
    conditional = abs(X@b)**2/norm
    hx = -.5*n
    return conditional,hx,conditional-.5*n


def constrained_ground(H, Q, target, bracket=(-10.,10.), tol=1e-12):
    """Invert a decreasing ground-state expectation of Q by bisection."""
    def at(bias):
        e,U = np.linalg.eigh(H+bias*Q)
        y = U[:,0]
        return np.vdot(y,Q@y).real,y,e[0]-bias*target
    lo,hi = bracket
    if not lo < hi or not at(lo)[0] >= target >= at(hi)[0]:
        raise ValueError("Bracket the desired expectation")
    for _ in range(100):
        mid = (lo+hi)/2
        value,y,dual = at(mid)
        if abs(value-target) <= tol:
            return mid,y,dual
        if value > target:
            lo = mid
        else:
            hi = mid
    raise RuntimeError("Unresolved target. Check for a ground-state crossing")


def uniform_scale(points, weights, fields, gamma):
    """Scale a grid and its density and Cartesian derivatives in co-moving order."""
    xyz,w,r = map(np.asarray,(points,weights,fields))
    if gamma <= 0 or not np.isfinite(gamma):
        raise ValueError("Use a positive finite scale")
    if xyz.shape != (w.size,3) or w.ndim != 1 or r.shape != (4,w.size):
        raise ValueError("Use N×3 points, N weights and a 4×N density array")
    return xyz/gamma,w/gamma**3,r*np.array([gamma**3]+[gamma**4]*3)[:,None]


def gap_components(energies, homo, lumo):
    """Vertical energy differences for N-1, N, N+1 and neutral orbital energies."""
    minus,neutral,plus = energies
    I = minus-neutral
    A = neutral-plus
    orbital = lumo-homo
    return I,A,I-A,orbital,(I-A)-orbital


def one_orbital_terms(alpha, beta, h, J):
    """Frozen normalized spatial orbital, independent fractional spin occupations."""
    a,b = np.broadcast_arrays(np.asarray(alpha,float),np.asarray(beta,float))
    if not np.all((a >= 0) & (a <= 1) & (b >= 0) & (b <= 1)):
        raise ValueError("Each spin occupation must lie between zero and one")
    return (a+b)*h,.5*(a+b)**2*J,-.5*(a*a+b*b)*J
