"""Closed-shell teaching implementations for Inside DFT chapters 30–33."""
import numpy as np


def hf_pair(R):
    """Two rigid HF molecules, coordinates in angstrom and F-F distance R."""
    if not np.isfinite(R) or R <= 1.84:
        raise ValueError("Use an F-F separation above 1.84 angstrom")
    d = .917
    t = np.deg2rad(60.)
    return [("F",(0.,0.,0.)), ("H",(0.,0.,d)), ("F",(0.,0.,R)),
            ("H",(d*np.sin(t),0.,R+d*np.cos(t)))]


def pw92_limit(n, polarized):
    """Original PW92 constants, unlike the modified PBE endpoints."""
    if polarized:
        A,a,b,c,d,e = .015545,.20548,14.1189,6.1977,3.3662,.62517
    else:
        A,a,b,c,d,e = .031091,.21370,7.5957,3.5876,1.6382,.49294
    x = (3/(4*np.pi*n))**(1/6)
    return -2*A*(1+a*x*x)*np.log1p(1/(2*A*x*(b+x*(c+x*(d+x*e)))))


def sr_ratio(t):
    """Uniform short-range exchange fraction at t=kF/omega."""
    from scipy.special import erf
    t = np.asarray(t,dtype=float)
    if np.any(t < 0) or not np.all(np.isfinite(t)):
        raise ValueError("Expected finite nonnegative kF/omega")
    out = np.zeros_like(t)
    small = t < 1
    q = t[small]**2
    power = np.ones_like(q)
    for j in range(1,17):
        power *= -q/j
        out[small] -= (8/3)*power*(1/(2*j+1)-1.5/(2*j+2)+.5/(2*j+4))
    u = t[~small]
    a = .5/u
    out[~small] = 1-(8/3)*a*(np.sqrt(np.pi)*erf(u)
                             +2*a*((1-2*a*a)*np.expm1(-u*u)-.5))
    return out


def wb97(n, sigma, variant):
    """Unpolarized semilocal energy components per electron for positive n."""
    n,sigma = np.broadcast_arrays(n,sigma)
    if not np.all((n>0)&(sigma>=0)&np.isfinite(n)&np.isfinite(sigma)):
        raise ValueError("Positive density and nonnegative gradient square required")
    if variant=="WB97X":
        cx = [.842294,.726479,1.04760,-5.70635,13.2794]
        cs = [1.,-4.33879,18.2308,-31.7430,17.2901]
        co = [1.,2.37031,-11.3995,6.58405,-3.78132]
    elif variant=="WB97X_V":
        cx,cs,co = [.833,.603,1.194],[.556,-.257],[1.219,-1.850]
    else:
        raise ValueError("Choose WB97X or WB97X_V")
    X = (sigma/4)/(n/2)**(8/3)
    def fit(g,c):
        return np.polynomial.polynomial.polyval(g*X/(1+g*X),c)
    k = (3*np.pi**2*n)**(1/3)
    ss = pw92_limit(n/2,True)
    os = pw92_limit(n,False)-ss
    return -3*k/(4*np.pi)*sr_ratio(k/.3)*fit(.004,cx),ss*fit(.2,cs),os*fit(.006,co)


def vv10_energy(coords, weights, n, sigma, b=6., C=.01, block=96):
    """VV10 in bohr, including the counterterm. Use the PySCF density mask."""
    from scipy.spatial.distance import cdist
    if isinstance(block, (bool, np.bool_)) or not isinstance(block, (int, np.integer)) or block <= 0:
        raise ValueError("Use a positive integer block size")
    block = int(block)
    keep = n >= 1e-8
    r,d,s = coords[keep],n[keep],sigma[keep]
    mass = weights[keep]*d
    freq = np.sqrt(4*np.pi*d/3+C*(s/d**2)**2)
    k = 1.5*np.pi*b*(d/(9*np.pi))**(1/6)
    value = (3/b**2)**.75/32*mass.sum()
    for i in range(0,len(d),block):
        row = slice(i,i+block)
        r2 = cdist(r[row],r,"sqeuclidean")
        left = freq[row,None]*r2+k[row,None]
        right = freq*r2+k
        phi = -1.5/(left*right*(left+right))
        value += .5*mass[row]@(phi@mass)
    return value


def ovov(eri, occupied, virtual):
    """Transform real chemists' AO integrals in four steps. Result indexed iajb."""
    t = np.einsum("pqrs,pi->iqrs",eri,occupied,optimize=True)
    t = np.einsum("iqrs,rj->iqjs",t,occupied,optimize=True)
    t = np.einsum("iqjs,qa->iajs",t,virtual,optimize=True)
    return np.einsum("iajs,sb->iajb",t,virtual,optimize=True)


def pair_energies(g, eo, ev):
    """Ordered occupied-pair energies from real canonical restricted orbitals."""
    g = np.asarray(g)
    eo,ev = np.asarray(eo),np.asarray(ev)
    for energy in (eo, ev):
        if (energy.ndim != 1 or energy.dtype.kind not in "iuf"
                or not np.isfinite(energy).all()):
            raise ValueError("Orbital energies must be real finite vectors")
    eo, ev = eo.astype(float, copy=False), ev.astype(float, copy=False)
    if g.shape != (eo.size,ev.size,eo.size,ev.size) or not eo.size or not ev.size:
        raise ValueError("Use nonempty occupied and virtual spaces with iajb integrals")
    if np.iscomplexobj(g) or not np.all(np.isfinite(g)):
        raise ValueError("Expected real finite integrals")
    gap = ev[None,:]-eo[:,None]
    if not np.all(gap>0):
        raise ValueError("Nonpositive occupied-virtual gap")
    den = gap[:,:,None,None]+gap[None,None,:,:]
    amp = -g/den
    opposite = (amp*g).sum(axis=(1,3))
    same = (amp*(g-g.swapaxes(1,3))).sum(axis=(1,3))
    return opposite,same,amp


def hf_d3(numbers, xyz):
    """2013 DSD-BLYP pairwise D3(BJ) in hartree for compact H/F systems in bohr."""
    z = np.asarray(numbers)
    xyz = np.asarray(xyz,float)
    if z.ndim!=1 or xyz.shape!=(len(z),3) or not np.all(np.isin(z,[1,9])):
        raise ValueError("Supply H and F atomic numbers with one position each")
    d = np.linalg.norm(xyz[:,None]-xyz[None,:],axis=-1)
    np.fill_diagonal(d,np.inf)
    if np.any(d<1e-8) or not np.all(np.isfinite(xyz)):
        raise ValueError("Invalid positions")
    rc = (4/3)*np.where(z==1,.32,.64)/.529177210903
    contacts = 1/(1+np.exp(-16*((rc[:,None]+rc)/d-1)))
    np.fill_diagonal(contacts,0.)
    cn = contacts.sum(axis=1)
    # simple-dftd3 v1.2.1 reference.f90, first two environments for H and F
    ref = {1:np.array([.9118,0.]),9:np.array([0.,.9982])}
    c6 = {(1,1):[[3.0267,4.7379],[4.7379,7.5916]],
          (1,9):[[5.1616,4.2672],[7.7441,6.3000]],
          (9,9):[[9.6916,8.2739],[8.2739,7.1341]]}
    def weight(i):
        u = -4*(cn[i]-ref[z[i]])**2
        w = np.exp(u-u.max())
        return w/w.sum()
    total = 0.
    for i,j in zip(*np.triu_indices(len(z),1)):
        if z[i]>z[j]:
            i,j = j,i
        coeff = weight(i)@c6[z[i],z[j]]@weight(j)
        total -= .57*coeff/(d[i,j]**6+5.4**6)
    return total


def error_summary(errors):
    """Rows are reactions, columns are methods. Return signed mean, MAE, RMS, max."""
    e = np.asarray(errors,dtype=float)
    if e.ndim!=2 or not e.size or not np.isfinite(e).all():
        raise ValueError("Use a finite, nonempty reaction by method matrix")
    return np.array([e.mean(0),abs(e).mean(0),np.sqrt((e*e).mean(0)),abs(e).max(0)])


def paired_mae(errors, first, second, draws=10000, seed=33):
    """Resample matched reaction rows. Return MAE(first) minus MAE(second)."""
    e = np.asarray(errors,float)
    error_summary(e)
    diff = abs(e[:,first])-abs(e[:,second])
    indices = np.random.default_rng(seed).integers(len(e),size=(draws,len(e)))
    return diff[indices].mean(axis=1)
