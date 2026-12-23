"""Local and gradient-dependent XC expressions in atomic units, chapters 20–24."""
import numpy as np


def dirac_exchange(up, down):
    """Exchange per volume and spin potentials for nonnegative spin densities."""
    a,b = np.broadcast_arrays(np.asarray(up,float),np.asarray(down,float))
    if not np.all((a >= 0) & (b >= 0) & np.isfinite(a) & np.isfinite(b)):
        raise ValueError("Use finite nonnegative spin densities")
    k = (6/np.pi)**(1/3)
    va,vb = -k*np.cbrt(a),-k*np.cbrt(b)
    return .75*(a*va+b*vb),va,vb


def local_correlation(n, z, model):
    """Per electron for n > 0 and |z| <= 1. Complex perturbations are allowed."""
    n,z = np.broadcast_arrays(n,z)
    if not np.all((n.real > 0) & (abs(z.real) <= 1) & np.isfinite(n) & np.isfinite(z)):
        raise ValueError("Positive density and physical spin polarization required")
    r = (3/(4*np.pi*n))**(1/3)
    x = np.sqrt(r)
    D = 4/(9*(2**(1/3)-1))
    if model == "VWN":
        def curve(A,b,c,x0):
            den = r+b*x+c
            Q = np.sqrt(4*c-b*b)
            theta = 2*np.arctan(Q/(2*x+b))/Q
            h = b*x0/(x0*x0+b*x0+c)
            return A*(np.log(r/den)+b*theta
                      -h*(np.log((x-x0)**2/den)+(2*x0+b)*theta))
        e0 = curve(.0310907,3.72744,12.9352,-.10498)
        e1 = curve(.01554535,7.06042,18.0578,-.325)
        stiffness = curve(-1/(6*np.pi**2),1.13107,13.0045,-.0047584)
    elif model in ("PW92","PW_MOD"):
        def curve(A,a,b,c,d,e):
            P = x*(b+x*(c+x*(d+x*e)))
            return -2*A*(1+a*r)*np.log1p(1/(2*A*P))
        if model == "PW92":
            A,B,C,D = .031091,.015545,.016887,1.709921
        else:
            A,B,C = .0310907,.01554535,.0168869
        e0 = curve(A,.21370,7.5957,3.5876,1.6382,.49294)
        e1 = curve(B,.20548,14.1189,6.1977,3.3662,.62517)
        stiffness = -curve(C,.11125,10.357,3.6231,.88026,.49671)
    else:
        raise ValueError("Choose VWN, PW92 or PW_MOD")
    f = ((1+z)**(4/3)+(1-z)**(4/3)-2)/(2**(4/3)-2)
    return e0+f*((1-z**4)*stiffness/D+z**4*(e1-e0))


def blyp_parts(n, sigma):
    """Closed-shell B88 and LYP per electron. n > 0 and sigma = |grad n|²."""
    n,sigma = np.broadcast_arrays(n,sigma)
    if not np.all((n.real > 0) & (sigma.real >= 0) & np.isfinite(n) & np.isfinite(sigma)):
        raise ValueError("Require positive density and nonnegative gradient square")
    beta = .0042
    y = sigma/n**(8/3)
    x = np.sqrt(2**(2/3)*y)
    ex = -.75*(3*n/np.pi)**(1/3)-beta*(n/2)**(1/3)*x**2/(1+6*beta*x*np.arcsinh(x))
    a,b,c,d = .04918,.132,.2533,.349
    r = n**(-1/3)
    L = 1+d*r
    delta = r*(c+d/L)
    cf = .3*(3*np.pi**2)**(2/3)
    ec = a*(-1+b*np.exp(-c*r)*(-cf+(3+7*delta)*y/72))/L
    return ex,ec


def pw_unpolarized(n, modified):
    """Unpolarized PW92 correlation per electron for positive total density."""
    A = .0310907 if modified else .031091
    x = (3/(4*np.pi*n))**(1/6)
    P = x*(7.5957+x*(3.5876+x*(1.6382+.49294*x)))
    return -2*A*(1+.21370*x*x)*np.log1p(1/(2*A*P))


def pw91_parts(n, sigma):
    """Closed-shell PW91 per electron, split into exchange, local c, H0, H1."""
    n,sigma = np.broadcast_arrays(n,sigma)
    if not np.all((n.real > 0) & (sigma.real >= 0) & np.isfinite(n) & np.isfinite(sigma)):
        raise ValueError("Require positive density and nonnegative gradient square")
    kf = (3*np.pi**2*n)**(1/3)
    s2 = sigma/(4*kf*kf*n*n)
    s = np.sqrt(s2)
    base = 1+.19645*s*np.arcsinh(7.7956*s)
    F = (base+(.2743-.1508*np.exp(-100*s2))*s2)/(base+.004*s2*s2)
    ex = -3*kf*F/(4*np.pi)
    r = (3/(4*np.pi*n))**(1/3)
    t2 = np.pi*sigma/(16*kf*n*n)
    e0 = pw_unpolarized(n,False)
    nu = 16*(3*np.pi**2)**(1/3)/np.pi
    beta = nu*.004235
    g = beta**2/(2*.09)
    A = (beta/g)/np.expm1(-e0/g)
    u = A*t2
    H0 = g*np.log1p((beta/g)*t2*(1+u)/(1+u+u*u))
    C = (.002568+.023266*r+.000007389*r*r)/(1+8.723*r+.472*r*r)
    H1 = nu*(C-.002568+3*.001667/7)*t2*np.exp(-100*s2)
    return ex,e0,H0,H1


def pbe_family(n, sigma, name):
    """Unpolarized exchange and correlation per electron for four PBE variants."""
    n,sigma = np.broadcast_arrays(n,sigma)
    if not np.all((n.real > 0) & (sigma.real >= 0) & np.isfinite(n) & np.isfinite(sigma)):
        raise ValueError("Require positive density and nonnegative gradient square")
    if name not in ("PBE","revPBE","RPBE","PBEsol"):
        raise ValueError("Unknown PBE variant")
    mu = 10/81 if name == "PBEsol" else .2195149727645171
    k = 1.245 if name == "revPBE" else .804
    beta = .046 if name == "PBEsol" else .06672455060314922
    kf = (3*np.pi**2*n)**(1/3)
    u = mu*sigma/(4*k*kf*kf*n*n)
    F = 1-k*np.expm1(-u) if name == "RPBE" else 1+k*u/(1+u)
    ex = -3*kf*F/(4*np.pi)
    e0 = pw_unpolarized(n,True)
    t2 = np.pi*sigma/(16*kf*n*n)
    g = (1-np.log(2))/np.pi**2
    y = (beta/g)*t2/np.expm1(-e0/g)
    ec = e0+g*np.log1p((beta/g)*t2*(1+y)/(1+y+y*y))
    return ex,ec


def gga_partials(recipe,n,sigma):
    """Return energy per electron and volume partials for an analytic GGA recipe."""
    h = 1e-24
    e = sum(recipe(n,sigma))
    dn = np.imag(sum(recipe(n+1j*h,sigma)))/h
    ds = np.imag(sum(recipe(n,sigma+1j*h)))/h
    return e,e+n*dn,n*ds
