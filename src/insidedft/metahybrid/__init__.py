"""Real restricted orbitals, atomic units. Use interior densities for derivatives."""
import numpy as np


def fields(ao, dm):
    """Return n, gradient (3, points), squared gradient and positive kinetic density."""
    v, g = ao[0], ao[1:4]
    u = v @ dm
    n = (v*u).sum(axis=1)
    grad = 2*np.einsum("kgi,gi->kg", g, u)
    sigma = (grad**2).sum(axis=0)
    tau = .5*((g @ dm)*g).sum(axis=(0,2))
    return n, grad, sigma, tau


def pw_end(n, polarized):
    """Modified PW92 at full or zero polarization, per electron."""
    x = (3/(4*np.pi*n))**(1/6)
    if polarized:
        A,a,b,c,d,e = .01554535,.20548,14.1189,6.1977,3.3662,.62517
    else:
        A,a,b,c,d,e = .0310907,.21370,7.5957,3.5876,1.6382,.49294
    return -2*A*(1+a*x*x)*np.log1p(1/(2*A*x*(b+x*(c+x*(d+x*e)))))


def pbe_c(n, sigma, polarized=False):
    """PBE correlation at a spin endpoint, with sigma for the supplied density."""
    k = (3*np.pi**2*n)**(1/3)
    phi = 2**(-1/3) if polarized else 1.
    t2 = np.pi*sigma/(16*k*n*n*phi**2)
    g = (1-np.log(2))/np.pi**2*phi**3
    u = .06672455060314922*phi**3*t2/g
    e = pw_end(n,polarized)
    y = u/np.expm1(-e/g)
    return e+g*np.log1p(u*(1+y)/(1+y+y*y))


def pbe_x(n, sigma):
    k = (3*np.pi**2*n)**(1/3)
    p = sigma/(4*k*k*n*n)
    u = .2195149727645171*p
    return -3*k/(4*np.pi)*(1+.804*u/(.804+u))


def tpss(n, sigma, tau):
    """TPSS exchange and correlation per electron, unpolarized physical inputs."""
    k = (3*np.pi**2*n)**(1/3)
    p = sigma/(4*k*k*n*n)
    z = sigma/(8*n*tau)
    a = (tau-sigma/(8*n))/(.3*k*k*n)
    q = .45*(a-1)/np.sqrt(1+.4*a*(a-1))+2*p/3
    m,b,h = 10/81,.804,1.537
    X = ((m+1.59096*z*z/(1+z*z)**2)*p + 146/2025*q*q
         -73/405*q*np.sqrt((.36*z*z+p*p)/2)+m*m*p*p/b
         +.72*np.sqrt(h)*m*z*z+h*.21951*p**3)/(1+np.sqrt(h)*p)**2
    ex = -3*k/(4*np.pi)*(1+b*X/(b+X))
    full = pbe_c(n,sigma)
    one = pbe_c(n/2,sigma/4,True)
    parallel = np.where(one.real > full.real, one, full)
    e = (1+.53*z*z)*full-1.53*z*z*parallel
    return ex, e*(1+2.8*e*z**3)


def switch(a, correlation=False, regular=False):
    """SCAN or rSCAN interpolation. Branch on the real part for complex steps."""
    a = np.asarray(a)
    if correlation:
        l,r,d = .64,1.5,.7
        coef = [1,-.64,-.4352,-1.535685604549,3.061560252175,
                -1.915710236206,.516884468372,-.051848879792]
    else:
        l,r,d = .667,.8,1.24
        coef = [1,-.667,-.4445555,-.663086601049,1.451297044490,
                -.887998041597,.234528941479,-.023185843322]
    out = np.zeros_like(a, dtype=np.result_type(a,1.))
    left = a.real <= 2.5 if regular else a.real < 1
    right = a.real > (2.5 if regular else 1)
    x = a[left]
    out[left] = np.polynomial.polynomial.polyval(x,coef) if regular else np.exp(-l*x/(1-x))
    out[right] = -d*np.exp(r/(1-a[right]))
    return out


def scan(n, sigma, tau, regular=False):
    """Closed-shell SCAN or rSCAN, per electron. Assumes tau >= tau_W."""
    k = (3*np.pi**2*n)**(1/3)
    p = sigma/(4*k*k*n*n)
    a = (tau-sigma/(8*n))/(.3*k*k*n+(1e-4 if regular else 0))
    if regular:
        a = a**3/(a*a+.001)
    m,b = 10/81,.065
    b2 = np.sqrt(5913/405000)
    b1 = 511/(27000*b2)
    b4 = m*m/b-1606/18225-b1*b1
    y = m*p+b4*p*p*np.exp(-b4*p/m)+(b1*p+b2*(1-a)*np.exp(-.5*(1-a)**2))**2
    h = 1+b*y/(b+y)
    gx = -np.expm1(-4.9479/np.where(p.real==0,1e-60,p)**.25)
    ex = -3*k/(4*np.pi)*gx*(h+switch(a,False,regular)*(1.174-h))
    r = (3/(4*np.pi*n))**(1/3)
    def endpoint(e, g, u):
        return e+g*np.log1p(np.expm1(-e/g)*(-np.expm1(-.25*np.log1p(4*u))))
    c = .0285764
    e0 = endpoint(-c/(1+.0889*np.sqrt(r)+.125541*r), c, .12802585262625815*p)
    e = pw_end(n,False)
    g = (1-np.log(2))/np.pi**2
    beta = .06672455060314922*(1+.1*r)/(1+.1778*r)
    t2 = np.pi*sigma/(16*k*n*n)
    e1 = endpoint(e,g,beta*t2/(g*np.expm1(-e/g)))
    return ex, e1+switch(a,True,regular)*(e0-e1)


def partials(recipe, n, sigma, tau):
    """Per-electron energy and three volume partials away from branch boundaries."""
    args = [n,sigma,tau]
    eps = sum(recipe(*args))
    v = []
    for j in range(3):
        step = args.copy()
        step[j] = args[j]+1j*1e-25
        v.append(n*np.imag(sum(recipe(*step)))/1e-25)
    return eps,eps+v[0],v[1],v[2]


def matrix(ao, w, grad, vn, vs, vt):
    """Separate density, squared-gradient and kinetic parts of the real AO matrix."""
    v, g = ao[0], ao[1:4]
    local = v.T @ ((w*vn)[:,None]*v)
    q = np.einsum("kg,kgi->gi", 2*w*vs*grad, g)
    cross = v.T @ q
    kinetic = sum(t.T @ ((.5*w*vt)[:,None]*t) for t in g)
    return local, cross+cross.T, kinetic


def jk(eri, dm):
    """Coulomb and exchange matrices from a real spin-summed density."""
    return np.einsum("ijkl,kl->ij",eri,dm), np.einsum("ikjl,kl->ij",eri,dm)


def m06_2x(n, sigma, tau):
    """Semilocal X, same-spin C, opposite-spin C per electron. Add 54% HF separately."""
    a = [.46,-.2206052,-.09431788,2.164494,-2.556466,-14.22133,
         15.55044,35.98078,-27.22754,-39.24093,15.22808,15.22227]
    cs = [.3097855,-5.528642,13.47420,-32.13623,28.46742]
    co = [.8833596,33.57972,-70.43548,49.78271,-18.52891]
    ds = [.6902145,.09847204,.2214797,-.001968264,-.006775479,0.]
    do = [.1166404,-.09120847,-.06726189,.00006720580,.0008448011,0.]
    X = (sigma/4)/(n/2)**(8/3)
    T = (tau/2)/(n/2)**(5/3)
    K = .3*(6*np.pi**2)**(2/3)
    Z = 2*(T-K)
    poly = np.polynomial.polynomial.polyval
    ex = pbe_x(n,sigma)*poly((K-T)/(K+T),a)
    def fit(x,z,g,b,c,d,cut=1.):
        u = g*x/(1+g*x)
        h = 1+b*(x+z)
        return (cut*poly(u,c)+d[0]/h+(d[1]*x+d[2]*z)/h**2
                +(d[3]*x*x+d[4]*x*z+d[5]*z*z)/h**3)
    same = pw_end(n/2,True)
    opp = pw_end(n,False)-same
    cut = -np.expm1(-4*(T/1e-10)**2)
    ss = same*(1-X/(8*T))*fit(X,Z,.06,.00515088,cs,ds,cut)
    ab = opp*fit(2*X,2*Z,.0031,.00304966,co,do)
    return ex, ss, ab


def hole_factor(s, nu, order=180, fitted=True):
    """Numerical screened PBE-hole enhancement. Broadcast s and omega/kF, SciPy needed."""
    from scipy.special import erfc, erfcx
    s,nu = np.broadcast_arrays(np.asarray(s)[...,None],np.asarray(nu)[...,None])
    if not np.all(np.isfinite(s) & np.isfinite(nu) & (s >= 0) & (nu >= 0)):
        raise ValueError("Use finite nonnegative s and nu")
    A,B,C,D = 1.0161144,-.37170836,-.077215461,.57786348
    m = 8.572844
    s = np.where(s < 1,s,np.where(s <= 15,s-np.logaddexp(0,s-m),m))
    H = (.00979681*s**2+.0410834*s**4)/(1+.187440*s**4+.00120824*s**5+.0347188*s**6)
    h = H*s*s
    b = D+h
    c = C+( (4*A*A/9+B-A*D)*H-1/27 )*s*s
    # Integral of y² J(y) is -3 pi/4. Solve this linear condition for e.
    target = .75*np.pi*(np.sqrt(A)*erfcx(1.5*np.sqrt(h/A))-1)
    e = (16*b**3.5*target/np.sqrt(np.pi)-8*A*b**3-4*B*b*b-6*c*b)/15
    q,w = np.polynomial.legendre.leggauss(order)
    y = (1+q)/(1-q)
    u = y*y
    z = nu*y
    tail = A/u*(np.expm1(-D*u)+(4*A*u/9)/(1+4*A*u/9))
    short = (B+c*u+e*u*u)*np.exp(-D*u)
    atten = erfc(z)
    if fitted:
        coeff = [1,-1.128223946706117,1.452736265762971,-1.243162299390327,
                 .971824836115601,-.568861079687373,.246880514820192,
                 -.065032363850763,.008401793031216]
        fit = np.polynomial.polynomial.polyval(z,coeff)*np.exp(-1.455915450052607*z*z)
        atten = np.where(nu <= 14,fit,np.exp(-2*z*z))
    integrand = y*np.exp(-h*u)*(tail*atten+short*erfc(z))
    return -8/9*(integrand @ (w*2/(1-q)**2))
