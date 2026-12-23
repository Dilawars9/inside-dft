# Study guide · Reading a functional as code

[Inside DFT](README.md) · [Advanced problems](#advanced-worked-problems) · [Density to PBE](chapters/01-density-to-pbe.md) · [B3LYP and Libxc](chapters/02-b3lyp-and-libxc.md)

For each exercise, write down a prediction before evaluating the cell. Use the stated section of the notebook to create the variables, then run the short experiment in a new cell. The answers below use the reference geometries.

## A map of the calculation

| Symbol | Meaning | Array in lesson 1 | Shape |
|---|---|---|---|
| $`A_{g\mu}`$ | Atomic orbital μ sampled at grid point g | `A` | points × AOs |
| $`C_{\mu i}`$ | Coefficient of AO μ in orbital i | `C` | AOs × MOs |
| $`f_i`$ | Occupation of orbital i | `occ` | MOs |
| $`D_{\mu\nu}`$ | Spin-summed AO density matrix | `D` | AOs × AOs |
| $`n_g`$ | Number density | `n` | points |
| $`\nabla n_g`$ | Spatial derivatives of the density | `grad` | 3 × points |
| $`\sigma_g`$ | Squared density gradient | `sigma` | points |
| $`w_g`$ | Volume weight of one quadrature point | `w` | points |
| $`\epsilon_g`$ | Semilocal energy per electron | `eps` | points |
| $`e_n,e_\sigma`$ | Partials of the energy per volume | `vn, vs` | points each |
| $V^{xc}$ | Matrix obtained by varying the integrated XC energy | `Vxc` | AOs × AOs |

Read `np.einsum('gm,mn,gn->g', A, D, A)` as a recipe for one number at each point. The grid index `g` remains. Both AO indices disappear because the contraction sums over them.

## 1 · Interference at the bond midpoint

**Lesson 1, section 2.** What information disappears when each AO contribution is squared separately?

```python
coherent = 2 * np.sum(terms)**2
diagonal_only = 2 * np.sum(terms**2)
print(coherent, diagonal_only, coherent - diagonal_only)
```

<details>
<summary>Worked explanation</summary>

The correct density is about 0.248376 electrons per bohr³. For real contributions $`t_\mu`$, expanding the occupied MO square gives

$`\displaystyle 2\left(\sum_\mu t_\mu\right)^2 =2\sum_\mu t_\mu^2+4\sum_{\mu\lt \nu}t_\mu t_\nu .`$

The last term is lost in the diagonal-only calculation. At this particular point all four contributions have the same sign, so the missing term is positive. A global sign change of the orbital reverses every amplitude and leaves every product unchanged.

</details>

## 2 · A charge check that separates basis overlap from quadrature

**Lesson 1, section 2.** Repeat the numerical electron count at three grid levels without reoptimizing the orbitals.

```python
for level in (0, 1, 3):
    grid = dft.gen_grid.Grids(mol)
    grid.level = level
    grid.build()
    values = numint.eval_ao(mol, grid.coords)
    density = numint.eval_rho(mol, values, D, xctype='LDA')
    print(level, len(density), np.sum(grid.weights*density))
print('AO result', np.einsum('ij,ji', D, S))
```

<details>
<summary>Worked explanation</summary>

The AO result stays at two because the density matrix and overlap are fixed. The quadrature changes as the integration nodes and weights change. Increasing the grid generally reduces error, though a particular sequence of grids need not improve monotonically. Changing the basis would be a different experiment.

</details>

## 3 · Why the energy per particle is insufficient

**Lesson 1, section 5.** Substitute the energy per electron where the LDA potential belongs.

```python
wrong = np.einsum('g,gm,gn->mn', w*eps_lda, A, A)
print(wrong[0,0] / Vx_lda[0,0])
```

<details>
<summary>Worked explanation</summary>

The ratio is 0.75. For Dirac exchange, $`e_x=-C_x n^{4/3}`$ and $`v_x=(4/3)\epsilon_x`$. The energy integral could pass while the SCF potential fails. Section 15 extends this idea to a GGA matrix element, including its gradient contribution.

</details>

## 4 · Isolate the B88 gradient correction

**Lesson 2, section 6.** Double the gradient magnitude at fixed density. Which components change?

```python
pair = as_gga(np.array([.1, .1]), np.array([.03, .12]))
for i in weights402:
    first, second = rows(i, pair, 0)[0]
    print(i, second - first)
```

<details>
<summary>Worked explanation</summary>

IDs 1 and 8 depend only on density. B88 and LYP change because doubling the gradient multiplies its squared magnitude by four. At fixed density unpolarized LYP is linear in that squared magnitude, while B88 contains a nonlinear denominator.

</details>

## 5 · Reconstruct a second hybrid variant

**Lesson 2, section 6.** Replace VWN-RPA by VWN5 without touching the reference dictionary.

```python
other = weights402.copy()
other[7] = other.pop(8)
v5 = mix(sample, deriv=1, weights=other)
check(v5, rows(recipe5, sample, 1), atol=1e-9, rtol=1e-10)
print('HF fraction', xc.hybrid_coeff(recipe5))
```

<details>
<summary>Worked explanation</summary>

The fraction remains 0.20. At the fixed water density the energy changes by about +0.037136 Eh. Section 9 measures the additional change after SCF relaxation separately. A difference in absolute energy between these two definitions is not an estimate of reaction-energy error.

</details>

## 6 · Differentiate a hybrid without double-counting exchange

**Lesson 2, sections 8–10.** The weighted HF energy is $`-0.05\,\mathrm{Tr}(DK)`$ for B3LYP. Why does the matrix contain $-0.10K$?

<details>
<summary>Worked explanation</summary>

The exchange matrix is linear in the density matrix. Expand the first variation,

```math
\delta \mathrm{Tr}(D K[D])=
\mathrm{Tr}(\delta D K[D])+\mathrm{Tr}(D K[\delta D])
=2\mathrm{Tr}(\delta D K[D]).
```

The final equality follows from the permutation symmetry of the two-electron integrals. Multiplying by −0.05 gives the matrix coefficient −0.10. The separate parameter derivative in section 13 instead varies the fraction of exact exchange and compensates the local exchange coefficient.

</details>

## Advanced worked problems

Open the linked chapter and run the notebook through the named section. Each short experiment uses variables from that notebook. The [reading guide](REFERENCES.md) links each model to its original papers.

### 03 · Which part of a UKS matrix breaks the spin symmetry?

[Spin PBE](chapters/03-spin-pbe.md), section 8. Does the Coulomb matrix contribute to the difference of the two Fock matrices? Predict which diagnostic would still pass if the same incorrect potential were added to both channels.

```python
print(np.linalg.norm((F[0]-F[1])-(V[0]-V[1])))
print(np.trace((D[0]-D[1])@S))
```

<details>
<summary>Worked explanation</summary>

The spin-independent core and Coulomb terms cancel exactly in the difference. Adding the same spurious term to each spin block would also cancel. The total energy and the independent matrix reconstruction are essential complementary checks. The second line gives two, the chosen electron-count difference. It depends on the projectors and overlap, without testing either potential.

</details>

### 04 · What changes if the kinetic input is halved?

[r²SCAN](chapters/04-r2scan.md), section 3. Test what happens if the prefactor in the positive kinetic energy density is applied twice.

```python
wrong = descriptors(n[mask],sig[mask],.5*tau[mask])[1]
print(np.min(wrong),np.count_nonzero(wrong < -1e-6))
```

<details>
<summary>Worked explanation</summary>

The erroneous numerator is negative wherever the Weizsäcker term exceeds half of the true orbital kinetic density. In a single-orbital region the two original terms agree and the sign error is particularly conspicuous. Diagnose the normalization by integrating the original kinetic density and checking the kinetic matrix before looking at the switching function.

</details>

### 05 · Can the same exchange energy come from two conventions?

[CAM-B3LYP](chapters/05-cam-b3lyp.md), section 7. Reconstruct the screened operator once using the short-range correction and once using the long-range correction.

```python
via_sr = aL*K(full,D) + beta*Ks
via_lr = aS*K(full,D) - beta*Kl
print(np.max(abs(via_sr-via_lr)))
```

<details>
<summary>Worked explanation</summary>

The full integral is the sum of the two screened integrals. Substitute this identity and use $`a_S=a_L+\beta`$. The negative coefficient on the short-range correction and the positive coefficient on the long-range correction are equivalent. This test isolates the operator from changes in orbital relaxation.

</details>

### 06 · How can a long-range exponent pass with the wrong energy?

[VV10](chapters/06-vv10.md), section 10. Deliberately count only half the fragment cross contribution.

```python
wrong = vals/2
print(-np.gradient(np.log(-wrong),np.log(dist))[-1])
print(-wrong[-1]*dist[-1]**6/c6)
```

<details>
<summary>Worked explanation</summary>

Multiplication by one half shifts the logarithm by a constant. Its derivative is unchanged, so the measured power still approaches six. The normalized coefficient tends to one half. The two cross blocks in the double integral already cancel the factor of one half.

</details>

### 07 · Does an origin shift change the response?

[Static response](chapters/07-xc-response.md), section 9. Translate the origin along the bond by five bohr.

```python
shifted = O.T@(r[2]-5*mf.get_ovlp())@U
print(np.max(abs(shifted.ravel()-P[2])))
print(np.linalg.norm(O.T@(r[2]-5*np.eye(len(D)))@U-shifted))
```

<details>
<summary>Worked explanation</summary>

The matrix of a constant operator is that constant times the AO overlap. Orthogonality removes it from the occupied–virtual block. Using the identity instead gives an artificial perturbation in a nonorthogonal basis. The polarizability follows from the projected field and therefore shares the correct origin invariance.

</details>

### 08 · How many states are enough for a static observable?

[TDDFT](chapters/08-tddft.md), section 11. Find the first root count at which each diagonal polarizability exceeds 90% of the finite-basis spectral sum.

```python
for label, curve in zip('xyz',fraction):
    print(label, np.flatnonzero(curve >= .9)[0]+1)
```

<details>
<summary>Worked explanation</summary>

The diagonal terms are nonnegative for positive roots, so each cumulative curve is monotone. A bright transition polarized along one axis can be completely absent along another. Converging a few visible peaks therefore gives no general stopping rule for integrating a static response. Off-diagonal terms can have either sign.

</details>

### 09 · Is the best fit an interior stationary point?

[Functional design](chapters/09-functional-design.md), section 9. Compare the unconstrained optimum with the allowed coefficient and test which training row has the most influence.

```python
print(raw,star)
print(labels[train[np.argmax(x[train]**2)]])
print(2*x[train]@(fixed-y)[train])
```

<details>
<summary>Worked explanation</summary>

The unconstrained optimum is about 2.61. The upper bound is one. At that endpoint the training objective still has a negative derivative. The nitrogen hydrogenation reaction supplies most of the curvature because its feature has the largest magnitude. Inspect the held-out reactions individually before making a transferability claim.

</details>

## Spin-flip learning · Worked problems 10–19

Run the corresponding notebook first. Each experiment below uses its in-memory arrays. Read the prediction before running the extra cell and check the conventions if your answer differs.

### 10 · Can two states have the same total spin but different flip weights?

[Open Chapter 10](chapters/10-spin-algebra.md). Compare the first singlet and the last singlet of the methylene calculation. Predict whether a spin eigenvalue fixes the number of determinants retained by the flip projector.

```python
for j in (1,5):
    part = states[j][allowed]
    print(j, np.vdot(part,part).real)
```

**Answer.** The saved weights are about 0.976 and 0.470. The projector restricts spatial substitutions as well as spin. A state can be a pure singlet with substantial amplitude outside the selected excitation space. Neither weight is an oscillator strength.

### 11 · Which Fock block is stationary for a closed–open rotation?

[Open Chapter 11](chapters/11-triplet-reference.md). On a doubly occupied to singly occupied pair the alpha occupations are both one. The beta occupations differ. Predict which channel survives before evaluating the slope for the deliberately rotated determinant.

```python
p,q = c[0],o[0]
print(2*(f[:,p]-f[:,q])*F[:,p,q], slopes[p,q])
```

**Answer.** The alpha contribution is zero. The beta contribution gives the full slope. For an open–virtual rotation the roles interchange. The finite differences in the chapter test both statements away from the stationary point.

### 12 · Can an energy match hide a density error?

[Open Chapter 12](chapters/12-spin-flip-tda.md). Compare the exact and symmetrized AO contractions on the first computed target.

```python
x = Y[:,0]
for sym in [False,True]:
    y = direct(x,sym)
    print(x@y-W[0],np.linalg.norm(y-W[0]*x))
```

**Answer.** The scalar error sees only the component parallel to the trial vector. The residual sees all components. The nonsymmetric transition density maps a hole to a particle. Its transpose describes a different process. A symmetric physical ground-state density does not justify symmetrizing this transition.

### 13 · Does more spin quadrature repair a missing GGA channel?

[Open Chapter 13](chapters/13-transverse-kernel.md). Keep just the density–density channel, then compare the first three eigenvalues to the complete PBE calculation.

```python
wrong = D + gga_product(scalar_only)
print((np.linalg.eigvalsh(wrong)[:3]-np.linalg.eigvalsh(target)[:3])*27.211386)
```

**Answer.** Vanishing quadrature error cannot recover terms removed before integration. The scalar-only matrix differs by about 0.179 Eh in Frobenius norm even though the complete contraction agrees with Forge to numerical precision on this grid. Repeat with a larger spatial grid to isolate the other error source.

### 14 · Why does a spin expectation of two fail to certify a triplet?

[Open Chapter 14](chapters/14-mixed-reference.md). Use the two combinations obtained by flipping opposite high-spin determinants in the four-open-shell sector.

```python
eigenvalues = np.array([0.,2.,6.])
mean = eigenvalues@weights
print(mean, (eigenvalues**2)@weights-mean**2)
```

**Answer.** Both means equal two. The symmetric combination has singlet weight two thirds and quintet weight one third, giving variance eight. The other has unit triplet weight and zero variance. State labels based on the mean alone would miss this distinction.

### 15 · Which native roots depend on CO–OV pairing?

[Open Chapter 15](chapters/15-openqp-mrsf.md). Remove only the CO–OV couplings. Compare to the same native LiH singlet amplitudes.

```python
base,W,keep,P = mixed(data,cx,1)
w,X = unpack(d)
u = min(t for h,t in data[-1])
co = np.array([data[-1][j][0]<u and data[-1][j][1]<=u+1 for j in keep])
ov = np.array([data[-1][j][0]>=u and data[-1][j][1]>u+1 for j in keep])
cross = np.outer(co,ov) | np.outer(ov,co)
for M in (base+W,base+np.where(cross,0,W)):
    print(np.linalg.norm(M@X[keep]-X[keep]*w,axis=0))
```

**Answer.** The change in the residual vector is exactly the negative omitted block applied to each eigenvector. Small errors on some roots can mean those roots barely sample the deleted couplings. The explicit seven-channel test covers the entire compact space.

### 16 · Does symmetry catch a wrong basis transformation?

[Open Chapter 16](chapters/16-nc-cv-mrsf.md). The final matrix called `broken` updates QQ while leaving PQ unchanged.

```python
print(np.linalg.norm(broken-broken.T))
print(np.max(abs(np.linalg.eigvalsh(broken)-omega)))
```

**Answer.** The matrix is symmetric to roundoff yet its spectrum changes. The reference run differs by about 0.062 Eh. The correction and its parent must use the same basis on both indices. This tests the molecular control, independently of a production nc-CV-MRSF spectrum.

### 17 · Which step looks best by accident?

[Open Chapter 17](chapters/17-mrsf-gradients.md). Inspect the deviation of the analytic S₁ component from each central difference and the extrapolations.

```python
print(np.c_[steps,fd[:,1]-analytic[1]])
print(richardson[:,1]-analytic[1])
```

**Answer.** At 0.01 bohr the S₁ central difference nearly coincides with the analytic value. The extrapolated sequence instead indicates an offset of about 0.000019 Eh per bohr. A single successful displacement can hide cancellation.

### 18 · Is the smallest gap also stationary along the seam?

[Open Chapter 18](chapters/18-state-tracking.md). Remove the component of the mean gradient along the gap gradient at the final structure.

```python
g0,g1 = path[-1][2]['grad'][1:3].reshape(2,-1)
b = g1-g0
b /= np.linalg.norm(b)
mean = (g1+g0)/2
print(np.linalg.norm(mean-b*(b@mean)))
```

**Answer.** The descent procedure only targets the energy difference. The quantity above removes one direction. A second independent coupling direction and a well-defined treatment of the degenerate subspace are needed to evaluate stationarity along the seam. The water vector belongs to another molecule and cannot provide that missing direction.

### 19 · Which changes alter spacings and which shift every line?

[Open Chapter 19](chapters/19-soc-xas.md). Remove the two-electron SOC contribution. Separately, switch the zero of the HCN core response.

```python
unshielded = np.linalg.eigvalsh(np.diag(diagonal)+one)
print(np.ptp(unshielded[1:4]),np.ptp(z[1:4]))
print(np.max(abs(np.diff(internal)-np.diff(separate))))
```

**Answer.** Removing an interaction changes the matrix and generally changes its splittings. Subtracting one constant from the same list of core energies leaves all spacings invariant. Orbital relaxation can change the spacings as well as the absolute positions.

## Papers and software

- [Becke, 1988](https://doi.org/10.1103/PhysRevA.38.3098) derives the exchange correction used in B88.
- [Lee, Yang and Parr, 1988](https://doi.org/10.1103/PhysRevB.37.785) gives the underlying correlation functional. The [Molpro functional equations](https://www.molpro.com/manual/doku.php?id=density_functional_descriptions) are useful for following the gradient representation.
- [Perdew and Wang, 1992](https://doi.org/10.1103/PhysRevB.45.13244) describes uniform-gas correlation. [Perdew, Burke and Ernzerhof, 1996](https://doi.org/10.1103/PhysRevLett.77.3865) develops PBE.
- [Stephens and coauthors, 1994](https://doi.org/10.1021/j100096a001) is the reference returned for Libxc ID 402.
- [PySCF DFT guide](https://pyscf.org/user/dft.html) covers functional strings and integration. The [Libxc manual](https://libxc.gitlab.io/manual/) and [catalogue](https://libxc.gitlab.io/functionals/) describe the native interface and IDs.
