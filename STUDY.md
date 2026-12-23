# Study guide · Reading a functional as code

[Course home](README.md) · [Density to PBE](chapters/01-density-to-pbe.md) · [B3LYP and Libxc](chapters/02-b3lyp-and-libxc.md)

For each exercise, write down a prediction before evaluating the cell. Use the stated section of the notebook to create the variables, then run the short experiment in a new cell. The answers below use the reference geometries.

## A map of the calculation

| Symbol | Meaning | Array in lesson 1 | Shape |
|---|---|---|---|
| $A_{g\mu}$ | Atomic orbital μ sampled at grid point g | `A` | points × AOs |
| $C_{\mu i}$ | Coefficient of AO μ in orbital i | `C` | AOs × MOs |
| $f_i$ | Occupation of orbital i | `occ` | MOs |
| $D_{\mu\nu}$ | Spin-summed AO density matrix | `D` | AOs × AOs |
| $n_g$ | Number density | `n` | points |
| $\nabla n_g$ | Spatial derivatives of the density | `grad` | 3 × points |
| $\sigma_g$ | Squared density gradient | `sigma` | points |
| $w_g$ | Volume weight of one quadrature point | `w` | points |
| $\epsilon_g$ | Semilocal energy per electron | `eps` | points |
| $e_n,e_\sigma$ | Partials of the energy per volume | `vn, vs` | points each |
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

The correct density is about 0.248376 electrons per bohr³. For real contributions $t_\mu$, expanding the occupied MO square gives

```math
2\left(\sum_\mu t_\mu\right)^2
=2\sum_\mu t_\mu^2+4\sum_{\mu<\nu}t_\mu t_\nu .
```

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

The ratio is 0.75. For Dirac exchange, $e_x=-C_x n^{4/3}$ and $v_x=(4/3)\epsilon_x$. The energy integral could pass while the SCF potential fails. Section 15 extends this idea to a GGA matrix element, including its gradient contribution.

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

**Lesson 2, sections 8–10.** The weighted HF energy is $-0.05\,\mathrm{Tr}(DK)$ for B3LYP. Why does the matrix contain $-0.10K$?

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

## Where to go next

- **Spin-polarized DFT** · Start from lesson 2, section 11. Derive the three gradient invariants for separate alpha and beta densities.
- **Meta-GGAs** · Start from lesson 1, section 4. Derive how the orbital kinetic energy density changes under a variation of the AO density matrix.
- **Linear response** · Start from lesson 2, section 5. Compare the derivative of the assembled potential matrix with a finite perturbation of the density matrix. Include the variation of the gradient itself.

These are extensions for independent study. The two current lessons cover ground-state RKS, with a spin-resolved point example.

## Papers and software

- [Becke, 1988](https://doi.org/10.1103/PhysRevA.38.3098) derives the exchange correction used in B88.
- [Lee, Yang and Parr, 1988](https://doi.org/10.1103/PhysRevB.37.785) gives the underlying correlation functional. The [Molpro functional equations](https://www.molpro.com/manual/doku.php?id=density_functional_descriptions) are useful for following the gradient representation.
- [Perdew and Wang, 1992](https://doi.org/10.1103/PhysRevB.45.13244) describes uniform-gas correlation. [Perdew, Burke and Ernzerhof, 1996](https://doi.org/10.1103/PhysRevLett.77.3865) develops PBE.
- [Stephens and coauthors, 1994](https://doi.org/10.1021/j100096a001) is the reference returned for Libxc ID 402.
- [PySCF DFT guide](https://pyscf.org/user/dft.html) covers functional strings and integration. The [Libxc manual](https://libxc.gitlab.io/manual/) and [catalogue](https://libxc.gitlab.io/functionals/) describe the native interface and IDs.
