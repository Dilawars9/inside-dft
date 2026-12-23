# Investigations beyond the worked examples

[Learning guide](../LEARNING.md) · [Reference values](../benchmarks/README.md)

## Which error are you measuring?

Start from [M03](../chapters/01-mathematical-foundations/M03-vector-spaces-and-bases.md). Hold the target orbital fixed and vary the receiving basis. Record its retained squared norm, the Gram condition number and the direct three-dimensional residual. Then hold both bases fixed and increase only the quadrature level. Separate projection loss from integration error by plotting the direct residual minus the analytic residual.

## How much symmetry survives a basis change?

In [M05](../chapters/01-mathematical-foundations/M05-eigenvalues-and-eigenvectors.md) substitute a larger basis. Identify every function odd under reflection through the molecular plane, including higher angular momenta. Check the odd–even coupling before diagonalizing. Compare degeneracies at fixed geometry and then perturb a single atom. Report the perturbation and the SCF tolerance separately.

## Does orbital rotation change a meta-GGA ingredient?

Combine [M04](../chapters/01-mathematical-foundations/M04-matrices-and-operators.md) with [r²SCAN](../chapters/04-r2scan.md). On one fixed grid compare density and positive kinetic energy density before and after an occupied rotation. Use a mixing with a virtual orbital as a control. Report both the maximum pointwise change and a quadrature-weighted difference.
