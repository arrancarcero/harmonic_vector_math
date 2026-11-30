# Visualizing Prime Equidistribution in (ℤ/24ℤ)×

**An Empirical Geometry of the Eight Coprime Residue Classes**
Paulo Velazquez · [@Sky_Cero](https://x.com/Sky_Cero)

> Scope note: this is a visualization and expository account of **established**
> results — the prime number theorem for arithmetic progressions, and known
> biases in consecutive primes. No new theorem is claimed, and nothing here
> proves or provides evidence for the Riemann Hypothesis. See §III.

## Abstract

This note presents a geometric visualization of how primes p > 3 distribute
across the reduced residue system modulo 24. It renders proven and conjectured
structure from analytic number theory as an 8-phase toroidal diagram. The aim
is a clear visual language, not a derivation.

## I. The eight gates

Every prime p > 3 is coprime to 24, so it occupies one of the φ(24) = 8 reduced
residue classes:

```
{1, 5, 7, 11, 13, 17, 19, 23}
```

These are the "open gates." The non-coprime classes are closed to primes > 3 by
the elementary sieve. A notable feature of this modulus: **a² ≡ 1 (mod 24) for
every unit a**, and 24 is the largest modulus for which this holds. Hence
(ℤ/24ℤ)× is elementary abelian of order 8 — isomorphic to **(ℤ/2)³** — and every
element is its own inverse.

> Correction from an earlier draft: the symmetry group is (ℤ/2)³ of order 8, not
> the Klein four-group V₄ (order 4).

## II. Equidistribution — what the data shows

As x grows, the density of primes in each of the eight classes converges to
1/φ(24) = 0.125. This is the **Prime Number Theorem for arithmetic progressions**
(Dirichlet 1837; effective form, de la Vallée Poussin 1896). It holds
**unconditionally** — independently of the Riemann Hypothesis. The diagrams
visualize this known equidistribution; they do not assume or establish it.

## III. Relationship to the Riemann Hypothesis (scoped honestly)

The Generalized Riemann Hypothesis for Dirichlet L-functions concerns not
*whether* the densities converge — that is settled — but the *size of the error
term*, conjecturally O(x^{1/2+ε}).

The observed variance decrease is **consistent with** such a bound but cannot,
from finite data, distinguish an exponent of 1/2 from a slightly larger one —
and that distinction is the entire content of GRH. These plots are therefore an
illustration compatible with GRH, **not evidence for it and not a proof**.

## IV. Transition structure

Beyond static density, a prime's residue is correlated with the next prime's
residue. Two established phenomena appear:

- **Gap dominance.** Gaps of 6 ("sexy primes") dominate over large ranges; 6 is
  the empirical "jumping champion." Consistent with the Hardy–Littlewood
  k-tuple conjecture's predicted tuple densities.
- **Transition bias.** Consecutive primes avoid repeating residues more than a
  uniform model predicts — the **Lemke Oliver–Soundararajan bias** (2016),
  derived heuristically from the Hardy–Littlewood conjecture.

## V. Geometric synthesis

Arranging the 24 residues on a dial and reading the prime sequence as hops
between the eight open gates gives a discrete dynamical picture on a torus, with
the (ℤ/2)³ self-inverse symmetry governing the gates. This is a representation
of the results above, offered as a visualization rather than a derivation.

## Conclusion

Primes modulo 24 are not uniformly random but constrained by proven
equidistribution and known consecutive-prime biases. This note contributes a
geometric visualization of those facts. It does not resolve, nor supply evidence
for, the Riemann Hypothesis, whose content lies in error-term bounds beyond the
reach of finite empirical plots.

## References

- P. G. L. Dirichlet (1837), theorem on primes in arithmetic progressions.
- C.-J. de la Vallée Poussin (1896), effective PNT for arithmetic progressions.
- G. H. Hardy & J. E. Littlewood (1923), "Partitio Numerorum III" (k-tuple conjecture).
- R. J. Lemke Oliver & K. Soundararajan (2016), "Unexpected biases in the
  distribution of consecutive primes," *PNAS*.
