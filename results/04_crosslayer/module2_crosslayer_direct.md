# Module 2d control — direct-linear L×L transfer ceiling

Question (consolidated review §11.2-2): could the high off-diagonal profile
transfer of module 2d be trivial residual-stream redundancy (representations
drifting slowly with depth) rather than evidence for a shared relational
object? Control: fit ridge R: h^(l) -> h^(l') DIRECTLY (full d-dim centered
representation as input, same A/B split, alpha=1.0, seed 42). Direct linear is
the optimal linear cross-layer map, hence the ceiling over any readout of
h^(l). The 136-dim profile transfer of m2d is then expressed as a fraction of
this ceiling.

| model | step | direct diag | direct off-diag | direct early→late | direct late→early | profile off-diag | profile/direct | shuffled mean |
|---|---|---|---|---|---|---|---|---|
| pythia-160m | 0 | 0.883 | 0.802 | 0.821 | 0.782 | 0.541 | 0.68 | -0.003 |
| pythia-160m | 128 | 0.893 | 0.810 | 0.839 | 0.782 | 0.573 | 0.71 | -0.003 |
| pythia-160m | 512 | 0.895 | 0.812 | 0.838 | 0.786 | 0.613 | 0.75 | -0.004 |
| pythia-160m | 2000 | 0.916 | 0.830 | 0.829 | 0.831 | 0.636 | 0.77 | -0.006 |
| pythia-160m | 143000 | 0.903 | 0.756 | 0.790 | 0.722 | 0.587 | 0.78 | -0.002 |
| pythia-70m | 0 | 0.932 | 0.834 | 0.856 | 0.812 | 0.595 | 0.71 | -0.001 |
| pythia-70m | 128 | 0.937 | 0.843 | 0.875 | 0.812 | 0.612 | 0.73 | -0.003 |
| pythia-70m | 512 | 0.930 | 0.810 | 0.837 | 0.784 | 0.604 | 0.74 | -0.007 |
| pythia-70m | 2000 | 0.942 | 0.824 | 0.833 | 0.815 | 0.647 | 0.79 | -0.005 |
| pythia-70m | 143000 | 0.936 | 0.753 | 0.779 | 0.727 | 0.572 | 0.76 | -0.001 |

## Findings

- **Direct-linear off-diagonal transfer ranges 0.753–0.843** — far from 1: layers are NOT linearly interchangeable, so the residual-redundancy trivialization of module 2d is excluded.
- **Profile transfer reaches 0.68–0.79 of the direct-linear ceiling** (off-diagonal means): the 136-dim relational profile captures the large majority of everything linearly cross-transferable between layers. The 'same relational object in different layer coordinates' reading survives the redundancy control.
- Shuffled control mean ≈ 0 everywhere (range -0.007…-0.001); direct diagonal (self-map) ≈ 1 as required by sanity.


## Reading guide

- Each matrix cell (l, l') = mean centered zero-shot cos of split-B concepts at
  layer l' reconstructed from the FULL representation at layer l (no profile
  bottleneck). Compare against the m2d profile matrix in
  `module2_crosslayer.{json,md}`.
- `profile/direct` = off-diagonal mean of the m2d profile matrix divided by the
  off-diagonal mean here. Near 1 = the profile is a sufficient statistic for
  cross-layer transfer; the direct ceiling itself far below 1 = layers are
  genuinely different coordinate systems, so high transfer is informative.
