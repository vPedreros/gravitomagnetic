# nDGP brane equations: from the Israel junction conditions to Koyama & Silva (2007)

This folder computes the effective 4D field equations on the brane of the normal-branch DGP
(nDGP) braneworld, at Post-Friedmann order: $c^{-2}$ for the scalar sector and $c^{-3}$ for the
gravitomagnetic (frame-dragging) sector. The scalar sector is checked against the quasi-static
equations of Koyama & Silva (2007); the $c^{-3}$ sector is the new part.

> **Status (11 Dec 2026).** `ndgp.nb` has been run, and its exported results contain the correct
> brane-bending terms. `ndgp_ks.nb` builds on it and has **not been run yet**. Every expected
> output quoted below was derived independently with `ndgp_pf_sympy.py`, so each check cell in
> `ndgp_ks.nb` should return `0` (or `{}`).

---

## 1. Files

| File | What it is | Status |
|---|---|---|
| `ndgp.nb` | xAct/xCoba. Gaussian-normal (GN) bulk, brane bent at $y=\epsilon_\phi\,\varphi(x)$. Builds the normal, projectors, $K_{\mu\nu}$, induced metric, $G_{\mu\nu}$ and the Israel tensor. | Runs. Its brane equations are correct. |
| `ndgp_ks.nb` | **Recommended.** The computational cells of `ndgp.nb` unchanged, plus the Gauss constraint, the Post-Friedmann reduction, the Koyama–Silva checks and the $0i$ equation at $c^{-3}$. | Not yet run. |
| `ndgp_pf_sympy.py` | Independent sympy derivation of the same equations (Sections 3–6 of this README), with every check from `ndgp_ks.nb`. Run `python3 ndgp_pf_sympy.py`; it takes about 70 s. | Runs; every check passes. |
| `ndgp_pf.nb` | The same physics in plain Mathematica (no xAct), written in $t$ with $\lambda=1/c$ as the only expansion parameter. Includes a straight-brane cross-check. | Not yet run. |
| `ndgp_pf_xact.nb` | An earlier xAct attempt at the Post-Friedmann version. | **Does not run.** Superseded by `ndgp_ks.nb`. |
| `ndgp_nongnc.nb` | Straight brane at $y=0$ with $g_{\mu y}=\epsilon_\phi r_c\partial_\mu\varphi$. | See Section 7: the construction is not a true coordinate change. |
| `new_ndgp.nb` | An older copy of `ndgp_nongnc.nb` without the $0i$ quasi-static filter. It writes to the **same** `ndgp_nongnc_*` export files. | Avoid; re-running it overwrites the `nongnc` exports. |
| `*_for_tex*.txt`, `*_export.tex`, `xact_israel_audit*.txt` | Exports of the notebooks above. `ndgp_bg_substituted_for_tex.txt` comes from `ndgp.nb`. | |
| `ndgp_nongnc_general_to_qsa.tex/.pdf` | Write-up of the `nongnc` results. | Its "gauge transformation" statement needs correcting (Section 7). |

---

## 2. Conventions

- Signature $(-,+,+,+,+)$. Bulk coordinates $X^A=(x^0,x^1,x^2,x^3,y)$.
- Index ranges: $A,B,\dots\in\{0,\dots,4\}$; $\mu,\nu,\dots\in\{0,\dots,3\}$; $i,j,k\in\{1,2,3\}$.
- `ndgp.nb` uses $x^0=ct$. `ndgp_pf.nb` and the converted results in `ndgp_ks.nb` use cosmic time $t$, so every factor of $1/c$ is explicit.
- $\nabla^2=\delta^{ij}\partial_i\partial_j$ is the **comoving** Laplacian. A dot means $d/dt$, and $H=\dot a/a$.
- $\mathbb{Z}_2$ symmetry about the brane. All brane quantities are evaluated on the $y\to0^+$ side, and the unit normal points to **increasing** $y$.
- Branch sign $\sigma$: $\sigma=-1$ is the **normal branch (nDGP)**, $\sigma=+1$ the self-accelerating branch. In the code $\sigma$ stays a symbol, and only $\sigma^2=1$ is used.
- Crossover scale: $r_c = M_4^2/(2M_5^3)$.

---

## 3. Bulk metric and background

### 3.1 Perturbed bulk metric (Gaussian-normal gauge, as in `ndgp.nb`)

$$
ds_5^2 = -N^2(x^0,y)\Big[1+2\epsilon_g\frac{\Phi}{c^2}\Big](dx^0)^2
+ 2\epsilon_g\,\frac{A^2(x^0,y)\,B_i}{c^3}\,dx^0dx^i
+ A^2(x^0,y)\Big[1-2\epsilon_g\frac{\Psi}{c^2}\Big]\delta_{ij}\,dx^idx^j
+ dy^2 .
$$

- GN gauge means $g_{yy}=1$ and $g_{\mu y}=0$.
- The metric perturbations $\Phi,\Psi,B_i$ are functions of all five coordinates $(x^\mu,y)$.
- $\epsilon_g$ and $\epsilon_\phi$ are bookkeeping parameters only; they are set to 1 at the end.
- $B_i$ is the gravitomagnetic vector potential. It carries $1/c^3$, following the Post-Friedmann scalings of Milillo et al. (2015).

### 3.2 Background: Deffayet's flat-bulk solution

$$
N(t,y)=1+\sigma\,\frac{|y|}{c}\,\frac{\ddot a}{\dot a},\qquad
A(t,y)=a(t)\Big[1+\sigma\,\frac{|y|}{c}\,H\Big].
$$

This solution is exact: the bulk is 5D Minkowski space for any $a(t)$. On the brane we use cosmic time, $N(t,0)=1$.

The derivatives needed on the brane are:
- $A_{,y}=\sigma a H/c$
- $N_{,y}=\sigma(H+\dot H/H)/c$
- $\partial_y^2A=\partial_y^2N=0$

All mixed derivatives follow from the formulas above. `ndgp_ks.nb` generates **every** derivative from them, rather than looking them up in a fixed list.

### 3.3 Background check

The background $00$ junction condition (Section 4.3) gives

$$
H^2-\sigma\,\frac{cH}{r_c}=\frac{8\pi G}{3}\rho
\quad\Rightarrow\quad \text{nDGP } (\sigma=-1):\; H^2+\frac{cH}{r_c}=\frac{8\pi G}{3}\rho .
$$

This fixes the sign conventions for the normal vector and the junction condition. The background $ij$ equation is its time derivative, consistent with $\dot\rho=-3H\rho$.

---

## 4. Brane geometry

### 4.1 Embedding: the brane-bending mode

In GN coordinates the brane sits at

$$
y=\epsilon_\phi\,\varphi(x^\mu)\qquad(\texttt{ndgp.nb};\ \varphi \text{ is a length}).
$$

Every $y$-dependent function ($N$, $A$, $\Phi$, $\Psi$, $B_i$) is **evaluated at the bent position** $y=\epsilon_\phi\varphi$ and Taylor-expanded. `OnBrane` does this with `yy[] -> epsphi vf`.

This is how terms such as $\varphi\,\partial_yN$ and $\varphi\,\partial_yA$ enter the induced metric. They are what produce the $H r_c$ terms in $\beta(t)$ below.

Normalisations of the bending field:

$$
\varphi_{\texttt{ndgp.nb}} = r_c\,\phi = \frac{r_c}{c^2}\,\varphi_{\rm KS},
\qquad \phi\ \text{dimensionless (brane displacement}/r_c\text{)}.
$$

$\varphi_{\rm KS}$ (called `vphi` in the code) is Koyama & Silva's $\varphi$ with $c$ restored. It has units of velocity².

### 4.2 Normal, tangents, induced metric, extrinsic curvature

$$
m_A=\partial_A\big(y-\epsilon_\phi\varphi\big)=(-\epsilon_\phi\partial_\mu\varphi,\,1),\qquad
n_A=\frac{m_A}{\sqrt{g^{BC}m_Bm_C}} ,
$$

$$
e^A{}_\mu=\delta^A{}_\mu+\delta^A{}_y\,\epsilon_\phi\partial_\mu\varphi,\qquad
\gamma_{\mu\nu}=e^A{}_\mu e^B{}_\nu\,g_{AB}\big|_{\rm brane},
$$

$$
K_{\mu\nu}=e^A{}_\mu e^B{}_\nu\,\nabla_A n_B\big|_{\rm brane},\qquad
K=\gamma^{\mu\nu}K_{\mu\nu}.
$$

`ndgp.nb` builds the bulk tensor $\tilde K_{AB}=P_A{}^CP_B{}^D\nabla_Cn_D$, with $P_A{}^B=\delta_A{}^B-n_An^B$, and then contracts it with $e^A{}_\mu$. Built-in checks: $n_An^A=1$, $\tilde K_{AB}$ is symmetric, and $\tilde K_{AB}n^B=0$.

Background values, in $t$-components:
- $K_{00}=-\sigma c\,\ddot a/\dot a$
- $K_{ij}=\sigma\,a\dot a\,\delta_{ij}/c$

### 4.3 Field equations on the brane

**Israel junction condition** ($\mathbb{Z}_2$, one-sided $K$):

$$
\mathcal I_{\mu\nu}\equiv G_{\mu\nu}[\gamma]-\frac{1}{r_c}\big(K_{\mu\nu}-\gamma_{\mu\nu}K\big)=\frac{8\pi G}{c^4}\,T_{\mu\nu}.
$$

**Gauss constraint.** This is the $yy$ component of the vacuum bulk equations, evaluated on the brane. It is the equation that closes the system:

$$
G^{(5)}_{yy}\big|_{\rm brane}=-\tfrac12\big(R^{(4)}-K^2+K_{\mu\nu}K^{\mu\nu}\big)=0 .
$$

In the code, $R^{(4)}=-\gamma^{\mu\nu}G_{\mu\nu}$. The Codazzi equation ($G^{(5)}_{\mu y}=0$) needs no separate treatment: it is equivalent to $\nabla^\mu T_{\mu\nu}=0$.

---

## 5. Approximation scheme

### 5.1 Bookkeeping truncation (`Trunc` in `ndgp.nb`)

`Trunc` keeps terms up to $\mathcal O(\epsilon_g)$ and $\mathcal O(\epsilon_\phi^2)$, and drops every $\epsilon_g\epsilon_\phi$ cross term. This matches the Post-Friedmann counting below.

### 5.2 Post-Friedmann counting (applied in `ndgp_ks.nb`, Section 6)

Expand in $\lambda=1/c$ with the following scalings:

| Quantity | Scaling |
|---|---|
| $\Phi,\Psi$ | $c^{-2}$, from the metric |
| $B_i$ | $c^{-3}$, from the metric |
| time derivatives | $\partial_0 = c^{-1}\partial_t$ |
| $r_c$ | $c\,R_c$, with $R_c\equiv r_c/c$ **held fixed** |
| $\phi$ | $\varphi_{\rm KS}/c^2$ |

Holding $r_c/c$ fixed is the physical choice: nDGP is only observationally relevant when $r_cH_0/c=\mathcal O(1)$. If $r_c$ were kept fixed instead, the model would simply reduce to GR as $c\to\infty$.

Consequences:

- The Galileon terms $r_c^2(\partial\partial\phi)^2$ are $\mathcal O(c^{-2})$, the **same order as** $\nabla^2\Psi/c^2$. Quadratic brane bending is therefore *not* a $c^{-4}$ effect.
- Mixed terms ($\Phi\phi$) and quadratic metric terms ($\Phi^2$) are $\mathcal O(c^{-4})$ and drop out. This is consistent with `Trunc`.
- **Leading orders kept** ($x^0$ components):
  - $\mathcal I_{00}$, $\mathcal I_{ij}$ and the Gauss constraint at $c^{-2}$;
  - $\mathcal I_{0i}$ at $c^{-3}$.
  - `LO[...]` also checks that all lower orders vanish.
- Normal derivatives $\partial_y\Phi$, $\partial_y\Psi$, $\partial_yB_i$ appear only through $K/r_c$. They are suppressed by $c/(k r_c)$ and drop out. The results therefore hold on scales well inside the crossover scale, $k\gg a/r_c$ (Koyama & Silva's regime), and **no bulk solution is needed** there.
- For dust, $T_{00}=\rho c^4(1+\dots)$ and $T_{ij}=\mathcal O(c^{-4})$ relative to it. The right-hand sides are $8\pi G\,\delta\rho$ ($00$), $0$ ($ij$) and $-8\pi G\rho\,a\,v_i$ ($0i$, coefficient of $c^{-3}$), with $v_i=a\,dx^i/dt$. Check the normalisation of $T_{0i}$ before using it quantitatively.

---

## 6. Results (sympy-verified; reproduced by the checks in `ndgp_ks.nb`)

Notation:
- $\phi\equiv\varphi_{\rm KS}$, with $c$ restored.
- $\Phi,\Psi$ are the GN bulk potentials evaluated **on the brane**.
- $Q\equiv(\nabla^2\phi)^2-(\partial_i\partial_j\phi)^2$.
- $E_{ij}\equiv\delta_{ij}Q/2-\nabla^2\phi\,\partial_i\partial_j\phi+\partial_i\partial_k\phi\,\partial_k\partial_j\phi$, which satisfies $\partial_iE_{ij}=0$.

### 6.1 Scalar sector at $c^{-2}$

**$00$:**

$$
\frac{2}{a^2}\nabla^2\Psi+\frac{1-2\sigma R_cH}{a^2}\nabla^2\phi+\frac{R_c^2}{2a^4}Q = 8\pi G\,\delta\rho .
$$

**$ij$:**

$$
(\delta_{ij}\nabla^2-\partial_i\partial_j)X-\frac{R_c^2}{a^2}E_{ij}=0,\qquad
X\equiv\Phi-\Psi-\alpha\phi,\qquad \alpha\equiv1-\sigma R_c\Big(2H+\frac{\dot H}{H}\Big).
$$

**Gauss:**

$$
\nabla^2\big(2\Psi-\Phi\big)=0 .
$$

This is the 5D linearised-gravity relation $\Phi=2\Psi$ in the bulk.

**Induced (physical) potentials.** These are read off $\gamma_{00}=-(1+2\Phi_{\rm ind}/c^2)$ and $\gamma_{ij}=a^2(1-2\Psi_{\rm ind}/c^2)\delta_{ij}+R_c^2\partial_i\phi\,\partial_j\phi/c^2$:

$$
\Phi_{\rm ind}=\Phi+\sigma R_c\Big(H+\frac{\dot H}{H}\Big)\phi,\qquad
\Psi_{\rm ind}=\Psi-\sigma R_cH\phi .
$$

In induced variables, the $00$ equation reads $2\nabla^2\Psi_{\rm ind}+\nabla^2\phi+R_c^2Q/(2a^2)=8\pi Ga^2\delta\rho$, and $X=\Phi_{\rm ind}-\Psi_{\rm ind}-\phi$.

### 6.2 Closure: Koyama & Silva

Take $(\mathcal I_{00}) - a^{-2}\sum_i(\mathcal I_{ii}) - (\text{Gauss})$. This gives

$$
3\beta\,\nabla^2\phi+\frac{R_c^2}{a^2}\Big[(\nabla^2\phi)^2-(\partial_i\partial_j\phi)^2\Big]=8\pi Ga^2\,\delta\rho,
\qquad \beta\equiv1-2\sigma R_cH\Big(1+\frac{\dot H}{3H^2}\Big),
$$

and, combined with the equations above,

$$
\nabla^2\Phi_{\rm ind}=4\pi Ga^2\delta\rho+\tfrac12\nabla^2\phi .
$$

**Linear level:** $\Psi=\alpha\phi$, $\Phi=2\alpha\phi$, and $\Phi_{\rm ind}=\tfrac{1+3\beta}{2}\phi$. Hence

$$
\nabla^2\Phi_{\rm ind}=4\pi Ga^2\delta\rho\left(1+\frac{1}{3\beta}\right).
$$

These are the Koyama & Silva (2007) equations; set $c=1$ and $R_c\to r_c$ to compare directly. For the normal branch, $\beta=1+2Hr_c(1+\dot H/3H^2)>0$.

### 6.3 Gravitomagnetic sector at $c^{-3}$ (new)

With $u\equiv\dot\phi-H\phi$:

$$
\tfrac12\big(\partial_i\partial_kB_k-\nabla^2B_i\big)
+\partial_i\Big[2(\dot\Psi+H\Phi)+(1-2\sigma R_cH)\,u\Big]
+\frac{R_c^2}{a^2}\Big(\partial_iu\,\nabla^2\phi-\partial_ju\,\partial_i\partial_j\phi\Big)
= -8\pi G\rho\,a\,v_i .
$$

- In induced variables, the gradient term becomes $\partial_i[2(\dot\Psi_{\rm ind}+H\Phi_{\rm ind})+u]$.
- No $\partial_yB_i$ survives: leakage of $B$ into the bulk is $\mathcal O(c^{-4})$.
- **The quadratic brane-bending term has a non-zero curl.** Taking the curl removes all the gradients and leaves

$$
-\tfrac12\nabla^2(\nabla\times\mathbf B)
+\frac{R_c^2}{a^2}\,\nabla\times\Big(\nabla u\,\nabla^2\phi-(\nabla u\cdot\nabla)\nabla\phi\Big)
=-8\pi G\,a\,\nabla\times(\rho\mathbf v).
$$

  So nDGP adds a Galileon vortical source to the frame-dragging potential at the same Post-Friedmann order as GR's.

**Caveat:** the induced shift is $\gamma_{0i}=a^2B_i/c^3+R_c^2\dot\phi\,\partial_i\phi/c^3$, with no extra powers of $c$. The vector potential measured on the brane in 4D Poisson gauge therefore needs a further 4D transformation that accounts for the second term.

---

## 7. Lessons from the earlier notebooks

1. **`ndgp_nongnc.nb` / `new_ndgp.nb`.** These put the brane at $y=0$ by adding $g_{\mu y}=\epsilon_\phi r_c\partial_\mu\varphi$ and $g_{\mu\nu}\ni r_c^2\partial_\mu\varphi\partial_\nu\varphi$, but leave $N(x^0,y)$ and $A(x^0,y)$ **unshifted**.
   - A true coordinate change $y_{\rm GN}=y+r_c\phi$ would also replace $N\to N(x^0,y+r_c\phi)$ (and the same for $A$, $\Phi$, $\Psi$, $B$).
   - Without that shift, the $\mathcal O(\epsilon_\phi)$ bulk metric is not flat. A sympy check found $R_{11}\ni 2\sigma r_c(\dot a/a)\,\partial_x^2\phi$.
   - The Israel equations from these notebooks are still right when $\Phi,\Psi$ are read as the *induced* potentials. But the bulk meaning of $\Phi,\Psi$ changes and the Gauss constraint differs, so $\beta(t)$ cannot be recovered from those notebooks.
   - `ndgp_pf.nb` (Section 7) builds the true straight-brane metric and checks that it gives the same $\gamma_{\mu\nu}$ and $K_{\mu\nu}$.
2. **Normalisations.** $\varphi$ is a length in `ndgp.nb` and dimensionless in `ndgp_nongnc.nb`; they are related by $\varphi_{\rm ndgp}=r_c\,\phi$. The old outputs are not directly comparable unless you convert.
3. **The old `QuasiStatic` filter** was not needed and did not do what its comment said (it kept terms in $\Phi$ and $\Psi$ without derivatives). Post-Friedmann counting performs the quasi-static reduction automatically.
4. **Kernel hygiene.** Start every xAct notebook from a fresh kernel (Evaluation > Quit Kernel). `ClearAll["Global`*"]` does not remove xAct definitions, and re-running `DefManifold`/`DefChart` produces the "not a valid index" messages saved in `ndgp.nb`.

---

## 8. How to run `ndgp_ks.nb`

1. Quit the kernel, open `ndgp_ks.nb`, and evaluate the whole notebook. Sections 1–3 are as slow as `ndgp.nb`.
2. Check the outputs:

   | Check | Expected |
   |---|---|
   | `normalCheck` | `1` |
   | symmetry checks | all zeros |
   | leftover / `yDerivs` checks | `{}` |
   | lower-order checks in `LO` | `{0}` |
   | background checks | $\{3H^2-3\sigma H/R_c,\ a^2[-(2\dot H+3H^2)+\sigma(3H+\dot H/H)/R_c],\ 0\}$ |
   | every Koyama–Silva / $0i$ check | `0` |

3. Results are exported to `ndgp_ks_results.txt`.

If a check fails, the most likely culprit is the pattern rules in Section 6 (`pfRules`). They assume the derivative forms that `ndgp.nb` produces, e.g. `Derivative[k0,ky][AA][u0[],0]`.

---

## 9. References

- C. Deffayet, *Cosmology on a brane in Minkowski bulk*, Phys. Lett. B 502 (2001) 199 — [hep-th/0010186](https://arxiv.org/abs/hep-th/0010186).
- K. Koyama & R. Maartens, *Structure formation in the DGP cosmological model*, JCAP 0601 (2006) 016 — [astro-ph/0511634](https://arxiv.org/abs/astro-ph/0511634).
- K. Koyama & F. P. Silva, *Non-linear interactions in a cosmological background in the DGP braneworld*, Phys. Rev. D 75 (2007) 084040 — [hep-th/0702169](https://arxiv.org/abs/hep-th/0702169).
- I. Milillo, D. Bertacca, M. Bruni & A. Maselli, *Missing link: a nonlinear post-Friedmann framework for small and large scales*, Phys. Rev. D 92 (2015) 023519 — [arXiv:1502.02985](https://arxiv.org/abs/1502.02985).
