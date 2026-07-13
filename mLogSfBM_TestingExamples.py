"""
===========================================================
File        : mLogSfBM_TestingExamples.py
Project     : mLogSfBM_Model
Authors     : Othmane Zarhali, Jean-François Muzy
Description :
    Runnable usage examples for mLogSfBM_Class.py, the OOP wrapper for
    the multivariate Log-SfBM (co-Hurst) simulation framework.

    Unlike mLogSfBM_UnitTesting.py, this file makes NO assertions.  It
    runs each method against realistic parameters, prints the actual
    output (path lengths, moments, covariance values, ...), and saves
    diagnostic figures to ./figures_mlogsfbm/, so you can read it top
    to bottom to understand what each part of the class does and what
    it returns.

    Examples marked ``[ORIGINAL]`` reproduce the concrete calls that
    appeared commented-out in the original source script
    (``Generates_Pair_of_logSfbm`` and ``test_cov``); they are
    faithfully re-stated using the OOP API with the original parameter
    values quoted explicitly for reference.

    All plots are saved to ./figures_mlogsfbm/<name>.png instead of
    being shown on-screen (matplotlib is set to the non-interactive
    "Agg" backend).

Contents
--------
    1.  Construction
            Bivariate (M=2) and trivariate (M=3) model construction,
            repr string.

    2.  Theoretical covariance helpers
            covariance_diagonal, covariance_cross,
            covariance_omega_cohurst_lag, _cohurst_kernel --
            printed values at a set of representative lags.

    3.  empirical_correlation  (static utility)
            Auto- and cross-correlation of two synthetic random walks.
            Figure: empirical_correlation.png

    4.  _build_cholesky_cov
            Shape, symmetry, and diagonal inspection of the covariance
            matrix assembled for the Cholesky backend.

    5.  simulate_paths("non qv")  --  raw omega paths
            Bivariate Cholesky draw; path statistics printed.
            Figure: omega_paths_non_qv.png

    6.  simulate_paths("qv MRM")  --  log-MRM quadratic-variation
            Mean-centred log-MRM paths; statistics printed.
            Figure: qv_mrm_paths.png

    7.  simulate_paths("qv MRW")  --  log-MRW quadratic-variation
            Mean-centred log-MRW paths; statistics printed.
            Figure: qv_mrw_paths.png

    8.  simulate_paths("non qv") -- spectral backend  [ORIGINAL]
            Reproduces the original Generates_Pair_of_logSfbm call
            (size=4096, subsample=8, T=512, lambda2=[0.06, 0.06],
            xi=0.5, H=[0.02, 0.02, 0.15], flagNoise=False) via the
            OOP API with simulate_paths("spectral").
            Figure: spectral_pair.png

    9.  plot_covariance  [ORIGINAL]
            Reproduces the original test_cov call (size=2^14, T=4096,
            lambda2=[0.05, 0.05], H=[0.02, 0.02, 0.15]) via the OOP
            API: three-panel C11 / C22 / C12 empirical-vs-theoretical
            covariance diagnostic plot.
            Figure: covariance_check_original.png

    10. simulate_logsfbm  --  price paths
            Bivariate log-SfBM cumulative price paths.
            Figure: logsfbm_price_paths.png

    11. Trivariate model (M=3)
            All three simulation types ("non qv", "qv MRM", "qv MRW")
            on a 3-dimensional model; path counts and lengths printed.

How to run
----------
    python mLogSfBM_TestingExamples.py

Dependencies
------------
``mLogSfBM_Class.py`` must be importable from the same directory.
The figures output directory (./figures_mlogsfbm/) is created
automatically if it does not already exist.

Note on Cholesky complexity
---------------------------
The Cholesky backend assembles a full (M*N*n_integ)^2 covariance
matrix.  Examples use small N (N*n_integ <= 256) to remain fast; for
production-scale simulations with large N use
simulation_method="spectral" (M=2 only) or pre-compute the covariance
matrix once and reuse it.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

from mLogSfBM_Class import mLogSfBM

FIGURES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "figures_mlogsfbm")
os.makedirs(FIGURES_DIR, exist_ok=True)


def section(title: str) -> None:
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def save_figure(name: str) -> None:
    fig = plt.gcf()
    if fig.get_axes():
        path = os.path.join(FIGURES_DIR, f"{name}.png")
        fig.savefig(path, dpi=110, bbox_inches="tight")
        print(f"  [figure -> figures_mlogsfbm/{name}.png]")
    plt.close(fig)


np.random.seed(2024)


# ===========================================================================
# 1. Construction
# ===========================================================================

section("1. mLogSfBM -- construction and repr")

# Bivariate model (M=2)
coH_biv = np.array([[0.02, 0.15],
                     [0.15, 0.02]])
lij_biv = np.array([[0.05, 0.03],
                     [0.03, 0.05]])

model_biv = mLogSfBM(
    coH_list          = coH_biv,
    lambda_i_j        = lij_biv,
    T                 = 512,
    N                 = 64,
    subsample         = 8,
    n_integ           = 4,
    xi                = 0.5,
)
print(f"\n  {model_biv}")
print(f"  M={model_biv.M}, T={model_biv.T}, N={model_biv.N}")

# Trivariate model (M=3)
coH_tri = np.array([[0.02, 0.12, 0.10],
                     [0.12, 0.03, 0.11],
                     [0.10, 0.11, 0.04]])
lij_tri = np.array([[0.05, 0.030, 0.020],
                     [0.030, 0.06, 0.025],
                     [0.020, 0.025, 0.04]])

model_tri = mLogSfBM(
    coH_list          = coH_tri,
    lambda_i_j        = lij_tri,
    T                 = 256,
    N                 = 128,
)
print(f"\n  {model_tri}")


# ===========================================================================
# 2. Theoretical covariance helpers
# ===========================================================================

section("2. Theoretical covariance helpers")

lags = np.array([1, 5, 10, 20, 50, 100, 200])

print("\n  covariance_diagonal(lags, H=0.02, lambda2=0.05, T=256):")
C_diag = mLogSfBM.covariance_diagonal(lags, H=0.02, lambda2=0.05, T=256)
print("   ->", np.round(C_diag, 6))

print("\n  covariance_cross(lags, H=[0.02,0.02,0.15], lambda2=[0.05,0.05], xi=0.5, T=256):")
C_cross = mLogSfBM.covariance_cross(
    lags, H=[0.02, 0.02, 0.15], lambda2=[0.05, 0.05], xi=0.5, T=256
)
print("   ->", np.round(C_cross, 6))

print("\n  covariance_omega_cohurst_lag(lags, H_ij=0.15, T=512, lambda_i=0.05, lambda_j=0.05, g_ij=0.5):")
C_oh = mLogSfBM.covariance_omega_cohurst_lag(lags, H_ij=0.15, T=512,
                                              lambda_i=0.05, lambda_j=0.05, g_ij=0.5)
print("   ->", np.round(C_oh, 6))

print("\n  _cohurst_kernel(lags, T=512, H_i=0.02, H_j=0.02, H_ij=0.15, xi_ij=0.04):")
K = mLogSfBM._cohurst_kernel(lags.astype(float), T=512.0,
                               H_i=0.02, H_j=0.02, H_ij=0.15, xi_ij=0.04)
print("   ->", np.round(K, 6))


# ===========================================================================
# 3. Empirical correlation utility
# ===========================================================================

section("3. empirical_correlation -- static utility method")

np.random.seed(1)
s1 = np.cumsum(np.random.randn(2000)) * 0.1
s2 = 0.7 * s1 + 0.3 * np.cumsum(np.random.randn(2000)) * 0.1

lags_out, cc11 = mLogSfBM.empirical_correlation(s1, s1, d_min=1, d_max=50)
lags_out, cc12 = mLogSfBM.empirical_correlation(s1, s2, d_min=1, d_max=50)

print(f"\n  auto-correlation at lag 1:  {cc11[0]:.6f}")
print(f"  cross-correlation at lag 1: {cc12[0]:.6f}")

plt.figure(figsize=(8, 3))
plt.plot(lags_out, cc11, label="C(s1,s1)")
plt.plot(lags_out, cc12, label="C(s1,s2)")
plt.xlabel("lag"); plt.legend(); plt.grid(); plt.tight_layout()
save_figure("empirical_correlation")


# ===========================================================================
# 4. Cholesky covariance matrix
# ===========================================================================

section("4. _build_cholesky_cov -- covariance matrix inspection")

cov = model_biv._build_cholesky_cov()
N_fine = model_biv.N * model_biv.n_integ
print(f"\n  Covariance matrix shape: {cov.shape}")
print(f"  Symmetric: {np.allclose(cov, cov.T)}")
print(f"  All diagonal entries >= 0: {np.all(np.diag(cov) >= 0)}")
print(f"  Diagonal (first 5): {np.diag(cov)[:5].round(6)}")


# ===========================================================================
# 5. simulate_paths -- "non qv" (raw omega)
# ===========================================================================

section("5. simulate_paths('non qv') -- raw correlated omega paths")

# NOTE: 'non qv' / 'qv MRM' / 'qv MRW' use the Cholesky backend;
# keep N*n_integ ≤ 256 for speed.  'spectral' is fast and M=2 only.
model_small = mLogSfBM(coH_list=coH_biv, lambda_i_j=lij_biv,
                        T=512, N=64, subsample=8, n_integ=4)
np.random.seed(10)
omega_paths = model_small.simulate_paths("non qv")
print(f"\n  Number of paths returned: {len(omega_paths)}")
for k, p in enumerate(omega_paths):
    print(f"  Component {k}: length={len(p)}, mean={p.mean():.4f}, std={p.std():.4f}")

plt.figure(figsize=(10, 4))
for k, p in enumerate(omega_paths):
    plt.plot(p[:300], label=f"ω_{k+1}(t)", alpha=0.8)
plt.xlabel("t"); plt.ylabel("ω"); plt.legend(); plt.grid(); plt.tight_layout()
save_figure("omega_paths_non_qv")


# ===========================================================================
# 6. simulate_paths -- "qv MRM"
# ===========================================================================

section("6. simulate_paths('qv MRM') -- log-MRM quadratic-variation paths")

np.random.seed(11)
mrm_paths = model_small.simulate_paths("qv MRM")
print(f"\n  Number of paths returned: {len(mrm_paths)}")
for k, p in enumerate(mrm_paths):
    print(f"  Component {k}: length={len(p)}, mean={p.mean():.2e}, std={p.std():.4f}")

plt.figure(figsize=(10, 4))
for k, p in enumerate(mrm_paths):
    plt.plot(p, label=f"log-MRM_{k+1}", alpha=0.8)
plt.xlabel("t"); plt.legend(); plt.grid(); plt.tight_layout()
save_figure("qv_mrm_paths")


# ===========================================================================
# 7. simulate_paths -- "qv MRW"
# ===========================================================================

section("7. simulate_paths('qv MRW') -- log-MRW quadratic-variation paths")

np.random.seed(12)
mrw_paths = model_small.simulate_paths("qv MRW")
print(f"\n  Number of paths returned: {len(mrw_paths)}")
for k, p in enumerate(mrw_paths):
    print(f"  Component {k}: length={len(p)}, mean={p.mean():.2e}, std={p.std():.4f}")

plt.figure(figsize=(10, 4))
for k, p in enumerate(mrw_paths):
    plt.plot(p, label=f"log-MRW_{k+1}", alpha=0.8)
plt.xlabel("t"); plt.legend(); plt.grid(); plt.tight_layout()
save_figure("qv_mrw_paths")


# ===========================================================================
# 8. simulate_paths -- spectral backend  [ORIGINAL example 1]
# ===========================================================================

section("8. simulate_paths -- spectral backend  [ORIGINAL: Generates_Pair_of_logSfbm]")

print("""
  Original call (from the pasted script):
    X1, X2 = Generates_Pair_of_logSfbm(
        size=4096, subsample=8, T=512,
        lambda2=[0.06, 0.06], xi=0.5,
        H=[0.02, 0.02, 0.15], flagNoise=False)
    plt.plot(X1); plt.plot(X2); plt.show()

  OOP equivalent:
""")

model_spectral = mLogSfBM(
    coH_list   = np.array([[0.02, 0.15], [0.15, 0.02]]),
    lambda_i_j = np.array([[0.06, 0.0],  [0.0,  0.06]]),
    T          = 512,
    N          = 512,
    subsample  = 8,
    n_integ    = 5,
    xi         = 0.5,
)

np.random.seed(42)
X1, X2 = model_spectral.simulate_paths("spectral")
print(f"  X1: length={len(X1)}, mean={X1.mean():.4f}, std={X1.std():.4f}")
print(f"  X2: length={len(X2)}, mean={X2.mean():.4f}, std={X2.std():.4f}")

plt.figure(figsize=(10, 4))
plt.plot(X1, label="X1", alpha=0.7)
plt.plot(X2, label="X2", alpha=0.7)
plt.xlabel("t"); plt.legend(); plt.grid(); plt.tight_layout()
save_figure("spectral_pair")


# ===========================================================================
# 9. plot_covariance   [ORIGINAL example 2]
# ===========================================================================

section("9. plot_covariance (spectral backend)  [ORIGINAL: test_cov(...)]")

print("""
  Original call (from the pasted script):
    test_cov(size=2**14, subsample=8, T=4096,
             lambda2=[0.05, 0.05], xi=0.5,
             H=[0.02, 0.02, 0.15])

  OOP equivalent -- run plot_covariance() on a spectral model with
  matching parameters:
""")

model_cov_check = mLogSfBM(
    coH_list   = np.array([[0.02, 0.15], [0.15, 0.02]]),
    lambda_i_j = np.array([[0.05, 0.0],  [0.0,  0.05]]),
    T          = 4096,
    N          = 2**11,
    subsample  = 8,
    n_integ    = 5,
    xi         = 0.5,
)

np.random.seed(43)
# Reproduce the three-panel C11/C22/C12 plot
paths_cov = model_cov_check.simulate_paths("spectral")
l1 = np.log(np.abs(paths_cov[0]) + 1e-300)
l2 = np.log(np.abs(paths_cov[1]) + 1e-300)

d_min, d_max = 1, 256
lags_th      = np.arange(d_min, d_max + 1)
H_v          = [0.02, 0.02, 0.15]
lam2_v       = [0.05, 0.05]

xx11, C11_emp = mLogSfBM.empirical_correlation(l1, l1, d_min, d_max)
xx22, C22_emp = mLogSfBM.empirical_correlation(l2, l2, d_min, d_max)
xx12, C12_emp = mLogSfBM.empirical_correlation(l1, l2, d_min, d_max)

C11_th = mLogSfBM.covariance_diagonal(lags_th, H_v[0], lam2_v[0], d_max)
C22_th = mLogSfBM.covariance_diagonal(lags_th, H_v[1], lam2_v[1], d_max)
C12_th = mLogSfBM.covariance_cross(lags_th, H_v, lam2_v, xi=0.5, T=d_max)

plt.figure(figsize=(10, 7))
for idx, (emp, th, title) in enumerate([
    (C11_emp, C11_th, "C11"),
    (C22_emp, C22_th, "C22"),
    (C12_emp, C12_th, "C12 (Cross)"),
]):
    plt.subplot(3, 1, idx + 1)
    plt.plot(lags_th, emp, label="Empirical")
    plt.plot(lags_th, th, "--", label="Theory")
    plt.title(title); plt.legend(); plt.grid()
plt.tight_layout()
save_figure("covariance_check_original")
print("  Empirical C11(lag=1):", round(C11_emp[0], 6),
      " | Theory:", round(C11_th[0], 6))
print("  Empirical C12(lag=1):", round(C12_emp[0], 6),
      " | Theory:", round(C12_th[0], 6))


# ===========================================================================
# 10. simulate_logsfbm -- log-SfBM price paths (MultiDimentionalLogSfbmPathsSimulationCoHurst)
# ===========================================================================

section("10. simulate_logsfbm -- mLog-SfBM price paths")

model_price = mLogSfBM(
    coH_list   = coH_biv,
    lambda_i_j = lij_biv,
    T          = 512,
    N          = 64,
    subsample  = 8,
    n_integ    = 4)
np.random.seed(20)
price_paths = model_price.simulate_logsfbm()
print(f"\n  Number of price paths: {len(price_paths)}")
for k, p in enumerate(price_paths):
    print(f"  Component {k}: length={len(p)}, min={p.min():.4f}, max={p.max():.4f}")

plt.figure(figsize=(10, 4))
for k, p in enumerate(price_paths):
    plt.plot(p, label=f"Price_{k+1}", alpha=0.8)
plt.xlabel("t"); plt.ylabel("cumulative log-SfBM"); plt.legend(); plt.grid(); plt.tight_layout()
save_figure("logsfbm_price_paths")


# ===========================================================================
# 11. Trivariate model -- all path types
# ===========================================================================

section("11. Trivariate model (M=3) -- all simulation types")

model_tri_sim = mLogSfBM(
    coH_list   = coH_tri,
    lambda_i_j = lij_tri,
    T          = 256,
    N          = 32,
    subsample  = 4,
    n_integ    = 4,
)
print(f"\n  {model_tri_sim}")

for sim_type in ("non qv", "qv MRM", "qv MRW"):
    np.random.seed(30)
    paths = model_tri_sim.simulate_paths(sim_type)
    print(f"\n  simulate_paths('{sim_type}'):")
    for k, p in enumerate(paths):
        print(f"    component {k}: length={len(p)}, finite={np.all(np.isfinite(p))}")


section("Done -- see ./figures_mlogsfbm/ for all saved plots")
