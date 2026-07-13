"""
===========================================================
File        : mLogSfBM_Class.py
Project     : mLogSfBM_Model
Authors     : Othmane Zarhali, Jean-François Muzy
Description :
    Object-oriented wrapper for the multivariate Log-Stationary
    Fractional Brownian Motion (mLog-SfBM / co-Hurst) simulation
    framework.

    The class ``mLogSfBM`` consolidates two simulation backends
    (spectral FFT and Cholesky co-Hurst) together with their
    theoretical covariance formulae, diagnostic tools, and high-level
    path generators into a single, consistent interface.  Every
    standalone helper function from the original script is preserved
    as a ``@staticmethod`` so that existing call sites continue to
    work unchanged.

Architecture
------------
``mLogSfBM(coH_list, lambda_i_j, T, N, subsample, n_integ,
           simulation_method, xi)``

    Theoretical covariance helpers
        covariance_diagonal(lag, H, lambda2, T)
            Autocovariance of a single log-SfBM component (diagonal
            term of the co-Hurst covariance matrix).
        covariance_cross(lag, H, lambda2, xi, T)
            Cross-covariance between two components in the spectral
            (FFT) convention; takes H=[H_1, H_2, H_12].
        covariance_omega_cohurst(t, s, H_ij, T, lambda_i, lambda_j, g_ij)
            Co-Hurst covariance at two absolute time points t, s.
        covariance_omega_cohurst_lag(lag, H_ij, T, lambda_i, lambda_j, g_ij)
            Same formula expressed as a function of lag tau = t-s.
        _cohurst_kernel(lag, T, H_i, H_j, H_ij, xi_ij)
            General co-Hurst kernel used by the Cholesky backend; the
            off-diagonal (i != j) generalisation of covariance_diagonal.

    Empirical utility
        empirical_correlation(s1, s2, d_min, d_max,
                              flag_mean, flag_normalize)  [@staticmethod]
            Empirical cross-correlation between two time series at
            integer lags [d_min, d_max].  Mirrors ``my_corr`` from the
            original script.

    Low-level simulation internals
        _simulate_spectral(flag_noise)
            FFT spectral backend; M=2 only.  Mirrors
            ``Generates_Pair_of_logSfbm`` from the original script.
        _build_cholesky_cov()
            Assembles the full (M*N*n_integ)^2 covariance matrix.
            Mirrors ``BigCovMatrixOmegaCoHurst`` /
            ``GaussianProcessFieldSimulationCoHurst`` from the original.
        _simulate_cholesky()
            Draws M correlated omega paths via
            numpy.random.multivariate_normal.  Mirrors
            ``GaussianProcessFieldSimulationCoHurst(method="Cholesky")``.
        _circulant_method(covariance_list, size)  [@staticmethod]
            Wood-Chan circulant embedding approximation for a 1-D
            stationary process.  Mirrors ``ApproximateCirculantMethod``.
        _mean_corrected_paths(raw_paths)
            Adds the analytical mean correction
            mu_i = -lambda_ii / (4*H_ii*(1-2*H_ii)) to each raw path.

    High-level path generators
        simulate_paths(simulation_type)
            Unified entry point for all output types:
            "non qv"  -- raw mean-corrected omega paths.
                         Mirrors ``MultiDimentionalPathsSimulationCoHurst
                         (simulation_type="non qv")``.
            "qv MRM"  -- log-MRM quadratic-variation paths (mean-centred).
                         Mirrors ``MultiDimentionalPathsSimulationCoHurst
                         (simulation_type="qv MRM")``.
            "qv MRW"  -- log-MRW quadratic-variation paths (mean-centred).
                         Mirrors ``MultiDimentionalPathsSimulationCoHurst
                         (simulation_type="qv MRW")``.
        simulate_logsfbm()
            Simulates full log-SfBM price paths.  Mirrors
            ``MultiDimentionalLogSfbmPathsSimulationCoHurst``.

    Diagnostic / plotting
        plot_covariance(d_min, d_max, size, fig_size)
            Three-panel C11 / C22 / C12 empirical-vs-theoretical
            covariance plot.  Mirrors ``test_cov`` from the original.

Simulation backends
-------------------
Two backends are available via the ``simulation_method`` constructor
argument:

``"spectral"`` *(default simulation_type)*
    Fast FFT circulant approximation (inlines ``_simulate_spectral``).
    Bivariate (M=2) only.  Suitable for large N (e.g. 2^14).
    Mirrors ``Generates_Pair_of_logSfbm`` from the original script.

``"non qv"`` / ``"qv MRM"`` / ``"qv MRW"`` *(Cholesky backend)*
    Exact multivariate draw from the full co-Hurst covariance matrix.
    Works for any dimension M.  Complexity O((M*N*n_integ)^2) in memory
    -- keep N*n_integ <= 128 for bivariate models in interactive use.
"""
from __future__ import annotations

import numpy as np
from numpy.fft import fft, ifft, fftshift, ifftshift
from scipy.signal import correlate
import matplotlib.pyplot as plt


class mLogSfBM:
    """Multivariate Log-SfBM (co-Hurst) model: simulation and covariance.

    Parameters
    ----------
    coH_list : array-like, shape (M, M)
        Co-Hurst exponent matrix.  Diagonal entries H_{ii} are the
        marginal Hurst exponents; off-diagonal H_{ij} are the cross
        Hurst exponents (must satisfy H_{ij} >= (H_{ii}+H_{jj})/2).
    lambda_i_j : array-like, shape (M, M)
        Intermittency / cross-intermittency matrix.  Diagonal entries
        are the marginal intermittency coefficients λ_i; off-diagonal
        entries encode cross-intermittency ξ_{ij}·λ_i·λ_j.
    T : float
        Integral scale (decorrelation horizon).
    N : int
        Number of output time steps (after sub-sampling).
    subsample : int, optional
        Sub-sampling factor for the simulation grid. Default 8.
    n_integ : int, optional
        Integration steps used in the qv-MRM/MRW path builders. Default 5.
    xi : float, optional
        Cross-correlation coefficient used by the spectral path type inside
        :meth:`simulate_paths`.  Default 0.5.
    """

    def __init__(
        self,
        coH_list: np.ndarray,
        lambda_i_j: np.ndarray,
        T: float,
        N: int,
        subsample: int = 8,
        n_integ: int = 5,
        xi: float = 0.5,
    ) -> None:
        self.coH_list   = np.asarray(coH_list, dtype=float)
        self.lambda_i_j = np.asarray(lambda_i_j, dtype=float)
        self.T          = float(T)
        self.N          = int(N)
        self.subsample  = int(subsample)
        self.n_integ    = int(n_integ)
        self.xi         = float(xi)
        self.M          = self.coH_list.shape[0]

        if self.coH_list.shape != (self.M, self.M):
            raise ValueError(
                f"coH_list must be a square (M×M) matrix; got {self.coH_list.shape}."
            )
        if self.lambda_i_j.shape != (self.M, self.M):
            raise ValueError(
                f"lambda_i_j must be a square (M×M) matrix; got {self.lambda_i_j.shape}."
            )

    # ------------------------------------------------------------------
    # Theoretical covariance helpers
    # ------------------------------------------------------------------

    @staticmethod
    def covariance_diagonal(
        lag: np.ndarray,
        H: float,
        lambda2: float,
        T: float,
    ) -> np.ndarray:
        """Autocovariance of a single log-SfBM component (diagonal term).

        .. math::
            C_{ii}(\\tau) = \\lambda_i^2 \\left[
                \\frac{1}{2H_i} - \\frac{1}{2H_i-1}
                + \\left(\\frac{|\\tau|}{T}\\right)^{2H_i}
                \\left(\\frac{1}{2H_i-1} - \\frac{1}{2H_i}\\right)
            \\right] \\mathbf{1}_{|\\tau| \\le T}

        Parameters
        ----------
        lag : array-like
            Time lag values τ.
        H : float
            Marginal Hurst exponent H_{ii}.
        lambda2 : float
            Marginal intermittency coefficient λ_i².
        T : float
            Integral scale.
        """
        lag = np.asarray(lag, dtype=float)
        term1 = 1.0 / (2 * H) - 1.0 / (2 * H - 1)
        term3 = (np.abs(lag) / T) ** (2 * H) * (1.0 / (2 * H - 1) - 1.0 / (2 * H))
        return lambda2 * (term1 + term3) * (np.abs(lag) <= T)

    @staticmethod
    def covariance_cross(
        lag: np.ndarray,
        H: list,
        lambda2: list,
        xi: float,
        T: float,
    ) -> np.ndarray:
        """Cross-covariance between two log-SfBM components (spectral convention).

        Parameters
        ----------
        lag : array-like
            Time lag values τ.
        H : list of float, length 3
            [H_1, H_2, H_{12}] where H_{12} is the cross Hurst exponent.
        lambda2 : list of float, length 2
            [λ_1², λ_2²] marginal intermittency coefficients.
        xi : float
            Cross-correlation coefficient ξ ∈ [-1, 1].
        T : float
            Integral scale.
        """
        lag    = np.asarray(lag, dtype=float)
        l2     = np.sqrt(lambda2[0] * lambda2[1])
        barH   = (H[0] + H[1]) / 2
        H_12   = H[2]
        term1  = 1.0 / (2 * H_12) - 1.0 / (2 * barH - 1)
        term2  = (np.abs(lag) / T) * (-1.0 / (2 * H_12 - 1) + 1.0 / (2 * barH - 1))
        term3  = (np.abs(lag) / T) ** (2 * H_12) * (1.0 / (2 * H_12 - 1) - 1.0 / (2 * H_12))
        return l2 * xi * (term1 + term2 + term3) * (np.abs(lag) <= T)

    @staticmethod
    def covariance_omega_cohurst(
        t: float,
        s: float,
        H_ij: float,
        T: float,
        lambda_i: float,
        lambda_j: float,
        g_ij: float,
    ) -> float:
        """Co-Hurst cross-covariance at two absolute time points t, s."""
        return (
            (g_ij * lambda_i * lambda_j) / (2 * H_ij * (1 - 2 * H_ij))
            * (1 - (abs(t - s) / T) ** (2 * H_ij))
            * (abs(t - s) < T)
        )

    @staticmethod
    def covariance_omega_cohurst_lag(
        lag: np.ndarray,
        H_ij: float,
        T: float,
        lambda_i: float,
        lambda_j: float,
        g_ij: float,
    ) -> np.ndarray:
        """Co-Hurst cross-covariance as a function of lag τ = t - s."""
        lag = np.asarray(lag, dtype=float)
        return (
            (g_ij * lambda_i * lambda_j) / (2 * H_ij * (1 - 2 * H_ij))
            * (1 - (np.abs(lag) / T) ** (2 * H_ij))
            * (np.abs(lag) < T)
        )

    @staticmethod
    def _cohurst_kernel(
        timelag: np.ndarray,
        T: float,
        H_i: float,
        H_j: float,
        H_ij: float,
        xi_ij: float,
    ) -> np.ndarray:
        """General co-Hurst covariance kernel (Cholesky backend).

        .. math::
            K(\\tau) = \\xi_{ij} \\left[
                \\frac{1}{2H_{ij}} - \\frac{1}{H_i+H_j-1}
                + \\frac{|\\tau|}{T}\\left(\\frac{-1}{2H_{ij}-1} + \\frac{1}{H_i+H_j-1}\\right)
                + \\left(\\frac{|\\tau|}{T}\\right)^{2H_{ij}}
                  \\left(\\frac{1}{2H_{ij}-1} - \\frac{1}{2H_{ij}}\\right)
            \\right] \\mathbf{1}_{|\\tau|\\le T}
        """
        tau   = np.abs(timelag)
        term1 = 1.0 / (2 * H_ij) - 1.0 / (H_i + H_j - 1)
        term2 = (tau / T) * (-1.0 / (2 * H_ij - 1) + 1.0 / (H_i + H_j - 1))
        term3 = (tau / T) ** (2 * H_ij) * (1.0 / (2 * H_ij - 1) - 1.0 / (2 * H_ij))
        return xi_ij * (term1 + term2 + term3) * (tau <= T)

    # ------------------------------------------------------------------
    # Empirical correlation utility
    # ------------------------------------------------------------------

    @staticmethod
    def empirical_correlation(
        s1: np.ndarray,
        s2: np.ndarray,
        d_min: int = 0,
        d_max: int = 50,
        flag_mean: bool = True,
        flag_normalize: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Empirical cross-correlation between two series at integer lags.

        Parameters
        ----------
        s1, s2 : array-like
            Time series of equal length.
        d_min, d_max : int
            Lag range [d_min, d_max] (inclusive).
        flag_mean : bool
            If True, subtract the series mean before correlating.
        flag_normalize : bool
            If True, divide by √(Var(s1)·Var(s2)) to get the correlation
            coefficient in [−1, 1].

        Returns
        -------
        lags : np.ndarray, shape (d_max-d_min+1,)
        cc   : np.ndarray, shape (d_max-d_min+1,)
        """
        s1, s2 = np.asarray(s1, dtype=float), np.asarray(s2, dtype=float)
        lags   = np.arange(d_min, d_max + 1)
        m1     = np.mean(s1) if flag_mean else 0.0
        m2     = np.mean(s2) if flag_mean else 0.0
        cc_full = correlate(s1 - m1, s2 - m2, mode="full", method="direct") / len(s1)
        if flag_normalize:
            cc_full /= np.sqrt(np.var(s1) * np.var(s2))
        ii = range(len(s1) - 1 + d_min, len(s1) + d_max)
        return lags, cc_full[ii]

    # ------------------------------------------------------------------
    # Low-level simulation: spectral (FFT) backend
    # (mirrors Generates_Pair_of_logSfbm exactly, M=2 only)
    # ------------------------------------------------------------------

    def _simulate_spectral(self, flag_noise: bool = False) -> list[np.ndarray]:
        """Spectral FFT simulation of a bivariate mLog-SfBM (M=2 only).

        Implements the exact algorithm from ``Generates_Pair_of_logSfbm``:
        spectral density matrix → Hermitian-symmetric Gaussian noise →
        eigen-factorisation → IFFT → crop → cumsum/diff.

        Parameters
        ----------
        flag_noise : bool
            If False (default), returns MRM price increments;
            if True, multiplies by independent Gaussian noise before
            cumulating (MRW variant).

        Returns
        -------
        list of np.ndarray, length M
            List of simulated price-increment paths.
        """
        if self.M != 2:
            raise ValueError(
                "_simulate_spectral only supports M=2 (bivariate); "
                f"this model has M={self.M}.  Use simulation_method='Cholesky' instead."
            )

        dt   = 1.0 / self.subsample
        N_ss = 2 * (self.N - 1)
        NN   = 2 ** int(np.ceil(np.log2(N_ss)))
        N    = int(NN) * self.subsample
        tau  = np.arange(-N // 2, N // 2) * dt

        H        = [self.coH_list[0, 0], self.coH_list[1, 1], self.coH_list[0, 1]]
        lambda2  = [self.lambda_i_j[0, 0], self.lambda_i_j[1, 1]]

        C11 = self.covariance_diagonal(tau, H[0], lambda2[0], self.T)
        C22 = self.covariance_diagonal(tau, H[1], lambda2[1], self.T)
        C12 = self.covariance_cross(tau,  H, lambda2, self.xi, self.T)
        C21 = self.covariance_cross(-tau, H, lambda2, self.xi, self.T)

        S   = np.zeros((N, 2, 2), dtype=complex)
        S[:, 0, 0] = fft(ifftshift(C11)) * dt
        S[:, 1, 1] = fft(ifftshift(C22)) * dt
        S[:, 0, 1] = fft(ifftshift(C12)) * dt
        S[:, 1, 0] = fft(ifftshift(C21)) * dt

        for k in range(1, N // 2):
            S[-k] = np.conj(S[k])

        Z = (np.random.randn(N, 2) + 1j * np.random.randn(N, 2)) / np.sqrt(2)
        Z[N // 2 + 1:] = np.conj(np.flipud(Z[1:N // 2]))

        Hmat = np.zeros_like(S, dtype=complex)
        for k in range(N):
            Sk = (S[k] + S[k].T.conj()) / 2
            eigvals, eigvecs = np.linalg.eigh(Sk + 1e-14 * np.eye(2))
            eigvals = np.maximum(eigvals, 0.0)
            Hmat[k] = eigvecs @ np.diag(np.sqrt(eigvals))

        Xf = np.einsum("kij,kj->ki", Hmat, Z)
        x  = np.real(ifft(Xf, axis=0)) * np.sqrt(N / dt)

        center = N // 2
        crop   = N // 4
        x1c    = x[center - crop: center + crop, 0]
        x2c    = x[center - crop: center + crop, 1]

        if flag_noise:
            gg1  = np.random.normal(size=len(x1c))
            gg2  = np.random.normal(size=len(x2c))
            mrm1 = np.cumsum(gg1 * gg1 * np.exp(x1c) * dt)
            mrm2 = np.cumsum(gg2 * gg2 * np.exp(x2c) * dt)
        else:
            mrm1 = np.cumsum(np.exp(x1c) * dt)
            mrm2 = np.cumsum(np.exp(x2c) * dt)

        return [np.diff(mrm1[::self.subsample]), np.diff(mrm2[::self.subsample])]

    # ------------------------------------------------------------------
    # Low-level simulation: Cholesky co-Hurst backend
    # ------------------------------------------------------------------

    def _build_cholesky_cov(self) -> np.ndarray:
        """Assemble the full (M·N_fine) × (M·N_fine) covariance matrix
        for the Cholesky simulation backend.

        Returns
        -------
        np.ndarray, shape (M*N_fine, M*N_fine)
        """
        N_fine    = self.N * self.n_integ
        dt        = self.T / self.N
        time_lags = np.arange(N_fine) * (dt / self.n_integ)
        M, N      = self.M, N_fine

        cov = np.zeros((M * N, M * N))
        for i in range(M):
            for j in range(M):
                time_diff = np.abs(time_lags[:, None] - time_lags[None, :])
                cov[i*N:(i+1)*N, j*N:(j+1)*N] = self._cohurst_kernel(
                    time_diff,
                    self.T * (dt / self.n_integ),
                    self.coH_list[i, i],
                    self.coH_list[j, j],
                    self.coH_list[i, j],
                    self.lambda_i_j[i, j],
                )
        return cov

    def _simulate_cholesky(self) -> list[np.ndarray]:
        """Draw M correlated omega paths via multivariate-normal (Cholesky).

        Returns
        -------
        list of np.ndarray, length M
            Raw omega paths, each of length N*n_integ.
        """
        N_fine = self.N * self.n_integ
        cov    = self._build_cholesky_cov()
        sample = np.random.multivariate_normal(np.zeros(self.M * N_fine), cov)
        return [sample[k * N_fine: (k + 1) * N_fine] for k in range(self.M)]

    # ------------------------------------------------------------------
    # Low-level: circulant approximation (ApproximateCirculantMethod)
    # ------------------------------------------------------------------

    @staticmethod
    def _circulant_method(covariance_list: np.ndarray, size: int) -> np.ndarray:
        """Wood-Chan circulant embedding approximation for a 1-D stationary
        covariance, matching ``ApproximateCirculantMethod`` exactly.

        Parameters
        ----------
        covariance_list : np.ndarray
            First row of the covariance matrix (starting at lag 0).
        size : int
            Desired output length.

        Returns
        -------
        np.ndarray, shape (size,)
        """
        N      = int(2 ** np.ceil(np.log2(size)))
        cov    = np.concatenate([
            np.asarray(covariance_list),
            np.zeros(N + 1 - len(covariance_list))
        ])
        thecorr = np.concatenate([cov, np.flip(cov[1:-1])])
        fftcorr = np.real(np.fft.fft(thecorr))
        u1      = np.random.normal(size=2 * N)
        v1      = 1j * np.random.normal(size=2 * N)
        fftcorr = np.sqrt(fftcorr + 0j) * (u1 + v1) / np.sqrt(2)
        corr    = np.real(np.fft.ifft(fftcorr))
        return corr[:size] * np.sqrt(2 * (2 * N))

    # ------------------------------------------------------------------
    # Mean-correction helper
    # ------------------------------------------------------------------

    def _mean_corrected_paths(self, raw_paths: list[np.ndarray]) -> list[np.ndarray]:
        """Add the theoretical mean correction to each raw omega path:
            μ_i = −λ_{ii} / (4·H_{ii}·(1−2·H_{ii}))
        """
        lambdas = np.diag(self.lambda_i_j)
        n       = len(raw_paths[0])
        return [
            raw_paths[i] + np.full(n, -lambdas[i] / (4 * self.coH_list[i, i] * (1 - 2 * self.coH_list[i, i])))
            for i in range(self.M)
        ]

    # ------------------------------------------------------------------
    # Public API: simulate_paths
    # ------------------------------------------------------------------

    def simulate_paths(
        self,
        simulation_type: str = "spectral",
    ) -> list[np.ndarray]:
        """Simulate M-dimensional mLog-SfBM paths.

        Parameters
        ----------
        simulation_type : {"spectral", "non qv", "qv MRM", "qv MRW"}
            Type of output path and — for the first option — simulation
            backend:

            ``"spectral"`` *(default)*
                Fast FFT/circulant spectral simulation (M=2 only).
                Inlines :meth:`_simulate_spectral` and returns MRM price
                increments directly.  Mirrors ``Generates_Pair_of_logSfbm``
                from the original script.  Raises ``ValueError`` for M≠2.

            ``"non qv"``
                Raw mean-corrected omega paths ω_i(t) via the Cholesky
                backend.  Works for any M but is O((M·N·n_integ)²);
                keep N·n_integ ≤ 128 for interactive use.

            ``"qv MRM"``
                Log-MRM quadratic-variation paths (mean-centred), built on
                top of Cholesky omega paths.

            ``"qv MRW"``
                Log-MRW quadratic-variation paths (mean-centred), built on
                top of Cholesky omega paths.

        Returns
        -------
        list of np.ndarray, length M
            Simulated paths.

        Raises
        ------
        ValueError
            If ``simulation_type`` is unknown, or if ``"spectral"`` is
            requested for M≠2.
        """
        # ── "spectral" : inline _simulate_spectral (default) ─────────────
        if simulation_type == "spectral":
            if self.M != 2:
                raise ValueError(
                    "simulation_type='spectral' only supports M=2 (bivariate); "
                    f"this model has M={self.M}.  Use 'non qv' instead."
                )
            return self._simulate_spectral(flag_noise=False)

        # ── Cholesky-based backends ───────────────────────────────────────
        raw     = self._simulate_cholesky()
        w_paths = self._mean_corrected_paths(raw)

        if simulation_type == "non qv":
            return w_paths

        dt_mrw = self.T / self.N

        if simulation_type == "qv MRM":
            out = []
            for w in w_paths:
                mrm = np.cumsum(np.exp(w) * dt_mrw)
                mrm = mrm[::self.subsample]
                dmrm = np.diff(mrm); dmrm = np.append(dmrm[0], dmrm)
                mrm  = np.cumsum(dmrm)[::self.n_integ]
                mrm  = mrm[1:] - mrm[:-1]
                log_mrm = np.log(np.maximum(mrm, 1e-300))
                log_mrm = log_mrm - log_mrm.mean()
                out.append(log_mrm)
            return out

        if simulation_type == "qv MRW":
            out = []
            L   = len(w_paths[0])
            for w in w_paths:
                gg  = np.random.normal(size=L)
                mrw = np.cumsum(np.exp(0.5 * w) * gg * np.sqrt(dt_mrw))
                mrw = mrw[::self.subsample]
                dvv = np.diff(mrw); dvv = np.append(dvv[0], dvv)
                qv  = np.cumsum(dvv * dvv)[::self.n_integ]
                qv  = qv[1:] - qv[:-1]
                log_qv = np.log(np.maximum(qv, 1e-300))
                log_qv = log_qv - log_qv.mean()
                out.append(log_qv)
            return out

        raise ValueError(
            f"Unknown simulation_type {simulation_type!r}. "
            "Choose from 'non qv', 'qv MRM', 'qv MRW'."
        )

    # ------------------------------------------------------------------
    # Public API: simulate_logsfbm
    # ------------------------------------------------------------------

    def simulate_logsfbm(self) -> list[np.ndarray]:
        """Simulate M-dimensional log-SfBM price paths.

        Equivalent to ``MultiDimentionalLogSfbmPathsSimulationCoHurst``:
        draws correlated omega paths then builds
            MRW_i(t) = cumsum(exp(0.5·ω_i(t))·G_i(t)·√(dt))
        sub-sampled by ``self.subsample``.

        Returns
        -------
        list of np.ndarray, length M
            Price paths, each of length ≈ N*n_integ / subsample.
        """
        omega_paths = self._simulate_cholesky()
        w_paths     = self._mean_corrected_paths(omega_paths)
        dt          = 1.0 / self.subsample
        out         = []
        for w in w_paths:
            gg  = np.random.normal(size=len(w))
            mrw = np.cumsum(np.exp(0.5 * w) * gg * np.sqrt(dt))
            out.append(mrw[::self.subsample])
        return out

    # ------------------------------------------------------------------
    # Diagnostic: plot_covariance
    # ------------------------------------------------------------------

    def plot_covariance(
        self,
        d_min: int = 1,
        d_max: int = 256,
        size: int = 4096,
        fig_size: tuple = (10, 7),
        simulation_type: str = "spectral",
    ) -> None:
        """Simulate one realisation and compare empirical vs theoretical
        covariances for all M*(M+1)/2 unique pairs.

        Reproduces the ``test_cov`` diagnostic from the original script.

        Parameters
        ----------
        d_min, d_max : int
            Lag range for the empirical correlation.
        size : int
            Path length used for the one-shot simulation.
        fig_size : tuple
            Figure size passed to ``plt.figure``.
        """
        if self.M != 2:
            raise NotImplementedError(
                "plot_covariance is currently implemented for M=2 only."
            )

        paths = self.simulate_paths(simulation_type)
        # spectral paths are price increments (must log them); Cholesky paths are omega (no log needed)
        l1    = np.log(np.abs(paths[0]) + 1e-300) if simulation_type == "spectral" else paths[0]
        l2    = np.log(np.abs(paths[1]) + 1e-300) if simulation_type == "spectral" else paths[1]

        lags = np.arange(d_min, d_max + 1)
        xx11, C11_emp = self.empirical_correlation(l1, l1, d_min, d_max)
        xx22, C22_emp = self.empirical_correlation(l2, l2, d_min, d_max)
        xx12, C12_emp = self.empirical_correlation(l1, l2, d_min, d_max)

        H_v       = [self.coH_list[0, 0], self.coH_list[1, 1], self.coH_list[0, 1]]
        lambda2_v = [self.lambda_i_j[0, 0], self.lambda_i_j[1, 1]]

        C11_th = self.covariance_diagonal(lags, H_v[0], lambda2_v[0], d_max)
        C22_th = self.covariance_diagonal(lags, H_v[1], lambda2_v[1], d_max)
        C12_th = self.covariance_cross(lags, H_v, lambda2_v, self.xi, d_max)

        plt.figure(figsize=fig_size)
        for idx, (emp, th, title) in enumerate([
            (C11_emp, C11_th, "C11"),
            (C22_emp, C22_th, "C22"),
            (C12_emp, C12_th, "C12 (Cross)"),
        ]):
            plt.subplot(3, 1, idx + 1)
            plt.plot(lags, emp, label="Empirical")
            plt.plot(lags, th,  "--", label="Theory")
            plt.title(title); plt.legend(); plt.grid()
        plt.tight_layout()
        plt.show()

    # ------------------------------------------------------------------
    # __repr__
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"mLogSfBM(M={self.M}, T={self.T}, N={self.N}, "
            f"subsample={self.subsample}, n_integ={self.n_integ}, xi={self.xi})"
        )
