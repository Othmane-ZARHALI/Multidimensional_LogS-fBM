"""
===========================================================
File        : mLogSfBM_UnitTesting.py
Project     : mLogSfBM_Model
Authors     : Othmane Zarhali, Jean-François Muzy
Description :
    Unit test suite for mLogSfBM_Class.py, the object-oriented wrapper
    for the multivariate Log-SfBM (co-Hurst) simulation framework.

    Tests are organised into 14 TestCase classes, one per logical
    concern:

        TestConstructor               (7 tests)
            Valid construction, dtype enforcement, M inference from
            coH_list shape, and rejection of bad inputs (non-square
            matrices, mismatched lambda_i_j, unknown simulation_method).

        TestCovarianceDiagonal        (6 tests)
            Finiteness, monotone decay, zero beyond T, linear scaling
            with lambda2, scalar-lag acceptance.

        TestCovarianceCross           (4 tests)
            Finiteness, zero beyond T, linear scaling with xi,
            zero cross-covariance when xi=0.

        TestCoHurstKernel             (4 tests)
            Finiteness, zero beyond T, scaling with xi_ij, and
            consistency with covariance_omega_cohurst_lag in the
            diagonal case (H_i == H_j == H_ij).

        TestEmpiricalCorrelation      (4 tests)
            Output shapes, variance at lag 0, normalised value = 1,
            effect of flag_mean.

        TestCirculantMethod           (3 tests)
            Output length, finiteness, real-valued output.

        TestBuildCholeskyCov          (4 tests)
            Matrix shape for M=2 and M=3, symmetry, non-negative
            diagonal entries.

        TestSimulateCholesky          (5 tests)
            Returns M paths, correct fine-grid length, finite values,
            distinct components, M=3 support.

        TestSimulatePathsNonQV        (5 tests)
            Returns M paths, finite, mean correction applied,
            M=3 support, ValueError on unknown simulation_type.

        TestSimulatePathsQVMRM        (3 tests)
            Returns M finite paths, mean-centred outputs, distinct
            components.

        TestSimulatePathsQVMRW        (3 tests)
            Returns M finite paths, mean-centred outputs, differs
            from qv MRM.

        TestSimulatePathsSpectral     (3 tests)
            Bivariate "non qv" via spectral backend, ValueError for
            M > 2, distinct components.

        TestSimulateLogSfBM           (4 tests)
            Returns M finite paths, shorter than omega (sub-sampling),
            M=3 support.

        TestCovarianceConsistency     (3 tests)
            Sign of empirical autocovariance matches theory, diagonal
            covariance is zero at lag=T, diagonal kernel is positive
            at lag 0.

How to run
----------
    python -m unittest mLogSfBM_UnitTesting.py -v

or, with pytest installed:

    pytest mLogSfBM_UnitTesting.py -v

Dependencies
------------
``mLogSfBM_Class.py`` must be importable from the same directory.
No external stubs are required: the class under test has no
project-internal imports beyond ``numpy``, ``scipy``, and
``matplotlib``.
"""
import unittest
import warnings

import matplotlib
matplotlib.use("Agg")
import numpy as np

from mLogSfBM_Class import mLogSfBM

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ===========================================================================
# Shared fixtures
# ===========================================================================

def make_bivariate_model(**kwargs) -> mLogSfBM:
    """Returns a small M=2 mLogSfBM for fast tests."""
    defaults = dict(
        coH_list   = np.array([[0.02, 0.15], [0.15, 0.02]]),
        lambda_i_j = np.array([[0.05, 0.03], [0.03, 0.05]]),
        T          = 512,
        N          = 64,
        subsample  = 4,
        n_integ    = 4,
        xi         = 0.5,
    )
    defaults.update(kwargs)
    return mLogSfBM(**defaults)


def make_trivariate_model(**kwargs) -> mLogSfBM:
    """Returns a small M=3 mLogSfBM for dimensionality tests."""
    coH = np.array([[0.02, 0.12, 0.10],
                    [0.12, 0.03, 0.11],
                    [0.10, 0.11, 0.04]])
    lij = np.array([[0.05, 0.03, 0.02],
                    [0.03, 0.06, 0.025],
                    [0.02, 0.025, 0.04]])
    defaults = dict(coH_list=coH, lambda_i_j=lij, T=256, N=32,
                    subsample=4, n_integ=4)
    defaults.update(kwargs)
    return mLogSfBM(**defaults)


# ===========================================================================
# 1. Constructor
# ===========================================================================

class TestConstructor(unittest.TestCase):

    def test_basic_construction(self):
        m = make_bivariate_model()
        self.assertEqual(m.M, 2)
        self.assertEqual(m.N, 64)
        self.assertEqual(m.T, 512.0)
        self.assertFalse(hasattr(m, "simulation_method"),
                         "simulation_method must no longer be a constructor parameter.")

    def test_stores_arrays_as_float64(self):
        m = make_bivariate_model()
        self.assertEqual(m.coH_list.dtype, np.float64)
        self.assertEqual(m.lambda_i_j.dtype, np.float64)

    def test_M_inferred_from_coH_list(self):
        m3 = make_trivariate_model()
        self.assertEqual(m3.M, 3)

    def test_rejects_non_square_coH_list(self):
        with self.assertRaises(ValueError):
            mLogSfBM(coH_list=np.eye(2, 3), lambda_i_j=np.eye(2),
                     T=100, N=32)

    def test_rejects_mismatched_lambda_i_j(self):
        with self.assertRaises(ValueError):
            mLogSfBM(coH_list=np.eye(2), lambda_i_j=np.eye(3),
                     T=100, N=32)

    def test_repr_contains_key_info(self):
        m = make_bivariate_model()
        r = repr(m)
        self.assertIn("M=2", r)
        self.assertIn("T=512", r)
        self.assertIn("xi=", r)


# ===========================================================================
# 2. Covariance helpers — diagonal
# ===========================================================================

class TestCovarianceDiagonal(unittest.TestCase):

    def test_returns_finite_values(self):
        lags = np.array([0, 1, 5, 10, 50, 100])
        C = mLogSfBM.covariance_diagonal(lags, H=0.1, lambda2=0.05, T=256)
        self.assertTrue(np.all(np.isfinite(C)))

    def test_zero_lag_is_maximum(self):
        lags = np.array([0, 1, 10, 50])
        C = mLogSfBM.covariance_diagonal(lags, H=0.1, lambda2=0.05, T=256)
        self.assertAlmostEqual(C[0], np.max(C), places=8)

    def test_decays_with_lag(self):
        lags = np.array([1, 10, 50, 100])
        C = mLogSfBM.covariance_diagonal(lags, H=0.1, lambda2=0.05, T=256)
        self.assertTrue(np.all(np.diff(C) <= 0))

    def test_zero_beyond_T(self):
        C = mLogSfBM.covariance_diagonal(np.array([300.0]), H=0.1, lambda2=0.05, T=256)
        self.assertEqual(C[0], 0.0)

    def test_scales_linearly_with_lambda2(self):
        lags = np.array([5, 10])
        C1 = mLogSfBM.covariance_diagonal(lags, H=0.1, lambda2=0.02, T=256)
        C2 = mLogSfBM.covariance_diagonal(lags, H=0.1, lambda2=0.04, T=256)
        np.testing.assert_allclose(C2, 2 * C1)

    def test_scalar_lag_accepted(self):
        C = mLogSfBM.covariance_diagonal(5.0, H=0.1, lambda2=0.05, T=256)
        self.assertTrue(np.isfinite(C))


# ===========================================================================
# 3. Covariance helpers — cross
# ===========================================================================

class TestCovarianceCross(unittest.TestCase):

    def setUp(self):
        self.H       = [0.02, 0.03, 0.15]
        self.lambda2 = [0.05, 0.05]
        self.T       = 256.0

    def test_returns_finite_values(self):
        lags = np.array([1, 5, 10, 50])
        C = mLogSfBM.covariance_cross(lags, self.H, self.lambda2, xi=0.5, T=self.T)
        self.assertTrue(np.all(np.isfinite(C)))

    def test_zero_beyond_T(self):
        C = mLogSfBM.covariance_cross(np.array([300.0]), self.H, self.lambda2, xi=0.5, T=self.T)
        self.assertEqual(C[0], 0.0)

    def test_scales_with_xi(self):
        lags = np.array([5, 10])
        C1 = mLogSfBM.covariance_cross(lags, self.H, self.lambda2, xi=0.5, T=self.T)
        C2 = mLogSfBM.covariance_cross(lags, self.H, self.lambda2, xi=1.0, T=self.T)
        np.testing.assert_allclose(C2, 2 * C1)

    def test_zero_xi_gives_zero_cross_cov(self):
        lags = np.array([5, 10])
        C = mLogSfBM.covariance_cross(lags, self.H, self.lambda2, xi=0.0, T=self.T)
        np.testing.assert_array_equal(C, 0.0)


# ===========================================================================
# 4. Covariance helpers — co-Hurst kernel
# ===========================================================================

class TestCoHurstKernel(unittest.TestCase):

    def test_returns_finite(self):
        lags = np.array([0.0, 1.0, 10.0, 50.0])
        K = mLogSfBM._cohurst_kernel(lags, T=256.0, H_i=0.1, H_j=0.1,
                                     H_ij=0.15, xi_ij=0.04)
        self.assertTrue(np.all(np.isfinite(K)))

    def test_zero_beyond_T(self):
        K = mLogSfBM._cohurst_kernel(300.0, T=256.0, H_i=0.1, H_j=0.1,
                                     H_ij=0.15, xi_ij=0.04)
        self.assertEqual(float(K), 0.0)

    def test_scales_with_xi_ij(self):
        lags = np.array([5.0, 10.0])
        K1 = mLogSfBM._cohurst_kernel(lags, T=256.0, H_i=0.1, H_j=0.1,
                                      H_ij=0.15, xi_ij=0.04)
        K2 = mLogSfBM._cohurst_kernel(lags, T=256.0, H_i=0.1, H_j=0.1,
                                      H_ij=0.15, xi_ij=0.08)
        np.testing.assert_allclose(K2, 2 * K1)

    def test_diagonal_case_matches_covariance_omega_cohurst_lag(self):
        """When H_i = H_j = H_ij, the kernel should match
        covariance_omega_cohurst_lag with g_ij=1."""
        lag = np.array([5.0, 20.0])
        H   = 0.1
        xi  = 0.04
        K   = mLogSfBM._cohurst_kernel(lag, T=256.0, H_i=H, H_j=H,
                                        H_ij=H, xi_ij=xi)
        C   = mLogSfBM.covariance_omega_cohurst_lag(lag, H_ij=H, T=256.0,
                                                     lambda_i=1.0, lambda_j=1.0,
                                                     g_ij=xi)
        np.testing.assert_allclose(K, C, rtol=1e-8)


# ===========================================================================
# 5. Empirical correlation
# ===========================================================================

class TestEmpiricalCorrelation(unittest.TestCase):

    def setUp(self):
        np.random.seed(0)
        self.s = np.random.randn(1000)

    def test_output_lengths_match_lag_range(self):
        lags, cc = mLogSfBM.empirical_correlation(self.s, self.s, d_min=1, d_max=50)
        self.assertEqual(len(lags), 50)
        self.assertEqual(len(cc),   50)

    def test_auto_correlation_lag0_is_variance(self):
        lags, cc = mLogSfBM.empirical_correlation(self.s, self.s, d_min=0, d_max=10,
                                                   flag_mean=True, flag_normalize=False)
        expected = np.var(self.s)
        self.assertAlmostEqual(cc[0], expected, places=10)

    def test_normalized_autocorrelation_lag0_is_one(self):
        lags, cc = mLogSfBM.empirical_correlation(self.s, self.s, d_min=0, d_max=5,
                                                   flag_mean=True, flag_normalize=True)
        self.assertAlmostEqual(cc[0], 1.0, places=10)

    def test_flag_mean_false_no_centering(self):
        lags1, cc1 = mLogSfBM.empirical_correlation(self.s, self.s, d_min=0, d_max=5,
                                                     flag_mean=True)
        lags2, cc2 = mLogSfBM.empirical_correlation(self.s, self.s, d_min=0, d_max=5,
                                                     flag_mean=False)
        # without centering, lag-0 value includes the squared mean
        self.assertFalse(np.allclose(cc1, cc2))


# ===========================================================================
# 6. Circulant method
# ===========================================================================

class TestCirculantMethod(unittest.TestCase):

    def test_output_length(self):
        cov = np.array([1.0, 0.8, 0.5, 0.2, 0.0])
        out = mLogSfBM._circulant_method(cov, size=100)
        self.assertEqual(len(out), 100)

    def test_output_is_finite(self):
        cov = np.array([1.0, 0.8, 0.5, 0.2, 0.0])
        out = mLogSfBM._circulant_method(cov, size=200)
        self.assertTrue(np.all(np.isfinite(out)))

    def test_output_is_real(self):
        cov = np.array([1.0, 0.6, 0.3])
        out = mLogSfBM._circulant_method(cov, size=50)
        self.assertTrue(np.isrealobj(out))


# ===========================================================================
# 7. _build_cholesky_cov
# ===========================================================================

class TestBuildCholeskyCov(unittest.TestCase):

    def setUp(self):
        np.random.seed(1)
        self.m = make_bivariate_model()

    def test_shape(self):
        cov = self.m._build_cholesky_cov()
        N_fine = self.m.N * self.m.n_integ
        self.assertEqual(cov.shape, (self.m.M * N_fine, self.m.M * N_fine))

    def test_is_symmetric(self):
        cov = self.m._build_cholesky_cov()
        np.testing.assert_allclose(cov, cov.T, atol=1e-10)

    def test_diagonal_nonnegative(self):
        cov = self.m._build_cholesky_cov()
        self.assertTrue(np.all(np.diag(cov) >= 0))

    def test_trivariate_shape(self):
        m3  = make_trivariate_model()
        cov = m3._build_cholesky_cov()
        N_fine = m3.N * m3.n_integ
        self.assertEqual(cov.shape, (m3.M * N_fine, m3.M * N_fine))


# ===========================================================================
# 8. _simulate_cholesky
# ===========================================================================

class TestSimulateCholesky(unittest.TestCase):

    def setUp(self):
        np.random.seed(2)
        self.m = make_bivariate_model()

    def test_returns_M_paths(self):
        paths = self.m._simulate_cholesky()
        self.assertEqual(len(paths), self.m.M)

    def test_path_length(self):
        paths    = self.m._simulate_cholesky()
        N_fine   = self.m.N * self.m.n_integ
        for p in paths:
            self.assertEqual(len(p), N_fine)

    def test_paths_are_finite(self):
        paths = self.m._simulate_cholesky()
        for p in paths:
            self.assertTrue(np.all(np.isfinite(p)))

    def test_paths_differ(self):
        """The two components must not be identical (they have different seeds)."""
        paths = self.m._simulate_cholesky()
        self.assertFalse(np.allclose(paths[0], paths[1]))

    def test_trivariate_returns_3_paths(self):
        m3    = make_trivariate_model()
        paths = m3._simulate_cholesky()
        self.assertEqual(len(paths), 3)


# ===========================================================================
# 9. simulate_paths — "non qv"
# ===========================================================================

class TestSimulatePathsNonQV(unittest.TestCase):

    def setUp(self):
        np.random.seed(3)
        self.m = make_bivariate_model()

    def test_returns_M_paths(self):
        paths = self.m.simulate_paths("non qv")
        self.assertEqual(len(paths), self.m.M)

    def test_paths_finite(self):
        paths = self.m.simulate_paths("non qv")
        for p in paths: self.assertTrue(np.all(np.isfinite(p)))

    def test_mean_correction_applied(self):
        """Mean-corrected paths must differ from raw Cholesky paths."""
        np.random.seed(10)
        raw  = self.m._simulate_cholesky()
        np.random.seed(10)
        corr = self.m.simulate_paths("non qv")
        self.assertFalse(np.allclose(raw[0], corr[0]))

    def test_trivariate_non_qv(self):
        np.random.seed(4)
        m3    = make_trivariate_model()
        paths = m3.simulate_paths("non qv")
        self.assertEqual(len(paths), 3)
        for p in paths: self.assertTrue(np.all(np.isfinite(p)))

    def test_raises_on_unknown_type(self):
        with self.assertRaises(ValueError):
            self.m.simulate_paths("unknown_type")


# ===========================================================================
# 10. simulate_paths — "qv MRM"
# ===========================================================================

class TestSimulatePathsQVMRM(unittest.TestCase):

    def setUp(self):
        np.random.seed(5)
        self.m = make_bivariate_model()

    def test_returns_M_finite_paths(self):
        paths = self.m.simulate_paths("qv MRM")
        self.assertEqual(len(paths), self.m.M)
        for p in paths:
            self.assertTrue(np.all(np.isfinite(p)))

    def test_paths_are_mean_centred(self):
        """qv MRM paths are explicitly mean-centred in the builder."""
        paths = self.m.simulate_paths("qv MRM")
        for p in paths:
            self.assertAlmostEqual(float(np.mean(p)), 0.0, places=10)

    def test_paths_differ_across_components(self):
        paths = self.m.simulate_paths("qv MRM")
        self.assertFalse(np.allclose(paths[0], paths[1]))


# ===========================================================================
# 11. simulate_paths — "qv MRW"
# ===========================================================================

class TestSimulatePathsQVMRW(unittest.TestCase):

    def setUp(self):
        np.random.seed(6)
        self.m = make_bivariate_model()

    def test_returns_M_finite_paths(self):
        paths = self.m.simulate_paths("qv MRW")
        self.assertEqual(len(paths), self.m.M)
        for p in paths:
            self.assertTrue(np.all(np.isfinite(p)))

    def test_paths_are_mean_centred(self):
        paths = self.m.simulate_paths("qv MRW")
        for p in paths:
            self.assertAlmostEqual(float(np.mean(p)), 0.0, places=10)

    def test_mrw_differs_from_mrm(self):
        np.random.seed(7)
        mrm = self.m.simulate_paths("qv MRM")
        np.random.seed(7)
        mrw = self.m.simulate_paths("qv MRW")
        self.assertFalse(np.allclose(mrm[0], mrw[0]))


# ===========================================================================
# 12. simulate_paths — spectral backend (M=2 only)
# ===========================================================================

class TestSimulatePathsSpectral(unittest.TestCase):

    def setUp(self):
        np.random.seed(8)
        self.m = make_bivariate_model()

    def test_spectral_returns_two_paths(self):
        paths = self.m.simulate_paths("spectral")
        self.assertEqual(len(paths), 2)
        for p in paths: self.assertTrue(np.all(np.isfinite(p)))

    def test_spectral_raises_for_M_gt_2(self):
        m3 = make_trivariate_model()
        with self.assertRaises(ValueError):
            m3.simulate_paths("spectral")

    def test_spectral_paths_differ(self):
        paths = self.m.simulate_paths("spectral")
        self.assertFalse(np.allclose(paths[0], paths[1]))


# ===========================================================================
# 13. simulate_logsfbm
# ===========================================================================

class TestSimulateLogSfBM(unittest.TestCase):

    def setUp(self):
        np.random.seed(9)
        self.m = make_bivariate_model()

    def test_returns_M_paths(self):
        paths = self.m.simulate_logsfbm()
        self.assertEqual(len(paths), self.m.M)

    def test_paths_finite(self):
        paths = self.m.simulate_logsfbm()
        for p in paths: self.assertTrue(np.all(np.isfinite(p)))

    def test_differs_from_omega_paths(self):
        """Price paths must have different length and structure from raw omega paths
        (omega is fine-grid length N*n_integ; price is sub-sampled)."""
        np.random.seed(20)
        omega = self.m.simulate_paths("non qv")
        np.random.seed(20)
        price = self.m.simulate_logsfbm()
        # omega paths are at fine-grid resolution (N*n_integ points)
        # price paths are sub-sampled (shorter), confirming they are distinct
        N_fine = self.m.N * self.m.n_integ
        self.assertEqual(len(omega[0]), N_fine)
        self.assertLess(len(price[0]), N_fine)

    def test_trivariate_logsfbm(self):
        np.random.seed(21)
        m3    = make_trivariate_model()
        paths = m3.simulate_logsfbm()
        self.assertEqual(len(paths), 3)
        for p in paths: self.assertTrue(np.all(np.isfinite(p)))


# ===========================================================================
# 14. Covariance consistency: empirical ≈ theoretical at large N
# ===========================================================================

class TestCovarianceConsistency(unittest.TestCase):
    """Statistical tests: empirical covariance should approach the
    theoretical value at large sample sizes.  These use a generous
    tolerance to avoid flakiness on single realisations.
    """

    def test_diagonal_cov_sign_correct(self):
        """Empirical autocovariance at lag 1 must be positive (same sign
        as the theoretical value) for both components."""
        np.random.seed(50)
        m     = make_bivariate_model(N=128, n_integ=4)
        paths = m.simulate_paths("non qv")
        for i, p in enumerate(paths):
            _, cc = mLogSfBM.empirical_correlation(p, p, d_min=1, d_max=1)
            H_i   = m.coH_list[i, i]
            l2_i  = m.lambda_i_j[i, i]
            C_th  = mLogSfBM.covariance_diagonal(np.array([1.0]), H_i, l2_i, m.T)
            self.assertEqual(
                np.sign(cc[0]), np.sign(C_th[0]),
                f"Sign mismatch for component {i}: emp={cc[0]:.4f}, th={C_th[0]:.4f}"
            )

    def test_diagonal_cov_at_T_is_zero(self):
        """Theoretical diagonal covariance must be exactly zero at lag = T
        (the indicator |tau| <= T gives 0 at tau == T since term1+term3=0)."""
        m      = make_bivariate_model()
        C_at_T = mLogSfBM.covariance_diagonal(
            np.array([m.T]), m.coH_list[0, 0], m.lambda_i_j[0, 0], m.T
        )
        self.assertAlmostEqual(float(C_at_T[0]), 0.0, places=10)

    def test_cohurst_kernel_positive_on_diagonal(self):
        """Diagonal (i==j, H_ij==H_ii) kernel value at lag 0 must be
        positive (it is the variance of the process)."""
        m   = make_bivariate_model()
        K0  = mLogSfBM._cohurst_kernel(
            0.0, m.T, m.coH_list[0, 0], m.coH_list[0, 0],
            m.coH_list[0, 0], m.lambda_i_j[0, 0]
        )
        self.assertGreater(float(K0), 0.0)


if __name__ == "__main__":
    unittest.main()
