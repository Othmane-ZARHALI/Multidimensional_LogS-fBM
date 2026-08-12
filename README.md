# mLog-SfBM

**Multivariate Log-Stationary Fractional Brownian Motion**

Python implementation of the **multivariate Log-SfBM (mLog-SfBM)** model introduced in:

> O. Zarhali, E. Bacry and J.-F. Muzy,  
> *From rough to multifractal multidimensional volatility: A multidimensional Log S-fBM model*, 2026.

The model extends Log-SfBM to the multivariate setting through a **co-Hurst matrix** $H$ and a **co-intermittency matrix** $\Lambda$, allowing marginal and cross-sectional rough and multifractal dynamics.

## Model

For each component $i$, the log-volatility process $\omega_i(t)$ is Gaussian with covariance

$$
\mathrm{Cov}\left(\omega_i(t),\omega_i(t+\tau)\right)
=
\frac{\lambda_i^2}{2H_i(1-2H_i)}
\left[
1-\left(\frac{|\tau|}{T}\right)^{2H_i}
\right]
\mathbf{1}_{\{|\tau|<T\}}.
$$

The multivariate model is characterized by the **co-Hurst matrix**

$$
H = (H_{ij})_{i,j=1}^M
$$

and the **co-intermittency matrix**

$$
\Lambda = (\Lambda_{ij})_{i,j=1}^M.
$$

The diagonal elements satisfy

$$
H_{ii}=H_i,
\qquad
\Lambda_{ii}=\lambda_i^2.
$$

The off-diagonal entries $H_{ij}$ and $\Lambda_{ij}$ control cross-component scaling and intermittency.

### Cross-covariance kernel

The general cross-covariance kernel used by the Cholesky implementation is

$$
C_{ij}(\tau)
=
\xi_{ij}
\left[
\frac{1}{2H_{ij}}
-
\frac{1}{H_i+H_j}
+
\frac{|\tau|}{T}
\left(
-\frac{1}{2H_{ij}-1}
+
\frac{1}{H_i+H_j-1}
\right)
+
\left(\frac{|\tau|}{T}\right)^{2H_{ij}}
\left(
\frac{1}{2H_{ij}-1}
-
\frac{1}{2H_{ij}}
\right)
\right]
\mathbf{1}_{\{|\tau|\leq T\}}.
$$

### Mean correction

The Gaussian field is mean-corrected according to

$$
\omega_i^c(t)
=
\omega_i(t)
-
\frac{\lambda_i^2}{4H_i(1-2H_i)}.
$$

so that

$$
\mathrm{E}\left[\exp\left(\omega_i^c(t)\right)\right]
=
1.
$$

## Features

- Multidimensional Log-SfBM simulation
- FFT spectral simulation for $M=2$
- Cholesky simulation for arbitrary $M$
- Theoretical covariance kernels
- MRM and MRW volatility simulations
- Empirical covariance diagnostics
- Simulation tools for GMM calibration

## Quick start

```python
import numpy as np
from mLogSfBM_Model.mLogSfBM_Class import mLogSfBM

H = np.array([
    [0.10, 0.15],
    [0.15, 0.10]
])

Lambda = np.array([
    [0.02, 0.015],
    [0.015, 0.02]
])

model = mLogSfBM(
    coH_list=H,
    lambda_i_j=Lambda,
    T=1000,
    N=1024
)

paths = model.simulate_paths("spectral")=
\xi_{ij}
\left[
\frac{1}{2H_{ij}}
-
\frac{1}{H_i+H_j}
+
\frac{|\tau|}{T}
\left(
-\frac{1}{2H_{ij}-1}
+
\frac{1}{H_i+H_j-1}
\right)
+
\left(\frac{|\tau|}{T}\right)^{2H_{ij}}
\left(
\frac{1}{2H_{ij}-1}
-
\frac{1}{2H_{ij}}
\right)
\right]
\mathbf{1}_{\{|\tau|\leq T\}}.
$$

### Mean correction

The Gaussian field is mean-corrected according to

$$
\omega_i^c(t)
=
\omega_i(t)
-
\frac{\lambda_i^2}{4H_i(1-2H_i)}.
$$

This normalization gives

$$
\mathrm{E}\left[\exp\left(\omega_i^c(t)\right)\right]
=
1.
$$

## Features

- Multidimensional Log-SfBM simulation
- FFT spectral simulation for $M=2$
- Cholesky simulation for arbitrary $M$
- Theoretical covariance kernels
- MRM and MRW volatility simulations
- Empirical covariance diagnostics
- Simulation tools for GMM calibration

## Quick start

```python
import numpy as np
from mLogSfBM_Model.mLogSfBM_Class import mLogSfBM

H = np.array([
    [0.10, 0.15],
    [0.15, 0.10]
])

Lambda = np.array([
    [0.02, 0.015],
    [0.015, 0.02]
])

model = mLogSfBM(
    coH_list=H,
    lambda_i_j=Lambda,
    T=1000,
    N=1024
)

paths = model.simulate_paths("spectral")
