"""Linear-Gaussian state-space model with the Kalman filter.

State:        x_t = F x_{t-1} + w_t,   w_t ~ N(0, Q)
Observation:  y_t = H x_t + v_t,       v_t ~ N(0, R)

The filter runs over the observed series; forecasts propagate the last filtered
state without further corrections.

References
----------
Kalman, R. E. (1960). A new approach to linear filtering and prediction problems.
    Journal of Basic Engineering, 82(1), 35-45.
Durbin, J., & Koopman, S. J. (2012). Time Series Analysis by State Space Methods, ch. 4.
"""
import numpy as np


class KalmanFilterModel:
    """Kalman filter for a univariate series with a fixed, known state-space form.

    Parameters
    ----------
    F : array (n, n)
        State transition matrix.
    H : array (1, n)
        Observation matrix.
    Q, R : array (n, n) and (1, 1), optional
        Process and observation noise covariances (identity by default).
    P, x0 : array (n, n) and (n, 1), optional
        Covariance (identity) and mean (zero) of the initial state.
    """

    def __init__(self, F, H, Q=None, R=None, P=None, x0=None):
        self.F = np.atleast_2d(np.asarray(F, dtype=float))
        self.H = np.atleast_2d(np.asarray(H, dtype=float))
        n_states, n_obs = self.F.shape[0], self.H.shape[0]

        def given_or(value, default):
            return default if value is None else np.asarray(value, dtype=float)

        self.Q = given_or(Q, np.eye(n_states))
        self.R = given_or(R, np.eye(n_obs))
        self.cov = given_or(P, np.eye(n_states))                    # state covariance
        self.state = given_or(x0, np.zeros((n_states, 1))).reshape(n_states, 1)

    def _propagate(self, state, cov):
        """One step ahead without an observation."""
        return self.F @ state, self.F @ cov @ self.F.T + self.Q

    def fit(self, series):
        """Filter the observations in ``series``; the state afterwards is the forecast origin."""
        eye = np.eye(len(self.F))
        for y in np.asarray(series, dtype=float).ravel():
            state, cov = self._propagate(self.state, self.cov)
            innovation_cov = self.H @ cov @ self.H.T + self.R
            gain = np.linalg.solve(innovation_cov.T, (cov @ self.H.T).T).T
            self.state = state + gain @ (y - self.H @ state)
            shrink = eye - gain @ self.H                            # Joseph form keeps cov symmetric
            self.cov = shrink @ cov @ shrink.T + gain @ self.R @ gain.T
        return self

    def _forecast(self, horizon):
        """Means and variances of the next ``horizon`` observations."""
        state, cov, means, variances = self.state, self.cov, [], []
        for _ in range(horizon):
            state, cov = self._propagate(state, cov)
            means.append((self.H @ state).item())
            variances.append((self.H @ cov @ self.H.T + self.R).item())
        return np.array(means), np.array(variances)

    def predict(self, horizon):
        return self._forecast(horizon)[0]

    def predict_variance(self, horizon):
        return self._forecast(horizon)[1]
