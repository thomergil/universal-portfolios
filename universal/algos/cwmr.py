import numpy as np
import scipy.stats
from numpy import diag, log, sqrt, trace
from numpy.linalg import inv

from .. import tools
from ..algo import Algo


class CWMR(Algo):
    """Confidence weighted mean reversion.

    Reference:
        B. Li, S. C. H. Hoi, P.L. Zhao, and V. Gopalkrishnan.
        Confidence weighted mean reversion strategy for online portfolio selection, 2013.
        http://jmlr.org/proceedings/papers/v15/li11b/li11b.pdf
    """

    PRICE_TYPE = "ratio"
    REPLACE_MISSING = True

    def __init__(self, eps=-0.5, confidence=0.95):
        """
        :param eps: Mean reversion threshold (expected return on current day must be lower
                    than this threshold). Recommended value is -0.5.
        :param confidence: Confidence parameter for profitable mean reversion portfolio.
                    Recommended value is 0.95.
        """
        super().__init__()

        # input check
        if not (0 <= confidence <= 1):
            raise ValueError("confidence must be from interval [0,1]")

        self.eps = eps
        self.theta = scipy.stats.norm.ppf(confidence)

    def init_weights(self, columns):
        m = len(columns)
        return np.ones(m) / m

    def init_step(self, X):
        m = X.shape[1]
        self.sigma = np.eye(m) / m**2

    def step(self, x, last_b, history):
        # initialize
        m = len(x)
        mu = np.asarray(last_b, dtype=float).reshape(-1, 1)
        sigma = self.sigma
        theta = self.theta
        eps = self.eps
        x = np.asarray(x, dtype=float).reshape(-1, 1)

        # 4. Calculate the following variables
        M = (mu.T @ x).item()
        V = (x.T @ sigma @ x).item()
        x_upper = np.sum(np.diag(sigma) * x.ravel()) / trace(sigma)

        # 5. Update the portfolio distribution
        mu, sigma = self.update(x, x_upper, mu, sigma, M, V, theta, eps)

        # 6. Normalize mu and sigma
        mu = tools.simplex_proj(mu.ravel())
        sigma = sigma / (m**2 * trace(sigma))
        self.sigma = sigma
        return mu

    def update(self, x, x_upper, mu, sigma, M, V, theta, eps):
        # lambda from equation 7
        foo = (V - x_upper * (x.T @ np.sum(sigma, axis=1, keepdims=True)).item()) / M**2 + V * theta**2 / 2.0
        a = foo**2 - V**2 * theta**4 / 4
        b = 2 * (eps - log(M)) * foo
        c = (eps - log(M)) ** 2 - V * theta**2

        if a != 0:
            discriminant = b**2 - 4 * a * c
            if discriminant < 0:
                lam = max(0, -b / (2.0 * a))
            else:
                sq = sqrt(discriminant)
                lam = max(0, (-b + sq) / (2.0 * a), (-b - sq) / (2.0 * a))
        elif b != 0:
            lam = max(0, -c / b)
        else:
            lam = 0
        # bound it due to numerical problems
        lam = min(lam, 1e7)

        # update mu and sigma
        U_sqroot = 0.5 * (-lam * theta * V + sqrt(lam**2 * theta**2 * V**2 + 4 * V))
        mu = mu - lam * sigma @ (x - x_upper) / M
        diag_x2 = np.diag(x.ravel() ** 2)
        tmp_sigma = inv(inv(sigma) + theta * lam / U_sqroot * diag_x2)
        if np.all(np.isfinite(tmp_sigma)):
            sigma = tmp_sigma
        return mu, sigma


class CWMR_VAR(CWMR):
    """First variant of a CWMR outlined in original article. It is
    only approximation to the posted problem."""

    def update(self, x, x_upper, mu, sigma, M, V, theta, eps):
        # lambda from equation 7
        foo = (V - x_upper * (x.T @ np.sum(sigma, axis=1, keepdims=True)).item()) / M**2
        a = 2 * theta * V * foo
        b = foo + 2 * theta * V * (eps - log(M))
        c = eps - log(M) - theta * V

        if a != 0:
            discriminant = b**2 - 4 * a * c
            if discriminant < 0:
                lam = max(0, -b / (2.0 * a))
            else:
                sq = sqrt(discriminant)
                lam = max(0, (-b + sq) / (2.0 * a), (-b - sq) / (2.0 * a))
        elif b != 0:
            lam = max(0, -c / b)
        else:
            lam = 0
        # bound it due to numerical problems
        lam = min(lam, 1e7)

        # update mu and sigma
        mu = mu - lam * sigma @ (x - x_upper) / M
        diag_x2 = np.diag(x.ravel() ** 2)
        tmp_sigma = inv(inv(sigma) + 2 * lam * theta * diag_x2)
        if np.all(np.isfinite(tmp_sigma)):
            sigma = tmp_sigma
        return mu, sigma


# use case
if __name__ == "__main__":
    tools.quickrun(CWMR())
