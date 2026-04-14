import numpy as np

from .. import tools
from ..algo import Algo


class Anticor(Algo):
    """Anticor (anti-correlation) is a heuristic portfolio selection algorithm.
    It adopts the consistency of positive lagged cross-correlation and negative
    autocorrelation to adjust the portfolio. Eventhough it has no known bounds and
    hence is not considered to be universal, it has very strong empirical results.

    Reference:
        A. Borodin, R. El-Yaniv, and V. Gogan.  Can we learn to beat the best stock, 2005.
        http://www.cs.technion.ac.il/~rani/el-yaniv-papers/BorodinEG03.pdf
    """

    def __init__(self, window=30, **kwargs):
        """
        :param window: Window parameter.
        :param kwargs: Accepted but ignored for backward compatibility (e.g. c_version).
        """
        super().__init__()
        self.window = window

    def weights(self, X):
        window = self.window
        n, m = X.shape
        weights = 1.0 / m * np.ones((n, m))

        # Bug 1 fix: paper defines LX1 and LX2 as LOG of price relatives.
        # Apply log transform before computing correlations and means.
        log_port = np.log(X)

        # Bug 2 fix: paper specifies Mcor(i,j) = corr(LX1_col_i, LX2_col_j)
        # where LX1 is the older window and LX2 is the more recent window.
        # rolling_corr(x, y) computes corr(x_col_i, y_col_j), so:
        #   x = port.shift(window)  → the older (LX1) window
        #   y = port                → the more recent (LX2) window
        CORR, EX, EX2 = tools.rolling_corr(log_port.shift(window), log_port, window=window)

        for t in range(n - 1):
            M = CORR[t, :, :]
            # Bug 2 fix (continued): mu should come from the recent window (LX2).
            mu = EX2[t, :]

            # Bug 3 fix: use post-drift weights b_hat_t.
            # b_hat_t(i) = weights[t,i] * x[t,i] / (weights[t,:] · x[t,:])
            x_t = X.values[t, :]
            portfolio_return = np.dot(weights[t, :], x_t)
            if portfolio_return > 0:
                b_hat = weights[t, :] * x_t / portfolio_return
            else:
                b_hat = weights[t, :].copy()

            # claim[i,j] is claim from stock i to j
            claim = np.zeros((m, m))

            for i in range(m):
                for j in range(m):
                    if i == j:
                        continue

                    # Bug 5 fix: paper uses mu[i] >= mu[j] (not strictly >).
                    # Tolerance: _convert_prices introduces ~1e-17 noise in
                    # price relatives.  Without tolerance, two stocks with
                    # nearly identical mu can produce asymmetric claims
                    # depending on floating-point rounding.
                    if mu[i] >= mu[j] - 1e-10 and M[i, j] > 0:
                        claim[i, j] += M[i, j]
                        # autocorrelation
                        if M[i, i] < 0:
                            claim[i, j] += abs(M[i, i])
                        if M[j, j] < 0:
                            claim[i, j] += abs(M[j, j])

            # calculate transfer using post-drift weights (Bug 3 fix)
            transfer = claim * 0.0
            for i in range(m):
                total_claim = sum(claim[i, :])
                if total_claim != 0:
                    transfer[i, :] = b_hat[i] * claim[i, :] / total_claim

            # update weights
            new_w = b_hat + np.sum(transfer, axis=0) - np.sum(transfer, axis=1)
            # Clip and renormalize: post-drift transfers can produce tiny
            # negatives due to b_hat_t(i) > b_t(i) when a stock appreciated.
            new_w = np.maximum(new_w, 0.0)
            w_sum = new_w.sum()
            weights[t + 1, :] = new_w / w_sum if w_sum > 0 else np.ones(m) / m

        return weights


if __name__ == "__main__":
    tools.quickrun(Anticor())
