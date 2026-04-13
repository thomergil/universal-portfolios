import numpy as np
import pandas as pd

from .. import tools
from .olmar import OLMAR


def norm(x):
    if isinstance(x, pd.Series):
        axis = 0
    else:
        axis = 1
    return np.sqrt((x**2).sum(axis=axis))


class RMR(OLMAR):
    """Robust Median Reversion. Strategy exploiting mean-reversion by robust
    L1-median estimator. Practically the same as OLMAR.

    Reference:
        Dingjiang Huang, Junlong Zhou, Bin Li, Steven C.H. Hoi, Shuigeng Zhou
        Robust Median Reversion Strategy for On-Line Portfolio Selection, 2013.
        http://ijcai.org/papers13/Papers/IJCAI13-296.pdf
    """

    PRICE_TYPE = "raw"
    REPLACE_MISSING = True

    def __init__(self, window=5, eps=10.0, tau=0.001):
        """
        :param window: Lookback window.
        :param eps: Constraint on return for new weights on last price (average of prices).
            x * w >= eps for new weights w.
        :param tau: Precision for finding median. Recommended value is around 0.001. Strongly
                    affects algo speed.
        """
        super().__init__(window, eps)
        self.tau = tau

    def step(self, x, last_b, history):
        """Override OLMAR.step() to fix warmup fallback for raw-price algos.

        During warmup (< window+1 rows), use the last price relative as
        prediction — not the last absolute price (which has wrong units).
        Per MATLAB reference rmr_day_weight.m: fallback is data(t1-1,:),
        the last price relative vector.
        """
        if len(history) < self.window + 1:
            if len(history) >= 2:
                x_pred = history.iloc[-1] / history.iloc[-2]
            else:
                x_pred = x  # first period — use current price relative
        else:
            x_pred = self.predict(x, history.iloc[-self.window:])
        return self.update(last_b, x_pred, self.eps)

    def predict(self, x, history):
        """Find L1 median of historical prices (Modified Weiszfeld algorithm).

        Uses the Vardi-Zhang (2000) correction to handle the degenerate case
        where the current estimate coincides with a data point (d_i = 0).
        """
        ZEROTOL = 1e-10
        y = history.median()  # coordinate-wise median as starting point (per MATLAB)
        y_last = None
        while y_last is None or norm(y - y_last) / (norm(y_last) + 1e-15) > self.tau:
            y_last = y
            d = norm(history - y)
            # Vardi-Zhang guard: skip rows where y coincides with a data point
            mask = d >= ZEROTOL
            if not mask.any():
                break  # y is exactly a data point — already at optimum
            d_safe = d[mask]
            hist_safe = history[mask]
            y = hist_safe.div(d_safe, axis=0).sum() / (1.0 / d_safe).sum()
        return y / x


if __name__ == "__main__":
    tools.quickrun(RMR())
