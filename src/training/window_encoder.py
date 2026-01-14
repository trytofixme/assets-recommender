import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

class WindowEncoder:
    def __init__(
        self,
        df: pd.DataFrame,
        features: list[str],
        window: int,
        stride: int,
        noise_std: float,
        scale_std: float,
    ):
        self.features = features
        self.window_size = window
        self.stride = stride
        self.noise_std = noise_std
        self.scale_std = scale_std

        self.idx = {f: i for i, f in enumerate(features)}
        self.idx_ret = self.idx["ret_1d"]
        self.idx_trading = self.idx["is_trading_day"]

        d = df.copy()
        d["date"] = pd.to_datetime(d["date"])
        d = d.dropna(subset=features)
        d = d.sort_values("date").reset_index(drop=True)

        self.dates = d["date"].tolist()
        X = d[features].astype(np.float32).values

        mask = np.ones(X.shape[1], bool)
        mask[self.idx_trading] = False

        self.scaler = StandardScaler()
        X[:, mask] = self.scaler.fit_transform(X[:, mask])

        self.X = X
        self.starts = list(range(0, len(X) - window + 1, stride))

    def __len__(self):
        return len(self.starts)

    def window(self, idx: int):
        s = self.starts[idx]
        e = s + self.window_size
        return self.X[s:e]

    def augment(self, x: np.ndarray):
        y = x.copy()
        L = len(y)

        def add(cols, k):
            y[:, cols] += np.random.normal(
                0, self.noise_std * k, size=(L, len(cols))
            )

        def mul(cols, k):
            scale = np.random.normal(
                1.0, self.scale_std * k, size=(1, len(cols))
            )
            y[:, cols] *= scale

        y[:, self.idx_trading] = x[:, self.idx_trading]
        add([self.idx_ret], 1.0)

        return y.astype(np.float32)

    def window_dates(self, idx: int):
        s = self.starts[idx]
        e = s + self.window_size - 1
        return self.dates[s], self.dates[e]
