import numpy as np
import pandas as pd
import yfinance as yf
from pathlib import Path


def _extract_close(df: pd.DataFrame, ticker: str) -> pd.Series:
    """Pull one close series out of a yfinance frame."""
    if isinstance(df.columns, pd.MultiIndex):
        if ("Close", ticker) in df.columns:
            return df[("Close", ticker)]
        level0 = df.columns.get_level_values(0)
        for key in ("Close", "Adj Close"):
            if key in level0:
                sub = df.xs(key, axis=1, level=0)
                if ticker in sub.columns:
                    return sub[ticker]
                return sub.iloc[:, 0]
        return df.iloc[:, 0]
    for key in ("Close", "Adj Close"):
        if key in df.columns:
            col = df[key]
            if isinstance(col, pd.DataFrame):
                if ticker in col.columns:
                    return col[ticker]
                return col.iloc[:, 0]
            return col
    return df.iloc[:, 0]


def load_returns(csv_path, ticker="^GSPC", start="2015-01-01", end=None):
    """Load cached closes or download, return daily log returns in percent."""
    csv_path = Path(csv_path)
    if csv_path.exists():
        df = pd.read_csv(csv_path, parse_dates=["date"], index_col="date")
        if "close" not in df.columns:
            raise ValueError(f"{csv_path} must have a 'close' column")
    else:
        raw = yf.download(ticker, start=start, end=end,
                          auto_adjust=True, progress=False)
        if raw is None or len(raw) == 0:
            raise ValueError(f"no data for {ticker} {start}..{end}")
        close = _extract_close(raw, ticker).dropna()
        if len(close) < 2:
            raise ValueError(f"not enough closes for {ticker}")
        df = pd.DataFrame({"close": close})
        df.index.name = "date"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_path, index_label="date")
    closes = pd.to_numeric(df["close"], errors="coerce").dropna().sort_index()
    if len(closes) < 2:
        raise ValueError("not enough closes to form returns")
    rets = 100.0 * np.log(closes / closes.shift(1)).dropna()
    rets.name = "ret"
    rets.index.name = "date"
    return rets
