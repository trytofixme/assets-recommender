import torch
import pandas as pd
import pandas_market_calendars as mcal

from src.datasets.datasets import PairDataset
from src.training.model import LSTMEncoder
from src.training.train import train_pair_model
from src.training.eval import eval_similarity
from src.training.window_encoder import WindowEncoder
from src.utils.path import PathUtils


def main():
    cfg = PathUtils.config("model_config.yaml")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    df = pd.read_csv(PathUtils.data("shares_2018_2025.csv"))
    df["date"] = pd.to_datetime(df["date"])

    cal = mcal.get_calendar("XMOS")
    schedule = cal.schedule(
        start_date="2018-01-01",
        end_date="2025-12-31",
    )

    trading_days = pd.DatetimeIndex(schedule.index).date
    trading_days_set = set(trading_days)

    print("Trading days:", len(trading_days))
    print("First:", trading_days[0], "Last:", trading_days[-1])

    df_msrs = df[df["ticker"] == "MSRS"].copy()
    df_msrs["is_trading_day"] = (
        df_msrs["date"].dt.date.isin(trading_days_set).astype("int8")
    )
    df_msrs = (
        df_msrs
        .sort_values("date")
        .reset_index(drop=True)
    )

    enc_window = WindowEncoder(
        df=df_msrs,
        features=cfg["features"],
        window=cfg["window"]["size"],
        stride=cfg["window"]["stride"],
        noise_std=cfg["augment"]["noise_std"],
        scale_std=cfg["augment"]["scale_std"],
    )

    dataset = PairDataset(enc_window)

    print("Windows:", len(dataset))
    print("Window size:", cfg["window"]["size"])
    print("Num features:", len(cfg["features"]))

    model = LSTMEncoder(
        input_dim=len(cfg["features"]),
        hidden_dim=cfg["model"]["hidden_dim"],
        num_layers=cfg["model"]["num_layers"],
        proj_dim=cfg["model"]["proj_dim"],
        dropout=cfg["model"]["dropout"],
    ).to(device)

    print(model)

    train_pair_model(
        model=model,
        dataset=dataset,
        config=cfg["train"],
        device=device,
    )

    sim = eval_similarity(
        model=model,
        encoder=enc_window,
        k=10,
        device=device,
    )

    print("\nSimilarity matrix:")
    print(sim)


if __name__ == "__main__":
    main()
