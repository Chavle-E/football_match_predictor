"""
data_loader.py
--------------
EPL მონაცემების ჩატვირთვა და გაერთიანება.

მონაცემთა წყარო: football-data.co.uk
GitHub mirror: datasets/football-datasets (Premier League)

თითო სეზონი = 380 მატჩი. 3 სეზონი (2021-24) = 1,140 მატჩი.
"""

from pathlib import Path
import pandas as pd

# პროექტის root დირექტორია (ამ ფაილიდან ერთი დონით ზემოთ)
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

# სეზონის ფაილების რუკა
SEASON_FILES = {
    "2021-22": "E0_2122.csv",
    "2022-23": "E0_2223.csv",
    "2023-24": "E0_2324.csv",
}

# მოდელისთვის საჭირო მინიმალური სვეტები
USE_COLUMNS = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]


def load_data(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """ჩატვირთავს სამივე სეზონს და აბრუნებს ერთიან DataFrame-ს."""
    frames = []
    for season, filename in SEASON_FILES.items():
        path = data_dir / filename
        if not path.exists():
            raise FileNotFoundError(
                f"ფაილი ვერ მოიძებნა: {path}\n"
                f"ჩამოტვირთეთ მონაცემები ან გაუშვით download_data.py"
            )
        df = pd.read_csv(path, usecols=lambda c: c in USE_COLUMNS)
        df["Season"] = season
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    # ვალიდური სტრიქონები (FTR უნდა იყოს H/D/A)
    data = data[data["FTR"].isin(["H", "D", "A"])].reset_index(drop=True)
    return data


def train_test_split_by_season(df: pd.DataFrame):
    """
    Train: 2021-22 + 2022-23 (760 მატჩი)
    Test:  2023-24 (380 მატჩი)

    დროზე დაფუძნებული split — ვერ ვიყენებთ მომავალ მონაცემებს წარსულის
    პროგნოზისთვის (data leakage-ის თავიდან აცილება).
    """
    train = df[df["Season"].isin(["2021-22", "2022-23"])].reset_index(drop=True)
    test = df[df["Season"] == "2023-24"].reset_index(drop=True)
    return train, test


if __name__ == "__main__":
    data = load_data()
    print(f"სულ მატჩი: {len(data)}")
    print(f"სეზონები: {sorted(data['Season'].unique())}")
    print(f"უნიკალური გუნდი: {data['HomeTeam'].nunique()}")
    print("შედეგების განაწილება:")
    print(data["FTR"].value_counts(normalize=True).round(3))
