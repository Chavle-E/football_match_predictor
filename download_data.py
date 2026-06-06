"""
download_data.py
----------------
EPL მონაცემების ჩამოტვირთვა (2021-22, 2022-23, 2023-24).

წყარო: football-data.co.uk (GitHub mirror: datasets/football-datasets).
მონაცემები უკვე შედის repo-ში data/ დირექტორიაში, მაგრამ ეს სკრიპტი
საშუალებას გაძლევთ თავიდან ჩამოტვირთოთ ან განაახლოთ.

გაშვება:  python download_data.py
"""

from pathlib import Path
import requests

DATA_DIR = Path(__file__).resolve().parent / "data"
BASE = "https://raw.githubusercontent.com/datasets/football-datasets/master/datasets/premier-league"

SEASONS = {"2122": "E0_2122.csv", "2223": "E0_2223.csv", "2324": "E0_2324.csv"}


def main():
    DATA_DIR.mkdir(exist_ok=True)
    for code, filename in SEASONS.items():
        url = f"{BASE}/season-{code}.csv"
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        (DATA_DIR / filename).write_bytes(resp.content)
        n_rows = resp.text.count("\n")
        print(f"✓ {filename}  ({n_rows - 1} მატჩი)")
    print("მზადაა. შემდეგი: python -m src.train")


if __name__ == "__main__":
    main()
