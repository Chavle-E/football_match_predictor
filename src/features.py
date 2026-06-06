"""
features.py
-----------
Feature engineering — გუნდების ისტორიული სტატისტიკის გამოთვლა და
თითო მატჩისთვის feature ვექტორის აგება.

ეს მოდული საერთოა train.py-სა და api.py-სთვის, რაც უზრუნველყოფს, რომ
პროგნოზირებისას ზუსტად იგივე feature-ები გამოითვალოს, რაც ვარჯიშისას
(train/serve skew-ის თავიდან აცილება).

idea: მატჩის feature-ები მთლიანად გამომდინარეობს ორი გუნდის სახელიდან —
რადგან გუნდების სტატისტიკა წინასწარ არის დათვლილი train მონაცემებზე.
ამიტომ API-ს მხოლოდ home_team და away_team სჭირდება.
"""

from __future__ import annotations
import pandas as pd

# feature-ების ფიქსირებული რიგი (train და serve ერთნაირად უნდა იყენებდეს)
FEATURE_NAMES = [
    "home_win_rate",     # მასპინძლის მოგების % სახლში
    "home_draw_rate",    # მასპინძლის ფრის % სახლში
    "home_gf",           # მასპინძლის საშ. გატანილი გოლი სახლში
    "home_ga",           # მასპინძლის საშ. გაშვებული გოლი სახლში
    "away_win_rate",     # სტუმრის მოგების % გასვლაზე
    "away_draw_rate",    # სტუმრის ფრის % გასვლაზე
    "away_gf",           # სტუმრის საშ. გატანილი გოლი გასვლაზე
    "away_ga",           # სტუმრის საშ. გაშვებული გოლი გასვლაზე
    "win_rate_diff",     # ძალთა სხვაობა (home_win_rate - away_win_rate)
    "goal_diff_expect",  # მოსალოდნელი გოლთა სხვაობა
]

CLASS_LABELS = ["H", "D", "A"]  # კლასების ფიქსირებული რიგი
LABEL_NAMES = {"H": "Home Win", "D": "Draw", "A": "Away Win"}


def build_team_stats(train_df: pd.DataFrame) -> dict:
    """
    თითო გუნდისთვის ითვლის home და away სტატისტიკას მხოლოდ train მონაცემებზე.
    აბრუნებს dict-ს: {team_name: {home_win_rate, home_gf, ...}}.
    """
    stats: dict[str, dict] = {}
    teams = sorted(set(train_df["HomeTeam"]) | set(train_df["AwayTeam"]))

    for team in teams:
        home = train_df[train_df["HomeTeam"] == team]
        away = train_df[train_df["AwayTeam"] == team]

        s = {}
        # --- სახლის (Home) სტატისტიკა ---
        if len(home) > 0:
            s["home_win_rate"] = (home["FTR"] == "H").mean()
            s["home_draw_rate"] = (home["FTR"] == "D").mean()
            s["home_gf"] = home["FTHG"].mean()
            s["home_ga"] = home["FTAG"].mean()
        else:
            s.update(home_win_rate=0.0, home_draw_rate=0.0, home_gf=0.0, home_ga=0.0)

        # --- გასვლის (Away) სტატისტიკა ---
        if len(away) > 0:
            s["away_win_rate"] = (away["FTR"] == "A").mean()
            s["away_draw_rate"] = (away["FTR"] == "D").mean()
            s["away_gf"] = away["FTAG"].mean()
            s["away_ga"] = away["FTHG"].mean()
        else:
            s.update(away_win_rate=0.0, away_draw_rate=0.0, away_gf=0.0, away_ga=0.0)

        stats[team] = {k: round(float(v), 4) for k, v in s.items()}

    # ლიგის საშუალო — fallback უცნობი (ახლადამოსული) გუნდისთვის
    stats["__LEAGUE_AVG__"] = _league_average(stats)
    return stats


def _league_average(stats: dict) -> dict:
    keys = ["home_win_rate", "home_draw_rate", "home_gf", "home_ga",
            "away_win_rate", "away_draw_rate", "away_gf", "away_ga"]
    avg = {}
    for k in keys:
        vals = [v[k] for t, v in stats.items() if t != "__LEAGUE_AVG__"]
        avg[k] = round(sum(vals) / len(vals), 4) if vals else 0.0
    return avg


def _get(stats: dict, team: str) -> dict:
    """გუნდის სტატისტიკა; უცნობი გუნდისთვის ლიგის საშუალო."""
    return stats.get(team, stats["__LEAGUE_AVG__"])


def match_features(home_team: str, away_team: str, stats: dict) -> list[float]:
    """ერთი მატჩის feature ვექტორი (FEATURE_NAMES-ის რიგით)."""
    h = _get(stats, home_team)
    a = _get(stats, away_team)

    win_rate_diff = h["home_win_rate"] - a["away_win_rate"]
    # მოსალოდნელი გოლთა სხვაობა: (მასპ. შეტევა vs სტუმრის დაცვა) - (სტუმრის შეტევა vs მასპ. დაცვა)
    goal_diff_expect = (h["home_gf"] - a["away_ga"]) - (a["away_gf"] - h["home_ga"])

    return [
        h["home_win_rate"], h["home_draw_rate"], h["home_gf"], h["home_ga"],
        a["away_win_rate"], a["away_draw_rate"], a["away_gf"], a["away_ga"],
        round(win_rate_diff, 4), round(goal_diff_expect, 4),
    ]


def build_feature_matrix(df: pd.DataFrame, stats: dict):
    """DataFrame-ს გადააქცევს feature მატრიცად (X) და target-ად (y)."""
    X = [match_features(r.HomeTeam, r.AwayTeam, stats) for r in df.itertuples()]
    y = df["FTR"].tolist()
    return X, y
