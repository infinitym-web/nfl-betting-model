"""
Do QB passing-yards UNDERS beat FanDuel's lines in bad-weather games?

    python3 fetch_props.py      # first: download the props
    python3 analyze_props.py

For each starting QB prop (FanDuel's line and price at bet time, usually
Saturday 10am ET) it finds his actual passing yards from play-by-play, and
compares bad-weather games (NOAA forecast: wind over 15 mph, rain, snow or
below freezing) with calm, dry outdoor games. It also checks how much
FanDuel lowered the line: the line versus the QB's average in his other
games that season.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from tool.odds import american_to_decimal

HERE = Path(__file__).parent


def norm(name):
    return re.sub(r"[^a-z]", "", re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", str(name).lower()))


def main():
    props = pd.read_csv(HERE / "data" / "props_pass_yds.csv")
    pg = pd.read_csv(HERE / "data" / "props_games.csv")
    games = pd.read_csv(HERE / "data" / "games.csv").set_index("game_id")

    # Actual passing yards per QB per game, from play-by-play
    pbp = []
    for season in sorted(pg.season.unique()):
        p = pd.read_parquet(HERE / "data" / "raw_pbp" / f"pbp_{season}.parquet",
                            columns=["game_id", "passer_player_id", "passing_yards", "pass_attempt", "sack"])
        p = p[p.passer_player_id.notna()]
        p["att"] = ((p.pass_attempt == 1) & (p.sack != 1)).astype(int)
        pbp.append(p.groupby(["game_id", "passer_player_id"]).agg(yds=("passing_yards", "sum"), att=("att", "sum")).reset_index())
    qb = pd.concat(pbp)
    qb_games = qb.merge(games[["season"]], left_on="game_id", right_index=True)
    season_tot = qb_games.groupby(["season", "passer_player_id"]).agg(tot=("yds", "sum"), n=("yds", "size"))

    # FanDuel line per player (fall back to another book only to measure lines, never to bet)
    fd = props[props.book == "fanduel"]
    lines = fd.pivot_table(index=["game_id", "player"], columns="side", values=["point", "price"], aggfunc="first")
    lines.columns = [f"{a}_{b}" for a, b in lines.columns]
    lines = lines.reset_index().dropna(subset=["point_under", "price_under"])

    rows = []
    for r in lines.itertuples():
        if r.game_id not in games.index:
            continue
        g = games.loc[r.game_id]
        qid = None
        for side in ("home", "away"):
            if norm(g[f"{side}_qb_name"]) == norm(r.player):
                qid = g[f"{side}_qb_id"]
        if qid is None:
            continue
        a = qb[(qb.game_id == r.game_id) & (qb.passer_player_id == qid)]
        if a.empty or a.att.iloc[0] == 0:
            continue  # didn't play: the bet would be void
        yds = float(a.yds.iloc[0])
        st = season_tot.loc[(g.season, qid)] if (g.season, qid) in season_tot.index else None
        avg_other = (st.tot - yds) / (st.n - 1) if st is not None and st.n > 1 else np.nan
        rows.append(dict(game_id=r.game_id, player=r.player, line=r.point_under, under_price=r.price_under,
                         yds=yds, avg_other=avg_other))
    d = pd.DataFrame(rows).merge(pg[["game_id", "weather", "w_temp", "w_wind", "w_precip", "w_snow"]], on="game_id")
    d["under_won"] = d.yds < d.line
    d["profit"] = np.where(d.yds < d.line, d.under_price.map(american_to_decimal) - 1, np.where(d.yds == d.line, 0, -1))
    d["line_vs_avg"] = d.line - d.avg_other
    d["actual_vs_line"] = d.yds - d.line

    groups = {
        "Calm, dry outdoors": d.weather == "normal",
        "All bad weather": d.weather == "bad",
        "  Wind over 15 mph": (d.weather == "bad") & (d.w_wind > 15),
        "  Rain": (d.weather == "bad") & (d.w_precip > 0.05),
        "  Below freezing": (d.weather == "bad") & (d.w_temp < 32),
        "  Snow": (d.weather == "bad") & (d.w_snow > 0.1),
        "  Wind over 20 mph": (d.weather == "bad") & (d.w_wind > 20),
    }
    print(f"{len(d)} QB passing-yards props with FanDuel lines and results "
          f"({d.game_id.nunique()} games, 2023-2026)\n")
    print(f"{'weather (NOAA forecast)':24s} {'props':>5s} {'under won':>9s} {'ROI':>7s}  {'90% luck range':>17s} "
          f"{'actual-line':>11s} {'line vs QB avg':>14s}")
    rng = np.random.default_rng(0)
    for name, m in groups.items():
        x = d[m]
        if x.empty:
            continue
        boots = [x.profit.to_numpy()[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
        lo, hi = np.percentile(boots, [5, 95])
        print(f"{name:24s} {len(x):5d} {x.under_won.mean():9.1%} {x.profit.mean():+7.1%}  [{lo:+6.1%}, {hi:+6.1%}] "
              f"{x.actual_vs_line.mean():+11.1f} {x.line_vs_avg.mean():+14.1f}")
    print("\nROI = flat 1-unit UNDER bets at FanDuel's price. Break-even at -112 is about 52.8%.")
    print("'line vs QB avg' = FanDuel's line minus the QB's average in his other games that season:")
    print("how much (if at all) the line was lowered for the weather.")
    d.to_csv(HERE / "output" / "props_pass_yds_results.csv", index=False)


if __name__ == "__main__":
    main()
