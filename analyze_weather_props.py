"""
How does weather change the stats that player and team props are built on?

    python3 analyze_weather_props.py

For every team in every game 2010-2026 it compares what the offense actually
did with what you'd EXPECT from that team's offense and its opponent's defense
in their OTHER games that season (roughly how a prop line is set):

    expected = team's offense average + opponent's defense-allowed average - league average

Then groups by weather. "Below expected" is the share of team-games that came
in under expectation - close to how often an UNDER on that stat would cash if
the line ignored the weather.

Two weather versions:
  recorded  the weather at kickoff (2010-2026, most games)
  forecast  NOAA's forecast issued about a day before (2020-2026) - what you can bet on
Kicking is measured per kick: make rate vs the league-wide make rate at that distance.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
SEASONS = range(2010, 2027)

STATS = {  # column: label
    "pass_yds": "Passing yards", "pass_att": "Pass attempts", "comp_pct": "Completion %",
    "ypa": "Yards per attempt", "pass_td": "Passing TDs", "sacks": "Sacks taken",
    "ints": "Interceptions", "rush_att": "Rush attempts", "rush_yds": "Rushing yards",
    "fumbles_lost": "Fumbles lost", "turnovers": "Turnovers", "fg_att": "Field goal attempts",
    "punts": "Punts", "points": "Points scored",
}


def team_games():
    cols = ["game_id", "season", "posteam", "defteam", "play_type", "pass_attempt", "sack", "complete_pass",
            "passing_yards", "pass_touchdown", "interception", "rush_attempt", "rushing_yards",
            "fumble_lost", "field_goal_attempt", "field_goal_result", "kick_distance",
            "punt_attempt", "qb_scramble"]
    frames, kicks = [], []
    for y in SEASONS:
        f = HERE / "data" / "raw_pbp" / f"pbp_{y}.parquet"
        if not f.exists():
            continue
        p = pd.read_parquet(f, columns=cols)
        p = p[p.posteam.notna()]
        p["att"] = ((p.pass_attempt == 1) & (p.sack != 1)).astype(int)
        g = p.groupby(["game_id", "season", "posteam", "defteam"]).agg(
            pass_att=("att", "sum"), comp=("complete_pass", "sum"), pass_yds=("passing_yards", "sum"),
            pass_td=("pass_touchdown", "sum"), sacks=("sack", "sum"), ints=("interception", "sum"),
            rush_att=("rush_attempt", "sum"), rush_yds=("rushing_yards", "sum"),
            fumbles_lost=("fumble_lost", "sum"), fg_att=("field_goal_attempt", "sum"),
            punts=("punt_attempt", "sum")).reset_index()
        frames.append(g)
        k = p[p.field_goal_attempt == 1][["game_id", "kick_distance", "field_goal_result"]].dropna()
        kicks.append(k)
    tg = pd.concat(frames, ignore_index=True)
    tg["comp_pct"] = tg.comp / tg.pass_att.replace(0, np.nan) * 100
    tg["ypa"] = tg.pass_yds / tg.pass_att.replace(0, np.nan)
    tg["turnovers"] = tg.ints + tg.fumbles_lost
    return tg, pd.concat(kicks, ignore_index=True)


def add_expected(tg, stat):
    """Leave-this-game-out season averages for the offense and the opposing defense."""
    off = tg.groupby(["season", "posteam"])[stat].agg(["sum", "count"])
    dfn = tg.groupby(["season", "defteam"])[stat].agg(["sum", "count"])
    lg = tg.groupby("season")[stat].mean()
    o = off.reindex(list(zip(tg.season, tg.posteam))).to_numpy()
    d = dfn.reindex(list(zip(tg.season, tg.defteam))).to_numpy()
    x = tg[stat].to_numpy()
    off_loo = (o[:, 0] - x) / (o[:, 1] - 1)
    def_loo = (d[:, 0] - x) / (d[:, 1] - 1)
    return off_loo + def_loo - tg.season.map(lg).to_numpy()


def buckets(df, temp, wind, precip, snow, indoor):
    out = df.is_indoor == 0
    return {
        "Indoors": indoor,
        "Outdoors, calm and dry": out & (wind < 10) & (precip <= 0.05) & (temp >= 32),
        "Wind 10-15 mph": out & wind.between(10, 15) & (precip <= 0.05),
        "Wind over 15 mph": out & (wind > 15) & (precip <= 0.05),
        "Rain": out & (precip > 0.05) & (snow <= 0.1),
        "Snow": out & (snow > 0.1),
        "Below freezing, dry": out & (temp < 32) & (precip <= 0.05),
    }


def main():
    games = pd.read_csv(HERE / "data" / "games.csv")
    games = games[games.season.isin(SEASONS) & games.result.notna()]
    tg, kicks = team_games()
    tg = tg[tg.game_id.isin(games.game_id)].copy()
    sc = games.set_index("game_id")
    is_home = tg.posteam == tg.game_id.map(sc.home_team)
    tg["points"] = np.where(is_home, tg.game_id.map(sc.home_score), tg.game_id.map(sc.away_score))
    for s in STATS:
        tg[f"exp_{s}"] = add_expected(tg, s)

    rec = pd.read_csv(HERE / "data" / "weather.csv").drop_duplicates("game_id").set_index("game_id")
    roof = games.set_index("game_id").roof
    tg["is_indoor"] = tg.game_id.map(roof).isin(["dome", "closed"]).astype(int)
    for c in ("w_temp", "w_wind", "w_precip", "w_snow"):
        tg[c] = tg.game_id.map(rec[c])

    fc = pd.read_csv(HERE / "data" / "weather_forecast_mos.csv")
    fc = fc[fc.snapshot == "late"].set_index("game_id")  # issued ~36h before kickoff
    for c in ("w_temp", "w_wind", "w_precip", "w_snow"):
        tg[f"f_{c}"] = tg.game_id.map(fc[c])

    pd.set_option("display.width", 220)
    for label, prefix in (("RECORDED WEATHER, 2010-2026", ""), ("NOAA FORECAST ~1 DAY AHEAD, 2020-2026", "f_")):
        d = tg if not prefix else tg[tg[f"{prefix}w_temp"].notna() | (tg.is_indoor == 1)]
        d = d[d.season >= (2010 if not prefix else 2020)]
        b = buckets(d, d[f"{prefix}w_temp"], d[f"{prefix}w_wind"], d[f"{prefix}w_precip"].fillna(0),
                    d[f"{prefix}w_snow"].fillna(0), d.is_indoor == 1)
        print(f"\n=== {label}: actual minus expected, per team per game ===")
        print("    (in brackets: share of team-games BELOW expectation; 50% = no effect)")
        rows = []
        for name, m in b.items():
            r = {"weather": name, "team-games": int(m.sum())}
            for s, lab in STATS.items():
                diff = (d.loc[m, s] - d.loc[m, f"exp_{s}"]).dropna()
                below = (d.loc[m, s] < d.loc[m, f"exp_{s}"]).mean()
                fmt = "{:+.1f}" if s in ("pass_yds", "rush_yds", "comp_pct", "points") else "{:+.2f}"
                r[lab] = f"{fmt.format(diff.mean())} [{below:.0%}]"
            rows.append(r)
        t = pd.DataFrame(rows).set_index("weather").T
        print(t.to_string())

    # Kicking: per kick, make rate vs league rate at that distance
    kicks = kicks[kicks.game_id.isin(tg.game_id)].copy()
    kicks["made"] = (kicks.field_goal_result == "made").astype(float)
    kicks["dist"] = pd.cut(kicks.kick_distance, [0, 29, 39, 49, 70], labels=["<30", "30-39", "40-49", "50+"])
    league = kicks.groupby("dist", observed=True).made.mean()
    kicks["exp"] = kicks.dist.map(league).astype(float)
    g1 = tg.drop_duplicates("game_id").set_index("game_id")
    for c in ("is_indoor", "w_temp", "w_wind", "w_precip", "w_snow"):
        kicks[c] = kicks.game_id.map(g1[c])
    b = buckets(kicks, kicks.w_temp, kicks.w_wind, kicks.w_precip.fillna(0), kicks.w_snow.fillna(0), kicks.is_indoor == 1)
    print("\n=== FIELD GOALS (recorded weather, 2010-2026): make rate vs league rate at the same distance ===")
    rows = []
    for name, m in b.items():
        k = kicks[m]
        r = {"weather": name, "kicks": len(k), "made": f"{k.made.mean():.1%}",
             "expected": f"{k.exp.mean():.1%}", "vs expected": f"{(k.made - k.exp).mean() * 100:+.1f} pts",
             "share 50+ yds": f"{(k.dist == '50+').mean():.0%}"}
        for dist in ("40-49", "50+"):
            kd = k[k.dist == dist]
            r[f"{dist} made"] = f"{kd.made.mean():.0%} (n={len(kd)})" if len(kd) else "-"
        rows.append(r)
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nLeague make rate by distance:", {k: f"{v:.0%}" for k, v in league.items()})


if __name__ == "__main__":
    main()
