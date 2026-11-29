"""
Download historical QB passing-yards props (The Odds API, paid; available from May 2023).

    python3 fetch_props.py --dry-run   # count games and credits, download nothing
    python3 fetch_props.py

Which games: outdoor / open-roof games since the 2023 season where NOAA's
forecast (the one available at bet time) showed wind over 15 mph, rain, snow
or below-freezing temperatures, plus a random sample of calm, dry outdoor
games for comparison.

When: the same bet times as the rest of the project - the latest of our weekly
snapshots (Mon 10am / Thu 11am / Sat 10am / Sun 12:45pm ET) that is at least
6 hours before kickoff and within 3.5 days of it. The weather class uses the
NOAA forecast published before that same moment.

Cost: 10 credits per game (one market; up to 10 books count once).
"""
import argparse
import json
import time
import urllib.error
from pathlib import Path

import pandas as pd

from fetch_odds import api_get, MIN_CREDITS_LEFT

HERE = Path(__file__).parent
RAW = HERE / "data" / "props_raw"
URL = ("https://api.the-odds-api.com/v4/historical/sports/americanfootball_nfl/events/{eid}/odds"
       "?markets=player_pass_yds&bookmakers=fanduel,draftkings,betmgm,williamhill_us"
       "&oddsFormat=american&date={date}")
N_NORMAL = 100


def bet_snapshots(games):
    """For each game: event id, bet time and snapshot label."""
    o = pd.read_csv(HERE / "data" / "odds_history.csv",
                    usecols=["event_id", "commence_time", "home_team", "away_team", "season", "snapshot", "snapshot_time"])
    o = o.drop_duplicates(["event_id", "snapshot", "snapshot_time"])
    o["kick"] = pd.to_datetime(o.commence_time)
    o["snap"] = pd.to_datetime(o.snapshot_time)
    lead = o.kick - o.snap
    o = o[(lead >= pd.Timedelta(hours=6)) & (lead <= pd.Timedelta(days=3.5)) & (o.kick >= "2023-08-01")]
    o = o.sort_values("snap").groupby("event_id").tail(1)  # latest qualifying snapshot
    o["gameday"] = o.kick.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    key = games[["game_id", "season", "home_team", "away_team", "gameday", "roof", "result"]]
    return o.merge(key, on=["season", "home_team", "away_team", "gameday"])


def classify(snaps):
    fc = pd.read_csv(HERE / "data" / "weather_forecast_mos.csv")
    s = snaps.merge(fc[["game_id", "snapshot", "w_temp", "w_wind", "w_precip", "w_snow"]],
                    on=["game_id", "snapshot"], how="inner")
    s = s[~s.roof.isin(["dome", "closed"]) & s.result.notna()]
    bad = (s.w_wind > 15) | (s.w_precip > 0.05) | (s.w_snow > 0.1) | (s.w_temp < 32)
    calm = (s.w_wind < 10) & (s.w_precip <= 0.05) & (s.w_temp >= 32)
    s["weather"] = None
    s.loc[bad, "weather"] = "bad"
    normal_ids = s[calm].sample(min(N_NORMAL, int(calm.sum())), random_state=7).index
    s.loc[normal_ids, "weather"] = "normal"
    return s[s.weather.notna()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    games = pd.read_csv(HERE / "data" / "games.csv")
    todo = classify(bet_snapshots(games))
    todo.drop(columns=["kick", "snap"]).to_csv(HERE / "data" / "props_games.csv", index=False)
    RAW.mkdir(parents=True, exist_ok=True)
    need = todo[[not (RAW / f"{g}.json").exists() for g in todo.game_id]]
    print(f"{(todo.weather == 'bad').sum()} bad-weather + {(todo.weather == 'normal').sum()} calm games; "
          f"{len(need)} to download (~{len(need) * 10} credits at most)")
    print("bet snapshot used:", todo.snapshot.value_counts().to_dict())
    if args.dry_run:
        return
    for i, r in enumerate(need.itertuples(), 1):
        try:
            data, left = api_get(URL.format(eid=r.event_id, date=r.snap.strftime("%Y-%m-%dT%H:%M:%SZ")))
        except urllib.error.HTTPError as e:
            print(f"  {r.game_id}: HTTP {e.code}")
            continue
        (RAW / f"{r.game_id}.json").write_text(json.dumps(data))
        if i % 25 == 0 or i == len(need):
            print(f"  {i}/{len(need)} done, {left} credits left", flush=True)
        if 0 <= left < MIN_CREDITS_LEFT:
            print(f"Stopping: only {left} credits left.")
            break
        time.sleep(0.3)

    rows = []
    for f in RAW.glob("*.json"):
        d = json.loads(f.read_text()).get("data") or {}
        for b in d.get("bookmakers", []):
            for m in b.get("markets", []):
                for o in m.get("outcomes", []):
                    rows.append(dict(game_id=f.stem, book=b["key"], player=o.get("description"),
                                     side=o["name"].lower(), point=o.get("point"), price=o["price"]))
    out = pd.DataFrame(rows)
    out.to_csv(HERE / "data" / "props_pass_yds.csv", index=False)
    print(f"Saved {len(out):,} prop prices for {out.game_id.nunique()} games")


if __name__ == "__main__":
    main()
