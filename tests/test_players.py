import pandas as pd

from src.sources.players import parse_fbref_standard, parse_understat_players


def test_understat_players():
    raw = [{"id": "1250", "player_name": "Mohamed Salah", "games": "38", "time": "3371", "goals": "29",
            "xG": "26.5", "assists": "18", "shots": "130", "position": "F M", "team_title": "Liverpool"},
           {"id": "77", "player_name": "Traspasado", "games": "20", "time": "1500", "goals": "3",
            "xG": "2.1", "assists": "1", "shots": "20", "position": "M", "team_title": "Everton,Fulham"}]
    df = parse_understat_players(raw, "E0", 2024)
    assert df.iloc[0].goals == 29 and df.iloc[0].minutes == 3371 and df.iloc[0].season == "2024/25"
    assert df.iloc[1].team == "Fulham"


def test_fbref_flattening():
    idx = pd.MultiIndex.from_tuples([("ENG-Premier League", "2425", "Liverpool", "Mohamed Salah")],
                                    names=["league", "season", "team", "player"])
    cols = pd.MultiIndex.from_tuples([("pos", ""), ("Playing Time", "MP"), ("Playing Time", "Min"),
                                      ("Performance", "Gls"), ("Performance", "Ast")])
    df = pd.DataFrame([["FW", 38, 3371, 29, 18]], index=idx, columns=cols)
    out = parse_fbref_standard(df)
    r = out.iloc[0]
    assert (r.league_code, r.season, r.goals, r.minutes) == ("E0", "2024/25", 29, 3371)
    assert pd.isna(r.shots)  # FBref ya no siempre trae tiros: queda vacío, no se inventa
