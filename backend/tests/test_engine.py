"""Offline tests for the v2 engine: ratings, as-of states, forecasts and live gating."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from fplai import forecast
from fplai.features.state import player_states
from fplai.models import engine as engine_mod
from fplai.models.assemble import XP_COLUMNS
from fplai.models.engine import EngineParams, Forecaster, build_rows
from fplai.models.strength import _outcome_probs, fit_ratings, implied_goals, match_signals

CLUBS = (1, 2, 3, 4)
STRONG, WEAK = 1, 4


@pytest.fixture(scope="module")
def tables() -> dict[str, pd.DataFrame]:
    """Three synthetic seasons of a four-club league with one clearly better side."""
    rng = np.random.default_rng(0)
    fixtures, matches, weeks = [], [], []
    rate = {1: 2.4, 2: 1.4, 3: 1.3, 4: 0.7}
    positions = ["GKP"] + ["DEF"] * 4 + ["MID"] * 4 + ["FWD"] * 2 + ["MID"] * 2
    for season in (2023, 2024, 2025):
        start = pd.Timestamp(f"{season}-08-10 14:00", tz="UTC")
        rounds = [((1, 2), (3, 4)), ((3, 1), (4, 2)), ((1, 4), (2, 3)),
                  ((2, 1), (4, 3)), ((1, 3), (2, 4)), ((4, 1), (3, 2))]
        fid = 0
        for gw in range(1, 19):
            for home, away in rounds[(gw - 1) % 6]:
                fid += 1
                goals = {home: rng.poisson(rate[home] * 1.1), away: rng.poisson(rate[away])}
                fixtures.append((season, gw, fid, start + pd.Timedelta(weeks=gw), home, away,
                                 goals[home], goals[away], True, False))
                for club, opp in ((home, away), (away, home)):
                    for i, pos in enumerate(positions):
                        mins = 90 if i < 11 else int(rng.choice([0, 0, 20]))
                        xg = 0.0 if pos == "GKP" else rate[club] * (0.25 if pos == "FWD" else 0.05)
                        g = rng.poisson(xg * mins / 90)
                        matches.append(
                            dict(season=season, gw=gw, fpl_fixture_id=fid, player_code=club * 100 + i,
                                 fpl_element_id=club * 100 + i, team_code=club, opponent_code=opp,
                                 was_home=club == home, position=pos, price=50.0 + 5 * (pos == "FWD"),
                                 minutes=mins, total_points=2 * (mins > 0) + 4 * g, goals_scored=g,
                                 assists=rng.poisson(0.1 * mins / 90),
                                 clean_sheets=int(goals[opp] == 0 and mins >= 60),
                                 goals_conceded=goals[opp], saves=3 if pos == "GKP" else 0,
                                 yellow_cards=int(rng.random() < 0.1), red_cards=0, own_goals=0,
                                 bonus=0, bps=10 + 20 * g, starts=int(i < 11),
                                 defensive_contribution=0 if pos == "GKP" else rng.poisson(8),
                                 tackles=2, recoveries=4, clearances_blocks_interceptions=4,
                                 xg=xg * mins / 90, xa=0.1 * mins / 90, us_xg=np.nan, us_xa=np.nan,
                                 void_gw=False))
                        weeks.append(dict(season=season, gw=gw, player_code=club * 100 + i,
                                          transfers_in_event=100, transfers_out_event=100))
    return {
        "fixtures": pd.DataFrame(fixtures, columns=[
            "season", "gw", "fpl_fixture_id", "kickoff_utc", "home_team_code", "away_team_code",
            "home_goals", "away_goals", "finished", "void"]),
        "player_match": pd.DataFrame(matches),
        "player_gw": pd.DataFrame(weeks),
        "teams": pd.DataFrame({"season": [2025] * 4, "team_code": CLUBS, "name": list("ABCD"),
                               "short_name": list("ABCD"), "footballdata_name": list("ABCD")}),
        "players": pd.DataFrame({"player_code": [c * 100 + i for c in CLUBS for i in range(13)],
                                 "web_name": "x"}),
    }


@pytest.fixture(scope="module")
def model(tables: dict[str, pd.DataFrame]) -> Forecaster:
    p = EngineParams(first_season=2023, far_horizons=(1, 3), minutes_rounds=40)
    return forecast.train_forecaster(tables, before=(2025, 12), params=p)


class TestStrength:
    def test_implied_goals_invert_the_scoreline_model(self) -> None:
        lh, la = np.array([1.9, 0.8]), np.array([0.9, 1.6])
        h, a = implied_goals(*_outcome_probs(lh, la))
        np.testing.assert_allclose(h, lh, rtol=0.05)
        np.testing.assert_allclose(a, la, rtol=0.05)

    def test_missing_odds_give_nan(self) -> None:
        h, a = implied_goals(np.array([np.nan]), np.array([0.3]), np.array([0.5]))
        assert np.isnan(h[0]) and np.isnan(a[0])

    def test_ratings_rank_clubs(self, tables: dict[str, pd.DataFrame]) -> None:
        r = fit_ratings(match_signals(tables), 2025, 10)
        assert max(r.attack, key=r.attack.get) == STRONG
        assert min(r.attack, key=r.attack.get) == WEAK
        strong, weak = r.lambdas(np.array([STRONG]), np.array([WEAK]))
        assert strong[0] > 2 * weak[0]

    def test_ratings_ignore_the_gameweek_and_later(self, tables: dict[str, pd.DataFrame]) -> None:
        signals = match_signals(tables)
        changed = signals.copy()
        future = (changed["season"] == 2025) & (changed["gw"] >= 10)
        changed.loc[future, ["home_goals", "away_goals", "home_xg", "away_xg"]] = 9.0
        assert fit_ratings(signals, 2025, 10) == fit_ratings(changed, 2025, 10)


class TestStates:
    def test_state_is_blind_to_its_own_and_later_gameweeks(
        self, tables: dict[str, pd.DataFrame]
    ) -> None:
        before = player_states(tables)
        pm = tables["player_match"].copy()
        future = (pm["season"] == 2025) & (pm["gw"] >= 10)
        pm.loc[future, ["minutes", "goals_scored", "xg", "total_points", "bps"]] = 77
        after = player_states({**tables, "player_match": pm})
        pick = lambda s: s[(s["season"] == 2025) & (s["gw"] == 10)].reset_index(drop=True)  # noqa: E731
        pd.testing.assert_frame_equal(pick(before), pick(after))

    def test_double_gameweek_uses_one_pre_deadline_state(
        self, tables: dict[str, pd.DataFrame]
    ) -> None:
        pm, fx = tables["player_match"].copy(), tables["fixtures"].copy()
        for d in (pm, fx):
            d.loc[(d["season"] == 2025) & (d["gw"] == 11), "gw"] = 10
        double = player_states({**tables, "player_match": pm, "fixtures": fx})
        week = double[(double["season"] == 2025) & (double["gw"] == 10)]
        single = player_states(tables)
        single = single[(single["season"] == 2025) & (single["gw"] == 10)]
        assert not week["player_code"].duplicated().any()
        a = week.set_index("player_code")["s_min_3"].sort_index()
        b = single.set_index("player_code")["s_min_3"].sort_index()
        pd.testing.assert_series_equal(a, b)

    def test_no_understat_only_features(self, tables: dict[str, pd.DataFrame]) -> None:
        # Understat is unavailable in-season: such a feature is always missing live.
        assert not [c for c in player_states(tables) if "us_" in c or "shots" in c]


class TestForecaster:
    def test_output_contract(self, tables: dict[str, pd.DataFrame], model: Forecaster) -> None:
        rows = build_rows(tables, [2025], model.params)
        rows = rows[rows["asof"] == 14]
        out = model.predict(rows)
        assert len(out) == len(rows)
        assert set(XP_COLUMNS) <= set(out.columns)
        parts = [c for c in XP_COLUMNS if c.startswith("xp_")]
        np.testing.assert_allclose(out[parts].sum(axis=1), out["xp"])
        np.testing.assert_allclose(out[["q0", "q1", "q2"]].sum(axis=1), 1.0)
        assert out["xp"].notna().all()

    def test_starters_and_strong_attack_score_more(
        self, tables: dict[str, pd.DataFrame], model: Forecaster
    ) -> None:
        rows = build_rows(tables, [2025], model.params, horizons=(0,))
        out = model.predict(rows[rows["gw"] >= 12])
        slot = out["player_code"] % 100
        assert out.loc[slot < 11, "q2"].mean() > 0.8
        assert out.loc[slot >= 11, "q2"].mean() < 0.3
        fwd = out[out["position"] == "FWD"]
        by_club = fwd.groupby("team_code")["xp_goals"].mean()
        assert by_club[STRONG] > by_club[WEAK]

    def test_save_load_roundtrip(
        self, tables: dict[str, pd.DataFrame], model: Forecaster, tmp_path
    ) -> None:
        rows = build_rows(tables, [2025], model.params, horizons=(0,)).query("gw == 14")
        model.save(tmp_path)
        pd.testing.assert_frame_equal(model.predict(rows), Forecaster.load(tmp_path).predict(rows))

    def test_minutes_override_zeroes_absent_players(
        self, tables: dict[str, pd.DataFrame], model: Forecaster
    ) -> None:
        rows = build_rows(tables, [2025], model.params, horizons=(0,)).query("gw == 14")
        gated = forecast._gate(model.minutes(rows), np.zeros(len(rows)))
        assert model.predict(rows, gated)["xp"].abs().max() < 1e-9

    def test_retrains_when_new_gameweeks_arrive(
        self, tables: dict[str, pd.DataFrame], tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        small = EngineParams(first_season=2023, far_horizons=(1,), minutes_rounds=10)
        monkeypatch.setattr(forecast, "EngineParams", lambda: small)
        pm = tables["player_match"]
        early = {**tables, "player_match": pm[(pm["season"] < 2025) | (pm["gw"] < 12)]}
        assert forecast.ensure_forecaster(early, tmp_path)[1] is True
        assert forecast.ensure_forecaster(early, tmp_path)[1] is False
        assert forecast.ensure_forecaster(tables, tmp_path)[1] is True


class TestAvailability:
    def test_flags(self) -> None:
        roster = pd.DataFrame(
            {"player_code": [1, 2, 3, 4, 5], "status": ["a", "i", "s", "d", "u"],
             "chance_of_playing": [np.nan, 0, 0, 75, 0]}
        )
        rows = pd.DataFrame(
            {"player_code": [1, 2, 2, 3, 3, 4, 4, 5, 2], "gw": [5, 5, 8, 5, 6, 5, 6, 9, 7],
             "horizon": [0, 0, 3, 0, 1, 0, 1, 4, 2]}
        )
        f = forecast.availability_factors(
            rows, np.full(len(rows), 0.9), SimpleNamespace(roster=roster), {(2, 7): 0.03}
        )
        np.testing.assert_allclose(f, [1, 0.3, 1, 0, 1, 0.65 / 0.9, 1, 0, 0.03])

    def test_doubt_never_raises_a_low_forecast(self) -> None:
        roster = pd.DataFrame({"player_code": [4], "status": ["d"], "chance_of_playing": [75]})
        rows = pd.DataFrame({"player_code": [4], "gw": [5], "horizon": [0]})
        ctx = SimpleNamespace(roster=roster)
        assert forecast.availability_factors(rows, np.array([0.2]), ctx, {})[0] == 1.0


def test_live_odds_win_over_archive_and_gain_probabilities(
    tables: dict[str, pd.DataFrame], monkeypatch: pytest.MonkeyPatch
) -> None:
    from fplai.data import football_data as fd

    row = {"season": 2025, "home_footballdata_name": "A", "away_footballdata_name": "D",
           "odds_h": 1.3, "odds_d": 5.0, "odds_a": 9.0, "odds_over25": 1.6, "odds_under25": 2.3}
    monkeypatch.setattr(fd, "parse_odds", lambda season: pd.DataFrame([{**row, "odds_h": 4.0}]))
    out = forecast.add_season_odds({**tables, "odds": pd.DataFrame([row])}, 2025)
    assert out["odds"]["p_h"].notna().all()
    signals = match_signals(out).query("season == 2025 and home_team_code == 1 and away_team_code == 4")
    assert signals["home_market"].notna().all()
    assert (signals["home_market"] > signals["away_market"]).all()


def test_engine_uses_every_state_feature(model: Forecaster) -> None:
    assert {"s_tnet", "s_xg90_20", "lam_for", "horizon"} <= set(model.near.features)
    assert engine_mod._KEYS[0] == "season"
