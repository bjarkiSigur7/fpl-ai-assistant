"""Train and run the v2 forecasting engine on processed tables and live snapshots."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from fplai.features.state import player_states
from fplai.models import bonus as bonus_model
from fplai.models.assemble import aggregate_gw
from fplai.models.engine import EngineParams, Forecaster, build_rows
from fplai.models.strength import match_signals
from fplai.models.team import _grid_outcomes, _scoreline_grid

if TYPE_CHECKING:
    from fplai.data.live import LiveContext

__all__ = ["add_season_odds", "ensure_forecaster", "live_forecast", "train_forecaster"]

logger = logging.getLogger(__name__)

_KEYS = ["season", "gw", "player_code", "fpl_fixture_id"]

#: Availability flags on top of the minutes model, measured on this season's snapshots
#: (GW2-17 2026-27). The model already sees most news through FPL transfers: players
#: flagged 75% were forecast to play 43% of the time and did 46%. Two gaps remain.
#: Injured players were forecast 9.5% next week and 20% the week after, against 2.9%
#: and 10% in reality: multiply by the factor for that many weeks ahead.
_INJURED = {0: 0.3, 1: 0.5}
#: Doubts the model is still confident about (fresh news) play less than it thinks,
#: 67% of the time at a 75% flag: cap next week's playing probability by chance.
_DOUBT_CAP = {75: 0.65, 50: 0.40, 25: 0.20, 0: 0.03}


def add_season_odds(tables: dict[str, pd.DataFrame], season: int) -> dict[str, pd.DataFrame]:
    """Add this season's closing odds (football-data) in front of any live prices.

    ``odds.parquet`` stops at the last completed season; without this the ratings would
    lose their strongest signal for every match played since August.
    """
    from fplai.data import football_data as fd

    def with_probabilities(raw: pd.DataFrame) -> pd.DataFrame:
        raw = raw.drop(columns=[c for c in raw.columns if c.startswith("p_")])
        return fd.demargin(
            fd.demargin(raw, ["odds_h", "odds_d", "odds_a"]), ["odds_over25", "odds_under25"]
        )

    odds = tables.get("odds")
    parts = []
    if odds is not None and len(odds):
        parts.append(odds[odds["season"] != season])
    try:
        parts.append(with_probabilities(fd.parse_odds(season)))
    except Exception as exc:  # noqa: BLE001 - ratings degrade to xG and goals
        logger.warning("no football-data odds for %s: %s", season, exc)
    if odds is not None and (odds["season"] == season).any():
        parts.append(with_probabilities(odds[odds["season"] == season]))
    return {**tables, "odds": pd.concat(parts, ignore_index=True)} if parts else tables


def _calibration(player_match: pd.DataFrame, min_rows: int = 2000) -> bonus_model.BonusCalibration:
    """Bonus calibration on the latest season with enough appearances."""
    played = player_match[player_match["minutes"] > 0].groupby("season").size()
    ready = played[played >= min_rows]
    if ready.empty:
        return bonus_model.DEFAULT_CALIBRATION
    return bonus_model.calibrate(player_match, int(ready.index.max()))


def train_forecaster(
    tables: dict[str, pd.DataFrame],
    *,
    before: tuple[int, int] | None = None,
    params: EngineParams | None = None,
) -> Forecaster:
    """Fit on every match before gameweek ``before = (season, gw)`` (default: all played)."""
    p = params or EngineParams()
    seasons = sorted(int(s) for s in tables["player_match"]["season"].unique())
    rows = build_rows(tables, seasons, p)
    pm = tables["player_match"]
    if before is not None:
        season, gw = before
        rows = rows[(rows["season"] < season) | ((rows["season"] == season) & (rows["gw"] < gw))]
        pm = pm[(pm["season"] < season) | ((pm["season"] == season) & (pm["gw"] < gw))]
    return Forecaster(p).fit(rows, _calibration(pm))


def ensure_forecaster(
    tables: dict[str, pd.DataFrame], models_dir: Path, *, retrain: bool = False
) -> tuple[Forecaster, bool]:
    """Load the saved model, retraining it when newer finished gameweeks are on disk."""
    pm = tables["player_match"]
    done = pm[pd.to_numeric(pm["minutes"], errors="coerce").notna()]
    last = int(done["season"].max())
    newest = (last, int(done.loc[done["season"] == last, "gw"].max()))
    path = models_dir / "engine"
    if not retrain:
        try:
            model = Forecaster.load(path)
            if model.near.trained_through == newest and model.params == EngineParams():
                return model, False
        except Exception as exc:  # noqa: BLE001 - missing or outdated artifact
            logger.info("no usable engine artifact (%s); training", exc)
    model = train_forecaster(tables)
    model.save(path)
    (path / "engine.json").write_text(json.dumps({"trained_through": list(newest)}) + "\n")
    return model, True


def _live_transfers(ctx: LiveContext, gw: int) -> pd.DataFrame:
    """This gameweek's transfers so far, shaped like ``player_gw`` rows."""
    boot = json.loads((ctx.snap_dir / "bootstrap.json").read_text())
    return pd.DataFrame(
        [
            {
                "season": ctx.season,
                "gw": gw,
                "player_code": int(e["code"]),
                "transfers_in_event": e.get("transfers_in_event"),
                "transfers_out_event": e.get("transfers_out_event"),
            }
            for e in boot["elements"]
        ]
    )


def _asof_rows(synth: pd.DataFrame, gw: int, kickoff: pd.Timestamp) -> pd.DataFrame:
    """One unplayed placeholder per rostered player in ``gw``.

    Gives every player a pre-deadline state, including those whose club has a blank.
    """
    rows = synth.sort_values(["gw", "fpl_fixture_id"]).drop_duplicates("player_code").copy()
    rows["gw"], rows["fpl_fixture_id"] = gw, -1
    rows["kickoff_utc"] = kickoff - pd.Timedelta("90min")
    return rows


def availability_factors(
    rows: pd.DataFrame,
    p_play: np.ndarray,
    ctx: LiveContext,
    overrides: dict[tuple[int, int], float],
) -> np.ndarray:
    """Multiplier in [0, 1] on ``p_play`` for players flagged as out or doubtful."""
    roster = ctx.roster.set_index("player_code")
    status = roster["status"].astype(str).to_dict()
    chance = pd.to_numeric(roster["chance_of_playing"], errors="coerce").to_dict()
    out = np.ones(len(rows))
    for i, (code, gw, h) in enumerate(
        zip(rows["player_code"], rows["gw"], rows["horizon"], strict=True)
    ):
        flag = status.get(int(code), "a")
        dated = overrides.get((int(code), int(gw)))
        if flag == "u" or (flag in ("s", "n") and h == 0):
            out[i] = 0.0
        elif dated is not None and dated < 0.5:  # kickoff is before the stated return
            out[i] = dated
        elif flag == "i":
            out[i] = _INJURED.get(int(h), 1.0)
        elif flag == "d" and h == 0:
            stated = chance.get(int(code), np.nan)
            cap = _DOUBT_CAP.get(int(stated) if stated == stated else 50, 0.65)
            out[i] = min(1.0, cap / max(p_play[i], 1e-6))
    return out


def _gate(minutes: pd.DataFrame, factor: np.ndarray) -> pd.DataFrame:
    out = minutes.copy()
    out["q1"] = out["q1"] * factor
    out["q2"] = out["q2"] * factor
    out["q0"] = 1.0 - out["q1"] - out["q2"]
    return out


def live_forecast(
    model: Forecaster,
    tables: dict[str, pd.DataFrame],
    ctx: LiveContext,
    target_fx: pd.DataFrame,
    synth: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Forecast ``target_fx`` for the live roster.

    Returns ``(per fixture, per gameweek, team fixtures)`` in the layouts of
    ``predictions.parquet``, ``predictions_gw.parquet`` and ``team_fixtures.parquet``.
    """
    from fplai.data import live

    season = ctx.season
    first_gw = int(target_fx["gw"].min())
    horizons = range(int(target_fx["gw"].max()) - first_gw + 1)
    kickoff = pd.to_datetime(
        target_fx.loc[target_fx["gw"] == first_gw, "kickoff_utc"], utc=True
    ).min()

    fx = tables["fixtures"][["season", "fpl_fixture_id", "kickoff_utc"]]
    pm = tables["player_match"].merge(fx, on=["season", "fpl_fixture_id"], how="left")
    history = pm[(pm["season"] < season) | (pm["gw"] < first_gw)]
    pg = tables["player_gw"]
    pg = pg[~((pg["season"] == season) & (pg["gw"] == first_gw))]
    state_tables = {
        **tables,
        "player_match": pd.concat([history, _asof_rows(synth, first_gw, kickoff)], ignore_index=True),
        "player_gw": pd.concat([pg, _live_transfers(ctx, first_gw)], ignore_index=True),
    }
    states = player_states(state_tables)
    states = states[(states["season"] == season) & (states["gw"] == first_gw)]

    rows = build_rows(
        {**tables, "player_match": synth}, [season], model.params, horizons=horizons,
        states=states, signals=match_signals(tables), asof=[(season, first_gw)],
        market_horizons=horizons,
    ).reset_index(drop=True)
    overrides, _ = live.availability_overrides(ctx)
    minutes = rows[_KEYS].merge(model.minutes(rows), on=_KEYS, validate="one_to_one")
    p_play = (minutes["q1"] + minutes["q2"]).to_numpy()
    minutes = _gate(minutes, availability_factors(rows, p_play, ctx, overrides))
    pred = model.predict(rows, minutes)
    pred["was_home"] = pred.pop("is_home").astype(bool)
    pred = pred.sort_values(["gw", "fpl_fixture_id", "player_code"]).reset_index(drop=True)

    team_fx = _team_fixtures(rows, target_fx)
    pred = pred.drop(columns=["horizon", "asof", "lam_for", "lam_against"])
    return pred, _per_gameweek(pred, tables["players"]), team_fx


def _team_fixtures(rows: pd.DataFrame, target_fx: pd.DataFrame) -> pd.DataFrame:
    home = rows[rows["is_home"] == 1.0].drop_duplicates("fpl_fixture_id")
    out = target_fx[
        ["season", "gw", "fpl_fixture_id", "kickoff_utc", "home_team_code", "away_team_code"]
    ].merge(
        home[["fpl_fixture_id", "lam_for", "lam_against", "mkt_for"]].rename(
            columns={"lam_for": "home_lambda", "lam_against": "away_lambda"}
        ),
        on="fpl_fixture_id",
    )
    grid = _scoreline_grid(out["home_lambda"].to_numpy(), out["away_lambda"].to_numpy(), 0.0)
    for name, value in _grid_outcomes(grid).items():
        if name != "p_over25":
            out[name] = value
    out["odds_blended"] = out.pop("mkt_for").notna()
    return out


def _per_gameweek(pred: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    keys = ["season", "gw", "player_code"]
    gw = aggregate_gw(pred)
    absent = pred.groupby(keys, as_index=False)["q0"].prod()
    context = pred.drop_duplicates(keys, keep="last")[[*keys, "team_code", "position", "price"]]
    names = players[["player_code", "web_name"]].drop_duplicates("player_code")
    return (
        gw.merge(absent, on=keys, how="left")
        .merge(context, on=keys, how="left")
        .merge(names, on="player_code", how="left")
    )


def describe(model: Forecaster) -> dict[str, Any]:
    """Small summary for logs and manifests."""
    return {"trained_through": model.near.trained_through, "features": len(model.near.features)}
