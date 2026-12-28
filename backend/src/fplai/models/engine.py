"""Forecasting engine v2: horizon-aware expected points from as-of information.

One training row is "player state before gameweek ``a``" x "match in gameweek
``a + h``", so forecasts several weeks out are learned as such instead of reusing
next-week behaviour. Layers:

* fixture goal expectancies from :mod:`fplai.models.strength`, refitted per as-of week;
* a multiclass minutes model (0 / 1-59 / 60+) plus conditional minutes;
* Poisson boosters for goals, assists, saves, defensive actions and yellow cards, with
  exposure and the fixture's goal expectancy as offset;
* event-sampled bonus (:func:`fplai.models.bonus.expected_bonus_sampled`).

A booster trained directly on points was tested as a blend partner and dropped: it was
less accurate alone (RMSE 1.909 vs 1.891 on 2025-26) and did not improve the blend.

Everything is walk-forward safe: a state holds only earlier gameweeks, and ratings are
fitted on earlier matches only.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from fplai import rules
from fplai.features.state import STATE_PREFIX, player_states
from fplai.models import bonus as bonus_model
from fplai.models.assemble import (
    DEFCON_STAT_SHARES,
    XP_COLUMNS,
    _nb_tail_prob,
    _pos_points,
    _poisson_floor_ev,
)
from fplai.models.strength import StrengthParams, fit_ratings, match_signals

__all__ = ["Engine", "EngineParams", "Forecaster", "build_rows", "fixture_context"]

_KEYS = ["season", "gw", "player_code", "fpl_fixture_id"]
_POS = {"GKP": 0, "DEF": 1, "MID": 2, "FWD": 3}
_CTX = ["lam_for", "lam_against", "is_home", "n_fix", "rest_days", "phase", "horizon"]
_OUTFIELD = ("DEF", "MID", "FWD")
_LGB: dict[str, Any] = {"verbose": -1, "num_threads": 8, "seed": 7, "deterministic": True}


@dataclass(frozen=True)
class EngineParams:
    """Training configuration."""

    #: Next-week forecasts get their own model; the far model covers the rest.
    near_horizons: tuple[int, ...] = (0,)
    far_horizons: tuple[int, ...] = (1, 3, 6)
    first_season: int = 2018
    season_decay: float = 0.85
    #: Weight on xG/xA (vs realized goals/assists) in the attacking targets.
    xg_weight: float = 0.7
    #: Weight of a fixture's own market price against the ratings, where priced.
    market_weight: float = 0.8
    minutes_rounds: int = 500
    strength: StrengthParams = field(default_factory=StrengthParams)


def fixture_context(
    signals: pd.DataFrame, pairs: Iterable[tuple[int, int]], horizons: Sequence[int],
    params: StrengthParams,
) -> pd.DataFrame:
    """Per (as-of week, fixture, side): goal expectancies and schedule facts."""
    out = []
    by_season = {int(s): f for s, f in signals.groupby("season")}
    for season, asof in pairs:
        fx = by_season[season]
        target = fx[(fx["gw"] - asof).isin(list(horizons))]
        if target.empty:
            continue
        ratings = fit_ratings(signals, season, asof, params)
        lam_h, lam_a = ratings.lambdas(target["home_team_code"], target["away_team_code"])
        for home in (True, False):
            me, opp = ("home", "away") if home else ("away", "home")
            out.append(
                pd.DataFrame(
                    {
                        "season": season,
                        "asof": asof,
                        "gw": target["gw"].to_numpy(dtype=int),
                        "horizon": target["gw"].to_numpy(dtype=int) - asof,
                        "fpl_fixture_id": target["fpl_fixture_id"].to_numpy(dtype=int),
                        "team_code": target[f"{me}_team_code"].to_numpy(dtype=int),
                        "opponent_code": target[f"{opp}_team_code"].to_numpy(dtype=int),
                        "is_home": float(home),
                        "lam_for": lam_h if home else lam_a,
                        "lam_against": lam_a if home else lam_h,
                        # Closing/live prices for this very fixture; only usable at h=0-1.
                        "mkt_for": target[f"{me}_market"].to_numpy(dtype=float),
                        "mkt_against": target[f"{opp}_market"].to_numpy(dtype=float),
                    }
                )
            )
    ctx = pd.concat(out, ignore_index=True)
    ctx["n_fix"] = ctx.groupby(["season", "asof", "gw", "team_code"])["gw"].transform("size")
    ctx["phase"] = ctx["gw"] / 38.0
    return ctx.merge(_rest_days(signals), on=["season", "fpl_fixture_id", "team_code"], how="left")


def _rest_days(signals: pd.DataFrame) -> pd.DataFrame:
    parts = [
        signals[["season", "fpl_fixture_id", f"{s}_team_code", "kickoff_utc"]].rename(
            columns={f"{s}_team_code": "team_code"}
        )
        for s in ("home", "away")
    ]
    long = pd.concat(parts).sort_values(["season", "team_code", "kickoff_utc"])
    gap = long.groupby(["season", "team_code"])["kickoff_utc"].diff().dt.total_seconds() / 86400.0
    long["rest_days"] = gap.clip(upper=21)
    return long.drop(columns="kickoff_utc")


def build_rows(
    tables: dict[str, pd.DataFrame],
    seasons: Sequence[int],
    params: EngineParams,
    *,
    horizons: Sequence[int] | None = None,
    states: pd.DataFrame | None = None,
    signals: pd.DataFrame | None = None,
    asof: Sequence[tuple[int, int]] | None = None,
    market_horizons: Sequence[int] = (0,),
) -> pd.DataFrame:
    """Join player states to matches ``h`` gameweeks ahead, with labels where played.

    Market prices of the match itself are blended in only for ``market_horizons``:
    history stores closing odds, which nobody has several weeks out.
    """
    hs = tuple(
        horizons if horizons is not None else (*params.near_horizons, *params.far_horizons)
    )
    states = states if states is not None else player_states(tables)
    signals = signals if signals is not None else match_signals(tables)
    states = states[states["season"].isin(list(seasons))]
    pairs = asof if asof is not None else [
        (int(s), int(g))
        for s, g in states[["season", "gw"]].drop_duplicates().itertuples(index=False)
    ]
    ctx = fixture_context(signals, pairs, hs, params.strength)
    priced = ctx["horizon"].isin(list(market_horizons)) & ctx["mkt_for"].notna()
    for lam, mkt in (("lam_for", "mkt_for"), ("lam_against", "mkt_against")):
        k = params.market_weight
        ctx.loc[priced, lam] = ctx.loc[priced, lam] ** (1 - k) * ctx.loc[priced, mkt] ** k
    pm = tables["player_match"]
    pm = pm[pm["season"].isin(list(seasons))]
    pm = pm[~pm["void_gw"].astype("boolean").fillna(False).astype(bool)]
    labels = pd.DataFrame({k: pm[k].to_numpy(dtype=int) for k in (*_KEYS, "team_code")})
    for col in _LABELS:
        labels[col] = (
            pd.to_numeric(pm[col], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
            if col in pm.columns else np.nan
        )
    for fpl, us in (("xg", "us_xg"), ("xa", "us_xa")):
        labels[fpl] = labels[fpl].fillna(labels[us])
    # The target row's club is authoritative (it is the current squad when live).
    rows = labels.merge(
        ctx, on=["season", "gw", "fpl_fixture_id", "team_code"], how="inner"
    )
    st = states.rename(columns={"gw": "asof"}).drop(columns=["team_code"])
    rows = rows.merge(st, on=["season", "asof", "player_code"], how="inner")
    rows["pos"] = rows["position"].map(_POS).astype(float)
    return rows


_LABELS = (
    "minutes", "total_points", "goals_scored", "assists", "clean_sheets", "saves",
    "yellow_cards", "red_cards", "own_goals", "bonus", "defensive_contribution",
    "tackles", "recoveries", "clearances_blocks_interceptions", "xg", "xa", "us_xg", "us_xa",
)


def _defcon_label(rows: pd.DataFrame) -> np.ndarray:
    cbit = rows["tackles"] + rows["clearances_blocks_interceptions"]
    cbit = cbit + np.where(rows["position"] == "DEF", 0.0, rows["recoveries"])
    return rows["defensive_contribution"].fillna(cbit).to_numpy(dtype=float)


class Engine:
    """Trained forecasting engine. ``fit`` on history, ``predict`` on :func:`build_rows`."""

    def __init__(self, params: EngineParams | None = None) -> None:
        self.params = params or EngineParams()
        self.features: list[str] = []
        self.boosters: dict[str, lgb.Booster] = {}
        self.base: dict[str, dict[str, float]] = {}
        self.defcon_disp: dict[str, float] = {}
        self.flat: dict[str, dict[str, float]] = {}
        self.calibration = bonus_model.DEFAULT_CALIBRATION
        self.trained_through: tuple[int, int] | None = None

    # -- training ---------------------------------------------------------------------

    def _train(
        self, name: str, x: pd.DataFrame, y: np.ndarray, weight: np.ndarray, rounds: int,
        offset: np.ndarray | None = None, **params: Any,
    ) -> None:
        cfg = {**_LGB, "learning_rate": 0.03, "num_leaves": 31, "min_data_in_leaf": 200,
               "feature_fraction": 0.5, "bagging_fraction": 0.7, "bagging_freq": 1,
               "lambda_l2": 10.0, **params}
        data = lgb.Dataset(x, label=y, weight=weight, init_score=offset, free_raw_data=True)
        self.boosters[name] = lgb.train(cfg, data, num_boost_round=rounds)

    def _offset(self, rows: pd.DataFrame, target: str) -> np.ndarray:
        """log expected count per 90 before the booster's correction."""
        base = rows["position"].map(self.base[target]).to_numpy(dtype=float)
        if target in ("goals", "assists"):
            base = base * rows["lam_for"].to_numpy(dtype=float) / 1.4
        elif target == "saves":
            base = base * (rows["lam_against"].to_numpy(dtype=float) / 1.4) ** 0.7
        return np.log(np.clip(base, 1e-6, None))

    def fit(self, rows: pd.DataFrame, calibration: bonus_model.BonusCalibration | None = None) -> Engine:
        p = self.params
        rows = rows[rows["minutes"].notna()].reset_index(drop=True)
        if calibration is not None:
            self.calibration = calibration
        last = int(rows["season"].max())
        self.trained_through = (last, int(rows.loc[rows["season"] == last, "gw"].max()))
        self.features = sorted(c for c in rows.columns if c.startswith(STATE_PREFIX)) + _CTX + ["pos"]
        recent = rows["season"].to_numpy() >= p.first_season
        w = p.season_decay ** (last - rows["season"].to_numpy(dtype=float))
        mins = rows["minutes"].to_numpy()
        x = rows[self.features].astype(np.float32)

        bucket = np.where(mins == 0, 0, np.where(mins < 60, 1, 2))
        self._train("minutes", x[recent], bucket[recent], w[recent], p.minutes_rounds,
                    objective="multiclass", num_class=3,
                    num_leaves=24, min_data_in_leaf=400)
        for name, mask in (("mu1", recent & (bucket == 1)), ("mu2", recent & (bucket == 2))):
            self._train(name, x[mask], mins[mask], w[mask], 120, objective="l2")

        on = mins > 0
        expo = np.where(on, mins / 90.0, np.nan)
        k = p.xg_weight
        goals = rows["goals_scored"].to_numpy(dtype=float)
        assists = rows["assists"].to_numpy(dtype=float)
        targets = {
            # xG is rescaled per position so the blended target keeps the goal total.
            "goals": (goals, rows["xg"].to_numpy(dtype=float), k, _OUTFIELD),
            "assists": (assists, rows["xa"].to_numpy(dtype=float), k, _OUTFIELD),
            "saves": (rows["saves"].to_numpy(dtype=float), None, 0.0, ("GKP",)),
            "defcon": (_defcon_label(rows), None, 0.0, _OUTFIELD),
            "yellow": (rows["yellow_cards"].to_numpy(dtype=float), None, 0.0, (*_OUTFIELD, "GKP")),
        }
        pos = rows["position"].to_numpy()
        for name, (y, proxy, kx, positions) in targets.items():
            y = y.copy()
            if proxy is not None:
                for q in positions:
                    m = on & (pos == q) & ~np.isnan(proxy)
                    scale = (w[m] * y[m]).sum() / max((w[m] * proxy[m]).sum(), 1e-9)
                    y[m] = (1 - kx) * y[m] + kx * scale * proxy[m]
            ok = on & np.isin(pos, positions) & ~np.isnan(y)
            # Defensive actions exist for 2016-18 and 2025+ only, so keep every season.
            ok &= recent | (name == "defcon")
            self.base[name] = {
                q: float((w * np.nan_to_num(y))[ok & (pos == q)].sum()
                         / (w * np.nan_to_num(expo))[ok & (pos == q)].sum())
                for q in positions
            }
            off = self._offset(rows[ok], name) + np.log(expo[ok])
            rounds = {"goals": 220, "assists": 200, "saves": 120, "defcon": 250, "yellow": 120}[name]
            self._train(name, x[ok], y[ok], w[ok], rounds, off, objective="poisson",
                        num_leaves=15, min_data_in_leaf=500)
            if name == "defcon":
                mu = np.exp(off) * self.boosters[name].predict(x[ok])
                full, q_ok = mins[ok] >= 60, pos[ok]
                for q in positions:
                    m = full & (q_ok == q)
                    alpha = ((y[ok][m] - mu[m]) ** 2 - mu[m]).mean() / (mu[m] ** 2).mean()
                    self.defcon_disp[q] = float(np.clip(alpha, 0.01, 1.0))
        for name, col in (("red", "red_cards"), ("own_goal", "own_goals")):
            self.flat[name] = {
                q: float(rows.loc[on & (pos == q), col].sum() / expo[on & (pos == q)].sum())
                for q in _POS
            }
        return self

    # -- prediction -------------------------------------------------------------------

    def minutes(self, rows: pd.DataFrame) -> pd.DataFrame:
        x = rows[self.features].astype(np.float32)
        q = self.boosters["minutes"].predict(x)
        out = rows[_KEYS].copy()
        out[["q0", "q1", "q2"]] = q / q.sum(axis=1, keepdims=True)
        out["mu1"] = np.clip(self.boosters["mu1"].predict(x), 1.0, 59.0)
        out["mu2"] = np.clip(self.boosters["mu2"].predict(x), 60.0, 90.0)
        return out

    def rates(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Fixture-specific expected events per 90 minutes."""
        x = rows[self.features].astype(np.float32)
        out = rows[_KEYS].copy()
        pos = rows["position"].to_numpy()
        for name, base in self.base.items():
            ok = np.isin(pos, list(base))
            v = np.zeros(len(rows))
            if ok.any():
                v[ok] = np.exp(self._offset(rows[ok], name)) * self.boosters[name].predict(x[ok])
            out[name] = v
        for name, base in self.flat.items():
            out[name] = rows["position"].map(base).to_numpy(dtype=float)
        return out

    def predict(self, rows: pd.DataFrame, minutes: pd.DataFrame | None = None) -> pd.DataFrame:
        """Expected points per player-fixture: ``XP_COLUMNS`` plus minutes and context.

        ``minutes`` overrides the minutes model (live availability gating).
        """
        rows = rows.reset_index(drop=True)
        parts = [
            self._predict_season(r.reset_index(drop=True), int(s), minutes)
            for s, r in rows.groupby("season")
        ]
        return pd.concat(parts, ignore_index=True)

    def _predict_season(
        self, rows: pd.DataFrame, season: int, override: pd.DataFrame | None
    ) -> pd.DataFrame:
        if override is None:
            mins = self.minutes(rows)
        else:
            mins = rows[_KEYS].merge(override, on=_KEYS, how="left", validate="one_to_one")
        rates = self.rates(rows)
        scoring = rules.get_scoring(season)
        pos = rows["position"].astype(str)
        q1, q2 = mins["q1"].to_numpy(), mins["q2"].to_numpy()
        share = (q1 * mins["mu1"].to_numpy() + q2 * mins["mu2"].to_numpy()) / 90.0
        ev = {n: rates[n].to_numpy() * share for n in
              ("goals", "assists", "saves", "defcon", "yellow", "red", "own_goal")}
        lam_against = rows["lam_against"].to_numpy(dtype=float)
        p_cs = np.exp(-lam_against)
        conceded = lam_against * share
        pts = lambda action: _pos_points(scoring, action, pos)  # noqa: E731

        out = rows[_KEYS].copy()
        out["xp_appearance"] = q1 * pts("short_play") + q2 * pts("long_play")
        out["xp_goals"] = pts("goals_scored") * ev["goals"]
        out["xp_assists"] = pts("assists") * ev["assists"]
        out["xp_cs"] = pts("clean_sheets") * q2 * p_cs
        out["xp_concede"] = pts("goals_conceded") * _poisson_floor_ev(
            conceded, rules.CONCEDED_PER_POINT, grid_max=15)
        out["xp_saves"] = pts("saves") * _poisson_floor_ev(
            ev["saves"], rules.SAVES_PER_POINT, grid_max=30)
        out["xp_defcon"] = 0.0
        if "defensive_contribution" in scoring:
            disp = pos.map(self.defcon_disp).fillna(0.1).to_numpy(dtype=float)
            thr = pos.map(rules.DEFCON_THRESHOLDS).to_numpy(dtype=float)
            # Threshold probability per minutes bucket, not at the average minutes.
            p_def = sum(
                q * _nb_tail_prob(rates["defcon"].to_numpy() * mins[mu].to_numpy() / 90.0, disp, thr)
                for q, mu in ((q1, "mu1"), (q2, "mu2"))
            )
            out["xp_defcon"] = pts("defensive_contribution") * np.nan_to_num(p_def)
        shares = np.array([DEFCON_STAT_SHARES[q] for q in pos])
        profile = rows[_KEYS].assign(
            team_code=rows["team_code"], position=pos, q1=q1, q2=q2, e_goals=ev["goals"],
            e_assists=ev["assists"], e_cs=q2 * p_cs, e_goals_conceded=conceded,
            e_saves=ev["saves"], e_cbi=ev["defcon"] * shares[:, 0],
            e_tackles=ev["defcon"] * shares[:, 1], e_recoveries=ev["defcon"] * shares[:, 2],
            e_yellow=ev["yellow"], e_red=ev["red"], e_own_goals=ev["own_goal"],
        )
        out["xp_bonus"] = bonus_model.expected_bonus_sampled(
            profile.assign(gw=rows["gw"] * 100 + rows["horizon"]), season,
            calibration=self.calibration,
        ).to_numpy() * pts("bonus")
        out["xp_cards"] = pts("yellow_cards") * ev["yellow"] + pts("red_cards") * ev["red"]
        out["xp_other"] = pts("own_goals") * ev["own_goal"]
        out["xp"] = out[[c for c in XP_COLUMNS if c.startswith("xp_")]].sum(axis=1)
        for c in ("q0", "q1", "q2", "mu1", "mu2"):
            out[c] = mins[c].to_numpy()
        for c in ("team_code", "opponent_code", "is_home", "position", "price", "lam_for",
                  "lam_against", "horizon", "asof"):
            out[c] = rows[c].to_numpy()
        return out


class Forecaster:
    """The deployed model: one :class:`Engine` for next week and one for later weeks."""

    FILE = "engine.joblib"

    def __init__(self, params: EngineParams | None = None) -> None:
        self.params = params or EngineParams()
        self.near = Engine(self.params)
        self.far = Engine(self.params)

    def fit(
        self, rows: pd.DataFrame, calibration: bonus_model.BonusCalibration | None = None
    ) -> Forecaster:
        near = rows["horizon"].isin(self.params.near_horizons)
        self.near.fit(rows[near], calibration)
        self.far.fit(rows[~near], calibration)
        return self

    def _split(self, rows: pd.DataFrame) -> list[tuple[Engine, pd.DataFrame]]:
        near = rows["horizon"].isin(self.params.near_horizons)
        return [(e, r) for e, r in ((self.near, rows[near]), (self.far, rows[~near])) if len(r)]

    def minutes(self, rows: pd.DataFrame) -> pd.DataFrame:
        return pd.concat([e.minutes(r) for e, r in self._split(rows)], ignore_index=True)

    def predict(self, rows: pd.DataFrame, minutes: pd.DataFrame | None = None) -> pd.DataFrame:
        parts = [e.predict(r, minutes) for e, r in self._split(rows)]
        return pd.concat(parts, ignore_index=True)

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path / self.FILE, compress=3)

    @classmethod
    def load(cls, path: Path) -> Forecaster:
        model = joblib.load(path / cls.FILE)
        if not isinstance(model, cls):
            raise TypeError(f"{path / cls.FILE} does not hold a {cls.__name__}")
        return model
