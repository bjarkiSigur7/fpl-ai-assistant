"""Dynamic team strength: a weekly refitted, market-informed Poisson rating model.

Replaces the season-frozen Dixon-Coles fit for forecasting. Before every gameweek the
model refits attack/defence ratings on all earlier matches of the clubs in the league::

    log lam_home = mu + home + att[h] - def[a]      log lam_away = mu + att[a] - def[h]

Each match contributes one observation per side, a weighted blend of the goals implied
by the closing odds (by far the best signal), expected goals and goals scored. Matches
decay exponentially with age, and ratings are ridge-shrunk towards a prior (0 for
established clubs, :data:`PROMOTED_PRIOR` for promoted ones).

The settings were tuned on 2021-2024 only. Held-out correlation with goals scored:
2025-26 0.287 (frozen model 0.251), 2026-27 GW1-17 0.288 (frozen 0.192), on a par with
the closing market itself (0.313 / 0.286).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import poisson

__all__ = [
    "PROMOTED_PRIOR",
    "StrengthParams",
    "TeamRatings",
    "fit_ratings",
    "implied_goals",
    "match_signals",
]

#: (attack, defence) log-rating priors for promoted clubs.
PROMOTED_PRIOR: tuple[float, float] = (-0.22, -0.18)

_MAX_GOALS = 10


@dataclass(frozen=True)
class StrengthParams:
    """Observation weights, decay and shrinkage of :func:`fit_ratings`."""

    w_market: float = 2.0
    w_xg: float = 0.3
    w_goals: float = 0.3
    half_life_days: float = 40.0
    ridge: float = 2.0
    max_age_days: float = 900.0


def _outcome_probs(lh: np.ndarray, la: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k = np.arange(_MAX_GOALS + 1)
    grid = poisson.pmf(k[None], lh[:, None])[:, :, None] * poisson.pmf(k[None], la[:, None])[:, None]
    i, j = np.indices(grid.shape[1:])
    return (
        (grid * (i > j)).sum((1, 2)),
        (grid * (i < j)).sum((1, 2)),
        (grid * (i + j > 2.5)).sum((1, 2)),
    )


def implied_goals(
    p_home: np.ndarray, p_away: np.ndarray, p_over25: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Goal expectancies (home, away) whose Poisson scoreline best matches the odds.

    De-margined probabilities in; NaN out where the 1X2 prices are missing. A missing
    totals price is ignored.
    """
    axis = np.linspace(np.log(0.2), np.log(4.5), 90)
    gh, ga = (g.ravel() for g in np.meshgrid(axis, axis, indexing="ij"))
    t_home, t_away, t_over = _outcome_probs(np.exp(gh), np.exp(ga))
    out = np.full((len(p_home), 2), np.nan)
    for n, (h, a, o) in enumerate(zip(p_home, p_away, p_over25, strict=True)):
        if np.isnan(h) or np.isnan(a):
            continue
        err = (t_home - h) ** 2 + (t_away - a) ** 2
        if not np.isnan(o):
            err = err + (t_over - o) ** 2
        near = np.argpartition(err, 6)[:6]
        w = 1.0 / (err[near] + 1e-9)
        out[n] = np.exp((gh[near] * w).sum() / w.sum()), np.exp((ga[near] * w).sum() / w.sum())
    return out[:, 0], out[:, 1]


def match_signals(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per non-void fixture with goals, xG and market-implied goals per side."""
    fx = tables["fixtures"]
    fx = fx[~fx["void"].astype(bool)].copy()
    fx["kickoff_utc"] = pd.to_datetime(fx["kickoff_utc"], utc=True)
    for col in ("home_goals", "away_goals"):
        fx[col] = pd.to_numeric(fx[col], errors="coerce").astype(float)

    keys = ["season", "fpl_fixture_id"]
    pm = tables["player_match"]
    xg = pd.to_numeric(pm["xg"], errors="coerce").astype(float)
    xg = xg.fillna(pd.to_numeric(pm["us_xg"], errors="coerce").astype(float))
    side = (
        pm.assign(_xg=xg, was_home=pm["was_home"].astype(bool))
        .groupby([*keys, "was_home"])["_xg"]
        .sum(min_count=5)
        .unstack()
        .reindex(columns=[True, False])
    )
    side.columns = pd.Index(["home_xg", "away_xg"])
    fx = fx.merge(side.reset_index(), on=keys, how="left")

    odds = tables.get("odds")
    if odds is None or odds.empty:
        return fx.assign(home_market=np.nan, away_market=np.nan)
    names = _team_names(tables["teams"])
    o = odds.copy()
    for s in ("home", "away"):
        o[f"{s}_team_code"] = [
            names.get((int(season), str(name)))
            for season, name in zip(o["season"], o[f"{s}_footballdata_name"], strict=True)
        ]
    o = o.dropna(subset=["home_team_code", "away_team_code"])
    probs = [pd.to_numeric(o[c], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
             for c in ("p_h", "p_a", "p_over25")]
    o["home_market"], o["away_market"] = implied_goals(*probs)
    o = o.astype({"home_team_code": "int64", "away_team_code": "int64"})
    # Later rows win: live odds are appended after the archive.
    o = o.drop_duplicates(["season", "home_team_code", "away_team_code"], keep="last")
    return fx.merge(
        o[["season", "home_team_code", "away_team_code", "home_market", "away_market"]],
        on=["season", "home_team_code", "away_team_code"],
        how="left",
    )


def _team_names(teams: pd.DataFrame) -> dict[tuple[int, str], int]:
    out: dict[tuple[int, str], int] = {}
    for col in ("short_name", "name", "footballdata_name"):
        if col in teams.columns:
            sub = teams.dropna(subset=[col])
            for season, name, code in zip(sub["season"], sub[col], sub["team_code"], strict=True):
                out[(int(season), str(name))] = int(code)
    return out


@dataclass(frozen=True)
class TeamRatings:
    """Fitted ratings; :meth:`lambdas` gives goal expectancies for any fixture."""

    attack: dict[int, float]
    defence: dict[int, float]
    mu: float
    home: float

    def lambdas(self, home: np.ndarray, away: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        att_h = np.array([self.attack[int(c)] for c in home])
        att_a = np.array([self.attack[int(c)] for c in away])
        def_h = np.array([self.defence[int(c)] for c in home])
        def_a = np.array([self.defence[int(c)] for c in away])
        return (
            np.exp(self.mu + self.home + att_h - def_a),
            np.exp(self.mu + att_a - def_h),
        )


def fit_ratings(
    signals: pd.DataFrame,
    season: int,
    gw: int,
    params: StrengthParams | None = None,
) -> TeamRatings:
    """Fit ratings for ``season`` using only matches from before ``gw``'s deadline."""
    p = params or StrengthParams()
    this = signals[signals["season"] == season]
    if this.empty:
        raise ValueError(f"no fixtures for season {season}")
    clubs = sorted(set(this["home_team_code"]) | set(this["away_team_code"]))
    previous = signals[signals["season"] == season - 1]
    settled = set(previous["home_team_code"]) if len(previous) else set(clubs)
    upcoming = this.loc[this["gw"] == gw, "kickoff_utc"]
    if upcoming.empty:
        upcoming = this.loc[this["gw"] >= gw, "kickoff_utc"]
    now = upcoming.min() if len(upcoming) else this["kickoff_utc"].max()

    before = (signals["season"] < season) | ((signals["season"] == season) & (signals["gw"] < gw))
    age = (now - signals["kickoff_utc"]).dt.total_seconds() / 86400.0
    train = signals[
        before
        & (age > 0)
        & (age < p.max_age_days)
        & signals["home_goals"].notna()
        & signals["home_team_code"].isin(clubs)
        & signals["away_team_code"].isin(clubs)
    ]
    decay = 0.5 ** (age.loc[train.index].to_numpy() / p.half_life_days)

    n = len(clubs)
    prior = np.zeros(2 * n + 2)
    for i, code in enumerate(clubs):
        if code not in settled:
            prior[i], prior[n + i] = PROMOTED_PRIOR
    prior[2 * n], prior[2 * n + 1] = np.log(1.3), 0.2

    index = {code: i for i, code in enumerate(clubs)}
    h = train["home_team_code"].map(index).to_numpy(dtype=int)
    a = train["away_team_code"].map(index).to_numpy(dtype=int)
    m = len(train)
    rows = np.arange(m)
    x = np.zeros((2 * m, 2 * n + 2))
    x[rows, h], x[rows, n + a], x[rows, 2 * n], x[rows, 2 * n + 1] = 1.0, -1.0, 1.0, 1.0
    x[m + rows, a], x[m + rows, n + h], x[m + rows, 2 * n] = 1.0, -1.0, 1.0

    ys, ws = [], []
    for side in ("home", "away"):
        total, weight = np.zeros(m), np.zeros(m)
        for col, w in (("market", p.w_market), ("xg", p.w_xg), ("goals", p.w_goals)):
            v = train[f"{side}_{col}"].to_numpy(dtype=float)
            ok = ~np.isnan(v)
            total += np.where(ok, np.nan_to_num(v), 0.0) * w
            weight += np.where(ok, w, 0.0)
        ys.append(total / weight)
        ws.append(weight * decay)
    y, w_all = np.concatenate(ys), np.concatenate(ws)

    penalty = np.full(2 * n + 2, p.ridge)
    penalty[-2:] = 0.05
    beta = prior.copy()
    for _ in range(25):
        mean = np.exp(x @ beta)
        grad = x.T @ (w_all * (y - mean)) - penalty * (beta - prior)
        hess = (x * (w_all * mean)[:, None]).T @ x + np.diag(penalty)
        step = np.linalg.solve(hess, grad)
        beta = beta + np.clip(step, -1.0, 1.0)
        if np.abs(step).max() < 1e-8:
            break
    return TeamRatings(
        attack={c: float(beta[i]) for i, c in enumerate(clubs)},
        defence={c: float(beta[n + i]) for i, c in enumerate(clubs)},
        mu=float(beta[2 * n]),
        home=float(beta[2 * n + 1]),
    )
