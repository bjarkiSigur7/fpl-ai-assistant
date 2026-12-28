"""As-of player state: everything known about a player before a gameweek's deadline.

:func:`player_states` returns one row per ``(season, gw, player_code)`` whose ``s_*``
columns use only matches from strictly earlier gameweeks, plus pre-deadline facts for
that gameweek (price and FPL transfers). The forecasting engine joins these states to
fixtures up to several gameweeks ahead, so a horizon-3 row is trained on exactly the
information a horizon-3 forecast has.

Transfers matter: managers sell injured players and buy returning ones before the
deadline, which makes them a decade-long archive of team news that ``status`` flags
(only snapshotted live) cannot provide.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["STATE_PREFIX", "player_states"]

STATE_PREFIX = "s_"

#: Half-lives, in team matches, for playing-time averages.
_TIME_HALF_LIVES = (1.0, 3.0, 8.0, 25.0)
#: Half-lives, in team matches, for per-90 event rates.
_RATE_HALF_LIVES = (6.0, 20.0, 60.0)
#: Event columns turned into decayed per-90 rates.
_EVENTS = ("goals", "assists", "xg", "xa", "bps", "bonus", "points", "saves", "defcon", "yellow")


def _num(df: pd.DataFrame, col: str) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), np.nan)
    return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def _defcon_count(df: pd.DataFrame) -> np.ndarray:
    """Position-relevant defensive actions; NaN in seasons without the inputs."""
    direct = _num(df, "defensive_contribution")
    pos = df["position"].astype(str).to_numpy()
    base = _num(df, "tackles") + _num(df, "clearances_blocks_interceptions")
    base = base + np.where(pos == "DEF", 0.0, _num(df, "recoveries"))
    out = np.where(np.isnan(direct), base, direct)
    return np.where(pos == "GKP", np.nan, out)


def _match_frame(pm: pd.DataFrame) -> pd.DataFrame:
    d = pm[~pm["void_gw"].astype("boolean").fillna(False).astype(bool)]
    minutes = _num(d, "minutes")
    starts = _num(d, "starts")
    xg, xa = _num(d, "xg"), _num(d, "xa")
    out = pd.DataFrame(
        {
            "season": d["season"].to_numpy(dtype=int),
            "gw": d["gw"].to_numpy(dtype=int),
            "fixture": d["fpl_fixture_id"].to_numpy(dtype=int),
            "player_code": d["player_code"].to_numpy(dtype=int),
            "team_code": d["team_code"].to_numpy(dtype=int),
            "position": d["position"].astype(str).to_numpy(),
            "price": _num(d, "price"),
            "kickoff": pd.to_datetime(d["kickoff_utc"], utc=True).to_numpy()
            if "kickoff_utc" in d.columns
            else np.datetime64("NaT"),
            "minutes": minutes,
            "start": np.where(np.isnan(starts), minutes >= 60, (starts > 0) | (minutes >= 60)),
            "goals": _num(d, "goals_scored"),
            "assists": _num(d, "assists"),
            # FPL (Opta) xG from 2022-23; Understat before that. Understat is not
            # available in-season, so its own columns must never be features.
            "xg": np.where(np.isnan(xg), _num(d, "us_xg"), xg),
            "xa": np.where(np.isnan(xa), _num(d, "us_xa"), xa),
            "bps": _num(d, "bps"),
            "bonus": _num(d, "bonus"),
            "points": _num(d, "total_points"),
            "saves": _num(d, "saves"),
            "defcon": _defcon_count(d),
            "yellow": _num(d, "yellow_cards"),
        }
    )
    return out


def player_states(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build the as-of state table from ``player_match`` and ``player_gw``.

    Rows of unplayed fixtures (NaN minutes) are allowed: they get a state but never
    update one, so live rosters go through the same code as history.
    """
    pm = tables["player_match"]
    if "kickoff_utc" not in pm.columns:
        fx = tables["fixtures"][["season", "fpl_fixture_id", "kickoff_utc"]]
        pm = pm.merge(fx, on=["season", "fpl_fixture_id"], how="left")
    d = _match_frame(pm)
    d = d.sort_values(["player_code", "season", "gw", "kickoff", "fixture"], kind="stable")
    d = d.reset_index(drop=True)
    n = len(d)

    codes, player = np.unique(d["player_code"].to_numpy(), return_inverse=True)
    first = np.r_[True, player[1:] != player[:-1]]
    start_idx = np.maximum.accumulate(np.where(first, np.arange(n), 0))
    order = np.arange(n) - start_idx
    steps = int(order.max()) + 1
    by_step = [np.flatnonzero(order == k) for k in range(steps)]

    minutes = d["minutes"].to_numpy()
    played_row = ~np.isnan(minutes)
    mins = np.nan_to_num(minutes)
    started = d["start"].to_numpy(dtype=float)
    on = (mins > 0).astype(float)
    events = np.column_stack([d[c].to_numpy(dtype=float) for c in _EVENTS])
    has = ~np.isnan(events)
    events = np.nan_to_num(events)
    season = d["season"].to_numpy()
    team = d["team_code"].to_numpy()
    kick = d["kickoff"].to_numpy().astype("datetime64[s]").astype("int64") / 86400.0

    p = len(codes)
    td = 0.5 ** (1.0 / np.array(_TIME_HALF_LIVES))
    rd = 0.5 ** (1.0 / np.array(_RATE_HALF_LIVES))
    t_w = np.zeros((p, len(td)))
    t_sum = np.zeros((p, len(td), 4))  # minutes, start, played, 60+
    r_num = np.zeros((p, len(rd), len(_EVENTS)))
    r_min = np.zeros((p, len(rd), len(_EVENTS)))
    last = np.full((p, 4), np.nan)  # minutes in each of the last four matches
    zeros, streak, seen = np.zeros(p), np.zeros(p), np.zeros(p)
    peak = np.zeros(p)  # start share just before the current absence
    last_day, last_team, last_season = np.full(p, np.nan), np.full(p, -1), np.full(p, -1)
    szn_min, szn_start, szn_n = np.zeros(p), np.zeros(p), np.zeros(p)

    names = [f"{STATE_PREFIX}{k}_{h:g}" for h in _TIME_HALF_LIVES for k in ("min", "st", "on", "full")]
    names += [f"{STATE_PREFIX}{e}90_{h:g}" for h in _RATE_HALF_LIVES for e in _EVENTS]
    names += [f"{STATE_PREFIX}exp_{h:g}" for h in _RATE_HALF_LIVES]
    names += [f"{STATE_PREFIX}last{i}" for i in range(1, 5)]
    names += [f"{STATE_PREFIX}{k}" for k in (
        "zeros", "streak", "seen", "peak", "days_out", "new_club", "new_season",
        "season_min", "season_start_share", "season_n",
    )]
    feats = np.full((n, len(names)), np.nan, dtype=np.float32)

    for idx in by_step:
        q = player[idx]
        new = last_season[q] != season[idx]
        szn_min[q[new]] = szn_start[q[new]] = szn_n[q[new]] = 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            t_mean = np.where(t_w[q][:, :, None] > 0, t_sum[q] / t_w[q][:, :, None], np.nan)
            rate = np.where(r_min[q] > 0, 90.0 * r_num[q] / r_min[q], np.nan)
            share = np.where(szn_n[q] > 0, szn_start[q] / szn_n[q], np.nan)
        feats[idx] = np.column_stack(
            [
                t_mean.reshape(len(idx), -1),
                rate.reshape(len(idx), -1),
                r_min[q][:, :, 0],
                last[q],
                zeros[q], streak[q], seen[q], peak[q],
                kick[idx] - last_day[q],
                (last_team[q] != team[idx]) & (last_team[q] >= 0),
                new,
                szn_min[q], share, szn_n[q],
            ]
        )
        u = idx[played_row[idx]]
        if not u.size:
            continue
        q = player[u]
        vals = np.column_stack([mins[u], started[u], on[u], mins[u] >= 60])
        with np.errstate(divide="ignore", invalid="ignore"):
            before = np.where(t_w[q, 1] > 0, t_sum[q, 1, 1] / t_w[q, 1], 0.0)
        out_now = mins[u] == 0
        peak[q] = np.where(out_now & (zeros[q] == 0), before, np.where(out_now, peak[q], 0.0))
        t_sum[q] = t_sum[q] * td[None, :, None] + vals[:, None, :]
        t_w[q] = t_w[q] * td[None] + 1.0
        ex = mins[u][:, None] * has[u]
        r_num[q] = r_num[q] * rd[None, :, None] + (events[u] * has[u])[:, None, :]
        r_min[q] = r_min[q] * rd[None, :, None] + ex[:, None, :]
        last[q] = np.column_stack([mins[u], last[q][:, :3]])
        zeros[q] = np.where(out_now, zeros[q] + 1, 0.0)
        streak[q] = np.where(started[u] > 0, streak[q] + 1, 0.0)
        seen[q] += 1
        last_day[q] = np.where(out_now, last_day[q], kick[u])
        last_team[q], last_season[q] = team[u], season[u]
        szn_min[q] += mins[u]
        szn_start[q] += started[u]
        szn_n[q] += 1

    state = pd.concat(
        [
            d[["season", "gw", "player_code", "team_code", "position", "price"]],
            pd.DataFrame(feats, columns=names),
        ],
        axis=1,
    )
    # First match of a (double) gameweek: nothing from the gameweek itself is known.
    state = state.drop_duplicates(["season", "gw", "player_code"], keep="first")
    state = _add_transfers(state, tables["player_gw"])
    return _add_squad_context(state).reset_index(drop=True)


def _add_transfers(state: pd.DataFrame, player_gw: pd.DataFrame) -> pd.DataFrame:
    g = pd.DataFrame(
        {
            "season": player_gw["season"].to_numpy(dtype=int),
            "gw": player_gw["gw"].to_numpy(dtype=int),
            "player_code": player_gw["player_code"].to_numpy(dtype=int),
            "tin": _num(player_gw, "transfers_in_event"),
            "tout": _num(player_gw, "transfers_out_event"),
        }
    ).drop_duplicates(["season", "gw", "player_code"], keep="last")
    totals = g.groupby(["season", "gw"])[["tin", "tout"]].transform("sum")
    ok = (totals["tin"] > 0) & (totals["tout"] > 0)
    # Shares of the week's market: comparable across eras and before the deadline.
    s_in = (1e4 * g["tin"] / totals["tin"]).where(ok)
    s_out = (1e4 * g["tout"] / totals["tout"]).where(ok)
    g["s_tin"], g["s_tout"] = np.log1p(s_in), np.log1p(s_out)
    g["s_tnet"] = np.log((s_in + 0.5) / (s_out + 0.5))
    g = g.sort_values(["player_code", "season", "gw"], kind="stable")
    prev = g.groupby(["player_code", "season"])[["s_tin", "s_tout", "s_tnet"]]
    g[["s_tin_prev", "s_tout_prev", "s_tnet_prev"]] = prev.shift(1).to_numpy()
    return state.merge(g.drop(columns=["tin", "tout"]), on=["season", "gw", "player_code"], how="left")


def _add_squad_context(state: pd.DataFrame) -> pd.DataFrame:
    """Rank and competition within the player's club and position."""
    s = state.copy()
    keys = ["season", "gw", "team_code", "position"]
    s["s_price"] = s["price"]
    grp = s.groupby(keys)
    share = s["s_st_3"].fillna(0.0)
    s["s_price_rank"] = grp["price"].rank(ascending=False, method="min")
    s["s_start_rank"] = share.groupby([s[k] for k in keys]).rank(ascending=False, method="min")
    s["s_rivals"] = share.groupby([s[k] for k in keys]).transform("sum") - share
    s["s_rival_out"] = (
        s["s_tout"].groupby([s[k] for k in keys]).transform("max")
    )
    club = ["season", "gw", "team_code"]
    s["s_price_share"] = s["price"] / s.groupby(club)["price"].transform("mean")
    xg = (s["s_xg90_20"].fillna(0.0) * s["s_min_3"].fillna(0.0) / 90.0)
    xa = (s["s_xa90_20"].fillna(0.0) * s["s_min_3"].fillna(0.0) / 90.0)
    club_keys = [s[k] for k in club]
    s["s_xg_share"] = xg / xg.groupby(club_keys).transform("sum").clip(lower=0.2)
    s["s_xa_share"] = xa / xa.groupby(club_keys).transform("sum").clip(lower=0.2)
    return s
