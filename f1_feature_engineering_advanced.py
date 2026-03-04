# f1_feature_engineering_advanced.py
# -----------------------------------------------------------
# Feature engineering for F1 race outcome modeling (2019–2025).
# - Leak-free rolling features (driver/team/track)
# - Regulation-era & season-context features
# - Outputs 40+ engineered features + target columns
#
# Usage:
#   python f1_feature_engineering_advanced.py ^
#       --in f1_results_2019_2025_clean.csv ^
#       --out f1_features_2019_2025.csv
#
# Notes:
# - Expects schema:
#   Year, Round, RaceName, FullName, TeamName, Position, Points, Podium, Win, DNF
# - No same-race leakage: all rolling features are .shift(1)
# - Season context uses the actual max round per season
# -----------------------------------------------------------

import argparse
import math
from typing import List, Dict

import numpy as np
import pandas as pd


# ------------------------------
# Team name normalization
# ------------------------------
TEAM_NAME_MAP = {
    # ── 2026 renames ──
    "Kick Sauber":                "Audi",
    "Kick Sauber-Ferrari":        "Audi",
    "RB":                         "Racing Bulls",
    "RB-Honda RBPT":              "Racing Bulls",
    "Racing Bulls-Honda RBPT":    "Racing Bulls",
    # ── Red Bull engine-suffix variants ──
    "Red Bull Racing-Honda":      "Red Bull Racing",
    "Red Bull Racing-Honda RBPT": "Red Bull Racing",
    "Red Bull Racing-RBPT":       "Red Bull Racing",
    # ── McLaren ──
    "McLaren-Mercedes":           "McLaren",
    # ── Aston Martin ──
    "Aston Martin-Mercedes":      "Aston Martin",
    "Aston Martin Aramco-Mercedes": "Aston Martin",
    # ── Alpine / Renault lineage ──
    "Alpine-Renault":             "Alpine",
    "Renault":                    "Alpine",
    # ── Williams ──
    "Williams-Mercedes":          "Williams",
    # ── Haas ──
    "Haas-Ferrari":               "Haas",
    "Haas F1 Team":               "Haas",
    # ── AlphaTauri / Toro Rosso lineage → Racing Bulls ──
    "AlphaTauri":                 "Racing Bulls",
    "AlphaTauri-Honda":           "Racing Bulls",
    "AlphaTauri-Honda RBPT":      "Racing Bulls",
    "AlphaTauri-RBPT":            "Racing Bulls",
    "Toro Rosso":                 "Racing Bulls",
    "Toro Rosso-Honda":           "Racing Bulls",
    # ── Alfa Romeo / Sauber lineage → Audi ──
    "Alfa Romeo Racing":          "Audi",
    "Alfa Romeo Racing-Ferrari":  "Audi",
    "Alfa Romeo-Ferrari":         "Audi",
    "Alfa Romeo":                 "Audi",
    # ── Racing Point → Aston Martin ──
    "Racing Point":               "Aston Martin",
    "Racing Point-BWT Mercedes":  "Aston Martin",
}


def normalize_team_names(df: pd.DataFrame) -> pd.DataFrame:
    """Map historical team names to current names for rolling stat continuity."""
    df = df.copy()
    df["TeamName"] = df["TeamName"].replace(TEAM_NAME_MAP)
    return df


def apply_cold_start_defaults(df: pd.DataFrame) -> pd.DataFrame:
    """Fill NaN features for brand-new drivers/teams with data-driven defaults.

    - New drivers (all key driver features NaN): position features set to
      ~P18-P20 range (75th-pctl of position cols), points/rate features set
      to low percentile (25th for points, 15th for success rates).
    - New teams (all key team features NaN): bottom-quartile team features.
    - Partial data (e.g. Hadjar with some 2025 races): NOT overridden.
    """
    df = df.copy()

    # --- detect cold-start rows ---
    drv_sentinel = ["drv_points_mean_3", "drv_points_mean_5", "drv_points_mean_10"]
    drv_sentinel = [c for c in drv_sentinel if c in df.columns]
    cold_driver = df[drv_sentinel].isna().all(axis=1) if drv_sentinel else pd.Series(False, index=df.index)

    team_sentinel = ["team_points_mean_3", "team_points_mean_5", "team_points_mean_10"]
    team_sentinel = [c for c in team_sentinel if c in df.columns]
    cold_team = df[team_sentinel].isna().all(axis=1) if team_sentinel else pd.Series(False, index=df.index)

    if not cold_driver.any() and not cold_team.any():
        return df  # nothing to fill

    # --- compute baselines from non-NaN data ---
    def _fill_col(col, pctl):
        """Return the given percentile of non-NaN values for *col*, or 0."""
        if col not in df.columns:
            return 0.0
        valid = df.loc[~cold_driver & ~cold_team, col].dropna()
        return float(valid.quantile(pctl)) if len(valid) > 0 else 0.0

    # Driver feature defaults  (rookie prior: ~P18-P20 expected position)
    drv_defaults = {}
    for col in [c for c in df.columns if c.startswith("drv_")]:
        if "pos_mean" in col or "best_pos" in col:
            drv_defaults[col] = _fill_col(col, 0.75)     # higher pos = worse
        elif "rate" in col and "dnf" in col:
            drv_defaults[col] = _fill_col(col, 0.50)     # median DNF rate
        elif "rate" in col:
            drv_defaults[col] = _fill_col(col, 0.15)     # low success rates
        elif "career_starts" in col:
            drv_defaults[col] = 0
        elif "season_pts" in col:
            drv_defaults[col] = 0.0
        elif "std" in col:
            drv_defaults[col] = _fill_col(col, 0.50)     # median variability
        elif "momentum" in col:
            drv_defaults[col] = 0.0                       # neutral trend
        else:
            drv_defaults[col] = _fill_col(col, 0.25)     # low points

    # Track feature defaults  (never been to any track)
    trk_defaults = {}
    for col in [c for c in df.columns if c.startswith("trk_")]:
        if "starts_prior" in col:
            trk_defaults[col] = 0
        elif "pos_mean" in col or "best_pos" in col:
            trk_defaults[col] = _fill_col(col, 0.75)
        else:
            trk_defaults[col] = _fill_col(col, 0.25)

    # Team feature defaults  (bottom-quartile, not zeros)
    team_defaults = {}
    for col in [c for c in df.columns if c.startswith("team_")]:
        if "rate" in col and "dnf" in col:
            team_defaults[col] = _fill_col(col, 0.50)
        elif "rate" in col:
            team_defaults[col] = _fill_col(col, 0.15)
        elif "season_pts" in col:
            team_defaults[col] = 0.0
        elif "teammate_strength" in col or "proxy" in col:
            team_defaults[col] = 0.0
        else:
            team_defaults[col] = _fill_col(col, 0.25)

    # --- apply to cold rows only ---
    if cold_driver.any():
        for col, val in {**drv_defaults, **trk_defaults}.items():
            if col in df.columns:
                df.loc[cold_driver, col] = df.loc[cold_driver, col].fillna(val)

    if cold_team.any():
        for col, val in team_defaults.items():
            if col in df.columns:
                df.loc[cold_team, col] = df.loc[cold_team, col].fillna(val)

    return df


# ------------------------------
# Helpers (no same-race leakage)
# ------------------------------
def sort_chronologically(df: pd.DataFrame) -> pd.DataFrame:
    # Chronological order only; don't sort by Position (prevents leakage)
    return df.sort_values(["Year", "Round", "RaceName", "FullName"]).reset_index(drop=True)


def safe_fill_pos_for_metrics(pos: pd.Series, dnf_as_pos: int = 23) -> pd.Series:
    """Fill NaN Position (DNFs) with a backstop rank for position-based metrics."""
    s = pd.to_numeric(pos, errors="coerce")
    return s.fillna(dnf_as_pos)


def rolling_mean_shifted(s: pd.Series, window: int, min_periods: int = 1) -> pd.Series:
    return s.shift(1).rolling(window=window, min_periods=min_periods).mean()


def rolling_sum_shifted(s: pd.Series, window: int, min_periods: int = 1) -> pd.Series:
    return s.shift(1).rolling(window=window, min_periods=min_periods).sum()


def rolling_std_shifted(s: pd.Series, window: int, min_periods: int = 2) -> pd.Series:
    return s.shift(1).rolling(window=window, min_periods=min_periods).std()


def expanding_min_shifted(s: pd.Series) -> pd.Series:
    # expanding min up to prior observation
    return s.shift(1).expanding().min()


def cumcount_shifted(g: pd.core.groupby.generic.SeriesGroupBy) -> pd.Series:
    # career/track starts up to prior observation
    return g.cumcount()


# ------------------------------
# Feature builders
# ------------------------------
def add_driver_features(df: pd.DataFrame,
                        dnf_as_pos: int = 23,
                        driver_windows: List[int] = [3, 5, 10]) -> pd.DataFrame:
    """Driver form features: rolling points/positions/top10/podium/win/dnf, momentum, etc."""
    df = df.copy()
    df["Position_for_metrics"] = safe_fill_pos_for_metrics(df["Position"], dnf_as_pos)

    # group per driver in strict chronological order
    df = df.sort_values(["FullName", "Year", "Round", "RaceName"]).reset_index(drop=True)
    g = df.groupby("FullName", sort=False)

    # Rolling points/position means
    for w in driver_windows:
        df[f"drv_points_mean_{w}"] = g["Points"].transform(lambda s: rolling_mean_shifted(s, w))
        df[f"drv_pos_mean_{w}"] = g["Position_for_metrics"].transform(lambda s: rolling_mean_shifted(s, w))

    # Rolling rates
    is_top10 = (df["Position"].le(10)).astype(int).fillna(0)
    is_podium = df["Podium"].astype(int)
    is_win = df["Win"].astype(int)
    is_dnf = df["DNF"].astype(int)

    df["drv_top10_rate_5"] = g[is_top10.name].transform(lambda s: rolling_mean_shifted(is_top10.loc[s.index], 5))
    df["drv_podium_rate_5"] = g[is_podium.name].transform(lambda s: rolling_mean_shifted(is_podium.loc[s.index], 5))
    df["drv_win_rate_5"] = g[is_win.name].transform(lambda s: rolling_mean_shifted(is_win.loc[s.index], 5))
    df["drv_dnf_rate_5"] = g[is_dnf.name].transform(lambda s: rolling_mean_shifted(is_dnf.loc[s.index], 5))

    # Variability / momentum
    df["drv_points_std_5"] = g["Points"].transform(lambda s: rolling_std_shifted(s, 5))
    df["drv_points_momentum_3_10"] = df["drv_points_mean_3"] - df["drv_points_mean_10"]
    df["drv_best_pos_5"] = g["Position_for_metrics"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).min())

    # Season-to-date cumulative points (prior to this race)
    df["drv_season_pts_to_date"] = (
        df.sort_values(["FullName", "Year", "Round"])
          .groupby(["FullName", "Year"], sort=False)["Points"]
          .cumsum()
          .groupby([df["FullName"], df["Year"]], sort=False).shift(1)
    )

    # Career starts to date
    df["drv_career_starts"] = g.cumcount()  # 0,1,2... = prior starts


    # Restore overall chronological order
    df = df.sort_values(["Year", "Round", "RaceName", "FullName"]).reset_index(drop=True)
    return df


def add_track_features(df: pd.DataFrame,
                       dnf_as_pos: int = 23) -> pd.DataFrame:
    """Driver’s track-specific experience and form."""
    df = df.copy()
    df["Position_for_metrics"] = safe_fill_pos_for_metrics(df["Position"], dnf_as_pos)

    # Per (Driver, Track)
    df = df.sort_values(["FullName", "RaceName", "Year", "Round"]).reset_index(drop=True)
    g = df.groupby(["FullName", "RaceName"], sort=False)
    df["trk_driver_starts_prior"] = g.cumcount()  # prior appearances at this track


    # Rolling/expanding performance at this track (prior only)
    df["trk_points_mean_3"] = g["Points"].transform(lambda s: rolling_mean_shifted(s, 3))
    df["trk_pos_mean_3"] = g["Position_for_metrics"].transform(lambda s: rolling_mean_shifted(s, 3))
    df["trk_best_pos_ever"] = g["Position_for_metrics"].transform(expanding_min_shifted)

    # Back to race chronology
    df = df.sort_values(["Year", "Round", "RaceName", "FullName"]).reset_index(drop=True)
    return df


def _build_team_round_table(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate to one row per (Year, Round, TeamName)."""
    tmp = (
        df.groupby(["Year", "Round", "TeamName"], as_index=False)
          .agg(
              team_points=("Points", "sum"),
              team_podiums=("Podium", "sum"),
              team_wins=("Win", "sum"),
              team_dnfs=("DNF", "sum"),
          )
          .sort_values(["TeamName", "Year", "Round"], ignore_index=True)
    )
    # Convert counts to indicators for "any" events that better reflect team performance
    tmp["team_any_podium"] = (tmp["team_podiums"] > 0).astype(int)
    tmp["team_any_win"] = (tmp["team_wins"] > 0).astype(int)
    tmp["team_any_dnf"] = (tmp["team_dnfs"] > 0).astype(int)
    return tmp


def add_team_features(df: pd.DataFrame,
                      team_windows_pts: List[int] = [3, 5, 10],
                      team_windows_rate: List[int] = [5, 10]) -> pd.DataFrame:
    """Team performance trends (points & event rates), joined back to each driver row."""
    df = df.copy()
    team_round = _build_team_round_table(df)

    tg = team_round.groupby("TeamName", sort=False)

    # Rolling team points means
    for w in team_windows_pts:
        team_round[f"team_points_mean_{w}"] = tg["team_points"].transform(lambda s: rolling_mean_shifted(s, w))

    # Rolling team event rates (any podium/win/dnf)
    for w in team_windows_rate:
        team_round[f"team_podium_rate_{w}"] = tg["team_any_podium"].transform(lambda s: rolling_mean_shifted(s, w))
        team_round[f"team_win_rate_{w}"] = tg["team_any_win"].transform(lambda s: rolling_mean_shifted(s, w))
        team_round[f"team_dnf_rate_{w}"] = tg["team_any_dnf"].transform(lambda s: rolling_mean_shifted(s, w))

    # Season-to-date team points (prior)
    team_round["team_season_pts_to_date"] = (
        team_round.sort_values(["TeamName", "Year", "Round"])
                  .groupby(["TeamName", "Year"], sort=False)["team_points"]
                  .cumsum()
                  .groupby([team_round["TeamName"], team_round["Year"]], sort=False)
                  .shift(1)
    )

    # Join back to each driver row
    df = df.merge(
        team_round,
        on=["Year", "Round", "TeamName"],
        how="left",
        validate="m:1"
    )

    # Teammate approximation (team mean minus driver’s rolling)
    # If you later add an explicit teammate-link feature, you can replace this.
    if "drv_points_mean_5" in df.columns and "team_points_mean_5" in df.columns:
        df["teammate_strength_proxy_5"] = df["team_points_mean_5"] - df["drv_points_mean_5"]

    return df


def add_regulation_and_season_features(df: pd.DataFrame) -> pd.DataFrame:
    """Regulation era (post-2022) + season context / pressure."""
    df = df.copy()
    # Max rounds per year (use schedule-known count; safe from leakage)
    year_max_round = df.groupby("Year")["Round"].max().to_dict()

    def season_row_features(row) -> Dict[str, float]:
        year = int(row["Year"])
        r = int(row["Round"])
        max_r = max(1, int(year_max_round.get(year, 24)))

        post_2022 = 1 if year >= 2022 else 0
        post_2026 = 1 if year >= 2026 else 0
        season_progress = r / max_r

        early = 1 if r <= max(3, max_r // 5) else 0
        mid = 1 if (r > max(3, max_r // 5) and r <= max_r - 6) else 0
        late = 1 if r > max_r - 6 else 0

        # linear ramp over last ~9 rounds
        pressure = max(0.0, (r - (max_r - 9)) / 9.0)

        return {
            "era_post_2022": post_2022,
            "era_post_2026": post_2026,
            "season_progress": season_progress,
            "season_early": early,
            "season_mid": mid,
            "season_late": late,
            "championship_pressure": pressure,
        }

    feat_df = pd.DataFrame([season_row_features(r) for _, r in df.iterrows()])
    df = pd.concat([df.reset_index(drop=True), feat_df.reset_index(drop=True)], axis=1)

    # Interactions: driver/team form x regulation era
    if "drv_points_mean_5" in df.columns:
        df["drv_points_mean_5_x_post22"] = df["drv_points_mean_5"] * df["era_post_2022"]
        df["drv_points_mean_5_x_post26"] = df["drv_points_mean_5"] * df["era_post_2026"]
    if "team_points_mean_5" in df.columns:
        df["team_points_mean_5_x_post22"] = df["team_points_mean_5"] * df["era_post_2022"]
        df["team_points_mean_5_x_post26"] = df["team_points_mean_5"] * df["era_post_2026"]

    return df


def assemble_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Create target columns for training."""
    y = pd.DataFrame(index=df.index)
    # Regression target
    y["y_position"] = df["Position"]
    # Binary targets
    y["y_win"] = df["Win"].astype(int)
    y["y_podium"] = df["Podium"].astype(int)
    y["y_points_scored"] = (df["Points"] > 0).astype(int)
    y["y_top10"] = (df["Position"].le(10)).astype(int).fillna(0)
    y["y_dnf"] = df["DNF"].astype(int)

    # Attach identifiers
    base_cols = ["Year", "Round", "RaceName", "FullName", "TeamName"]
    y = pd.concat([df[base_cols].reset_index(drop=True), y.reset_index(drop=True)], axis=1)
    return y


def build_feature_table(df: pd.DataFrame, dnf_as_pos: int = 23) -> pd.DataFrame:
    """Full pipeline to generate features from raw race-level rows."""
    # Sort chronologically (no position in sort keys)
    df = sort_chronologically(df)

    # Normalize team names for historical continuity (e.g. Kick Sauber -> Audi)
    df = normalize_team_names(df)

    # Base identifiers
    base_cols = ["Year", "Round", "RaceName", "FullName", "TeamName", "Position", "Points", "Podium", "Win", "DNF"]

    # Driver features
    df = add_driver_features(df, dnf_as_pos=dnf_as_pos)

    # Track features
    df = add_track_features(df, dnf_as_pos=dnf_as_pos)

    # Team features (requires driver features for teammate proxy)
    df = add_team_features(df)

    # Regulation-era & season features
    df = add_regulation_and_season_features(df)

    # Targets
    targets = assemble_targets(df)

    # Select feature columns (everything engineered minus raw label columns)
    keep_cols = [
        # identifiers
        "Year","Round","RaceName","FullName","TeamName",
        # driver rolling / form
        "drv_points_mean_3","drv_points_mean_5","drv_points_mean_10",
        "drv_pos_mean_3","drv_pos_mean_5","drv_pos_mean_10",
        "drv_top10_rate_5","drv_podium_rate_5","drv_win_rate_5","drv_dnf_rate_5",
        "drv_points_std_5","drv_points_momentum_3_10","drv_best_pos_5","drv_season_pts_to_date","drv_career_starts",
        # track features
        "trk_driver_starts_prior","trk_points_mean_3","trk_pos_mean_3","trk_best_pos_ever",
        # team features
        "team_points_mean_3","team_points_mean_5","team_points_mean_10",
        "team_podium_rate_5","team_podium_rate_10","team_win_rate_5","team_win_rate_10",
        "team_dnf_rate_5","team_dnf_rate_10","team_season_pts_to_date","teammate_strength_proxy_5",
        # regulation/season context
        "era_post_2022","era_post_2026",
        "season_progress","season_early","season_mid","season_late","championship_pressure",
        "drv_points_mean_5_x_post22","team_points_mean_5_x_post22",
        "drv_points_mean_5_x_post26","team_points_mean_5_x_post26",
        # raw useful signals (OPTIONAL to keep; model can ignore if not used)
        "Points","Podium","Win","DNF","Position"
    ]

    # Apply cold-start defaults for new drivers/teams (fills NaN with priors)
    X = df[keep_cols].copy()
    X = apply_cold_start_defaults(X)

    return X, targets


# ------------------------------
# CLI
# ------------------------------
def main():
    ap = argparse.ArgumentParser(description="F1 feature engineering (leak-free rolling features).")
    ap.add_argument("--in", dest="inp", required=True, help="Input CSV (e.g., f1_results_2019_2025_clean.csv)")
    ap.add_argument("--out", dest="out", required=True, help="Output features CSV")
    ap.add_argument("--out-targets", dest="out_targets", default=None, help="Optional targets CSV (else merged output)")
    ap.add_argument("--dnf-fill", dest="dnf_fill", type=int, default=23, help="DNF placeholder for position-based metrics (grid size + 1)")
    args = ap.parse_args()

    df = pd.read_csv(args.inp)

    # basic schema check / coerce
    needed = {"Year","Round","RaceName","FullName","TeamName","Position","Points","Podium","Win","DNF"}
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Input is missing required columns: {missing}")

    # build features & targets
    X, y = build_feature_table(df, dnf_as_pos=args.dnf_fill)

    if args.out_targets:
        X.to_csv(args.out, index=False)
        y.to_csv(args.out_targets, index=False)
        print(f"[DONE] Features -> {args.out}")
        print(f"[DONE] Targets  -> {args.out_targets}")
    else:
        # Merge features + targets for a single training table (convenient)
        merged = pd.merge(
            X,
            y,
            on=["Year","Round","RaceName","FullName","TeamName"],
            how="left",
            validate="1:1"
        )
        merged.to_csv(args.out, index=False)
        print(f"[DONE] Features+Targets -> {args.out}")

    # quick sanity print
    print(f"[ROWS] {len(df)} input rows  ->  {len(X)} feature rows")


if __name__ == "__main__":
    main()
