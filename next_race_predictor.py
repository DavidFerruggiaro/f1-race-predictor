# Next-race & multi-round predictor with iterative carry-forward
# - Uses calibrated models if present
# - Updates season stage flags and (if available) season points features each round
# - Produces different predictions for rounds 15,16,... because features evolve
#
# Usage:
#   python next_race_predictor.py --rounds 1 --total-rounds 24
#   python next_race_predictor.py --rounds 5 --total-rounds 24
#
import os
import argparse
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
import joblib

from f1_feature_engineering_advanced import apply_cold_start_defaults

warnings.filterwarnings("ignore")

POINTS_TABLE = {1:25, 2:18, 3:15, 4:12, 5:10, 6:8, 7:6, 8:4, 9:2, 10:1}

def exp_points_from_position(pos: float) -> float:
    """Piecewise-linear interpolation of FIA points from expected position."""
    if np.isnan(pos):
        return 0.0
    if pos <= 1:
        return POINTS_TABLE[1]
    if pos >= 10:
        # interpolate between floor/ceil if 10<pos<11, else 0 for >10
        if pos < 11:
            f, c = int(np.floor(pos)), int(np.ceil(pos))
            pf = POINTS_TABLE.get(f, 0)
            pc = POINTS_TABLE.get(c, 0)
            w = pos - f
            return (1 - w) * pf + w * pc
        return 0.0
    f, c = int(np.floor(pos)), int(np.ceil(pos))
    pf = POINTS_TABLE.get(f, 0)
    pc = POINTS_TABLE.get(c, 0)
    w = pos - f
    return (1 - w) * pf + w * pc

def season_flags(round_no: int, total_rounds: int):
    frac = (round_no - 1) / max(total_rounds, 1)
    early = 1 if frac < 1/3 else 0
    mid   = 1 if (1/3 <= frac < 2/3) else 0
    late  = 1 if frac >= 2/3 else 0
    # a smooth 0→1 pressure curve; optionally squared to emphasize late season
    pressure = float(frac ** 2)
    return early, mid, late, pressure

def load_models():
    def pick(fname_base):
        cal = f"models/{fname_base}_cal.pkl"
        raw = f"models/{fname_base}.pkl"
        return cal if os.path.exists(cal) else raw

    win_path    = pick("f1_win_predictor")
    podium_path = pick("f1_podium_predictor")
    top10_path  = pick("f1_top10_predictor")
    pos_path    = "models/f1_position_predictor.pkl"

    win = joblib.load(win_path)
    pod = joblib.load(podium_path)
    t10 = joblib.load(top10_path)
    pos = joblib.load(pos_path)

    print("✅ Loaded calibrated models")
    return win, pod, t10, pos

def get_feature_columns(features_csv="f1_features_2019_2025.csv"):
    df = pd.read_csv(features_csv, nrows=5)
    exclude = {
        "Year","Round","RaceName","FullName","TeamName",
        "Points","Podium","Win","DNF","Position",
        "y_position","y_win","y_podium","y_points_scored","y_top10","y_dnf"
    }
    feature_cols = [c for c in df.columns if c not in exclude]
    return feature_cols

def driver_snapshot(features_csv="f1_features_2019_2025.csv", year=2025):
    df = pd.read_csv(features_csv)
    df = df[df["Year"] == year].sort_values(["Round","FullName"])
    # take last row per driver (latest completed round)
    snap = df.groupby("FullName", as_index=False).tail(1).reset_index(drop=True)
    last_round = int(snap["Round"].max())
    print(f"📅 Season {year}: last completed round={last_round} -> starting at round {last_round+1}")
    print(f"🏎️ Using {len(snap)} driver rows as current form snapshot")
    return snap, last_round

def predict_round(records_df, feature_cols, win_clf, pod_clf, top10_clf, pos_reg):
    records_df = apply_cold_start_defaults(records_df)
    X = records_df[feature_cols].infer_objects(copy=False).fillna(0.0).to_numpy(dtype=float)
    # Predict calibrated probabilities / expected pos
    p_win = win_clf.predict_proba(X)[:, 1] if hasattr(win_clf, "predict_proba") else win_clf.predict(X)
    p_pod = pod_clf.predict_proba(X)[:, 1] if hasattr(pod_clf, "predict_proba") else pod_clf.predict(X)
    p_t10 = top10_clf.predict_proba(X)[:, 1] if hasattr(top10_clf, "predict_proba") else top10_clf.predict(X)
    exp_pos = np.clip(pos_reg.predict(X), 1.0, 22.0)

    out = records_df[["Year","Round","RaceName","FullName","TeamName"]].copy()
    out["win_prob"] = p_win
    out["podium_prob"] = p_pod
    out["top10_prob"] = p_t10
    out["expected_position"] = exp_pos
    out["exp_points"] = [exp_points_from_position(p) for p in exp_pos]
    return out

def apply_carry_forward(snapshot, preds_df, driver_pts_carry, team_pts_carry):
    """If season-points-to-date features exist, bump them by expected points."""
    # Column names may or may not exist based on your feature file
    drv_col = next((c for c in snapshot.columns if c.lower().startswith("drv_season_pts_to_date")), None)
    team_col = next((c for c in snapshot.columns if c.lower().startswith("team_season_pts_to_date")), None)

    # Update driver-level cumulative season points
    if drv_col is not None:
        for i in range(len(snapshot)):
            name = snapshot.at[i, "FullName"]
            snapshot.at[i, drv_col] = float(snapshot.at[i, drv_col]) + driver_pts_carry.get(name, 0.0)

    # Update team-level cumulative season points
    if team_col is not None:
        # compute extra points per team
        for i in range(len(snapshot)):
            team = snapshot.at[i, "TeamName"]
            snapshot.at[i, team_col] = float(snapshot.at[i, team_col]) + team_pts_carry.get(team, 0.0)

    return snapshot

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="f1_features_2019_2025.csv", help="Engineered features CSV")
    ap.add_argument("--rounds", type=int, default=1, help="How many future rounds to predict iteratively")
    ap.add_argument("--total-rounds", type=int, default=24, help="Total rounds in the season for season-stage flags")
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Load models & feature columns
    win_clf, pod_clf, top10_clf, pos_reg = load_models()
    feature_cols = get_feature_columns(args.features)

    # Snapshot at last completed round
    snap, last_round = driver_snapshot(args.features, year=args.year)

    # Ensure required structural columns present in snapshot for printing
    for col, fill in [("RaceName","TBD")]:
        if col not in snap.columns:
            snap[col] = fill

    next_round = last_round + 1
    rounds_to_run = max(1, int(args.rounds))
    total_rounds = int(args.total_rounds)

    all_rows = []      # accumulate per-round predictions
    winners_rows = []  # winners per round

    # Carry-forward stores expected points added each round
    driver_pts_add = defaultdict(float)
    team_pts_add = defaultdict(float)

    for r in range(next_round, min(next_round + rounds_to_run, total_rounds + 1)):
        # fresh working copy
        work = snap.copy()

        # Update Year/Round/RaceName and season-stage flags if those columns exist
        work["Year"] = args.year
        work["Round"] = r
        if "RaceName" in work.columns:
            work["RaceName"] = f"Round {r}"

        early, mid, late, pressure = season_flags(r, total_rounds)
        if "season_early" in work.columns: work["season_early"] = early
        if "season_mid"   in work.columns: work["season_mid"]   = mid
        if "season_late"  in work.columns: work["season_late"]  = late
        if "championship_pressure" in work.columns: work["championship_pressure"] = pressure

        # Apply carry-forward to season points features (if present)
        work = apply_carry_forward(work, None, driver_pts_add, team_pts_add)

        # Predict this round
        round_preds = predict_round(work, feature_cols, win_clf, pod_clf, top10_clf, pos_reg)
        round_preds["RoundLabel"] = f"Round {r}"

        # Sort by win prob, then podium, then lowest expected position
        round_preds = round_preds.sort_values(
            by=["win_prob","podium_prob","expected_position"], ascending=[False, False, True]
        ).reset_index(drop=True)

        # Pretty console print (top 10)
        print("\n" + "="*60)
        print(f"🏁 PREDICTING: Round {r} ({work['RaceName'].iloc[0]})")
        print("-"*60)
        print(f"{'Pos':<3} {'Driver':<20} {'Team':<20} {'Win%':>5} {'Pod%':>5} {'ExpPos':>6}")
        print("-"*60)
        for i, row in round_preds.head(10).iterrows():
            print(f"{i+1:<3} {row['FullName'][:20]:<20} {row['TeamName'][:20]:<20} "
                  f"{row['win_prob']*100:5.1f} {row['podium_prob']*100:5.1f} {row['expected_position']:6.1f}")

        # Save per-round CSV
        round_csv = os.path.join(args.out_dir, f"f1_round_{r:02d}_predictions.csv")
        round_preds.to_csv(round_csv, index=False, encoding="utf-8-sig")

        # Update carry-forward points for next iteration
        driver_pts_add.clear()
        team_pts_add.clear()
        for _, row in round_preds.iterrows():
            dp = float(row["exp_points"])
            driver_pts_add[row["FullName"]] += dp
            team_pts_add[row["TeamName"]]   += dp

        # Keep summary
        all_rows.append(round_preds.assign(pred_round=r))
        winners_rows.append({
            "Round": r,
            "PredictedWinner": round_preds.iloc[0]["FullName"],
            "Team": round_preds.iloc[0]["TeamName"],
            "WinProb": round_preds.iloc[0]["win_prob"],
            "PodiumProb": round_preds.iloc[0]["podium_prob"],
            "ExpPos": round_preds.iloc[0]["expected_position"]
        })

    # Write consolidated outputs
    all_df = pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()
    all_out = os.path.join(args.out_dir, "f1_upcoming_race_predictions.csv")
    all_df.to_csv(all_out, index=False, encoding="utf-8-sig")

    winners_df = pd.DataFrame(winners_rows)
    winners_out = os.path.join(args.out_dir, "f1_race_winners_forecast.csv")
    winners_df.to_csv(winners_out, index=False, encoding="utf-8-sig")

    print(f"\n💾 Full predictions -> {all_out}")
    print(f"💾 Winners forecast -> {winners_out}")
    print("\n🎉 RACE PREDICTION ANALYSIS COMPLETE!")

if __name__ == "__main__":
    main()
