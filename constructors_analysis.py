# F1 2025 Constructors Championship Analysis (robust header mapping + fallbacks)
import os
import argparse
import numpy as np
import pandas as pd
import warnings

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt

def at_least_one(p_list):
    p = np.clip(np.array(p_list, dtype=float), 0.0, 1.0)
    return float(1.0 - np.prod(1.0 - p))  # P(any event) = 1 - Π(1-p)

def parse_prob(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return 0.0
    s = str(x).strip()
    if s == "" or s.lower() == "nan":
        return 0.0
    if s.endswith("%"):
        try:
            return float(s[:-1]) / 100.0
        except:
            return 0.0
    try:
        v = float(s)
        return v / 100.0 if v > 1.0 else v
    except:
        return 0.0

def parse_float_series(series):
    out = []
    for x in series:
        if x is None or (isinstance(x, float) and np.isnan(x)):
            out.append(0.0)
            continue
        s = str(x).replace(",", "").strip()
        if s == "" or s.lower() == "nan":
            out.append(0.0)
            continue
        try:
            out.append(float(s))
        except:
            out.append(0.0)
    return np.array(out, dtype=float)

def pick_col(columns, candidates):
    for c in candidates:
        if c in columns:
            return c
    return None

def safe_markdown_table(df):
    try:
        return df.to_markdown(index=False)
    except Exception:
        return "```\n" + df.to_string(index=False) + "\n```"

def main():
    ap = argparse.ArgumentParser(description="Constructors projection from driver predictions")
    ap.add_argument("--preds", default="results/f1_2025_championship_predictions.csv",
                    help="Driver-level championship predictions CSV")
    ap.add_argument("--remaining-races", type=int, default=10,
                    help="Estimated number of races remaining")
    ap.add_argument("--out-csv", default="results/f1_2025_constructors_predictions.csv")
    ap.add_argument("--out-png", default="results/f1_2025_constructors_analysis.png")
    ap.add_argument("--out-md",  default="results/f1_2025_constructors_predictions.md")
    args = ap.parse_args()

    if not os.path.exists(args.preds):
        raise FileNotFoundError(f"Missing predictions file: {args.preds}")

    os.makedirs("results", exist_ok=True)

    raw = pd.read_csv(args.preds)
    cols = set(raw.columns)

    # Map flexible columns from different script variants
    k_team   = pick_col(cols, ["TeamName","Team","Constructor","constructor","team"])
    k_sp     = pick_col(cols, ["season_points","SeasonPts","SeasonPoints","Season Pts","current_pts","current_points"])
    k_expr   = pick_col(cols, ["exp_pts_per_race","ExpPts/R","expPtsPerRace","exp_points_per_race","ExpPtsPerRace"])
    k_pwin   = pick_col(cols, ["win_prob","WinProb","Win%","win%","p_win","win_probability"])
    k_ppod   = pick_col(cols, ["podium_prob","PodiumProb","Podium%","podium%","p_podium","podium_probability"])
    k_proj   = pick_col(cols, ["projected_final_points","ProjectedFinalPoints","proj_points",
                               "ProjectedPoints","projected_points","championship_points_projection"])

    missing_core = []
    if k_team is None: missing_core.append("TeamName/team")
    if k_expr is None: missing_core.append("exp_pts_per_race/ExpPts/R/exp_points_per_race")
    if k_pwin is None: missing_core.append("win_prob/win_probability")
    if k_ppod is None: missing_core.append("podium_prob/podium_probability")
    if missing_core:
        raise ValueError(
            "Missing required columns. Could not resolve: "
            + ", ".join(missing_core)
            + f"\nFound columns: {sorted(cols)}"
        )

    # Build base frame with mapped columns
    team = raw[k_team].astype(str)
    exp_per_race = parse_float_series(raw[k_expr])
    win_prob = np.array([parse_prob(x) for x in raw[k_pwin]], dtype=float)
    pod_prob = np.array([parse_prob(x) for x in raw[k_ppod]], dtype=float)

    # Season points: direct if available, else derive from projected_final - remaining * exp_per_race
    if k_sp is not None:
        season_pts = parse_float_series(raw[k_sp])
        derived_flag = False
    else:
        if k_proj is None:
            warnings.warn(
                "No season_points and no projected_final_points column found; "
                "assuming current points = 0 (ranking will rely only on projected remaining)."
            )
            season_pts = np.zeros(len(raw), dtype=float)
            derived_flag = True
        else:
            proj_final = parse_float_series(raw[k_proj])
            remaining = int(args.remaining_races)
            season_pts = proj_final - remaining * exp_per_race
            season_pts = np.maximum(season_pts, 0.0)  # clamp
            derived_flag = True

    if derived_flag:
        print("⚠️  season_points not found in predictions CSV.")
        if k_proj is None:
            print("    Using season_points = 0 (fallback).")
        else:
            print("    Derived season_points ≈ projected_final − remaining_races * exp_pts_per_race.")
            print(f"    remaining_races = {int(args.remaining_races)}")

    df = pd.DataFrame({
        "TeamName": team,
        "season_points": season_pts,
        "exp_pts_per_race": exp_per_race,
        "win_prob": win_prob,
        "podium_prob": pod_prob,
    })

    remaining_races = int(args.remaining_races)
    df["exp_points_remaining"] = df["exp_pts_per_race"] * remaining_races

    # Aggregate numeric fields by team
    agg = (df.groupby("TeamName", as_index=False)
             .agg(season_points=("season_points","sum"),
                  exp_points_remaining=("exp_points_remaining","sum")))

    # Combine per-team probabilities correctly: P(at least one driver achieves it)
    probs = []
    for team_name, grp in df.groupby("TeamName"):
        probs.append({
            "TeamName": team_name,
            "team_win_prob": at_least_one(grp["win_prob"].values),
            "team_podium_prob": at_least_one(grp["podium_prob"].values),
        })
    probs_df = pd.DataFrame(probs)

    constructors = (agg.merge(probs_df, on="TeamName", how="left")
                      .assign(projected_final_points=lambda d: d["season_points"] + d["exp_points_remaining"])
                      .sort_values("projected_final_points", ascending=False)
                      .reset_index(drop=True))
    constructors["rank"] = constructors.index + 1

    # Console summary
    print("🏆 2025 F1 CONSTRUCTORS CHAMPIONSHIP PROJECTION")
    print("="*86)
    print(f"{'Rank':<4} {'Team':<26} {'Current':>8} {'Remain':>8} {'Final':>8} {'Team Win%':>10} {'Team Pod%':>10}")
    print("-"*86)
    for _, r in constructors.iterrows():
        print(f"{int(r['rank']):<4} {r['TeamName']:<26} {r['season_points']:>8.0f} "
              f"{r['exp_points_remaining']:>8.1f} {r['projected_final_points']:>8.0f} "
              f"{r['team_win_prob']*100:>9.1f}% {r['team_podium_prob']*100:>9.1f}%")

    # Save CSV
    constructors.to_csv(args.out_csv, index=False, encoding="utf-8-sig")
    print(f"\n💾 Constructors CSV -> {args.out_csv}")

    # Markdown summary
    md = safe_markdown_table(
        constructors[["rank","TeamName","season_points","exp_points_remaining",
                      "projected_final_points","team_win_prob","team_podium_prob"]]
        .rename(columns={
            "season_points":"current_pts",
            "exp_points_remaining":"remaining_pts",
            "projected_final_points":"projected_final",
        })
    )
    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"📝 Markdown summary -> {args.out_md}")

    # Visualization: stacked current vs remaining + team win probability
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 8))

    vis = constructors.copy()
    vis["TeamShort"] = vis["TeamName"].str.slice(0, 22)
    y = np.arange(len(vis))

    ax1.barh(y, vis["season_points"], alpha=0.65, label="Current Points")
    ax1.barh(y, vis["exp_points_remaining"], left=vis["season_points"], alpha=0.9, label="Projected Remaining")
    ax1.set_yticks(y)
    ax1.set_yticklabels(vis["TeamShort"])
    ax1.invert_yaxis()
    ax1.set_xlabel("Points")
    ax1.set_title("Constructors: Current vs Projected Remaining")
    ax1.legend()

    ax2.barh(y, vis["team_win_prob"] * 100.0, alpha=0.85)
    ax2.set_yticks(y)
    ax2.set_yticklabels(vis["TeamShort"])
    ax2.invert_yaxis()
    ax2.set_xlabel("Team Win Probability (%)\n(At least one driver wins)")
    ax2.set_title("Team Win Probability")

    plt.tight_layout()
    plt.savefig(args.out_png, dpi=300, bbox_inches="tight")
    plt.close("all")
    print(f"📊 Visualization -> {args.out_png}")

if __name__ == "__main__":
    main()
