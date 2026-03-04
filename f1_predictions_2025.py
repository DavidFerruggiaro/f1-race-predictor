# f1_predictions_2025.py
import os
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

print("🔮 F1 2025 CHAMPIONSHIP PREDICTIONS (Calibrated if available)")
print("=" * 50)

DATA_PATH = "f1_features_2019_2025.csv"
MODELS_DIR = "models"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

def _load_model(name):
    cal_path = os.path.join(MODELS_DIR, f"{name}_cal.pkl")
    raw_path = os.path.join(MODELS_DIR, f"{name}.pkl")
    path = cal_path if os.path.exists(cal_path) else raw_path
    return joblib.load(path)

def load_models_and_data():
    win_model = _load_model("f1_win_predictor")
    podium_model = _load_model("f1_podium_predictor")
    top10_model = _load_model("f1_top10_predictor")
    position_model = _load_model("f1_position_predictor")
    df = pd.read_csv(DATA_PATH).sort_values(["Year","Round","FullName"]).reset_index(drop=True)
    return (win_model, podium_model, top10_model, position_model, df)

def get_feature_columns(df: pd.DataFrame):
    exclude = {
        "Year","Round","RaceName","FullName","TeamName",
        "Points","Podium","Win","DNF","Position",
        "y_position","y_win","y_podium","y_points_scored","y_top10","y_dnf"
    }
    return [c for c in df.columns if c not in exclude]

def get_2025_grid(df: pd.DataFrame):
    grid = sorted(df.loc[df["Year"] == 2025, "FullName"].unique().tolist())
    if grid:
        return grid
    return []

def get_remaining_races(df: pd.DataFrame, year=2025, target_total_rounds=24):
    have = df.loc[df["Year"] == year, "Round"]
    max_round = int(have.max()) if not have.empty else 0
    remaining = max(0, target_total_rounds - max_round)
    return remaining, max_round

def expected_points_per_race(p_win: float, p_podium: float, p_top10: float):
    p1 = p_win
    p23 = max(0.0, p_podium - p_win)
    p2 = p3 = p23 / 2.0
    p4_10 = max(0.0, p_top10 - p_podium)
    avg_4_to_10 = 6.14
    return 25.0*p1 + 18.0*p2 + 15.0*p3 + avg_4_to_10*p4_10

def most_recent_features(df: pd.DataFrame, driver: str):
    d = df[df["FullName"] == driver]
    if d.empty:
        return None
    d_2025 = d[d["Year"] == 2025]
    row = d_2025.iloc[-1] if not d_2025.empty else d.iloc[-1]
    return row

def predict_driver(driver: str, models, df: pd.DataFrame, feature_cols):
    win_model, podium_model, top10_model, position_model = models
    rec = most_recent_features(df, driver)
    if rec is None: return None
    X = rec[feature_cols].fillna(0.0).to_numpy(dtype=float).reshape(1, -1)
    p_win = float(win_model.predict_proba(X)[0, 1])
    p_podium = float(podium_model.predict_proba(X)[0, 1])
    p_top10 = float(top10_model.predict_proba(X)[0, 1])
    pos_pred = float(position_model.predict(X)[0])
    return {
        "driver": driver, "team": rec.get("TeamName","Unknown"),
        "win_probability": p_win, "podium_probability": p_podium, "top10_probability": p_top10,
        "expected_position": pos_pred,
        "current_form": float(rec.get("drv_pos_mean_5", np.nan)),
        "career_experience": int(rec.get("drv_career_starts", 0)),
        "team_strength": float(rec.get("team_points_mean_5", np.nan)),
        "last_year": int(rec["Year"]), "last_round": int(rec["Round"]),
    }

def predict_2025_championship(target_total_rounds=24):
    models = load_models_and_data()
    win_model, podium_model, top10_model, position_model, df = models
    feature_cols = get_feature_columns(df)
    drivers = get_2025_grid(df)
    remaining_races, last_round_2025 = get_remaining_races(df, 2025, target_total_rounds)
    print(f"🎯 Predicting for {len(drivers)} drivers | Remaining races (est.): {remaining_races} (through Round {last_round_2025})")

    rows = []
    for drv in drivers:
        pred = predict_driver(drv, (win_model, podium_model, top10_model, position_model), df, feature_cols)
        if pred: rows.append(pred)

    pred_df = pd.DataFrame(rows).sort_values("win_probability", ascending=False).reset_index(drop=True)
    pred_df["exp_points_per_race"] = pred_df.apply(
        lambda r: expected_points_per_race(r["win_probability"], r["podium_probability"], r["top10_probability"]), axis=1
    )
    pred_df["expected_wins_season"] = pred_df["win_probability"] * remaining_races
    pred_df["championship_points_projection"] = pred_df["exp_points_per_race"] * remaining_races
    pred_df = pred_df.sort_values("championship_points_projection", ascending=False).reset_index(drop=True)

    meta = {"remaining_races": remaining_races, "last_round_2025": last_round_2025, "feature_cols": len(feature_cols)}
    return pred_df, meta

def create_championship_visualization(pred_df: pd.DataFrame, meta: dict):
    plt.figure(figsize=(16, 12))
    top_10 = pred_df.head(10)
    plt.subplot(2, 3, 1)
    colors = ["gold","silver","#CD7F32"] + ["lightblue"] * max(0, len(top_10)-3)
    bars = plt.barh(range(len(top_10)), top_10["championship_points_projection"], color=colors)
    plt.yticks(range(len(top_10)), top_10["driver"]); plt.xlabel("Projected Championship Points")
    plt.title("2025 F1 Championship Predictions", fontweight="bold"); plt.gca().invert_yaxis()
    for bar, pts in zip(bars, top_10["championship_points_projection"]):
        plt.text(bar.get_width()+3, bar.get_y()+bar.get_height()/2, f"{pts:.0f}", va="center")

    plt.subplot(2, 3, 2)
    plt.scatter(pred_df["win_probability"], pred_df["expected_position"],
                s=np.clip(pred_df["championship_points_projection"], 20, 200)*0.8, alpha=0.6)
    for _, r in pred_df.head(5).iterrows():
        plt.annotate(r["driver"].split()[-1], (r["win_probability"], r["expected_position"]),
                     xytext=(5,5), textcoords="offset points", fontsize=9)
    plt.xlabel("Win Probability per Race"); plt.ylabel("Expected Average Position")
    plt.title("Performance vs Win Probability", fontweight="bold"); plt.gca().invert_yaxis()

    plt.subplot(2, 3, 3)
    team_perf = pred_df.groupby("team")[["win_probability","podium_probability"]].mean().sort_values("win_probability", ascending=False).head(8)
    x = np.arange(len(team_perf)); width = 0.35
    plt.bar(x - width/2, team_perf["win_probability"], width, label="Win Prob", alpha=0.85)
    plt.bar(x + width/2, team_perf["podium_probability"], width, label="Podium Prob", alpha=0.85)
    plt.xlabel("Team"); plt.ylabel("Probability"); plt.title("Team Performance Comparison", fontweight="bold")
    plt.xticks(x, [t[:12] for t in team_perf.index], rotation=45); plt.legend()

    plt.subplot(2, 3, 4)
    vals = top_10["expected_wins_season"].head(5).to_numpy()
    labels = [n.split()[-1] for n in top_10["driver"].head(5)]
    if vals.sum() == 0: vals = np.ones_like(vals)
    plt.pie(vals, labels=labels, autopct="%1.1f%%", startangle=90)
    plt.title("Expected Win Distribution (Top 5)", fontweight="bold")

    plt.subplot(2, 3, 5)
    plt.scatter(pred_df["career_experience"], pred_df["current_form"],
                c=pred_df["win_probability"], s=60, cmap="viridis", alpha=0.75)
    plt.xlabel("Career Experience (Races)"); plt.ylabel("Current Form (Avg Pos Last 5)")
    plt.title("Experience vs Current Form", fontweight="bold"); plt.colorbar(label="Win Probability")
    plt.gca().invert_yaxis()

    plt.subplot(2, 3, 6); plt.axis("off")
    summary = (
        "2025 F1 CHAMPIONSHIP PREDICTIONS\n\n"
        f"🏁 Through Round {meta.get('last_round_2025','?')} • Remaining races ≈ {meta.get('remaining_races','?')}\n\n"
        "📊 Modeling:\n"
        "- Race-grouped time-series CV\n"
        "- Calibrated probabilities (isotonic)\n"
        "- No same-race leakage\n"
    )
    plt.text(0.05, 0.97, summary, fontsize=10, va="top",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="gold", alpha=0.3))
    plt.tight_layout()
    out_png = "f1_2025_championship_predictions.png"
    plt.savefig(out_png, dpi=300, bbox_inches="tight"); plt.show()
    print(f"📊 Championship prediction visualization saved to: {out_png}")

if __name__ == "__main__":
    preds, meta = predict_2025_championship(target_total_rounds=24)
    print(f"\n🏆 2025 F1 CHAMPIONSHIP PREDICTIONS:")
    print("=" * 60)
    print(f"{'Rank':<4} {'Driver':<18} {'Team':<14} {'Win%':<7} {'Podium%':<9} {'ExpPts/R':<9} {'SeasonPts':<10}")
    print("-" * 90)
    for i, (_, r) in enumerate(preds.head(10).iterrows(), start=1):
        print(f"{i:<4} {r['driver'][:18]:<18} {r['team'][:14]:<14} "
              f"{r['win_probability']:.1%}  {r['podium_probability']:.1%}   "
              f"{r['exp_points_per_race']:.2f}    {r['championship_points_projection']:.0f}")

    csv_path = os.path.join(RESULTS_DIR, "f1_2025_championship_predictions.csv")
    md_path  = os.path.join(RESULTS_DIR, "f1_2025_championship_predictions.md")
    preds.to_csv(csv_path, index=False)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# 2025 Championship Predictions\n\n")
        f.write(f"- Through **Round {meta['last_round_2025']}**, remaining races ≈ **{meta['remaining_races']}**\n")
        f.write(f"- Calibrated models; race-grouped CV\n\n")
        f.write(preds.head(10).to_markdown(index=False))
    print(f"\n✅ 2025 CHAMPIONSHIP PREDICTIONS COMPLETE!")
    print(f"💾 Detailed predictions: {csv_path}")
    print(f"📝 Summary markdown:    {md_path}")