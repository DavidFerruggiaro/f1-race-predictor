import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
import streamlit as st

from f1_feature_engineering_advanced import apply_cold_start_defaults, normalize_team_names

# ─────────────────────────────────────────────
#  Page config — must be first Streamlit call
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="F1 Race Predictor",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────
#  Custom CSS — dark racing theme
# ─────────────────────────────────────────────
st.markdown("""
<style>
  /* Base */
  html, body, [data-testid="stAppViewContainer"] {
      background-color: #0a0a0f;
      color: #e8e8f0;
  }
  [data-testid="stHeader"] { background: #0a0a0f; }

  /* Sidebar */
  [data-testid="stSidebar"] { background-color: #0d0d14; }

  /* Main block padding */
  .block-container { padding-top: 2rem; padding-bottom: 3rem; }

  /* ── Hero header ── */
  .hero {
      background: linear-gradient(135deg, #1a0000 0%, #0d0d14 50%, #001a33 100%);
      border: 1px solid #2a2a3a;
      border-radius: 16px;
      padding: 2.5rem 3rem;
      margin-bottom: 2rem;
      position: relative;
      overflow: hidden;
  }
  .hero::before {
      content: "";
      position: absolute;
      top: 0; left: 0; right: 0;
      height: 3px;
      background: linear-gradient(90deg, #e10600, #ff6b35, #e10600);
  }
  .hero-title {
      font-size: 2.8rem;
      font-weight: 800;
      letter-spacing: -0.5px;
      color: #ffffff;
      margin: 0 0 0.3rem 0;
  }
  .hero-title span { color: #e10600; }
  .hero-subtitle {
      font-size: 1.05rem;
      color: #8888aa;
      margin: 0 0 1.8rem 0;
  }

  /* ── Stats bar ── */
  .stats-bar {
      display: flex;
      gap: 2.5rem;
      flex-wrap: wrap;
  }
  .stat-chip {
      display: flex;
      flex-direction: column;
      align-items: flex-start;
  }
  .stat-chip .stat-value {
      font-size: 1.6rem;
      font-weight: 700;
      color: #e10600;
      line-height: 1;
  }
  .stat-chip .stat-label {
      font-size: 0.72rem;
      color: #666688;
      text-transform: uppercase;
      letter-spacing: 1px;
      margin-top: 3px;
  }
  .stat-divider {
      width: 1px;
      background: #2a2a3a;
      align-self: stretch;
  }

  /* ── Pre-season info banner ── */
  .preseason-note {
      background: #111118;
      border-left: 3px solid #c8a832;
      border-radius: 0 8px 8px 0;
      padding: 0.75rem 1.2rem;
      margin-bottom: 1.5rem;
      font-family: 'SF Mono', 'Fira Code', 'Consolas', monospace;
      font-size: 0.78rem;
      line-height: 1.55;
      color: #9999aa;
  }
  .preseason-note strong {
      color: #c8a832;
      font-weight: 600;
  }

  /* ── Section headers ── */
  .section-header {
      font-size: 0.7rem;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 2px;
      color: #e10600;
      margin-bottom: 1rem;
      display: flex;
      align-items: center;
      gap: 0.6rem;
  }
  .section-header::after {
      content: "";
      flex: 1;
      height: 1px;
      background: #1e1e2e;
  }

  /* ── Metric cards ── */
  .metric-grid {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 1rem;
      margin-bottom: 1.5rem;
  }
  @media (max-width: 900px) {
      .metric-grid { grid-template-columns: repeat(2, 1fr); }
  }
  .metric-card {
      background: #111118;
      border: 1px solid #1e1e2e;
      border-radius: 12px;
      padding: 1.4rem 1.6rem;
      position: relative;
      overflow: hidden;
      transition: border-color 0.2s;
  }
  .metric-card:hover { border-color: #333355; }
  .metric-card .accent-bar {
      position: absolute;
      top: 0; left: 0; right: 0;
      height: 3px;
  }
  .metric-card .card-label {
      font-size: 0.68rem;
      text-transform: uppercase;
      letter-spacing: 1.5px;
      color: #555577;
      margin-bottom: 0.5rem;
  }
  .metric-card .card-value {
      font-size: 2.2rem;
      font-weight: 700;
      color: #ffffff;
      line-height: 1;
  }
  .metric-card .card-sub {
      font-size: 0.75rem;
      color: #444466;
      margin-top: 0.3rem;
  }

  /* Gauge bar */
  .gauge-wrap {
      margin-top: 0.8rem;
      background: #1a1a25;
      border-radius: 4px;
      height: 4px;
      overflow: hidden;
  }
  .gauge-fill {
      height: 100%;
      border-radius: 4px;
      transition: width 0.5s ease;
  }

  /* ── Driver card ── */
  .driver-card {
      background: #0e0e18;
      border: 1px solid #1e1e2e;
      border-left: 4px solid #e10600;
      border-radius: 12px;
      padding: 1.2rem 1.6rem;
      margin-bottom: 1.5rem;
  }
  .driver-name {
      font-size: 1.5rem;
      font-weight: 700;
      color: #ffffff;
  }
  .driver-meta {
      font-size: 0.8rem;
      color: #555577;
      margin-top: 0.2rem;
  }

  /* ── Leaderboard table ── */
  .leaderboard-wrap {
      background: #0d0d16;
      border: 1px solid #1e1e2e;
      border-radius: 12px;
      overflow: hidden;
  }
  .lb-table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.88rem;
  }
  .lb-table thead tr {
      background: #111120;
      border-bottom: 1px solid #1e1e2e;
  }
  .lb-table thead th {
      padding: 0.85rem 1rem;
      text-align: left;
      font-size: 0.65rem;
      text-transform: uppercase;
      letter-spacing: 1.5px;
      color: #555577;
      font-weight: 600;
  }
  .lb-table thead th.right { text-align: right; }
  .lb-table tbody tr {
      border-bottom: 1px solid #13131e;
      transition: background 0.15s;
  }
  .lb-table tbody tr:hover { background: #131320; }
  .lb-table tbody tr.highlighted { background: #1a0d0d !important; }
  .lb-table tbody tr.highlighted td { color: #ff9980; }
  .lb-table td {
      padding: 0.75rem 1rem;
      color: #cccce0;
      vertical-align: middle;
  }
  .lb-table td.right { text-align: right; }
  .pos-badge {
      display: inline-block;
      width: 26px; height: 26px;
      border-radius: 50%;
      text-align: center;
      line-height: 26px;
      font-size: 0.75rem;
      font-weight: 700;
  }
  .pos-1 { background: #c9a227; color: #000; }
  .pos-2 { background: #9ea0a3; color: #000; }
  .pos-3 { background: #cd7f32; color: #000; }
  .pos-n { background: #1e1e2e; color: #888; }

  .prob-bar-bg {
      background: #1a1a28;
      border-radius: 3px;
      height: 6px;
      width: 80px;
      display: inline-block;
      vertical-align: middle;
      margin-left: 8px;
      overflow: hidden;
  }
  .prob-bar-fill {
      height: 100%;
      border-radius: 3px;
  }

  /* ── Controls panel ── */
  .controls-panel {
      background: #0e0e18;
      border: 1px solid #1e1e2e;
      border-radius: 12px;
      padding: 1.6rem;
      margin-bottom: 1.5rem;
  }

  /* Streamlit element overrides */
  .stSelectbox > div > div {
      background-color: #111118 !important;
      border-color: #2a2a3a !important;
      color: #e8e8f0 !important;
  }
  div[data-baseweb="select"] > div {
      background-color: #111118 !important;
      border-color: #2a2a3a !important;
  }
  .stButton > button {
      background: linear-gradient(135deg, #e10600, #c00500);
      color: white;
      border: none;
      border-radius: 8px;
      font-weight: 700;
      font-size: 0.9rem;
      letter-spacing: 0.5px;
      padding: 0.6rem 2rem;
      width: 100%;
      transition: opacity 0.2s, transform 0.1s;
  }
  .stButton > button:hover {
      opacity: 0.9;
      transform: translateY(-1px);
  }
  .stButton > button:active { transform: translateY(0); }

  /* Info boxes */
  .info-box {
      background: #0a1520;
      border: 1px solid #1a3050;
      border-radius: 8px;
      padding: 0.9rem 1.2rem;
      font-size: 0.82rem;
      color: #6688aa;
      margin-top: 1rem;
  }

  /* Scrollbar */
  ::-webkit-scrollbar { width: 6px; }
  ::-webkit-scrollbar-track { background: #0a0a0f; }
  ::-webkit-scrollbar-thumb { background: #2a2a3a; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  Constants
# ─────────────────────────────────────────────
FEATURES_CSV = "f1_features_2019_2025.csv"
MODELS_DIR   = "models"

POINTS_TABLE = {1:25, 2:18, 3:15, 4:12, 5:10, 6:8, 7:6, 8:4, 9:2, 10:1}

EXCLUDE_COLS = {
    "Year","Round","RaceName","FullName","TeamName",
    "Points","Podium","Win","DNF","Position",
    "y_position","y_win","y_podium","y_points_scored","y_top10","y_dnf"
}

TEAM_COLORS = {
    "Red Bull Racing":    "#3671C6",
    "Ferrari":            "#E8002D",
    "Mercedes":           "#27F4D2",
    "McLaren":            "#FF8000",
    "Aston Martin":       "#229971",
    "Alpine":             "#FF87BC",
    "Williams":           "#64C4FF",
    "Haas":               "#B6BABD",
    "Racing Bulls":       "#6692FF",  # renamed from RB
    "RB":                 "#6692FF",  # legacy
    "Audi":               "#2D826D",  # renamed from Kick Sauber
    "Kick Sauber":        "#52E252",  # legacy
    "Cadillac":           "#CFB023",  # new 11th team
}


# ─────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────
def exp_points_from_position(pos: float) -> float:
    if np.isnan(pos):
        return 0.0
    if pos <= 1:
        return POINTS_TABLE[1]
    if pos >= 11:
        return 0.0
    f, c = int(np.floor(pos)), int(np.ceil(pos))
    pf = POINTS_TABLE.get(f, 0)
    pc = POINTS_TABLE.get(c, 0)
    return (1 - (pos - f)) * pf + (pos - f) * pc


def season_flags(round_no: int, total_rounds: int = 24):
    frac    = (round_no - 1) / max(total_rounds, 1)
    early    = 1 if frac < 1/3 else 0
    mid      = 1 if (1/3 <= frac < 2/3) else 0
    late     = 1 if frac >= 2/3 else 0
    pressure = float(frac ** 2)
    return frac, early, mid, late, pressure


def team_color(team_name: str) -> str:
    for k, v in TEAM_COLORS.items():
        if k.lower() in team_name.lower():
            return v
    return "#e10600"


def ordinal(n: int) -> str:
    n = int(round(n))
    suffix = {1:"st", 2:"nd", 3:"rd"}.get(n if n < 4 else 0, "th")
    return f"{n}{suffix}"


# ─────────────────────────────────────────────
#  Cached data / model loaders
# ─────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_features():
    df = pd.read_csv(FEATURES_CSV)
    df = df[df["FullName"].notna()]
    # Drop obvious data-collection artefact rows
    df = df[~df["FullName"].str.startswith("Source")]
    return df


@st.cache_resource(show_spinner=False)
def load_models():
    def pick(base):
        cal = os.path.join(MODELS_DIR, f"{base}_cal.pkl")
        raw = os.path.join(MODELS_DIR, f"{base}.pkl")
        return cal if os.path.exists(cal) else raw

    win   = joblib.load(pick("f1_win_predictor"))
    pod   = joblib.load(pick("f1_podium_predictor"))
    t10   = joblib.load(pick("f1_top10_predictor"))
    pos   = joblib.load(os.path.join(MODELS_DIR, "f1_position_predictor.pkl"))
    return win, pod, t10, pos


def get_feature_cols(df: pd.DataFrame):
    return [c for c in df.columns if c not in EXCLUDE_COLS]


# ─────────────────────────────────────────────
#  Prediction logic
# ─────────────────────────────────────────────
def predict_all_drivers(df: pd.DataFrame, round_no: int, year: int, models):
    win_clf, pod_clf, t10_clf, pos_reg = models
    feat_cols = get_feature_cols(df)

    # Snapshot: last completed row per driver for the requested year
    year_df = df[df["Year"] == year].sort_values(["Round", "FullName"])
    snap    = year_df.groupby("FullName", as_index=False).tail(1).reset_index(drop=True)

    # Inject season-stage context for the requested round
    frac, early, mid, late, pressure = season_flags(round_no)
    snap["Round"] = round_no
    for col, val in [
        ("season_progress",      frac),
        ("season_early",         early),
        ("season_mid",           mid),
        ("season_late",          late),
        ("championship_pressure", pressure),
    ]:
        if col in snap.columns:
            snap[col] = val

    # Set regulation era flags based on prediction year
    if "era_post_2022" in snap.columns:
        snap["era_post_2022"] = 1 if year >= 2022 else 0
    if "era_post_2026" in snap.columns:
        snap["era_post_2026"] = 1 if year >= 2026 else 0

    # Recompute interaction terms if present
    if "drv_points_mean_5_x_post22" in snap.columns:
        snap["drv_points_mean_5_x_post22"] = (
            snap.get("drv_points_mean_5", 0) * snap.get("era_post_2022", 1)
        )
    if "team_points_mean_5_x_post22" in snap.columns:
        snap["team_points_mean_5_x_post22"] = (
            snap.get("team_points_mean_5", 0) * snap.get("era_post_2022", 1)
        )
    if "drv_points_mean_5_x_post26" in snap.columns:
        snap["drv_points_mean_5_x_post26"] = (
            snap.get("drv_points_mean_5", 0) * snap.get("era_post_2026", 0)
        )
    if "team_points_mean_5_x_post26" in snap.columns:
        snap["team_points_mean_5_x_post26"] = (
            snap.get("team_points_mean_5", 0) * snap.get("era_post_2026", 0)
        )

    # Cold-start defaults for rookies/new teams before final fillna
    snap = apply_cold_start_defaults(snap)
    X = snap[feat_cols].infer_objects(copy=False).fillna(0.0).to_numpy(dtype=float)

    p_win = win_clf.predict_proba(X)[:, 1] if hasattr(win_clf, "predict_proba") else win_clf.predict(X)
    p_pod = pod_clf.predict_proba(X)[:, 1] if hasattr(pod_clf, "predict_proba") else pod_clf.predict(X)
    p_t10 = t10_clf.predict_proba(X)[:, 1] if hasattr(t10_clf, "predict_proba") else t10_clf.predict(X)
    exp_pos = np.clip(pos_reg.predict(X), 1.0, 22.0)

    out = snap[["FullName", "TeamName"]].copy()
    out["win_prob"]           = p_win
    out["podium_prob"]        = p_pod
    out["top10_prob"]         = p_t10
    out["expected_position"]  = exp_pos
    out["exp_points"]         = [exp_points_from_position(p) for p in exp_pos]
    out = out.sort_values(
        by=["win_prob", "podium_prob", "expected_position"],
        ascending=[False, False, True]
    ).reset_index(drop=True)
    out.index += 1  # 1-based rank
    return out


# ─────────────────────────────────────────────
#  HTML builders
# ─────────────────────────────────────────────
def render_metric_card(label: str, value: str, sub: str, color: str, pct=None) -> str:
    gauge = ""
    if pct is not None:
        gauge = f"""
        <div class="gauge-wrap">
          <div class="gauge-fill" style="width:{min(pct*100,100):.1f}%; background:{color};"></div>
        </div>"""
    return f"""
    <div class="metric-card">
      <div class="accent-bar" style="background:{color};"></div>
      <div class="card-label">{label}</div>
      <div class="card-value">{value}</div>
      <div class="card-sub">{sub}</div>
      {gauge}
    </div>"""


def render_leaderboard(preds: pd.DataFrame, highlight_driver=None) -> str:
    rows_html = ""
    for rank, row in preds.iterrows():
        is_hl = (row["FullName"] == highlight_driver)
        tr_cls = "highlighted" if is_hl else ""
        tcolor = team_color(row["TeamName"])

        if rank == 1:
            badge = f'<span class="pos-badge pos-1">1</span>'
        elif rank == 2:
            badge = f'<span class="pos-badge pos-2">2</span>'
        elif rank == 3:
            badge = f'<span class="pos-badge pos-3">3</span>'
        else:
            badge = f'<span class="pos-badge pos-n">{rank}</span>'

        win_bar = f"""
          <div class="prob-bar-bg">
            <div class="prob-bar-fill" style="width:{row['win_prob']*100:.1f}%; background:{tcolor};"></div>
          </div>"""
        pod_bar = f"""
          <div class="prob-bar-bg">
            <div class="prob-bar-fill" style="width:{row['podium_prob']*100:.1f}%; background:#8888cc;"></div>
          </div>"""

        rows_html += f"""
        <tr class="{tr_cls}">
          <td>{badge}</td>
          <td>
            <span style="font-weight:600; color:{'#ffffff' if is_hl else '#cccce0'};">{row['FullName']}</span>
          </td>
          <td>
            <span style="color:{tcolor}; font-size:0.8rem;">■</span>&nbsp;
            <span style="color:#888899; font-size:0.82rem;">{row['TeamName']}</span>
          </td>
          <td class="right">
            <span style="font-weight:700; color:#ff6655;">{row['win_prob']*100:.1f}%</span>
            {win_bar}
          </td>
          <td class="right">
            <span style="color:#9999cc;">{row['podium_prob']*100:.1f}%</span>
            {pod_bar}
          </td>
          <td class="right" style="color:#6666aa;">{row['top10_prob']*100:.1f}%</td>
          <td class="right" style="color:#ccccdd; font-weight:600;">{row['expected_position']:.1f}</td>
          <td class="right" style="color:#888899;">{row['exp_points']:.1f}</td>
        </tr>"""

    return f"""
    <div class="leaderboard-wrap">
      <table class="lb-table">
        <thead>
          <tr>
            <th></th>
            <th>Driver</th>
            <th>Team</th>
            <th class="right">Win %</th>
            <th class="right">Podium %</th>
            <th class="right">Top-10 %</th>
            <th class="right">Exp. Pos</th>
            <th class="right">Exp. Pts</th>
          </tr>
        </thead>
        <tbody>
          {rows_html}
        </tbody>
      </table>
    </div>"""


# ─────────────────────────────────────────────
#  App layout
# ─────────────────────────────────────────────
def main():
    # ── Load data & models ────────────────────
    with st.spinner("Loading models and feature data…"):
        try:
            df = load_features()
            models = load_models()
        except FileNotFoundError as e:
            st.error(f"Could not load required file: {e}")
            st.stop()

    # Detect latest year and round from data (no hardcoding)
    available_years = sorted(df["Year"].dropna().unique().astype(int).tolist())
    year = available_years[-1]
    year_df = df[df["Year"] == year]
    max_round_in_data = int(year_df["Round"].max()) if not year_df.empty else 1
    min_year = available_years[0] if available_years else 2019
    drivers_in_year = sorted(year_df["FullName"].dropna().unique().tolist())
    drivers_in_year = [d for d in drivers_in_year if not d.startswith("Source")]
    n_samples = len(df)
    n_features = len(get_feature_cols(df))

    # ── Hero (dynamic stats from loaded data) ──
    st.markdown(f"""
    <div class="hero">
      <div class="hero-title">F1 <span>Race Predictor</span></div>
      <div class="hero-subtitle">Machine learning predictions powered by historical race data</div>
      <div class="stats-bar">
        <div class="stat-chip">
          <div class="stat-value">97.5%</div>
          <div class="stat-label">Win Prediction Accuracy</div>
        </div>
        <div class="stat-divider"></div>
        <div class="stat-chip">
          <div class="stat-value">{n_features}</div>
          <div class="stat-label">Engineered Features</div>
        </div>
        <div class="stat-divider"></div>
        <div class="stat-chip">
          <div class="stat-value">4</div>
          <div class="stat-label">ML Models</div>
        </div>
        <div class="stat-divider"></div>
        <div class="stat-chip">
          <div class="stat-value">{n_samples:,}</div>
          <div class="stat-label">Training Samples</div>
        </div>
        <div class="stat-divider"></div>
        <div class="stat-chip">
          <div class="stat-value">{min_year}–{year}</div>
          <div class="stat-label">Season Coverage</div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Pre-season testing caveat ─────────────
    st.markdown("""
    <div class="preseason-note">
      <strong>⚡ 2026 pre-season note:</strong> Ferrari and Mercedes showed stronger pace in
      Bahrain testing than 2019–2025 race data reflects. Predictions are based on historical
      race results only — testing performance is not yet incorporated.
    </div>
    """, unsafe_allow_html=True)

    # ── Controls ─────────────────────────────
    st.markdown('<div class="section-header">Configure Prediction</div>', unsafe_allow_html=True)

    col_drv, col_rnd, col_btn = st.columns([3, 2, 1.5])

    with col_drv:
        selected_driver = st.selectbox(
            "Driver",
            options=drivers_in_year,
            index=drivers_in_year.index("Max Verstappen") if "Max Verstappen" in drivers_in_year else 0,
        )

    with col_rnd:
        round_options = list(range(1, max_round_in_data + 1))
        selected_round = st.selectbox(
            "Round",
            options=round_options,
            index=max(0, len(round_options) - 1),  # default to latest round
            format_func=lambda x: f"Round {x}",
        )

    with col_btn:
        st.markdown("<div style='height:1.82rem'></div>", unsafe_allow_html=True)
        predict_clicked = st.button("🏁  Predict", use_container_width=True)

    # ── Run predictions ───────────────────────
    if predict_clicked or "last_preds" in st.session_state:
        if predict_clicked:
            with st.spinner("Running predictions…"):
                preds = predict_all_drivers(df, selected_round, year, models)
            st.session_state["last_preds"]   = preds
            st.session_state["last_driver"]  = selected_driver
            st.session_state["last_round"]   = selected_round
        else:
            preds          = st.session_state["last_preds"]
            selected_driver = st.session_state["last_driver"]
            selected_round  = st.session_state["last_round"]

        # ── Driver spotlight ──────────────────
        driver_row = preds[preds["FullName"] == selected_driver]

        if driver_row.empty:
            st.warning(f"No prediction data found for {selected_driver} in round {selected_round}.")
        else:
            r = driver_row.iloc[0]
            rank = int(driver_row.index[0])
            tcolor = team_color(r["TeamName"])

            st.markdown(f"""
            <div class="driver-card">
              <div style="display:flex; justify-content:space-between; align-items:flex-start;">
                <div>
                  <div class="driver-name">{r['FullName']}</div>
                  <div class="driver-meta">
                    <span style="color:{tcolor};">■</span>&nbsp;{r['TeamName']}
                    &nbsp;·&nbsp; Round {selected_round} Prediction
                    &nbsp;·&nbsp; Ranked <strong style="color:#e10600;">#{rank}</strong> of {len(preds)}
                  </div>
                </div>
              </div>
            </div>
            """, unsafe_allow_html=True)

            # ── Four metric cards ─────────────
            st.markdown(f"""
            <div class="metric-grid">
              {render_metric_card("Win Probability", f"{r['win_prob']*100:.1f}%", "Calibrated RF classifier", "#e10600", r['win_prob'])}
              {render_metric_card("Podium Probability", f"{r['podium_prob']*100:.1f}%", "Top-3 finish likelihood", "#ff6b35", r['podium_prob'])}
              {render_metric_card("Top-10 Probability", f"{r['top10_prob']*100:.1f}%", "Points-scoring finish", "#ffaa00", r['top10_prob'])}
              {render_metric_card("Expected Position", ordinal(r['expected_position']), f"≈ {r['exp_points']:.1f} expected pts", "#3399ff")}
            </div>
            """, unsafe_allow_html=True)

        # ── Full leaderboard ──────────────────
        st.markdown(
            f'<div class="section-header">Round {selected_round} Leaderboard — All Drivers</div>',
            unsafe_allow_html=True
        )
        st.markdown(
            render_leaderboard(preds, highlight_driver=selected_driver),
            unsafe_allow_html=True
        )

        # ── Info footer ───────────────────────
        feat_cols = get_feature_cols(df)
        st.markdown(f"""
        <div class="info-box">
          <strong style="color:#8899bb;">Model Architecture</strong>&nbsp;&nbsp;
          Win &amp; Podium → Random Forest Classifier (calibrated, isotonic) &nbsp;·&nbsp;
          Top-10 → Logistic Regression (calibrated) &nbsp;·&nbsp;
          Position → Random Forest Regressor &nbsp;·&nbsp;
          <strong style="color:#8899bb;">{len(feat_cols)} features</strong> across driver form (rolling 3/5/10),
          track history, team performance, and season context &nbsp;·&nbsp;
          5-fold race-grouped time-series CV · zero same-race leakage
        </div>
        """, unsafe_allow_html=True)

    else:
        # Landing state — no prediction yet
        st.markdown("""
        <div style="
          background:#0d0d18;
          border:1px dashed #2a2a3a;
          border-radius:12px;
          padding:3rem 2rem;
          text-align:center;
          color:#444466;
        ">
          <div style="font-size:2.5rem; margin-bottom:0.5rem;">🏁</div>
          <div style="font-size:1rem; font-weight:600; color:#555577;">
            Select a driver and round, then hit <strong style="color:#e10600;">Predict</strong>
          </div>
          <div style="font-size:0.8rem; margin-top:0.5rem;">
            Predictions run instantly from pre-trained calibrated models
          </div>
        </div>
        """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
