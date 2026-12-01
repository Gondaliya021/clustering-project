"""import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import randint

from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Load Data
df = pd.read_csv('diamonds.csv')

# Drop unnamed index column if present
if 'Unnamed: 0' in df.columns:
    df = df.drop(columns=['Unnamed: 0'])

x = df.drop(columns=["price"])
y = df["price"]

# Split Data
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# --- STEP 1: SPLIT NUMERICAL AND CATEGORICAL ---
num_train = x_train.drop(columns=['cut', 'color', 'clarity'])
num_test = x_test.drop(columns=['cut', 'color', 'clarity'])

cat_train = x_train[['cut', 'color', 'clarity']]
cat_test = x_test[['cut', 'color', 'clarity']]

# --- STEP 2: SCALING NUMERICAL DATA ---
scaler = StandardScaler()
num_train_s = pd.DataFrame(scaler.fit_transform(num_train), columns=num_train.columns, index=num_train.index)
num_test_s = pd.DataFrame(scaler.transform(num_test), columns=num_test.columns, index=num_test.index)

# --- STEP 3: ENCODING CATEGORICAL DATA ---
Encoder = OrdinalEncoder(categories=[
    ["Fair", "Good", "Very Good", "Premium", "Ideal"],
    ['J', 'I', 'H', 'G', 'F', 'E', 'D'],
    ['I1', 'SI2', 'SI1', 'VS2', 'VS1', 'VVS2', 'VVS1', 'IF']
])

cat_train_e = pd.DataFrame(Encoder.fit_transform(cat_train), columns=['cut', 'color', 'clarity'], index=cat_train.index)
cat_test_e = pd.DataFrame(Encoder.transform(cat_test), columns=['cut', 'color', 'clarity'], index=cat_test.index)

# --- STEP 4: COMBINE DATA ---
x_train_new = num_train_s.join(cat_train_e)
x_test_new = num_test_s.join(cat_test_e)

# --- STEP 6: RANDOM FOREST WITH GRIDSEARCHCV (OPTIMIZED) ---
rf = RandomForestRegressor(random_state=42)

# Reduced grid: 2 x 2 x 2 = 8 combinations (24 fits total instead of 108)
param_grid = {
    "n_estimators": [100 , 200 , 300],
    "max_depth": [5, 10, 15],
    "min_samples_split": [2, 5, 10]
}

grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=3,
    n_jobs=-2,  # Leaves 1 CPU core free so your PC doesn't freeze
    verbose=1,  # Prints progress in terminal so you know it's not stuck
    scoring='neg_mean_squared_error'
)

st.write("Running GridSearchCV... check terminal for progress...")
grid_search.fit(x_train_new, y_train)

best_params = grid_search.best_params_
st.subheader("Best Parameters (GridSearchCV):")
st.json(best_params)

best_rf_grid = grid_search.best_estimator_
pred_grid = best_rf_grid.predict(x_test_new)

grid_rmse = np.sqrt(mean_squared_error(y_test, pred_grid))
grid_r2 = r2_score(y_test, pred_grid)

print(f"GridSearch Model RMSE: {grid_rmse:.2f}")
print(f"GridSearch Model R2: {grid_r2:.4f}\n")
st.write(f"**GridSearch RF** — RMSE: `{grid_rmse:.2f}` | R²: `{grid_r2:.4f}`")

# --- STEP 7: RANDOM FOREST WITH RANDOMIZEDSEARCHCV (OPTIMIZED) ---
param_distributions1 = {
    "n_estimators": randint(50, 150),
    "max_depth": randint(5, 25),
    "min_samples_split": randint(2, 10),
    "min_samples_leaf": randint(1, 5)
}

random_search = RandomizedSearchCV(
    estimator=rf,
    param_distributions=param_distributions1,
    n_iter=8,   # Reduced from 20 to 8 iterations for faster execution
    cv=3,
    random_state=42,
    n_jobs=-2,
    verbose=1,
    scoring='neg_mean_squared_error'
)

st.write("Running RandomizedSearchCV... check terminal for progress...")
random_search.fit(x_train_new, y_train)

print("Best Parameters (RandomizedSearch):")
print(random_search.best_params_)
st.subheader("Best Parameters (RandomizedSearchCV):")
st.json(random_search.best_params_)

best_rf_random = random_search.best_estimator_
pred_random = best_rf_random.predict(x_test_new)

random_rmse = np.sqrt(mean_squared_error(y_test, pred_random))
random_r2 = r2_score(y_test, pred_random)

print(f"RandomizedSearch Model RMSE: {random_rmse:.2f}")
print(f"RandomizedSearch Model R2: {random_r2:.4f}")
st.write(f"**RandomizedSearch RF** — RMSE: `{random_rmse:.2f}` | R²: `{random_r2:.4f}`")
"""

import io
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
import streamlit as st

st.set_page_config(
    page_title="Unsupervised Clustering Project",
    page_icon="🧩",
    layout="wide",
)

st.title("🧩 Unsupervised Clustering Project (Diamonds Dataset)")
st.write(
    "Applies **StandardScaler** + **OrdinalEncoder** (from your preprocessing"
    " pipeline) to cluster data without target labels (`y`), compares"
    " clustering algorithms, visualizes clusters in 2D PCA, and assigns"
    " clusters to new inputs."
)

# --- 1. DATA UPLOAD / LOAD ---
st.sidebar.header("1. Data Source")
uploaded_file = st.sidebar.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is None:
  st.info(
      "Upload `diamonds.csv` (or any tabular CSV) in the sidebar to begin"
      " clustering."
  )
  st.stop()

raw_df = pd.read_csv(uploaded_file)
if "Unnamed: 0" in raw_df.columns:
  raw_df = raw_df.drop(columns=["Unnamed: 0"])

st.sidebar.header("2. Clustering Settings")
max_rows = st.sidebar.slider(
    "Sample Size for Fast Clustering",
    min_value=500,
    max_value=min(15000, len(raw_df)),
    value=min(3000, len(raw_df)),
    step=500,
)
n_clusters = st.sidebar.slider(
    "Number of Clusters (k)", min_value=2, max_value=10, value=4, step=1
)
dbscan_eps = st.sidebar.slider(
    "DBSCAN eps", min_value=0.3, max_value=3.0, value=1.2, step=0.1
)
dbscan_min_samples = st.sidebar.slider(
    "DBSCAN min_samples", min_value=3, max_value=30, value=10, step=1
)

# Sample reproducibly so Agglomerative & Silhouette compute quickly
df_sample = raw_df.sample(n=max_rows, random_state=42).copy()

# --- STEP 1: SPLIT NUMERICAL AND CATEGORICAL (MATCHING YOUR SCRIPT) ---
known_cat_cols = [
    c for c in ["cut", "color", "clarity"] if c in df_sample.columns
]
other_cat_cols = [
    c
    for c in df_sample.select_dtypes(include=["object", "category"]).columns
    if c not in known_cat_cols
]
all_cat_cols = known_cat_cols + other_cat_cols
num_cols = [c for c in df_sample.columns if c not in all_cat_cols]

# --- STEP 2: SCALING NUMERICAL DATA ---
scaler = StandardScaler()
num_scaled = pd.DataFrame(
    scaler.fit_transform(df_sample[num_cols]),
    columns=num_cols,
    index=df_sample.index,
)

# --- STEP 3: ENCODING CATEGORICAL DATA ---
encoder = None
if all_cat_cols:
  categories = []
  for col in all_cat_cols:
    if col == "cut":
      categories.append(["Fair", "Good", "Very Good", "Premium", "Ideal"])
    elif col == "color":
      categories.append(["J", "I", "H", "G", "F", "E", "D"])
    elif col == "clarity":
      categories.append(
          ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]
      )
    else:
      categories.append(sorted(df_sample[col].astype(str).unique().tolist()))

  encoder = OrdinalEncoder(
      categories=categories,
      handle_unknown="use_encoded_value",
      unknown_value=-1,
  )
  cat_encoded = pd.DataFrame(
      encoder.fit_transform(df_sample[all_cat_cols].astype(str)),
      columns=all_cat_cols,
      index=df_sample.index,
  )
  x_processed = pd.concat([num_scaled, cat_encoded], axis=1)
else:
  x_processed = num_scaled.copy()

# --- STEP 4: RUN CLUSTERING MODELS ---
if st.button(
    "Run Unsupervised Clustering", type="primary", use_container_width=True
):
  models_labels = {}
  fitted_objects = {}

  # 1. K-Means
  kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
  models_labels["K-Means"] = kmeans.fit_predict(x_processed)
  fitted_objects["K-Means"] = kmeans

  # 2. Agglomerative (Hierarchical) Clustering
  agg = AgglomerativeClustering(n_clusters=n_clusters)
  models_labels["Agglomerative"] = agg.fit_predict(x_processed)
  fitted_objects["Agglomerative"] = agg

  # 3. Gaussian Mixture Model (GMM)
  gmm = GaussianMixture(n_components=n_clusters, random_state=42)
  models_labels["Gaussian Mixture (GMM)"] = gmm.fit_predict(x_processed)
  fitted_objects["Gaussian Mixture (GMM)"] = gmm

  # 4. DBSCAN (density-based, automatically finds clusters + noise = -1)
  dbscan = DBSCAN(eps=dbscan_eps, min_samples=dbscan_min_samples)
  models_labels["DBSCAN"] = dbscan.fit_predict(x_processed)
  fitted_objects["DBSCAN"] = dbscan

  # --- STEP 5: EVALUATE CLUSTERING METRICS ---
  eval_rows = []
  for name, labels in models_labels.items():
    unique_clusters = set(labels) - {-1}
    n_found = len(unique_clusters)
    noise_pct = round(float(np.mean(labels == -1) * 100), 2)

    if n_found >= 2:
      valid_mask = labels != -1
      sil = round(
          float(silhouette_score(x_processed[valid_mask], labels[valid_mask])),
          4,
      )
      db_idx = round(
          float(
              davies_bouldin_score(x_processed[valid_mask], labels[valid_mask])
          ),
          4,
      )
      ch_idx = round(
          float(
              calinski_harabasz_score(
                  x_processed[valid_mask], labels[valid_mask]
              )
          ),
          2,
      )
    else:
      sil, db_idx, ch_idx = np.nan, np.nan, np.nan

    eval_rows.append({
        "Model": name,
        "Clusters_Found": n_found,
        "Noise_%": noise_pct,
        "Silhouette_Score (Higher=Better)": sil,
        "Davies_Bouldin (Lower=Better)": db_idx,
        "Calinski_Harabasz (Higher=Better)": ch_idx,
    })

  eval_df = pd.DataFrame(eval_rows).sort_values(
      by="Silhouette_Score (Higher=Better)", ascending=False, na_position="last"
  )
  st.session_state["cluster_state"] = {
      "eval_df": eval_df,
      "models_labels": models_labels,
      "kmeans": kmeans,
      "gmm": gmm,
      "scaler": scaler,
      "encoder": encoder,
      "num_cols": num_cols,
      "all_cat_cols": all_cat_cols,
      "df_sample": df_sample,
      "x_processed": x_processed,
  }

if "cluster_state" not in st.session_state:
  st.warning("Click **Run Unsupervised Clustering** above to train and evaluate.")
  st.stop()

state = st.session_state["cluster_state"]
eval_df = state["eval_df"]
models_labels = state["models_labels"]
x_proc = state["x_processed"]
df_samp = state["df_sample"]

st.subheader("1. Clustering Model Comparison")
st.dataframe(eval_df, use_container_width=True, hide_index=True)

# --- STEP 6: ELBOW METHOD & 2D PCA VISUALIZATION ---
col_left, col_right = st.columns(2)

with col_left:
  st.markdown("**Elbow Method (K-Means Inertia)**")
  inertias = []
  k_range = range(2, 10)
  for k_val in k_range:
    km_tmp = KMeans(n_clusters=k_val, random_state=42, n_init=5).fit(x_proc)
    inertias.append(km_tmp.inertia_)

  fig_elbow, ax_elbow = plt.subplots(figsize=(6, 4))
  ax_elbow.plot(list(k_range), inertias, marker="o", color="#1f77b4")
  ax_elbow.set_xlabel("Number of Clusters (k)")
  ax_elbow.set_ylabel("Inertia (Within-Cluster Sum of Squares)")
  ax_elbow.set_title("Elbow Curve")
  st.pyplot(fig_elbow)
  plt.close(fig_elbow)

with col_right:
  viz_model = st.selectbox(
      "Select Model for 2D PCA Cluster Plot", list(models_labels.keys()), index=0
  )
  pca = PCA(n_components=2, random_state=42)
  coords = pca.fit_transform(x_proc)
  chosen_labels = models_labels[viz_model]

  fig_pca, ax_pca = plt.subplots(figsize=(6, 4))
  scatter = ax_pca.scatter(
      coords[:, 0], coords[:, 1], c=chosen_labels, cmap="tab10", alpha=0.65, s=18
  )
  ax_pca.set_xlabel("PCA Component 1")
  ax_pca.set_ylabel("PCA Component 2")
  ax_pca.set_title(f"{viz_model} Clusters (2D PCA Projection)")
  plt.colorbar(scatter, ax=ax_pca, label="Cluster ID")
  st.pyplot(fig_pca)
  plt.close(fig_pca)

# --- STEP 7: CLUSTER PROFILING & DOWNLOAD ---
st.subheader("2. Cluster Summary Profile (K-Means)")
profile_df = df_samp.copy()
profile_df["Cluster"] = models_labels["K-Means"]
st.dataframe(
    profile_df.groupby("Cluster")[state["num_cols"]].mean().round(2),
    use_container_width=True,
)

csv_out = profile_df.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download Clustered Dataset (CSV)",
    data=csv_out,
    file_name="clustered_output.csv",
    mime="text/csv",
)

# --- STEP 8: PREDICT CLUSTER FOR NEW DIAMOND INPUT ---
if set(["carat", "depth", "table", "price", "x", "y", "z"]).issubset(
    set(state["num_cols"])
):
  st.subheader("3. Assign Cluster to a New Diamond (K-Means)")
  c1, c2 = st.columns(2)
  with c1:
    carat = st.number_input("Carat", 0.05, 10.0, 0.70, 0.01)
    depth = st.number_input("Depth (%)", 40.0, 80.0, 61.5, 0.1)
    table = st.number_input("Table", 40.0, 100.0, 57.0, 0.1)
    price = st.number_input("Price ($)", 100.0, 50000.0, 2500.0, 10.0)
    x_dim = st.number_input("Length x (mm)", 0.0, 15.0, 5.70, 0.01)
    y_dim = st.number_input("Width y (mm)", 0.0, 15.0, 5.70, 0.01)
    z_dim = st.number_input("Depth z (mm)", 0.0, 15.0, 3.50, 0.01)
  with c2:
    cut = st.selectbox(
        "Cut", ["Fair", "Good", "Very Good", "Premium", "Ideal"], index=4
    )
    color = st.selectbox(
        "Color", ["J", "I", "H", "G", "F", "E", "D"], index=3
    )
    clarity = st.selectbox(
        "Clarity",
        ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"],
        index=3,
    )

  if st.button("Predict Cluster", type="primary", use_container_width=True):
    row_dict = {
        "carat": carat,
        "depth": depth,
        "table": table,
        "price": price,
        "x": x_dim,
        "y": y_dim,
        "z": z_dim,
        "cut": cut,
        "color": color,
        "clarity": clarity,
    }
    num_in = pd.DataFrame(
        [[row_dict[c] for c in state["num_cols"]]], columns=state["num_cols"]
    )
    num_in_s = pd.DataFrame(
        state["scaler"].transform(num_in), columns=state["num_cols"]
    )

    if state["encoder"] is not None and state["all_cat_cols"]:
      cat_in = pd.DataFrame(
          [[row_dict[c] for c in state["all_cat_cols"]]],
          columns=state["all_cat_cols"],
      )
      cat_in_e = pd.DataFrame(
          state["encoder"].transform(cat_in.astype(str)),
          columns=state["all_cat_cols"],
      )
      feat_in = pd.concat([num_in_s, cat_in_e], axis=1)
    else:
      feat_in = num_in_s

    assigned_cluster = int(state["kmeans"].predict(feat_in)[0])
    st.success(f"Assigned Cluster: **Cluster {assigned_cluster}**")