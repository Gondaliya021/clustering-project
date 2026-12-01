# clustering-project
In This, Include Unsupervised Clustering Projects

# 🧩 Unsupervised Clustering Project (Streamlit)

An end-to-end unsupervised machine learning project built with **Streamlit** and **scikit-learn**. It applies `StandardScaler` to numerical features and `OrdinalEncoder` to categorical grades (`cut`, `color`, `clarity`), compares multiple clustering algorithms without target labels, visualizes clusters in 2D PCA space, and predicts cluster assignments for new samples.

---

## ✨ Features

- **Unsupervised Preprocessing:**
  - Scales continuous features (`carat`, `depth`, `table`, `price`, `x`, `y`, `z`) using `StandardScaler`.
  - Encodes ordered categorical grades (`cut`, `color`, `clarity`) using `OrdinalEncoder`.
- **Clustering Algorithms Compared:**
  - **K-Means Clustering**
  - **Agglomerative (Hierarchical) Clustering**
  - **Gaussian Mixture Models (GMM)**
  - **DBSCAN** (density-based clustering with automatic noise detection)
- **Unsupervised Evaluation Metrics:**
  - **Silhouette Score** (higher is better)
  - **Davies-Bouldin Index** (lower is better)
  - **Calinski-Harabasz Score** (higher is better)
- **Visualizations & Export:**
  - **Elbow Curve** for choosing optimal `k`.
  - **2D PCA Scatter Plot** colored by cluster assignments.
  - Cluster feature mean profiles, downloadable clustered CSV, and single-item cluster prediction.

---

## ⚙️ Installation & Usage

```bash
pip install numpy pandas matplotlib scikit-learn streamlit
streamlit run clustering_app.py
