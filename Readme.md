**🌸 Clustering Studio 🌸**

**Overview**

**Clustering Studio** is a professional, interactive web application built with **Streamlit** for performing and visualizing clustering analysis on uploaded datasets.

The application supports multiple clustering algorithms, includes proper preprocessing pipelines, interactive visualizations, and dynamic prediction capabilities — all wrapped in a clean, corporate feminine interface.

---

**Features**  
**Supported Algorithms**

* **K-Means**  
* **DBSCAN**  
* **Agglomerative Clustering – Single Linkage**  
* **Agglomerative Clustering – Complete Linkage**

---

**Data Preprocessing Pipeline**

The application automatically:

* Removes ID-like columns (unique values per row)  
* Handles missing values:  
  * Numeric → Mean Imputation  
  * Categorical → Most Frequent Imputation  
* Scales numeric features (StandardScaler)  
* One-hot encodes categorical features  
* Applies PCA for 2D visualization

All preprocessing steps are handled using a `ColumnTransformer` and `Pipeline` to ensure consistency between training and prediction.

---

**Visualization**

* Interactive 2D cluster visualization using **PCA \+ Plotly**  
* Dark corporate color palette for better contrast  
* Adjustable marker size and opacity  
* Silhouette score display (when applicable)

---

**Cluster Interpretation**

* Cluster summary table (mean numeric values per cluster)  
* Clear cluster label display  
* Structured interpretation for business understanding

---

**Prediction (K-Means Only)**

* Dynamically generates input fields based on dataset features  
* Applies the same preprocessing pipeline  
* Predicts cluster membership for new data points  
* Displays characteristics of the predicted cluster

---

**Technologies Used**

* Python  
* Streamlit  
* Scikit-learn  
* Plotly  
* Pandas  
* NumPy

---

**Algorithm Details**  
**K-Means**

Partitions data into k clusters by minimizing within-cluster variance.

**DBSCAN**

Density-based clustering that identifies clusters of varying shapes and detects noise.

**Agglomerative – Single Linkage**

Merges clusters based on the closest pair of points.

**Agglomerative – Complete Linkage**

Merges clusters based on the farthest pair of points.

---

**Notes**

* Prediction is only supported for **K-Means**, as hierarchical and density-based methods do not natively support prediction for unseen data.  
* PCA is used solely for visualization and does not affect clustering results.  
* The silhouette score is displayed only when valid (i.e., more than one cluster and no noise-only results).

---

**Author**

Aya JAMIRI & Noura ZAHRAOUI 

---

