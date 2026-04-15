# 🚕 NYC Taxi Fare Prediction with PySpark

A large-scale machine learning project that predicts NYC Yellow Taxi fares using **Apache Spark (PySpark)**. Built end-to-end on **3 million+ real trip records** from January 2023, this project covers the full ML pipeline — from data ingestion and cleaning to feature engineering, model training with hyperparameter tuning, and evaluation.

---

## 📌 Project Overview

| Field | Detail |
|---|---|
| **Dataset** | NYC TLC Yellow Taxi Trip Data — January 2023 |
| **Dataset Size** | ~3,066,766 rows · 19 columns · 45.46 MB (Parquet) |
| **Target Variable** | `total_amount` (taxi fare in USD) |
| **Task Type** | Regression |
| **ML Framework** | PySpark MLlib |
| **Platform** | Google Colab / Jupyter Notebook |
| **Language** | Python 3 |

---

## 🗂️ Repository Structure

```
nyc-taxi-fare-prediction-pyspark/
│
├── taxi_fare_prediction.ipynb   # Main Jupyter Notebook (end-to-end pipeline)
├── README.md                    # Project documentation
└── images/
    └── rf_metrics_bar_chart.png # Random Forest evaluation bar chart
```

---

## ⚙️ Environment & Dependencies

| Package | Version |
|---|---|
| Python | 3.x |
| PySpark | 3.5.1 |
| Java (OpenJDK) | 11 |
| matplotlib | latest |

### Setup (Google Colab)

```bash
# Install Java
apt-get install -y openjdk-11-jdk-headless

# Install PySpark
pip install pyspark==3.5.1

# Set Java environment
export JAVA_HOME=/usr/lib/jvm/java-11-openjdk-amd64
```

### SparkSession Configuration

```python
spark = SparkSession.builder \
    .appName("TaxiFarePrediction") \
    .config("spark.sql.shuffle.partitions", "100") \
    .config("spark.driver.memory", "6g") \
    .getOrCreate()
```

---

## 📥 Dataset

- **Source:** [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
- **File:** `yellow_tripdata_2023-01.parquet`
- **Download:**

```bash
wget https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2023-01.parquet
```

### Key Columns

| Column | Type | Description |
|---|---|---|
| `tpep_pickup_datetime` | timestamp | Pickup date and time |
| `tpep_dropoff_datetime` | timestamp | Dropoff date and time |
| `trip_distance` | double | Trip distance in miles |
| `PULocationID` | long | Pickup zone ID |
| `DOLocationID` | long | Dropoff zone ID |
| `passenger_count` | double | Number of passengers |
| `fare_amount` | double | Base fare |
| `total_amount` | double | **Target variable** — total fare |

---

## 🧹 Data Cleaning

Two cleaning stages were applied to ensure model-ready data:

1. **Fare Filtering**
   - Removed rows where `total_amount` is `null`, `≤ 0`, or `≥ 1000`
   - Eliminates free rides, refunds, and extreme outliers

2. **Null Row Removal**
   - Dropped rows missing any required field: `total_amount`, `trip_distance`, `passenger_count`, pickup/dropoff timestamps
   - Only ~0.13% of data removed — dataset is very clean

| Stage | Row Count |
|---|---|
| Raw data | 3,066,766 |
| After fare filtering | ~3,066,300 |
| After null removal | **3,062,808** |

---

## 🔧 Feature Engineering

### Time-Based Features (extracted from pickup timestamp)

| Feature | Description |
|---|---|
| `trip_seconds` | Trip duration = dropoff − pickup (unix seconds) |
| `pickup_hour` | Hour of day (0–23) |
| `pickup_dayofweek` | Day of week (1–7) |
| `pickup_month` | Month number |

**Duration filter:** Only trips between 0 and 6 hours (21,600 seconds) were retained to remove unrealistic records.

### Location Standardization

- `PULocationID` → `pu_loc_id`
- `DOLocationID` → `do_loc_id`

Consistent lowercase snake_case naming prevents reference issues downstream.

---

## 🏗️ Feature Engineering Pipeline

The full Spark ML pipeline:

```
StringIndexer (pickup_hour, pickup_dayofweek)
      ↓
OneHotEncoder (pickup_hour_ohe, pickup_dayofweek_ohe)
      ↓
VectorAssembler
  → OHE vectors + [pu_loc_id, do_loc_id, trip_distance,
                   passenger_count, trip_seconds, pickup_month]
      ↓
raw_features (37-dimensional vector)
```

| Stage | Purpose |
|---|---|
| `StringIndexer` | Converts categorical columns to numeric indices |
| `OneHotEncoder` | Encodes small-range categoricals to avoid ordinal assumptions |
| `VectorAssembler` | Merges all features into a single `raw_features` vector |

> **Design Note:** Location IDs (`pu_loc_id`, `do_loc_id`) are treated as **numeric** (not categorical) to avoid high-cardinality OHE explosion across 265 NYC taxi zones.

---

## ✂️ Train–Test Split

```python
train_df, test_df = model_df.randomSplit([0.8, 0.2], seed=42)
```

| Split | Rows |
|---|---|
| Training | 2,449,956 |
| Testing | 612,852 |

---

## 🤖 Model: Random Forest Regressor

### Why Random Forest?

- Handles nonlinear fare patterns (distance, time, location)
- Robust to noisy real-world data and outliers
- Supports mixed feature types without scaling
- Avoids overfitting through bagging
- Provides feature importance scores

### Hyperparameter Tuning (3-Fold Cross-Validation)

```python
rf_grid = ParamGridBuilder()
    .addGrid(rf.numTrees, [10, 20])
    .addGrid(rf.maxDepth, [4, 6])
    .build()
```

| Parameter | Values Tested |
|---|---|
| `numTrees` | 10, 20 |
| `maxDepth` | 4, 6 |
| Total CV fits | 12 (4 combos × 3 folds) |

**Best Model:** `numTrees=20`, `numFeatures=37` — selected by lowest RMSE.

---

## 📊 Results

| Metric | Value | Interpretation |
|---|---|---|
| **RMSE** | `9.82` | ~$10 error on larger mistakes |
| **MAE** | `4.05` | ~$4 average absolute error |
| **R²** | `0.802` | Model explains **80.2%** of fare variance |

### Evaluation Bar Chart

![RandomForest Evaluation Metrics](images/rf_metrics_bar_chart.png)

> An R² of **0.80** is strong for noisy, real-world taxi data at this scale.

---

## 🚀 How to Run

### 1. Clone the Repository

```bash
git clone https://github.com/muhammedshihab1001/nyc-taxi-fare-prediction-pyspark.git
cd nyc-taxi-fare-prediction-pyspark
```

### 2. Open in Google Colab (Recommended)

- Upload `taxi_fare_prediction.ipynb` to [Google Colab](https://colab.research.google.com/)
- Or click **Open in Colab** if the badge is present in the notebook

### 3. Run the Notebook

- Run all cells **in order** — setup, data download, cleaning, feature engineering, training, and evaluation are fully sequential
- No manual data downloads needed — the dataset is fetched automatically via `wget` inside the notebook

### 4. Local Jupyter (Optional)

```bash
pip install pyspark==3.5.1 matplotlib
jupyter notebook taxi_fare_prediction.ipynb
```

> **Note:** Java 11 must be installed locally and `JAVA_HOME` set correctly if running outside Colab. Training with cross-validation on 2.4M rows may take 10–20 minutes depending on hardware.

---

## 📄 Data Source

NYC Taxi & Limousine Commission (TLC) Trip Record Data is publicly available at:
[https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)

---

## 👤 Author

**Muhammed Shihab P**

>Project built as part of an end-to-end Machine Learning portfolio

---

## 📄 License
 
This project is open source and available under the [MIT License](LICENSE).