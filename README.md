# 🧠 NutriAI — Calorie Prediction & Diet Recommendation System

## Datasets Used

| Dataset | Source | Description |
|---------|--------|-------------|
| **CIQUAL Food Composition** | [pyfood Python package](https://pypi.org/project/pyfood/) (INRAE/CIQUAL French Food Database) | 531 foods with calories, protein, carbs, fat, fiber, sugar per 100g |
| **Calorie Prediction** | Synthesized using **Mifflin-St Jeor BMR Equation (1990)** — *A new predictive equation for resting energy expenditure in healthy individuals* | 5,000 records with age, gender, height, weight, activity → TDEE |

### Dataset Source Links
- CIQUAL: https://ciqual.anses.fr/ (via https://pypi.org/project/pyfood/)
- Mifflin-St Jeor paper: https://pubmed.ncbi.nlm.nih.gov/2305711/
- Additional reference: https://www.kaggle.com/datasets/niharika41298/gym-exercise-data (for exercise context)
- Additional reference: https://www.kaggle.com/datasets/irkaal/foodcom-recipes-and-reviews (food nutrition reference)

## Project Structure
```
diet_project/
├── app.py                    # Flask REST API backend
├── data/
│   ├── calorie_prediction.csv  # 5000 BMR-derived training records
│   ├── food_nutrition.csv      # 531 CIQUAL foods with macros
│   └── food_clustered.csv      # Foods with K-Means cluster labels
├── models/
│   ├── calorie_model.pkl       # Trained Random Forest model
│   ├── kmeans_model.pkl        # Trained K-Means (k=6) model
│   ├── encoders.pkl            # Label encoders
│   ├── food_scaler.pkl         # StandardScaler for food features
│   ├── cluster_labels.json     # Cluster ID → category name
│   └── model_results.json      # Model accuracy comparison
├── frontend/
│   └── index.html             # Glassmorphism UI
└── README.md
```

## ML Models

| Model | MAE (kcal) | R² Score |
|-------|-----------|---------|
| Linear Regression | 315.9 | 0.5662 |
| Decision Tree | 98.3 | 0.9474 |
| **Random Forest** ✅ | **56.3** | **0.9822** |

**Best Model: Random Forest** — 100 trees, selected automatically.

## K-Means Clusters

| Cluster | Label | Avg Calories | Foods |
|---------|-------|-------------|-------|
| 0 | Low Calorie | ~63 kcal | Fruits, vegetables |
| 1 | High Fat + Protein | ~421 kcal | Nuts, seeds, soy |
| 2 | Energy Dense | ~348 kcal | Legumes, grains |
| 3 | Pure Fat | ~791 kcal | Oils, coconut |
| 4 | Lean Protein | ~136 kcal | Fish, seafood, spices |
| 5 | High Carb | ~351 kcal | Dates, chestnuts, cereals |

## How to Run

### Requirements
```bash
pip install flask flask-cors scikit-learn pandas numpy pyfood
```

### Step 1: Train the Models (already done, but to retrain)
```bash
cd diet_project
python3 train.py
```

### Step 2: Start the Backend
```bash
cd diet_project
python3 app.py
```
Backend runs on: **http://localhost:5000**

### Step 3: Open the Frontend
Open `frontend/index.html` in your browser.
Or serve it:
```bash
cd diet_project/frontend
python3 -m http.server 8080
# Then open http://localhost:8080
```

## API Endpoints

### POST /predict_calories
```json
{
  "age": 28,
  "gender": "female",
  "height_cm": 165,
  "weight_kg": 62,
  "activity_level": "moderately_active",
  "goal": "weight_loss"
}
```
Activity levels: `sedentary`, `lightly_active`, `moderately_active`, `very_active`, `extra_active`
Goals: `maintenance`, `weight_loss`, `weight_gain`

### POST /recommend_meals
```json
{
  "target_calories": 1800,
  "goal": "weight_loss",
  "num_meals": 3
}
```

### GET /model_stats
Returns model accuracy, food database size, cluster info, dataset sources.
# Data-Mining-Project
