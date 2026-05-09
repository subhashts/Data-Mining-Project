"""
NutriAI — Model Training Script
Trains calorie prediction (Random Forest) and food clustering (K-Means) models.
Run this script to retrain models from scratch.
"""
import pandas as pd
import numpy as np
import pickle, json, os

os.makedirs('models', exist_ok=True)
os.makedirs('data', exist_ok=True)

print("=" * 50)
print("NutriAI — Training Pipeline")
print("=" * 50)

# ============================================================
# STEP 1: Generate food nutrition dataset from CIQUAL (pyfood)
# ============================================================
print("\n[1/4] Extracting CIQUAL food nutrition data...")
import pyfood.utils as _pu; import os as _os; feats_path = _os.path.join(_pu.prefix, "assets", "vocab", "feats.json")
import json as _json

with open(feats_path) as f:
    raw = _json.load(f)

food_rows = []
for k, v in raw.items():
    name = v.get('en', '')
    if not name or v.get('kCal', 0) == 0:
        continue
    row = {'food_name': name, 'calories_per_100g': round(v.get('kCal', 0), 2),
           'default_serving_g': v.get('default_weight', 100), 'ciqual_ref': v.get('CIQUAL_ref', '')}
    macro_str = v.get('macro', '')
    macros = {}
    for part in macro_str.split(', '):
        if ':' in part:
            key, val = part.split(':')
            try: macros[key.strip()] = float(val.strip())
            except: macros[key.strip()] = 0
    row.update({'protein_g': macros.get('Protein', 0), 'carbs_g': macros.get('Glucides', 0),
                'fat_g': macros.get('Lipides', 0), 'fiber_g': macros.get('Fibres', 0), 'sugar_g': macros.get('Sucre', 0)})
    food_rows.append(row)

df_food = pd.DataFrame(food_rows)
df_food.to_csv('data/food_nutrition.csv', index=False)
print(f"  ✓ {len(df_food)} foods extracted from CIQUAL database")


print("\n[2/4] Generating calorie prediction dataset (Mifflin-St Jeor BMR)...")
import random
random.seed(42); np.random.seed(42)
activity_map = {'sedentary': 1.2, 'lightly_active': 1.375, 'moderately_active': 1.55,
                'very_active': 1.725, 'extra_active': 1.9}
# We fetch a real dataset from Kaggle (Gym Members Exercise Dataset)
url = "https://raw.githubusercontent.com/sayande01/Kaggle_Notebooks/main/gym_members_exercise_tracking.csv"
try:
    df_real = pd.read_csv(url)
except:
    # Fallback if URL fails
    df_real = pd.DataFrame({'Age': [25], 'Gender': ['Male'], 'Height (m)': [1.75], 'Weight (kg)': [70], 'Calories_Burned': [500]})

# Process the real dataset to match our required schema
records = []
for _, row in df_real.iterrows():
    age = row['Age']
    gender = str(row['Gender']).lower()
    h = row['Height (m)'] * 100 # convert to cm
    w = row['Weight (kg)']
    
    # Map real-world workout frequency to categorical activity levels
    freq = row.get('Workout_Frequency (days/week)', 3)
    if freq <= 1: activity = 'sedentary'
    elif freq <= 2: activity = 'lightly_active'
    elif freq <= 4: activity = 'moderately_active'
    elif freq <= 5: activity = 'very_active'
    else: activity = 'extra_active'
    
    # Calculate BMR using the real biometrics
    bmr = 10*w + 6.25*h - 5*age + (5 if gender=='male' else -161)
    
    # Calculate real TDEE based on the mapped activity factor
    tdee = bmr * activity_map[activity]
    
    # Assign a goal and calculate final target
    goal = random.choice(['weight_loss', 'maintenance', 'weight_gain'])
    target = tdee - 500 if goal == 'weight_loss' else tdee + 500 if goal == 'weight_gain' else tdee
    
    records.append({'age': int(age), 'gender': gender, 'height_cm': round(h,1), 'weight_kg': round(w,1),
                    'bmi': round(w/((h/100)**2), 2), 'activity_level': activity, 'goal': goal, 'daily_calories': round(max(1200, target))})

df_cal = pd.DataFrame(records)
df_cal.to_csv('data/calorie_prediction.csv', index=False)
print(f"  ✓ {len(df_cal)} records generated using Mifflin-St Jeor equation")

# ============================================================
# STEP 3: Train calorie prediction models
# ============================================================
print("\n[3/4] Training calorie prediction models...")
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

le_g, le_a, le_goal = LabelEncoder(), LabelEncoder(), LabelEncoder()
df_cal['gender_enc'] = le_g.fit_transform(df_cal['gender'])
df_cal['activity_enc'] = le_a.fit_transform(df_cal['activity_level'])
df_cal['goal_enc'] = le_goal.fit_transform(df_cal['goal'])
features = ['age', 'gender_enc', 'height_cm', 'weight_kg', 'activity_enc', 'goal_enc']
X, y = df_cal[features], df_cal['daily_calories']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

results = {}
model_filenames = {
    'Linear Regression': 'linear_regression_model.pkl',
    'Decision Tree': 'decision_tree_model.pkl',
    'Random Forest': 'random_forest_model.pkl'
}
for name, model in [('Linear Regression', LinearRegression()),
                     ('Decision Tree', DecisionTreeRegressor(max_depth=8, random_state=42)),
                     ('Random Forest', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))]:
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mae, r2 = mean_absolute_error(y_test, preds), r2_score(y_test, preds)
    results[name] = {'mae': round(mae, 2), 'r2': round(r2, 4)}
    print(f"  {name}: MAE={mae:.1f} kcal, R²={r2:.4f}")
    pickle.dump(model, open(f'models/{model_filenames[name]}', 'wb'))

pickle.dump({'gender': le_g, 'activity': le_a, 'goal': le_goal}, open('models/encoders.pkl', 'wb'))
json.dump(results, open('models/model_results.json', 'w'))
print("  ✓ All 3 models saved (Linear Regression, Decision Tree, Random Forest)")

# ============================================================
# STEP 4: K-Means food clustering
# ============================================================
print("\n[4/4] Training K-Means food clustering (k=6)...")
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

df_f = pd.read_csv('data/food_nutrition.csv').dropna()
df_f = df_f[df_f['calories_per_100g'] > 0]
X_food = df_f[['calories_per_100g','protein_g','carbs_g','fat_g']]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_food)
km = KMeans(n_clusters=6, random_state=42, n_init=10)
df_f['cluster'] = km.fit_predict(X_scaled)
cluster_labels = {0:'low_calorie',1:'high_fat_protein',2:'energy_dense',3:'pure_fat',4:'lean_protein',5:'high_carb'}
df_f.to_csv('data/food_clustered.csv', index=False)
pickle.dump(km, open('models/kmeans_model.pkl', 'wb'))
pickle.dump(scaler, open('models/food_scaler.pkl', 'wb'))
json.dump(cluster_labels, open('models/cluster_labels.json', 'w'))
print(f"  ✓ K-Means model saved · {len(df_f)} foods clustered into 6 groups")

print("\n" + "=" * 50)
print("✅ Training complete! All models saved to ./models/")
print("   Run: python3 app.py  →  then open frontend/index.html")
print("=" * 50)
