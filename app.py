from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import pickle
import json
import os

app = Flask(__name__)
CORS(app)

BASE = os.path.dirname(os.path.abspath(__file__))

# Load all 3 calorie prediction models
with open(f'{BASE}/models/linear_regression_model.pkl', 'rb') as f:
    lr_model = pickle.load(f)
with open(f'{BASE}/models/decision_tree_model.pkl', 'rb') as f:
    dt_model = pickle.load(f)
with open(f'{BASE}/models/random_forest_model.pkl', 'rb') as f:
    rf_model = pickle.load(f)

calorie_models = {
    'Linear Regression': lr_model,
    'Decision Tree': dt_model,
    'Random Forest': rf_model
}

with open(f'{BASE}/models/encoders.pkl', 'rb') as f:
    encoders = pickle.load(f)
with open(f'{BASE}/models/kmeans_model.pkl', 'rb') as f:
    kmeans = pickle.load(f)
with open(f'{BASE}/models/food_scaler.pkl', 'rb') as f:
    food_scaler = pickle.load(f)
with open(f'{BASE}/models/cluster_labels.json') as f:
    cluster_labels = json.load(f)
with open(f'{BASE}/models/model_results.json') as f:
    model_results = json.load(f)

df_food = pd.read_csv(f'{BASE}/data/food_clustered.csv')
df_food = df_food.dropna(subset=['food_name','calories_per_100g'])
weird_keywords = ['wine', 'vinegar', 'dill', 'parsley', 'cinnamon', 'vanilla', 'kombu', 'sauce', 'juice', 'water', 'tea', 'coffee', 'beer', 'alcohol', 'syrup', 'spice', 'herb']
df_food = df_food[~df_food['food_name'].str.lower().str.contains('|'.join(weird_keywords))]

# Load the comprehensive nutrition dataset for search
try:
    df_search = pd.read_csv(f'{BASE}/data/food_nutrition1.csv')
except:
    df_search = pd.DataFrame()

ACTIVITY_FACTORS = {
    'sedentary': 1.2,
    'lightly_active': 1.375,
    'moderately_active': 1.55,
    'very_active': 1.725,
    'extra_active': 1.9
}

@app.route('/search_food', methods=['GET'])
def search_food():
    try:
        query = request.args.get('q', '').lower().strip()
        if not query or df_search.empty:
            return jsonify({'success': True, 'results': []})
            
        matches = df_search[df_search['food_name'].str.lower().str.contains(query, na=False)]
        # Return top 10 matches
        results = matches.head(10).fillna('').to_dict(orient='records')
        return jsonify({'success': True, 'results': results})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/predict_calories', methods=['POST'])
def predict_calories():
    try:
        data = request.json
        age = int(data['age'])
        gender = data['gender'].lower()
        height_cm = float(data['height_cm'])
        weight_kg = float(data['weight_kg'])
        activity = data['activity_level']
        goal = data.get('goal', 'maintenance')

        gender_enc = encoders['gender'].transform([gender])[0]
        activity_enc = encoders['activity'].transform([activity])[0]
        goal_enc = encoders['goal'].transform([goal])[0]

        X = pd.DataFrame([[age, gender_enc, height_cm, weight_kg, activity_enc, goal_enc]], columns=["age","gender_enc","height_cm","weight_kg","activity_enc","goal_enc"])

        # Get predictions from ALL 3 models
        model_predictions = {}
        for name, model in calorie_models.items():
            pred = float(model.predict(X)[0])
            model_predictions[name] = round(pred)

        # Use Random Forest (best model) as the primary prediction
        predicted_calories = model_predictions['Random Forest']

        # Use the raw predicted calories
        adjusted = predicted_calories

        bmi = weight_kg / ((height_cm / 100) ** 2)
        if bmi < 18.5:
            bmi_category = 'Underweight'
        elif bmi < 25:
            bmi_category = 'Normal weight'
        elif bmi < 30:
            bmi_category = 'Overweight'
        else:
            bmi_category = 'Obese'

        # Mifflin-St Jeor for reference
        if gender == 'male':
            bmr = 10 * weight_kg + 6.25 * height_cm - 5 * age + 5
        else:
            bmr = 10 * weight_kg + 6.25 * height_cm - 5 * age - 161

        return jsonify({
            'success': True,
            'predicted_calories': round(predicted_calories),
            'adjusted_calories': round(max(1200, adjusted)),
            'bmr': round(bmr),
            'bmi': round(bmi, 1),
            'bmi_category': bmi_category,
            'goal': goal,
            'activity_factor': ACTIVITY_FACTORS.get(activity, 1.55),
            'model_predictions': model_predictions,
            'model_results': model_results
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


@app.route('/recommend_meals', methods=['POST'])
def recommend_meals():
    try:
        data = request.json
        target_calories = float(data['target_calories'])
        goal = data.get('goal', 'maintenance')
        num_meals = int(data.get('num_meals', 3))

        # Determine desired food cluster based on goal
        if goal == 'weight_loss':
            preferred_clusters = [0, 4]  # low_cal, lean_protein
            macro_split = {'protein': 0.35, 'carbs': 0.35, 'fat': 0.30}
        elif goal == 'weight_gain':
            preferred_clusters = [1, 2, 5]  # high_fat_protein, energy_dense, high_carb
            macro_split = {'protein': 0.30, 'carbs': 0.45, 'fat': 0.25}
        else:
            preferred_clusters = [0, 2, 4]  # balanced mix
            macro_split = {'protein': 0.25, 'carbs': 0.50, 'fat': 0.25}

        # Realistic serving ranges by cluster type (grams)
        SERVING_RANGES = {
            0: (120, 250),   # low_calorie (veggies/fruits) — larger portions
            1: (80, 180),    # high_fat_protein (cheese/meat)
            2: (80, 200),    # energy_dense (grains/nuts)
            3: (10, 30),     # pure_fat (oils/butter) — small portions
            4: (100, 220),   # lean_protein (fish/chicken)
            5: (100, 250),   # high_carb (bread/rice/pasta)
        }

        # Meal calorie distribution
        if num_meals == 3:
            meal_splits = [0.30, 0.40, 0.30]
            meal_names = ['Breakfast', 'Lunch', 'Dinner']
        elif num_meals == 4:
            meal_splits = [0.25, 0.35, 0.25, 0.15]
            meal_names = ['Breakfast', 'Lunch', 'Dinner', 'Snack']
        else:
            meal_splits = [0.20, 0.30, 0.35, 0.10, 0.05]
            meal_splits = meal_splits[:num_meals]
            meal_splits = [s/sum(meal_splits) for s in meal_splits]
            meal_names = ['Breakfast', 'Lunch', 'Dinner', 'Snack 1', 'Snack 2'][:num_meals]

        meals = []
        used_foods = set()  # avoid repeating foods across meals

        for i, (meal_name, fraction) in enumerate(zip(meal_names, meal_splits)):
            meal_calories = target_calories * fraction
            meal_foods = []
            remaining_cal = meal_calories

            # Use preferred clusters for most meals, all clusters for variety
            clusters_to_use = preferred_clusters if i % 2 == 0 else list(range(6))
            candidates = df_food[df_food['cluster'].isin(clusters_to_use)].copy()
            if len(candidates) < 10:
                candidates = df_food.copy()

            # Exclude already-used foods for variety
            candidates = candidates[~candidates['food_name'].isin(used_foods)]
            if len(candidates) < 10:
                candidates = df_food[df_food['cluster'].isin(clusters_to_use)].copy()

            # Target more foods per meal if calories are high, to avoid massive portion sizes
            if meal_calories > 800:
                items_per_meal = 6
            elif meal_calories > 500:
                items_per_meal = 5
            elif meal_calories > 300:
                items_per_meal = 4
            else:
                items_per_meal = 3
            
            cal_per_item = meal_calories / items_per_meal

            # Sort candidates by how close their calorie density matches what we need
            # for a reasonable serving size (~150g)
            candidates = candidates.sample(frac=1, random_state=i * 42 + 7).reset_index(drop=True)

            for _, food in candidates.iterrows():
                if remaining_cal <= 30 or len(meal_foods) >= items_per_meal + 1:
                    break

                cluster = int(food['cluster'])
                cal_per_g = food['calories_per_100g'] / 100.0
                if cal_per_g <= 0:
                    continue

                # Calculate ideal serving to contribute its share of remaining calories
                share_cal = remaining_cal / max(1, items_per_meal - len(meal_foods))
                ideal_serving = share_cal / cal_per_g

                # Clamp to realistic serving range for this food type
                min_serv, max_serv = SERVING_RANGES.get(cluster, (80, 200))

                # Skip if even the minimum serving overshoots remaining budget
                if min_serv * cal_per_g > remaining_cal * 1.15:
                    continue

                serving = max(min_serv, min(max_serv, ideal_serving))

                cal = serving * cal_per_g
                protein = (serving / 100) * food['protein_g']
                carbs = (serving / 100) * food['carbs_g']
                fat = (serving / 100) * food['fat_g']

                meal_foods.append({
                    'name': food['food_name'].title(),
                    'serving_g': round(serving),
                    'calories': round(cal),
                    'protein_g': round(protein, 1),
                    'carbs_g': round(carbs, 1),
                    'fat_g': round(fat, 1),
                    'cluster': cluster_labels.get(str(cluster), 'balanced')
                })
                used_foods.add(food['food_name'])
                remaining_cal -= cal

            # Scale servings proportionally to perfectly hit the calorie target, capped to avoid absurdity
            total_cal = sum(f['calories'] for f in meal_foods)
            if total_cal > 0:
                scale = meal_calories / total_cal
                scale = min(scale, 2.5)  # Cap the scaling to 2.5x to prevent absurd serving sizes
                for f in meal_foods:
                    f['serving_g'] = round(f['serving_g'] * scale)
                    f['calories'] = round(f['calories'] * scale)
                    f['protein_g'] = round(f['protein_g'] * scale, 1)
                    f['carbs_g'] = round(f['carbs_g'] * scale, 1)
                    f['fat_g'] = round(f['fat_g'] * scale, 1)
                total_cal = sum(f['calories'] for f in meal_foods)

            meals.append({
                'meal_name': meal_name,
                'target_calories': round(meal_calories),
                'actual_calories': total_cal,
                'foods': meal_foods
            })

        total_actual = sum(m['actual_calories'] for m in meals)

        return jsonify({
            'success': True,
            'target_daily_calories': round(target_calories),
            'total_planned_calories': total_actual,
            'goal': goal,
            'macro_split': macro_split,
            'meals': meals
        })
    except Exception as e:
        import traceback
        return jsonify({'success': False, 'error': str(e), 'trace': traceback.format_exc()}), 400


@app.route('/model_stats', methods=['GET'])
def model_stats():
    return jsonify({
        'models': model_results,
        'best_model': 'Random Forest',
        'food_database_size': len(df_food),
        'food_clusters': cluster_labels,
        'dataset_sources': {
            'food_nutrition': 'CIQUAL French Nutritional Database (via pyfood package)',
            'calorie_prediction': 'Mifflin-St Jeor BMR equation (1990) - 5000 synthetic records based on validated scientific formula'
        }
    })


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})


if __name__ == '__main__':
    app.run(debug=True, port=5000)
