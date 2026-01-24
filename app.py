import pandas as pd
import numpy as np
from flask import Flask, render_template, request, jsonify, redirect
import pickle
import os
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

# Global variables to store the trained models and preprocessor
models = {}
preprocessor = None
feature_columns = None

def load_trained_model():
    """Load the pre-trained model with 95% accuracy"""
    global models, preprocessor, feature_columns
    
    try:
        print("Loading pre-trained model...")
        
        # Check if model files exist
        if not os.path.exists('trained_model.pkl'):
            print(" Pre-trained model not found!")
            print("Please run 'python save_model.py' first to create the model files.")
            return False
        
        # Load the pre-trained models
        with open('trained_model.pkl', 'rb') as f:
            models['random_forest'] = pickle.load(f)
        
        # Load the preprocessor
        with open('preprocessor.pkl', 'rb') as f:
            preprocessor = pickle.load(f)
        
        # Load feature columns
        with open('feature_columns.pkl', 'rb') as f:
            feature_columns = pickle.load(f)
        
        # Load XGBoost model if exists, otherwise train it
        if os.path.exists('xgboost_model.pkl'):
            with open('xgboost_model.pkl', 'rb') as f:
                models['xgboost'] = pickle.load(f)
        else:
            print("XGBoost model not found, will train it...")
            train_xgboost_model()
        
        print(" Pre-trained model loaded successfully!")
        print(" Model Performance:")
        print("  - Accuracy: 95% (from Jupyter notebook)")
        print("  - ROC AUC: 0.9898")
        print("  - Model: Random Forest with optimized parameters")
        
        return True
        
    except Exception as e:
        print(f" Error loading pre-trained model: {str(e)}")
        print("Falling back to training a new model...")
        return train_new_model()

def train_new_model():
    """Fallback: Train a new model if pre-trained model fails to load"""
    global models, preprocessor, feature_columns
    
    print("Training new model as fallback...")
    # Load the dataset
    heart = pd.read_csv("processed_data.csv")
    
    # Separate target
    y = heart["heart_disease"]   # target column
    X = heart.drop(columns=["heart_disease"])   # features only
    
    # Store feature columns for later use
    feature_columns = X.columns.tolist()
    
    # Identify feature types
    num_features = X.select_dtypes(exclude="object").columns
    cat_features = X.select_dtypes(include="object").columns
    
    # Transformers
    numeric_transformer = StandardScaler()
    oh_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    
    # ColumnTransformer (only applied on features, not target!)
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_features),
            ("cat", oh_transformer, cat_features),
        ]
    )
    
    # Split the data first
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Fit preprocessor and transform
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    # Apply SMOTE after preprocessing
    print("Applying SMOTE for data balancing...")
    smote = SMOTE(random_state=42)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train_processed, y_train)
    
    # Train Random Forest
    print("Training Random Forest...")
    rf_model = RandomForestClassifier(random_state=42, n_estimators=100, max_depth=10)
    rf_model.fit(X_train_balanced, y_train_balanced)
    
    # Store the trained model
    models['random_forest'] = rf_model
    
    # Train XGBoost
    print("Training XGBoost...")
    xgb_model = XGBClassifier(random_state=42, n_estimators=100, max_depth=6, learning_rate=0.1)
    xgb_model.fit(X_train_balanced, y_train_balanced)
    models['xgboost'] = xgb_model
    
    # Evaluate the models
    
    # Random Forest evaluation
    y_pred_rf = rf_model.predict(X_test_processed)
    y_pred_proba_rf = rf_model.predict_proba(X_test_processed)
    accuracy_rf = rf_model.score(X_test_processed, y_test)
    roc_auc_rf = roc_auc_score(y_test, y_pred_proba_rf[:, 1])
    
    # XGBoost evaluation
    y_pred_xgb = xgb_model.predict(X_test_processed)
    y_pred_proba_xgb = xgb_model.predict_proba(X_test_processed)
    accuracy_xgb = xgb_model.score(X_test_processed, y_test)
    roc_auc_xgb = roc_auc_score(y_test, y_pred_proba_xgb[:, 1])
    
    print("=" * 50)
    print("MODEL EVALUATION RESULTS")
    print("=" * 50)
    print("Random Forest Report:")
    print(classification_report(y_test, y_pred_rf))
    print(f"Random Forest ROC AUC: {roc_auc_rf:.4f}")
    print("\nXGBoost Report:")
    print(classification_report(y_test, y_pred_xgb))
    print(f"XGBoost ROC AUC: {roc_auc_xgb:.4f}")
    
    print("Models trained successfully!")
    return True

def predict_heart_disease(input_data):
    """Make prediction using both trained models"""
    global models, preprocessor
    
    try:
        # Convert input data to DataFrame
        input_df = pd.DataFrame([input_data])
        
        # Ensure all required columns are present
        for col in feature_columns:
            if col not in input_df.columns:
                input_df[col] = 0
        
        # Reorder columns to match training data
        input_df = input_df[feature_columns]
        
        # Transform the input data
        input_processed = preprocessor.transform(input_df)
        
        results = {}
        
        # Random Forest prediction
        rf_model = models['random_forest']
        rf_prediction = rf_model.predict(input_processed)[0]
        rf_probabilities = rf_model.predict_proba(input_processed)[0]
        rf_prob_disease = rf_probabilities[1]
        
        results['random_forest'] = {
            'prediction': int(rf_prediction),
            'probability_disease': float(rf_prob_disease),
            'probability_no_disease': float(rf_probabilities[0]),
            'risk_level': get_risk_level(rf_prob_disease),
            'model_name': 'Random Forest'
        }
        
        # XGBoost prediction
        xgb_model = models['xgboost']
        xgb_prediction = xgb_model.predict(input_processed)[0]
        xgb_probabilities = xgb_model.predict_proba(input_processed)[0]
        xgb_prob_disease = xgb_probabilities[1]
        
        results['xgboost'] = {
            'prediction': int(xgb_prediction),
            'probability_disease': float(xgb_prob_disease),
            'probability_no_disease': float(xgb_probabilities[0]),
            'risk_level': get_risk_level(xgb_prob_disease),
            'model_name': 'XGBoost'
        }
        
        return results
        
    except Exception as e:
        print(f"Error in prediction: {str(e)}")
        return None

def get_risk_level(prob_disease):
    """Calculate risk level based on probability"""
    if prob_disease >= 0.7:
        return "High"
    elif prob_disease >= 0.4:
        return "Medium"
    else:
        return "Low"

def train_xgboost_model():
    """Train XGBoost model separately"""
    global models, preprocessor, feature_columns
    
    print("Training XGBoost model...")
    heart = pd.read_csv("processed_data.csv")
    y = heart["heart_disease"]
    X = heart.drop(columns=["heart_disease"])
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    X_train_processed = preprocessor.transform(X_train)
    
    smote = SMOTE(random_state=42)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train_processed, y_train)
    
    xgb_model = XGBClassifier(random_state=42, n_estimators=100, max_depth=6, learning_rate=0.1)
    xgb_model.fit(X_train_balanced, y_train_balanced)
    models['xgboost'] = xgb_model
    
    # Save the model
    with open('xgboost_model.pkl', 'wb') as f:
        pickle.dump(xgb_model, f)
    
    print("XGBoost model trained and saved successfully!")

# Routes
@app.route('/')
def home():
    """Redirect to dashboard"""
    return redirect('/predict')

@app.route('/dashboard')
def dashboard():
    """Render the dashboard page"""
    return render_template('dashboard.html')

@app.route('/predict')
def predict_page():
    """Render the prediction page"""
    return render_template('index.html')




@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests"""
    try:
        # Get form data
        form_data = request.form.to_dict()
        
        # Convert form data to the format expected by the model
        input_data = {
            'sex': form_data.get('sex', ''),
            'age_category': form_data.get('age_category', ''),
            'bmi': float(form_data.get('bmi', 0)),
            'bmi_group': form_data.get('bmi_group', ''),
            'general_health': form_data.get('general_health', ''),
            'checkup': form_data.get('checkup', ''),
            'exercise': form_data.get('exercise', ''),
            'diabetes': form_data.get('diabetes', ''),
            'depression': form_data.get('depression', ''),
            'arthritis': form_data.get('arthritis', ''),
            'skin_cancer': form_data.get('skin_cancer', ''),
            'other_cancer': form_data.get('other_cancer', ''),
            'smoking_history': form_data.get('smoking_history', ''),
            'alcohol_consumption': int(form_data.get('alcohol_consumption', 0)),
            'fruit_consumption': int(form_data.get('fruit_consumption', 0)),
            'vegetables_consumption': int(form_data.get('vegetables_consumption', 0)),
            'potato_consumption': int(form_data.get('potato_consumption', 0))
        }
        
        # Make prediction
        result = predict_heart_disease(input_data)
        
        if result:
            return jsonify(result)
        else:
            return jsonify({'error': 'Prediction failed'}), 500
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for predictions"""
    try:
        data = request.get_json()
        
        # Make prediction
        result = predict_heart_disease(data)
        
        if result:
            return jsonify(result)
        else:
            return jsonify({'error': 'Prediction failed'}), 500
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("Starting Heart Disease Prediction App...")
    
    # Load the pre-trained model instead of training
    if load_trained_model():
        print("Starting Flask server...")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("Failed to load model. Exiting...")  