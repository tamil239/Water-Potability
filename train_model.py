"""
AquaGuard Water Potability - Model Training Script
This script trains an XGBoost classifier to predict water potability.
If no dataset is found, it auto-generates synthetic demo data.
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import joblib

# Try to import XGBoost, fall back to GradientBoosting if not available
try:
    from xgboost import XGBClassifier
    USE_XGBOOST = True
except ImportError:
    from sklearn.ensemble import GradientBoostingClassifier
    USE_XGBOOST = False
    print("⚠️ XGBoost not found, using GradientBoostingClassifier")

# Constants
DATA_FILE = 'water_potability.csv'
MODEL_DIR = 'model_artifacts'
MODEL_FILE = os.path.join(MODEL_DIR, 'water_model.pkl')
META_FILE = os.path.join(MODEL_DIR, 'model_meta.json')

# Feature columns for water potability
FEATURES = ['ph', 'Hardness', 'Solids', 'Chloramines', 'Sulfate', 
            'Conductivity', 'Organic_carbon', 'Trihalomethanes', 'Turbidity']
TARGET = 'Potability'


def generate_synthetic_data(n_samples=3276):
    """
    Generate synthetic water quality data for training.
    This is used when the dataset is not available.
    """
    print("🔧 Generating synthetic demo data...")
    np.random.seed(42)
    
    n_potable = n_samples // 2
    n_non_potable = n_samples - n_potable
    
    # Generate potable water samples (with quality parameters)
    potable_data = {
        'ph': np.random.normal(7.0, 1.0, n_potable),
        'Hardness': np.random.normal(150, 30, n_potable),
        'Solids': np.random.normal(15000, 3000, n_potable),
        'Chloramines': np.random.normal(5, 1.5, n_potable),
        'Sulfate': np.random.normal(300, 50, n_potable),
        'Conductivity': np.random.normal(400, 100, n_potable),
        'Organic_carbon': np.random.normal(10, 3, n_potable),
        'Trihalomethanes': np.random.normal(50, 15, n_potable),
        'Turbidity': np.random.normal(3, 1, n_potable),
    }
    
    # Generate non-potable water samples (with different parameters)
    non_potable_data = {
        'ph': np.random.normal(5.5, 2.0, n_non_potable),
        'Hardness': np.random.normal(250, 50, n_non_potable),
        'Solids': np.random.normal(25000, 5000, n_non_potable),
        'Chloramines': np.random.normal(9, 2, n_non_potable),
        'Sulfate': np.random.normal(400, 80, n_non_potable),
        'Conductivity': np.random.normal(600, 150, n_non_potable),
        'Organic_carbon': np.random.normal(20, 5, n_non_potable),
        'Trihalomethanes': np.random.normal(80, 20, n_non_potable),
        'Turbidity': np.random.normal(6, 2, n_non_potable),
    }
    
    # Combine and create DataFrame
    df_potable = pd.DataFrame(potable_data)
    df_potable[TARGET] = 1
    
    df_non_potable = pd.DataFrame(non_potable_data)
    df_non_potable[TARGET] = 0
    
    df = pd.concat([df_potable, df_non_potable], ignore_index=True)
    
    # Clip values to realistic ranges
    df['ph'] = df['ph'].clip(0, 14)
    df['Hardness'] = df['Hardness'].clip(0, 500)
    df['Solids'] = df['Solids'].clip(0, 100000)
    df['Chloramines'] = df['Chloramines'].clip(0, 20)
    df['Sulfate'] = df['Sulfate'].clip(0, 500)
    df['Conductivity'] = df['Conductivity'].clip(0, 1000)
    df['Organic_carbon'] = df['Organic_carbon'].clip(0, 50)
    df['Trihalomethanes'] = df['Trihalomethanes'].clip(0, 150)
    df['Turbidity'] = df['Turbidity'].clip(0, 15)
    
    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    return df


def load_data():
    """Load dataset or generate synthetic data if not found."""
    if os.path.exists(DATA_FILE):
        print(f"📂 Loading dataset: {DATA_FILE}")
        df = pd.read_csv(DATA_FILE)
    else:
        print(f"⚠️ {DATA_FILE} not found!")
        df = generate_synthetic_data()
    
    return df


def preprocess_data(df):
    """Preprocess the data - handle missing values and scale features."""
    print("🔄 Preprocessing data...")
    
    # Fill missing values with median
    for col in FEATURES:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].median(), inplace=True)
    
    X = df[FEATURES]
    y = df[TARGET]
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    return X_scaled, y, scaler


def train_model(X, y):
    """Train the XGBoost or GradientBoosting classifier."""
    print(f"{'🚀 Training XGBoost model...' if USE_XGBOOST else '🚀 Training GradientBoosting model...'}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Train model
    if USE_XGBOOST:
        model = XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42,
            use_label_encoder=False,
            eval_metric='logloss'
        )
    else:
        model = GradientBoostingClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42
        )
    
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    
    print(f"Accuracy : {accuracy:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print(f"ROC-AUC  : {roc_auc:.4f}")
    
    return model, {'accuracy': accuracy, 'f1_score': f1, 'roc_auc': roc_auc}


def save_artifacts(model, scaler, metrics):
    """Save model and metadata to disk."""
    # Create model directory
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    # Save model
    joblib.dump(model, MODEL_FILE)
    print(f"✅ Model saved → {MODEL_FILE}")
    
    # Save metadata
    meta = {
        'features': FEATURES,
        'metrics': metrics,
        'model_type': 'XGBClassifier' if USE_XGBOOST else 'GradientBoostingClassifier',
        'scaler': 'StandardScaler'
    }
    
    with open(META_FILE, 'w') as f:
        json.dump(meta, f, indent=2)
    print(f"✅ Metadata  → {META_FILE}")


def main():
    print("=" * 50)
    print("🌊 AquaGuard Water Potability - Model Training")
    print("=" * 50)
    
    # Load and preprocess data
    df = load_data()
    print(f"Shape       : {df.shape}")
    
    X, y, scaler = preprocess_data(df)
    
    # Train model
    model, metrics = train_model(X, y)
    
    # Save artifacts
    save_artifacts(model, scaler, metrics)
    
    print("=" * 50)
    print("🎉 Training complete!")
    print("=" * 50)


if __name__ == '__main__':
    main()
