"""
AI-Driven Identity Risk Scoring Engine - Model Training Script
Trains an Isolation Forest model to detect anomalous user behavior
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib
from datetime import datetime


def convert_time_to_seconds(time_str):
    """
    Convert time string in HH:MM:SS format to total seconds.
    
    Args:
        time_str: Time string in format "HH:MM:SS"
    
    Returns:
        Total seconds as integer
    """
    try:
        parts = time_str.split(':')
        if len(parts) == 3:
            hours, minutes, seconds = map(int, parts)
            return hours * 3600 + minutes * 60 + seconds
        else:
            return 0
    except:
        return 0


def load_and_preprocess_data(json_path):
    """
    Load JSON dataset and preprocess it.
    
    Args:
        json_path: Path to the JSON dataset file
    
    Returns:
        Preprocessed DataFrame
    """
    print("=" * 60)
    print("STEP 1: DATA LOADING")
    print("=" * 60)
    
    # Load the JSON dataset
    df = pd.read_json(json_path)
    print(f"[OK] Dataset loaded successfully")
    print(f"  Total records: {len(df)}")
    print(f"  Features: {list(df.columns)}")
    
    return df


def preprocess_features(df):
    """
    Preprocess features: convert sessionDuration and drop userId.
    
    Args:
        df: Input DataFrame
    
    Returns:
        Preprocessed DataFrame
    """
    print("\n" + "=" * 60)
    print("STEP 2: DATA PREPROCESSING")
    print("=" * 60)
    
    # Create a copy to avoid modifying original
    df_processed = df.copy()
    
    # Convert sessionDuration from HH:MM:SS to total seconds
    print("[OK] Converting sessionDuration from HH:MM:SS to seconds...")
    df_processed['sessionDuration'] = df_processed['sessionDuration'].apply(convert_time_to_seconds)
    print(f"  Example conversion: {df['sessionDuration'].iloc[0]} -> {df_processed['sessionDuration'].iloc[0]} seconds")
    
    # Drop userId column (identifier only, not a feature)
    print("[OK] Dropping userId column (identifier only)...")
    if 'userId' in df_processed.columns:
        df_processed = df_processed.drop(columns=['userId'])
    
    # Select numerical features for training
    # Note: Excluding 'anomalousActivity' as it's not in the API request model
    # and may be a label rather than a feature
    print("[OK] Selecting numerical features...")
    numerical_features = [
        'failedLoginAttempts',
        'accessFrequency',
        'loginConsistency',
        'deviceConsistency',
        'accessLocationConsistency',
        'dwellTime',
        'mouseMovements',
        'scrollBehavior',
        'incidentReports',
        'passwordResets',
        'sessionDuration',
        'mfaEnabled',
        'failedTransactions',
        'accessToSensitiveData'
    ]
    
    # Ensure all features exist
    available_features = [f for f in numerical_features if f in df_processed.columns]
    df_features = df_processed[available_features].copy()
    
    print(f"  Selected {len(available_features)} numerical features")
    
    # Handle missing values
    print("[OK] Handling missing values...")
    missing_before = df_features.isnull().sum().sum()
    if missing_before > 0:
        print(f"  Found {missing_before} missing values")
        df_features = df_features.fillna(df_features.median())
        print("  [OK] Missing values filled with median")
    else:
        print("  [OK] No missing values found")
    
    return df_features, df_processed


def scale_features(df_features):
    """
    Normalize features using StandardScaler.
    
    Args:
        df_features: DataFrame with numerical features
    
    Returns:
        Scaled features array and fitted scaler
    """
    print("\n" + "=" * 60)
    print("STEP 3: FEATURE SCALING")
    print("=" * 60)
    
    # Initialize StandardScaler
    scaler = StandardScaler()
    
    # Fit and transform the features
    print("[OK] Fitting StandardScaler...")
    scaled_features = scaler.fit_transform(df_features)
    print("[OK] Features normalized successfully")
    
    return scaled_features, scaler


def train_isolation_forest(scaled_features):
    """
    Train Isolation Forest model.
    
    Args:
        scaled_features: Scaled feature array
    
    Returns:
        Trained IsolationForest model
    """
    print("\n" + "=" * 60)
    print("STEP 4: MODEL TRAINING")
    print("=" * 60)
    
    # Initialize IsolationForest
    print("[OK] Initializing IsolationForest model...")
    # Using contamination=0.5 to match actual anomaly rate in dataset (~50%)
    model = IsolationForest(
        n_estimators=200,
        contamination=0.5,
        random_state=42
    )
    
    # Train the model
    print("[OK] Training model on dataset...")
    model.fit(scaled_features)
    print("[OK] Model training completed")
    
    return model


def generate_predictions_and_scores(model, scaled_features):
    """
    Generate predictions and anomaly scores.
    
    Args:
        model: Trained IsolationForest model
        scaled_features: Scaled feature array
    
    Returns:
        predictions: Array of predictions (1 = normal, -1 = anomalous)
        scores: Array of anomaly scores
    """
    print("\n" + "=" * 60)
    print("STEP 5: PREDICTION & SCORING")
    print("=" * 60)
    
    # Generate predictions
    print("[OK] Generating predictions...")
    predictions = model.predict(scaled_features)
    
    # Calculate anomaly scores
    print("[OK] Calculating anomaly scores...")
    scores = model.decision_function(scaled_features)
    
    print(f"  Predictions shape: {predictions.shape}")
    print(f"  Scores shape: {scores.shape}")
    
    return predictions, scores


def calculate_risk_level(score):
    """
    Calculate risk level based on anomaly score.
    
    Args:
        score: Anomaly score from decision_function
    
    Returns:
        Risk level string
    """
    if score < -0.2:
        return "HIGH RISK - BLOCK ACCESS"
    elif score < 0:
        return "MEDIUM RISK - REQUIRE MFA"
    else:
        return "LOW RISK - ALLOW ACCESS"


def save_results(df_original, predictions, scores, output_path):
    """
    Save results to CSV file.
    
    Args:
        df_original: Original DataFrame with all features
        predictions: Array of predictions
        scores: Array of anomaly scores
        output_path: Path to save CSV file
    """
    print("\n" + "=" * 60)
    print("STEP 6: SAVING RESULTS")
    print("=" * 60)
    
    # Create results DataFrame
    df_results = df_original.copy()
    
    # Add predictions and scores
    df_results['anomaly_score'] = scores
    df_results['prediction'] = predictions
    
    # Calculate risk levels
    df_results['risk_level'] = df_results['anomaly_score'].apply(calculate_risk_level)
    
    # Save to CSV
    print(f"[OK] Saving results to {output_path}...")
    df_results.to_csv(output_path, index=False)
    print(f"[OK] Results saved successfully")
    print(f"  Total records: {len(df_results)}")
    
    return df_results


def save_model_artifacts(model, scaler, model_path, scaler_path):
    """
    Save trained model and scaler using joblib.
    
    Args:
        model: Trained IsolationForest model
        scaler: Fitted StandardScaler
        model_path: Path to save model
        scaler_path: Path to save scaler
    """
    print("\n" + "=" * 60)
    print("STEP 7: SAVING MODEL ARTIFACTS")
    print("=" * 60)
    
    # Save model
    print(f"[OK] Saving model to {model_path}...")
    joblib.dump(model, model_path)
    print("[OK] Model saved successfully")
    
    # Save scaler
    print(f"[OK] Saving scaler to {scaler_path}...")
    joblib.dump(scaler, scaler_path)
    print("[OK] Scaler saved successfully")


def print_statistics(df_results):
    """
    Print training statistics.
    
    Args:
        df_results: DataFrame with predictions and risk levels
    """
    print("\n" + "=" * 60)
    print("STEP 8: TRAINING STATISTICS")
    print("=" * 60)
    
    total_records = len(df_results)
    anomalies = (df_results['prediction'] == -1).sum()
    anomaly_percentage = (anomalies / total_records) * 100
    
    print(f"Total records: {total_records}")
    print(f"Number of anomalies detected: {anomalies}")
    print(f"Percentage of anomalies: {anomaly_percentage:.2f}%")
    
    # Risk level distribution
    print("\nRisk Level Distribution:")
    risk_counts = df_results['risk_level'].value_counts()
    for risk_level, count in risk_counts.items():
        percentage = (count / total_records) * 100
        print(f"  {risk_level}: {count} ({percentage:.2f}%)")
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 60)


def main():
    """
    Main function to orchestrate the training pipeline.
    """
    # File paths
    json_path = "user_activity_data.json"
    model_path = "isolation_model.pkl"
    scaler_path = "scaler.pkl"
    results_path = "risk_scored_sessions.csv"
    
    try:
        # Step 1: Load data
        df = load_and_preprocess_data(json_path)
        
        # Step 2: Preprocess features
        df_features, df_original = preprocess_features(df)
        
        # Step 3: Scale features
        scaled_features, scaler = scale_features(df_features)
        
        # Step 4: Train model
        model = train_isolation_forest(scaled_features)
        
        # Step 5: Generate predictions and scores
        predictions, scores = generate_predictions_and_scores(model, scaled_features)
        
        # Step 6: Save results
        df_results = save_results(df_original, predictions, scores, results_path)
        
        # Step 7: Save model artifacts
        save_model_artifacts(model, scaler, model_path, scaler_path)
        
        # Step 8: Print statistics
        print_statistics(df_results)
        
    except Exception as e:
        print(f"\n[ERROR] Error during training: {str(e)}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
