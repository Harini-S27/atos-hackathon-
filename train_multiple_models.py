"""
Multi-Model Training Script for Identity Risk Scoring
Trains multiple ML models and compares their performance with AUC-ROC
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report, roc_auc_score
import joblib
import json
from datetime import datetime

# Try to import LightGBM and XGBoost
try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


def convert_time_to_seconds(time_str):
    """Convert time string in HH:MM:SS format to total seconds."""
    try:
        parts = str(time_str).split(':')
        if len(parts) == 3:
            hours, minutes, seconds = map(int, parts)
            return hours * 3600 + minutes * 60 + seconds
        else:
            return int(time_str) if str(time_str).isdigit() else 0
    except:
        return 0


def load_and_preprocess_data(json_path):
    """Load and preprocess the dataset."""
    print("=" * 90)
    print("LOADING AND PREPROCESSING DATA")
    print("=" * 90)
    
    # Load dataset
    df = pd.read_json(json_path)
    print(f"[OK] Dataset loaded: {len(df)} records")
    
    # Convert sessionDuration
    df['sessionDuration'] = df['sessionDuration'].apply(convert_time_to_seconds)
    
    # Drop userId
    if 'userId' in df.columns:
        df = df.drop(columns=['userId'])
    
    # Select features
    numerical_features = [
        'failedLoginAttempts', 'accessFrequency', 'loginConsistency',
        'deviceConsistency', 'accessLocationConsistency', 'dwellTime',
        'mouseMovements', 'scrollBehavior', 'incidentReports',
        'passwordResets', 'sessionDuration', 'mfaEnabled',
        'failedTransactions', 'accessToSensitiveData'
    ]
    
    # Separate features and target
    X = df[numerical_features].copy()
    y = df['anomalousActivity'].copy()  # 1 = anomaly, 0 = normal
    
    # Handle missing values
    X = X.fillna(X.median())
    
    print(f"[OK] Features: {len(numerical_features)}")
    print(f"[OK] Target distribution: {y.value_counts().to_dict()}")
    
    return X, y, df


def scale_features(X_train, X_test):
    """Scale features using StandardScaler."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler


def train_isolation_forest(X_train, X_test, y_train, y_test):
    """Train Isolation Forest model."""
    print("\n" + "=" * 90)
    print("TRAINING: Isolation Forest")
    print("=" * 90)
    
    # Calculate contamination rate (max 0.5 for Isolation Forest)
    contamination = min(0.5, y_train.sum() / len(y_train))
    
    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42
    )
    
    model.fit(X_train)
    
    # Predictions
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    train_scores = model.decision_function(X_train)
    test_scores = model.decision_function(X_test)
    
    # Map predictions: -1 -> 1 (anomaly), 1 -> 0 (normal)
    train_pred_mapped = np.where(train_pred == -1, 1, 0)
    test_pred_mapped = np.where(test_pred == -1, 1, 0)
    
    # Calculate metrics
    train_acc = accuracy_score(y_train, train_pred_mapped)
    test_acc = accuracy_score(y_test, test_pred_mapped)
    test_precision = precision_score(y_test, test_pred_mapped, zero_division=0)
    test_recall = recall_score(y_test, test_pred_mapped, zero_division=0)
    test_f1 = f1_score(y_test, test_pred_mapped, zero_division=0)
    
    # For AUC-ROC, use decision function scores (normalize to 0-1)
    # Lower scores = more anomalous, so invert for AUC calculation
    test_scores_normalized = 1 / (1 + np.exp(-test_scores))  # Sigmoid normalization
    try:
        test_auc = roc_auc_score(y_test, test_scores_normalized)
    except:
        test_auc = 0.0
    
    cm = confusion_matrix(y_test, test_pred_mapped)
    
    results = {
        'model_name': 'Isolation Forest',
        'model': model,
        'train_accuracy': train_acc,
        'test_accuracy': test_acc,
        'precision': test_precision,
        'recall': test_recall,
        'f1_score': test_f1,
        'auc_roc': test_auc,
        'confusion_matrix': cm.tolist(),
        'test_scores': test_scores.tolist(),
        'test_predictions': test_pred_mapped.tolist()
    }
    
    print(f"[OK] Train Accuracy: {train_acc:.4f}")
    print(f"[OK] Test Accuracy: {test_acc:.4f}")
    print(f"[OK] Precision: {test_precision:.4f}")
    print(f"[OK] Recall: {test_recall:.4f}")
    print(f"[OK] F1-Score: {test_f1:.4f}")
    print(f"[OK] AUC-ROC: {test_auc:.4f}")
    
    return results


def train_random_forest(X_train, X_test, y_train, y_test):
    """Train Random Forest Classifier."""
    print("\n" + "=" * 90)
    print("TRAINING: Random Forest Classifier")
    print("=" * 90)
    
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    train_proba = model.predict_proba(X_train)[:, 1]
    test_proba = model.predict_proba(X_test)[:, 1]
    
    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)
    test_precision = precision_score(y_test, test_pred, zero_division=0)
    test_recall = recall_score(y_test, test_pred, zero_division=0)
    test_f1 = f1_score(y_test, test_pred, zero_division=0)
    test_auc = roc_auc_score(y_test, test_proba)
    
    cm = confusion_matrix(y_test, test_pred)
    
    results = {
        'model_name': 'Random Forest',
        'model': model,
        'train_accuracy': train_acc,
        'test_accuracy': test_acc,
        'precision': test_precision,
        'recall': test_recall,
        'f1_score': test_f1,
        'auc_roc': test_auc,
        'confusion_matrix': cm.tolist(),
        'test_scores': test_proba.tolist(),
        'test_predictions': test_pred.tolist()
    }
    
    print(f"[OK] Train Accuracy: {train_acc:.4f}")
    print(f"[OK] Test Accuracy: {test_acc:.4f}")
    print(f"[OK] Precision: {test_precision:.4f}")
    print(f"[OK] Recall: {test_recall:.4f}")
    print(f"[OK] F1-Score: {test_f1:.4f}")
    print(f"[OK] AUC-ROC: {test_auc:.4f}")
    
    return results


def train_gradient_boosting(X_train, X_test, y_train, y_test):
    """Train Gradient Boosting Classifier."""
    print("\n" + "=" * 90)
    print("TRAINING: Gradient Boosting Classifier")
    print("=" * 90)
    
    model = GradientBoostingClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        random_state=42
    )
    
    model.fit(X_train, y_train)
    
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    train_proba = model.predict_proba(X_train)[:, 1]
    test_proba = model.predict_proba(X_test)[:, 1]
    
    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)
    test_precision = precision_score(y_test, test_pred, zero_division=0)
    test_recall = recall_score(y_test, test_pred, zero_division=0)
    test_f1 = f1_score(y_test, test_pred, zero_division=0)
    test_auc = roc_auc_score(y_test, test_proba)
    
    cm = confusion_matrix(y_test, test_pred)
    
    results = {
        'model_name': 'Gradient Boosting',
        'model': model,
        'train_accuracy': train_acc,
        'test_accuracy': test_acc,
        'precision': test_precision,
        'recall': test_recall,
        'f1_score': test_f1,
        'auc_roc': test_auc,
        'confusion_matrix': cm.tolist(),
        'test_scores': test_proba.tolist(),
        'test_predictions': test_pred.tolist()
    }
    
    print(f"[OK] Train Accuracy: {train_acc:.4f}")
    print(f"[OK] Test Accuracy: {test_acc:.4f}")
    print(f"[OK] Precision: {test_precision:.4f}")
    print(f"[OK] Recall: {test_recall:.4f}")
    print(f"[OK] F1-Score: {test_f1:.4f}")
    print(f"[OK] AUC-ROC: {test_auc:.4f}")
    
    return results


def train_svm(X_train, X_test, y_train, y_test):
    """Train Support Vector Machine."""
    print("\n" + "=" * 90)
    print("TRAINING: Support Vector Machine (SVM)")
    print("=" * 90)
    
    model = SVC(
        kernel='rbf',
        probability=True,
        random_state=42
    )
    
    model.fit(X_train, y_train)
    
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    train_proba = model.predict_proba(X_train)[:, 1]
    test_proba = model.predict_proba(X_test)[:, 1]
    
    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)
    test_precision = precision_score(y_test, test_pred, zero_division=0)
    test_recall = recall_score(y_test, test_pred, zero_division=0)
    test_f1 = f1_score(y_test, test_pred, zero_division=0)
    test_auc = roc_auc_score(y_test, test_proba)
    
    cm = confusion_matrix(y_test, test_pred)
    
    results = {
        'model_name': 'SVM',
        'model': model,
        'train_accuracy': train_acc,
        'test_accuracy': test_acc,
        'precision': test_precision,
        'recall': test_recall,
        'f1_score': test_f1,
        'auc_roc': test_auc,
        'confusion_matrix': cm.tolist(),
        'test_scores': test_proba.tolist(),
        'test_predictions': test_pred.tolist()
    }
    
    print(f"[OK] Train Accuracy: {train_acc:.4f}")
    print(f"[OK] Test Accuracy: {test_acc:.4f}")
    print(f"[OK] Precision: {test_precision:.4f}")
    print(f"[OK] Recall: {test_recall:.4f}")
    print(f"[OK] F1-Score: {test_f1:.4f}")
    print(f"[OK] AUC-ROC: {test_auc:.4f}")
    
    return results


def train_logistic_regression(X_train, X_test, y_train, y_test):
    """Train Logistic Regression."""
    print("\n" + "=" * 90)
    print("TRAINING: Logistic Regression")
    print("=" * 90)
    
    model = LogisticRegression(
        max_iter=1000,
        random_state=42
    )
    
    model.fit(X_train, y_train)
    
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    train_proba = model.predict_proba(X_train)[:, 1]
    test_proba = model.predict_proba(X_test)[:, 1]
    
    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)
    test_precision = precision_score(y_test, test_pred, zero_division=0)
    test_recall = recall_score(y_test, test_pred, zero_division=0)
    test_f1 = f1_score(y_test, test_pred, zero_division=0)
    test_auc = roc_auc_score(y_test, test_proba)
    
    cm = confusion_matrix(y_test, test_pred)
    
    results = {
        'model_name': 'Logistic Regression',
        'model': model,
        'train_accuracy': train_acc,
        'test_accuracy': test_acc,
        'precision': test_precision,
        'recall': test_recall,
        'f1_score': test_f1,
        'auc_roc': test_auc,
        'confusion_matrix': cm.tolist(),
        'test_scores': test_proba.tolist(),
        'test_predictions': test_pred.tolist()
    }
    
    print(f"[OK] Train Accuracy: {train_acc:.4f}")
    print(f"[OK] Test Accuracy: {test_acc:.4f}")
    print(f"[OK] Precision: {test_precision:.4f}")
    print(f"[OK] Recall: {test_recall:.4f}")
    print(f"[OK] F1-Score: {test_f1:.4f}")
    print(f"[OK] AUC-ROC: {test_auc:.4f}")
    
    return results


def train_lightgbm(X_train, X_test, y_train, y_test):
    """Train LightGBM Classifier."""
    print("\n" + "=" * 90)
    print("TRAINING: LightGBM Classifier")
    print("=" * 90)
    
    model = lgb.LGBMClassifier(
        n_estimators=200,
        max_depth=10,
        learning_rate=0.1,
        random_state=42,
        verbose=-1
    )
    
    model.fit(X_train, y_train)
    
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    train_proba = model.predict_proba(X_train)[:, 1]
    test_proba = model.predict_proba(X_test)[:, 1]
    
    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)
    test_precision = precision_score(y_test, test_pred, zero_division=0)
    test_recall = recall_score(y_test, test_pred, zero_division=0)
    test_f1 = f1_score(y_test, test_pred, zero_division=0)
    test_auc = roc_auc_score(y_test, test_proba)
    
    cm = confusion_matrix(y_test, test_pred)
    
    results = {
        'model_name': 'LightGBM',
        'model': model,
        'train_accuracy': train_acc,
        'test_accuracy': test_acc,
        'precision': test_precision,
        'recall': test_recall,
        'f1_score': test_f1,
        'auc_roc': test_auc,
        'confusion_matrix': cm.tolist(),
        'test_scores': test_proba.tolist(),
        'test_predictions': test_pred.tolist()
    }
    
    print(f"[OK] Train Accuracy: {train_acc:.4f}")
    print(f"[OK] Test Accuracy: {test_acc:.4f}")
    print(f"[OK] Precision: {test_precision:.4f}")
    print(f"[OK] Recall: {test_recall:.4f}")
    print(f"[OK] F1-Score: {test_f1:.4f}")
    print(f"[OK] AUC-ROC: {test_auc:.4f}")
    
    return results


def train_xgboost(X_train, X_test, y_train, y_test):
    """Train XGBoost Classifier."""
    print("\n" + "=" * 90)
    print("TRAINING: XGBoost Classifier")
    print("=" * 90)
    
    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        eval_metric='logloss'
    )
    
    model.fit(X_train, y_train)
    
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    train_proba = model.predict_proba(X_train)[:, 1]
    test_proba = model.predict_proba(X_test)[:, 1]
    
    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)
    test_precision = precision_score(y_test, test_pred, zero_division=0)
    test_recall = recall_score(y_test, test_pred, zero_division=0)
    test_f1 = f1_score(y_test, test_pred, zero_division=0)
    test_auc = roc_auc_score(y_test, test_proba)
    
    cm = confusion_matrix(y_test, test_pred)
    
    results = {
        'model_name': 'XGBoost',
        'model': model,
        'train_accuracy': train_acc,
        'test_accuracy': test_acc,
        'precision': test_precision,
        'recall': test_recall,
        'f1_score': test_f1,
        'auc_roc': test_auc,
        'confusion_matrix': cm.tolist(),
        'test_scores': test_proba.tolist(),
        'test_predictions': test_pred.tolist()
    }
    
    print(f"[OK] Train Accuracy: {train_acc:.4f}")
    print(f"[OK] Test Accuracy: {test_acc:.4f}")
    print(f"[OK] Precision: {test_precision:.4f}")
    print(f"[OK] Recall: {test_recall:.4f}")
    print(f"[OK] F1-Score: {test_f1:.4f}")
    print(f"[OK] AUC-ROC: {test_auc:.4f}")
    
    return results


def compare_models(all_results):
    """Compare all models and generate summary in table format."""
    print("\n" + "=" * 90)
    print("MODEL COMPARISON SUMMARY")
    print("=" * 90)
    
    # Create comparison DataFrame
    comparison_data = []
    for result in all_results:
        comparison_data.append({
            'Model': result['model_name'],
            'Accuracy': result['test_accuracy'],
            'Precision': result['precision'],
            'Recall': result['recall'],
            'F1 Score': result['f1_score'],
            'AUC-ROC': result['auc_roc']
        })
    
    df_comparison = pd.DataFrame(comparison_data)
    
    # Format the table like the image
    print("\n")
    # Header
    header = f"{'Model':<25} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1 Score':<12} {'AUC-ROC':<12}"
    print(header)
    print("=" * 90)
    
    # Data rows
    for _, row in df_comparison.iterrows():
        print(f"{row['Model']:<25} {row['Accuracy']:<12.4f} {row['Precision']:<12.4f} {row['Recall']:<12.4f} {row['F1 Score']:<12.4f} {row['AUC-ROC']:<12.4f}")
    
    print("=" * 90)
    
    # Find best model (by F1-Score)
    best_model_idx = max(range(len(all_results)), key=lambda i: all_results[i]['f1_score'])
    best_model = all_results[best_model_idx]
    
    print("\n" + "=" * 90)
    print("BEST MODEL")
    print("=" * 90)
    print(f"Model: {best_model['model_name']}")
    print(f"Accuracy: {best_model['test_accuracy']:.4f}")
    print(f"Precision: {best_model['precision']:.4f}")
    print(f"Recall: {best_model['recall']:.4f}")
    print(f"F1-Score: {best_model['f1_score']:.4f}")
    print(f"AUC-ROC: {best_model['auc_roc']:.4f}")
    
    return best_model, df_comparison


def save_models_and_results(all_results, best_model, scaler, df_comparison):
    """Save all models and comparison results."""
    print("\n" + "=" * 90)
    print("SAVING MODELS AND RESULTS")
    print("=" * 90)
    
    # Save best model
    best_model_name = best_model['model_name'].lower().replace(' ', '_')
    joblib.dump(best_model['model'], f"{best_model_name}_model.pkl")
    print(f"[OK] Saved best model: {best_model_name}_model.pkl")
    
    # Save all models
    for result in all_results:
        model_name = result['model_name'].lower().replace(' ', '_')
        joblib.dump(result['model'], f"{model_name}_model.pkl")
        print(f"[OK] Saved model: {model_name}_model.pkl")
    
    # Save scaler
    joblib.dump(scaler, "scaler.pkl")
    print(f"[OK] Saved scaler: scaler.pkl")
    
    # Save comparison summary with AUC-ROC
    df_comparison.to_csv("model_comparison_summary.csv", index=False)
    print(f"[OK] Saved comparison: model_comparison_summary.csv")
    
    # Save detailed results as JSON
    results_summary = []
    for result in all_results:
        results_summary.append({
            'model_name': result['model_name'],
            'test_accuracy': float(result['test_accuracy']),
            'precision': float(result['precision']),
            'recall': float(result['recall']),
            'f1_score': float(result['f1_score']),
            'auc_roc': float(result['auc_roc']),
            'confusion_matrix': result['confusion_matrix']
        })
    
    with open("model_results.json", "w") as f:
        json.dump({
            'best_model': best_model['model_name'],
            'models': results_summary,
            'timestamp': datetime.now().isoformat()
        }, f, indent=2)
    
    print(f"[OK] Saved detailed results: model_results.json")


def main():
    """Main training pipeline."""
    json_path = "user_activity_data.json"
    
    try:
        # Load and preprocess
        X, y, df = load_and_preprocess_data(json_path)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
        
        # Train all models
        all_results = []
        
        # Isolation Forest (uses unscaled data)
        iso_result = train_isolation_forest(X_train.values, X_test.values, y_train, y_test)
        all_results.append(iso_result)
        
        # Other models (use scaled data)
        rf_result = train_random_forest(X_train_scaled, X_test_scaled, y_train, y_test)
        all_results.append(rf_result)
        
        gb_result = train_gradient_boosting(X_train_scaled, X_test_scaled, y_train, y_test)
        all_results.append(gb_result)
        
        svm_result = train_svm(X_train_scaled, X_test_scaled, y_train, y_test)
        all_results.append(svm_result)
        
        lr_result = train_logistic_regression(X_train_scaled, X_test_scaled, y_train, y_test)
        all_results.append(lr_result)
        
        # LightGBM and XGBoost (if available)
        if LIGHTGBM_AVAILABLE:
            lgb_result = train_lightgbm(X_train_scaled, X_test_scaled, y_train, y_test)
            all_results.append(lgb_result)
        else:
            print("\n[WARNING] LightGBM not available. Install with: pip install lightgbm")
        
        if XGBOOST_AVAILABLE:
            xgb_result = train_xgboost(X_train_scaled, X_test_scaled, y_train, y_test)
            all_results.append(xgb_result)
        else:
            print("\n[WARNING] XGBoost not available. Install with: pip install xgboost")
        
        # Compare models
        best_model, df_comparison = compare_models(all_results)
        
        # Save everything
        save_models_and_results(all_results, best_model, scaler, df_comparison)
        
        print("\n" + "=" * 90)
        print("TRAINING COMPLETED SUCCESSFULLY!")
        print("=" * 90)
        
    except Exception as e:
        print(f"\n[ERROR] Error during training: {str(e)}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
