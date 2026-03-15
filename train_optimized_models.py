"""
Optimized Multi-Model Training Script with Hyperparameter Tuning
Trains models with careful hyperparameter optimization for better accuracy
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
import joblib
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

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
    """Load and preprocess the dataset with feature engineering."""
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
    
    # Feature engineering
    print("[OK] Applying feature engineering...")
    X['risk_score'] = (
        X['failedLoginAttempts'] * 0.3 +
        X['incidentReports'] * 0.25 +
        X['failedTransactions'] * 0.2 +
        (1 - X['deviceConsistency']) * 0.15 +
        (1 - X['accessLocationConsistency']) * 0.1
    )
    
    X['behavioral_consistency'] = (
        X['loginConsistency'] * 0.4 +
        X['deviceConsistency'] * 0.3 +
        X['accessLocationConsistency'] * 0.3
    ) / 3
    
    X['interaction_intensity'] = (
        X['mouseMovements'] + X['scrollBehavior'] + X['dwellTime']
    ) / 3
    
    # Handle missing values
    X = X.fillna(X.median())
    
    print(f"[OK] Features: {len(X.columns)} (including engineered features)")
    print(f"[OK] Target distribution: {y.value_counts().to_dict()}")
    
    return X, y, df


def scale_features(X_train, X_test):
    """Scale features using StandardScaler."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler


def train_optimized_random_forest(X_train, X_test, y_train, y_test):
    """Train Random Forest with hyperparameter tuning."""
    print("\n" + "=" * 90)
    print("TRAINING: Random Forest (Optimized)")
    print("=" * 90)
    
    # Hyperparameter grid
    param_grid = {
        'n_estimators': [200, 300, 500],
        'max_depth': [10, 15, 20, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    
    base_model = RandomForestClassifier(random_state=42, n_jobs=-1)
    
    print("[OK] Performing grid search (this may take a while)...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid_search = GridSearchCV(
        base_model, param_grid, 
        cv=cv, 
        scoring='f1',
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    model = grid_search.best_estimator_
    
    print(f"[OK] Best parameters: {grid_search.best_params_}")
    
    # Predictions
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    test_proba = model.predict_proba(X_test)[:, 1]
    
    # Metrics
    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)
    test_precision = precision_score(y_test, test_pred, zero_division=0)
    test_recall = recall_score(y_test, test_pred, zero_division=0)
    test_f1 = f1_score(y_test, test_pred, zero_division=0)
    test_auc = roc_auc_score(y_test, test_proba)
    
    # Cross-validation score
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
    
    cm = confusion_matrix(y_test, test_pred)
    
    results = {
        'model_name': 'Random Forest (Optimized)',
        'model': model,
        'train_accuracy': train_acc,
        'test_accuracy': test_acc,
        'precision': test_precision,
        'recall': test_recall,
        'f1_score': test_f1,
        'auc_roc': test_auc,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'confusion_matrix': cm.tolist(),
        'best_params': grid_search.best_params_
    }
    
    print(f"[OK] Train Accuracy: {train_acc:.4f}")
    print(f"[OK] Test Accuracy: {test_acc:.4f}")
    print(f"[OK] CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
    print(f"[OK] Precision: {test_precision:.4f}")
    print(f"[OK] Recall: {test_recall:.4f}")
    print(f"[OK] F1-Score: {test_f1:.4f}")
    print(f"[OK] AUC-ROC: {test_auc:.4f}")
    
    return results


def train_optimized_gradient_boosting(X_train, X_test, y_train, y_test):
    """Train Gradient Boosting with hyperparameter tuning."""
    print("\n" + "=" * 90)
    print("TRAINING: Gradient Boosting (Optimized)")
    print("=" * 90)
    
    # Hyperparameter grid
    param_grid = {
        'n_estimators': [200, 300, 500],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.05, 0.1],
        'min_samples_split': [2, 5]
    }
    
    base_model = GradientBoostingClassifier(random_state=42)
    
    print("[OK] Performing grid search (this may take a while)...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid_search = GridSearchCV(
        base_model, param_grid,
        cv=cv,
        scoring='f1',
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    model = grid_search.best_estimator_
    
    print(f"[OK] Best parameters: {grid_search.best_params_}")
    
    # Predictions
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    test_proba = model.predict_proba(X_test)[:, 1]
    
    # Metrics
    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)
    test_precision = precision_score(y_test, test_pred, zero_division=0)
    test_recall = recall_score(y_test, test_pred, zero_division=0)
    test_f1 = f1_score(y_test, test_pred, zero_division=0)
    test_auc = roc_auc_score(y_test, test_proba)
    
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
    
    cm = confusion_matrix(y_test, test_pred)
    
    results = {
        'model_name': 'Gradient Boosting (Optimized)',
        'model': model,
        'train_accuracy': train_acc,
        'test_accuracy': test_acc,
        'precision': test_precision,
        'recall': test_recall,
        'f1_score': test_f1,
        'auc_roc': test_auc,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'confusion_matrix': cm.tolist(),
        'best_params': grid_search.best_params_
    }
    
    print(f"[OK] Train Accuracy: {train_acc:.4f}")
    print(f"[OK] Test Accuracy: {test_acc:.4f}")
    print(f"[OK] CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
    print(f"[OK] Precision: {test_precision:.4f}")
    print(f"[OK] Recall: {test_recall:.4f}")
    print(f"[OK] F1-Score: {test_f1:.4f}")
    print(f"[OK] AUC-ROC: {test_auc:.4f}")
    
    return results


def train_optimized_lightgbm(X_train, X_test, y_train, y_test):
    """Train LightGBM with hyperparameter tuning."""
    if not LIGHTGBM_AVAILABLE:
        return None
    
    print("\n" + "=" * 90)
    print("TRAINING: LightGBM (Optimized)")
    print("=" * 90)
    
    # Hyperparameter grid
    param_grid = {
        'n_estimators': [200, 300, 500],
        'max_depth': [5, 10, 15],
        'learning_rate': [0.01, 0.05, 0.1],
        'num_leaves': [31, 50, 100],
        'min_child_samples': [20, 30, 50]
    }
    
    base_model = lgb.LGBMClassifier(random_state=42, verbose=-1)
    
    print("[OK] Performing grid search (this may take a while)...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid_search = GridSearchCV(
        base_model, param_grid,
        cv=cv,
        scoring='f1',
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    model = grid_search.best_estimator_
    
    print(f"[OK] Best parameters: {grid_search.best_params_}")
    
    # Predictions
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    test_proba = model.predict_proba(X_test)[:, 1]
    
    # Metrics
    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)
    test_precision = precision_score(y_test, test_pred, zero_division=0)
    test_recall = recall_score(y_test, test_pred, zero_division=0)
    test_f1 = f1_score(y_test, test_pred, zero_division=0)
    test_auc = roc_auc_score(y_test, test_proba)
    
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
    
    cm = confusion_matrix(y_test, test_pred)
    
    results = {
        'model_name': 'LightGBM (Optimized)',
        'model': model,
        'train_accuracy': train_acc,
        'test_accuracy': test_acc,
        'precision': test_precision,
        'recall': test_recall,
        'f1_score': test_f1,
        'auc_roc': test_auc,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'confusion_matrix': cm.tolist(),
        'best_params': grid_search.best_params_
    }
    
    print(f"[OK] Train Accuracy: {train_acc:.4f}")
    print(f"[OK] Test Accuracy: {test_acc:.4f}")
    print(f"[OK] CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
    print(f"[OK] Precision: {test_precision:.4f}")
    print(f"[OK] Recall: {test_recall:.4f}")
    print(f"[OK] F1-Score: {test_f1:.4f}")
    print(f"[OK] AUC-ROC: {test_auc:.4f}")
    
    return results


def train_optimized_xgboost(X_train, X_test, y_train, y_test):
    """Train XGBoost with hyperparameter tuning."""
    if not XGBOOST_AVAILABLE:
        return None
    
    print("\n" + "=" * 90)
    print("TRAINING: XGBoost (Optimized)")
    print("=" * 90)
    
    # Hyperparameter grid
    param_grid = {
        'n_estimators': [200, 300, 500],
        'max_depth': [4, 6, 8],
        'learning_rate': [0.01, 0.05, 0.1],
        'subsample': [0.8, 0.9, 1.0],
        'colsample_bytree': [0.8, 0.9, 1.0]
    }
    
    base_model = xgb.XGBClassifier(random_state=42, eval_metric='logloss')
    
    print("[OK] Performing grid search (this may take a while)...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid_search = GridSearchCV(
        base_model, param_grid,
        cv=cv,
        scoring='f1',
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    model = grid_search.best_estimator_
    
    print(f"[OK] Best parameters: {grid_search.best_params_}")
    
    # Predictions
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    test_proba = model.predict_proba(X_test)[:, 1]
    
    # Metrics
    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)
    test_precision = precision_score(y_test, test_pred, zero_division=0)
    test_recall = recall_score(y_test, test_pred, zero_division=0)
    test_f1 = f1_score(y_test, test_pred, zero_division=0)
    test_auc = roc_auc_score(y_test, test_proba)
    
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
    
    cm = confusion_matrix(y_test, test_pred)
    
    results = {
        'model_name': 'XGBoost (Optimized)',
        'model': model,
        'train_accuracy': train_acc,
        'test_accuracy': test_acc,
        'precision': test_precision,
        'recall': test_recall,
        'f1_score': test_f1,
        'auc_roc': test_auc,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'confusion_matrix': cm.tolist(),
        'best_params': grid_search.best_params_
    }
    
    print(f"[OK] Train Accuracy: {train_acc:.4f}")
    print(f"[OK] Test Accuracy: {test_acc:.4f}")
    print(f"[OK] CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
    print(f"[OK] Precision: {test_precision:.4f}")
    print(f"[OK] Recall: {test_recall:.4f}")
    print(f"[OK] F1-Score: {test_f1:.4f}")
    print(f"[OK] AUC-ROC: {test_auc:.4f}")
    
    return results


def train_optimized_svm(X_train, X_test, y_train, y_test):
    """Train SVM with hyperparameter tuning."""
    print("\n" + "=" * 90)
    print("TRAINING: SVM (Optimized)")
    print("=" * 90)
    
    # Smaller grid for SVM (it's slower)
    param_grid = {
        'C': [0.1, 1, 10, 100],
        'gamma': ['scale', 'auto', 0.001, 0.01],
        'kernel': ['rbf', 'poly']
    }
    
    base_model = SVC(probability=True, random_state=42)
    
    print("[OK] Performing grid search (this may take a while)...")
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)  # Fewer folds for speed
    grid_search = GridSearchCV(
        base_model, param_grid,
        cv=cv,
        scoring='f1',
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    model = grid_search.best_estimator_
    
    print(f"[OK] Best parameters: {grid_search.best_params_}")
    
    # Predictions
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    test_proba = model.predict_proba(X_test)[:, 1]
    
    # Metrics
    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)
    test_precision = precision_score(y_test, test_pred, zero_division=0)
    test_recall = recall_score(y_test, test_pred, zero_division=0)
    test_f1 = f1_score(y_test, test_pred, zero_division=0)
    test_auc = roc_auc_score(y_test, test_proba)
    
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
    
    cm = confusion_matrix(y_test, test_pred)
    
    results = {
        'model_name': 'SVM (Optimized)',
        'model': model,
        'train_accuracy': train_acc,
        'test_accuracy': test_acc,
        'precision': test_precision,
        'recall': test_recall,
        'f1_score': test_f1,
        'auc_roc': test_auc,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'confusion_matrix': cm.tolist(),
        'best_params': grid_search.best_params_
    }
    
    print(f"[OK] Train Accuracy: {train_acc:.4f}")
    print(f"[OK] Test Accuracy: {test_acc:.4f}")
    print(f"[OK] CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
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
        if result is not None:
            comparison_data.append({
                'Model': result['model_name'],
                'Accuracy': result['test_accuracy'],
                'Precision': result['precision'],
                'Recall': result['recall'],
                'F1 Score': result['f1_score'],
                'AUC-ROC': result['auc_roc'],
                'CV Accuracy': result.get('cv_mean', 0)
            })
    
    df_comparison = pd.DataFrame(comparison_data)
    
    # Format the table
    print("\n")
    header = f"{'Model':<30} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1 Score':<12} {'AUC-ROC':<12} {'CV Accuracy':<12}"
    print(header)
    print("=" * 90)
    
    for _, row in df_comparison.iterrows():
        print(f"{row['Model']:<30} {row['Accuracy']:<12.4f} {row['Precision']:<12.4f} {row['Recall']:<12.4f} {row['F1 Score']:<12.4f} {row['AUC-ROC']:<12.4f} {row['CV Accuracy']:<12.4f}")
    
    print("=" * 90)
    
    # Find best model (by weighted score: 60% accuracy + 40% F1-Score)
    valid_results = [r for r in all_results if r is not None]
    best_model_idx = max(range(len(valid_results)), 
                        key=lambda i: 0.6 * valid_results[i]['test_accuracy'] + 0.4 * valid_results[i]['f1_score'])
    best_model = valid_results[best_model_idx]
    
    print("\n" + "=" * 90)
    print("BEST MODEL")
    print("=" * 90)
    print(f"Model: {best_model['model_name']}")
    print(f"Accuracy: {best_model['test_accuracy']:.4f}")
    print(f"Precision: {best_model['precision']:.4f}")
    print(f"Recall: {best_model['recall']:.4f}")
    print(f"F1-Score: {best_model['f1_score']:.4f}")
    print(f"AUC-ROC: {best_model['auc_roc']:.4f}")
    if 'cv_mean' in best_model:
        print(f"CV Accuracy: {best_model['cv_mean']:.4f} (+/- {best_model['cv_std']*2:.4f})")
    
    return best_model, df_comparison


def save_models_and_results(all_results, best_model, scaler, df_comparison):
    """Save all models and comparison results."""
    print("\n" + "=" * 90)
    print("SAVING MODELS AND RESULTS")
    print("=" * 90)
    
    # Save best model
    best_model_name = best_model['model_name'].lower().replace(' ', '_').replace('(', '').replace(')', '')
    joblib.dump(best_model['model'], f"{best_model_name}_model.pkl")
    print(f"[OK] Saved best model: {best_model_name}_model.pkl")
    
    # Save all models
    for result in all_results:
        if result is not None:
            model_name = result['model_name'].lower().replace(' ', '_').replace('(', '').replace(')', '')
            joblib.dump(result['model'], f"{model_name}_model.pkl")
            print(f"[OK] Saved model: {model_name}_model.pkl")
    
    # Save scaler
    joblib.dump(scaler, "scaler.pkl")
    print(f"[OK] Saved scaler: scaler.pkl")
    
    # Save comparison summary
    df_comparison.to_csv("model_comparison_summary_optimized.csv", index=False)
    print(f"[OK] Saved comparison: model_comparison_summary_optimized.csv")
    
    # Save detailed results as JSON
    results_summary = []
    for result in all_results:
        if result is not None:
            results_summary.append({
                'model_name': result['model_name'],
                'test_accuracy': float(result['test_accuracy']),
                'precision': float(result['precision']),
                'recall': float(result['recall']),
                'f1_score': float(result['f1_score']),
                'auc_roc': float(result['auc_roc']),
                'cv_mean': float(result.get('cv_mean', 0)),
                'cv_std': float(result.get('cv_std', 0)),
                'confusion_matrix': result['confusion_matrix'],
                'best_params': result.get('best_params', {})
            })
    
    with open("model_results_optimized.json", "w") as f:
        json.dump({
            'best_model': best_model['model_name'],
            'models': results_summary,
            'timestamp': datetime.now().isoformat()
        }, f, indent=2)
    
    print(f"[OK] Saved detailed results: model_results_optimized.json")


def main():
    """Main training pipeline with optimized models."""
    json_path = "user_activity_data.json"
    
    print("\n" + "=" * 90)
    print("OPTIMIZED MODEL TRAINING WITH HYPERPARAMETER TUNING")
    print("This will take longer but should improve accuracy significantly")
    print("=" * 90)
    
    try:
        # Load and preprocess
        X, y, df = load_and_preprocess_data(json_path)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
        
        # Train optimized models
        all_results = []
        
        # Random Forest
        rf_result = train_optimized_random_forest(X_train_scaled, X_test_scaled, y_train, y_test)
        all_results.append(rf_result)
        
        # Gradient Boosting
        gb_result = train_optimized_gradient_boosting(X_train_scaled, X_test_scaled, y_train, y_test)
        all_results.append(gb_result)
        
        # LightGBM
        if LIGHTGBM_AVAILABLE:
            lgb_result = train_optimized_lightgbm(X_train_scaled, X_test_scaled, y_train, y_test)
            all_results.append(lgb_result)
        else:
            print("\n[WARNING] LightGBM not available")
        
        # XGBoost
        if XGBOOST_AVAILABLE:
            xgb_result = train_optimized_xgboost(X_train_scaled, X_test_scaled, y_train, y_test)
            all_results.append(xgb_result)
        else:
            print("\n[WARNING] XGBoost not available")
        
        # SVM (optional, can be slow)
        svm_result = train_optimized_svm(X_train_scaled, X_test_scaled, y_train, y_test)
        all_results.append(svm_result)
        
        # Compare models
        best_model, df_comparison = compare_models(all_results)
        
        # Save everything
        save_models_and_results(all_results, best_model, scaler, df_comparison)
        
        print("\n" + "=" * 90)
        print("OPTIMIZED TRAINING COMPLETED SUCCESSFULLY!")
        print("=" * 90)
        
    except Exception as e:
        print(f"\n[ERROR] Error during training: {str(e)}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
