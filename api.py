"""
AI-Driven Identity Risk Scoring Engine - FastAPI Real-Time Risk Scoring Service
Frontend-ready API with visualization support
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import joblib
import numpy as np
import pandas as pd
import json
import os
from typing import List, Optional
from datetime import datetime


# Initialize FastAPI application
app = FastAPI(
    title="Identity Risk Scoring API",
    description="Real-time risk scoring for user access requests with frontend visualization support",
    version="2.0.0"
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Model and scaler paths
MODEL_RESULTS_PATH = "model_results.json"
SCALER_PATH = "scaler.pkl"

model = None
scaler = None
model_name = None
model_info = None


@app.on_event("startup")
async def load_model():
    """Load the best trained model and scaler when the API starts."""
    global model, scaler, model_name, model_info
    
    try:
        # Load model results to find best model
        if os.path.exists(MODEL_RESULTS_PATH):
            with open(MODEL_RESULTS_PATH, 'r') as f:
                results = json.load(f)
                model_name = results['best_model'].lower().replace(' ', '_')
                model_info = results
        else:
            # Fallback to isolation forest
            model_name = "isolation_forest"
        
        # Try to load best model, fallback to isolation_forest
        model_paths = [
            f"{model_name}_model.pkl",
            "isolation_forest_model.pkl",
            "isolation_model.pkl"
        ]
        
        model_loaded = False
        for path in model_paths:
            if os.path.exists(path):
                print(f"Loading model from {path}...")
                model = joblib.load(path)
                model_loaded = True
                print(f"[OK] Model loaded: {path}")
                break
        
        if not model_loaded:
            raise FileNotFoundError("No model file found")
        
        # Load scaler
        if os.path.exists(SCALER_PATH):
            scaler = joblib.load(SCALER_PATH)
            print("[OK] Scaler loaded successfully")
        else:
            raise FileNotFoundError(f"Scaler file not found: {SCALER_PATH}")
        
        print("API ready to serve requests!")
        
    except Exception as e:
        print(f"[ERROR] Error loading model/scaler: {str(e)}")
        raise


def convert_time_to_seconds(time_str):
    """Convert time string in HH:MM:SS format to total seconds."""
    if isinstance(time_str, (int, float)):
        return int(time_str)
    
    try:
        parts = str(time_str).split(':')
        if len(parts) == 3:
            hours, minutes, seconds = map(int, parts)
            return hours * 3600 + minutes * 60 + seconds
        else:
            return int(time_str) if str(time_str).isdigit() else 0
    except:
        return 0


def calculate_risk_level(score, is_isolation_forest=True):
    """
    Calculate risk level based on anomaly score.
    
    For Isolation Forest: lower scores = more anomalous
    For other models: higher probability = more anomalous
    """
    if is_isolation_forest:
        # Isolation Forest: negative scores indicate anomalies
        if score < -0.2:
            return "HIGH_RISK"
        elif score < 0:
            return "MEDIUM_RISK"
        else:
            return "LOW_RISK"
    else:
        # Other models: probability of anomaly (0-1)
        if score > 0.7:
            return "HIGH_RISK"
        elif score > 0.4:
            return "MEDIUM_RISK"
        else:
            return "LOW_RISK"


def get_risk_details(risk_level):
    """Get detailed risk information for frontend display."""
    risk_map = {
        "HIGH_RISK": {
            "level": "HIGH_RISK",
            "label": "High Risk - Block Access",
            "color": "#dc3545",
            "action": "BLOCK_ACCESS",
            "severity": 3,
            "icon": "danger"
        },
        "MEDIUM_RISK": {
            "level": "MEDIUM_RISK",
            "label": "Medium Risk - Require MFA",
            "color": "#ffc107",
            "action": "REQUIRE_MFA",
            "severity": 2,
            "icon": "warning"
        },
        "LOW_RISK": {
            "level": "LOW_RISK",
            "label": "Low Risk - Allow Access",
            "color": "#28a745",
            "action": "ALLOW_ACCESS",
            "severity": 1,
            "icon": "success"
        }
    }
    return risk_map.get(risk_level, risk_map["LOW_RISK"])


# Pydantic request model
class AccessRequest(BaseModel):
    """Request model for user access request with behavioral features."""
    failedLoginAttempts: int = Field(..., description="Number of failed login attempts")
    accessFrequency: int = Field(..., description="Access frequency metric")
    loginConsistency: int = Field(..., description="Login consistency score")
    deviceConsistency: int = Field(..., description="Device consistency score")
    accessLocationConsistency: int = Field(..., description="Access location consistency score")
    dwellTime: float = Field(..., description="Dwell time in seconds")
    mouseMovements: float = Field(..., description="Mouse movement metric")
    scrollBehavior: float = Field(..., description="Scroll behavior metric")
    incidentReports: int = Field(..., description="Number of incident reports")
    passwordResets: int = Field(..., description="Number of password resets")
    sessionDuration: str = Field(..., description="Session duration in HH:MM:SS format or seconds")
    mfaEnabled: int = Field(..., description="MFA enabled (1) or not (0)")
    failedTransactions: int = Field(..., description="Number of failed transactions")
    accessToSensitiveData: int = Field(..., description="Access to sensitive data (1) or not (0)")


# Enhanced response model for frontend
class RiskScoreResponse(BaseModel):
    """Enhanced response model with visualization-ready data."""
    # Core prediction data
    anomaly_score: float = Field(..., description="Anomaly score or probability")
    prediction: int = Field(..., description="Prediction: 1 (anomaly) or 0 (normal)")
    risk_level: str = Field(..., description="Risk level: HIGH_RISK, MEDIUM_RISK, or LOW_RISK")
    
    # Frontend visualization data
    risk_details: dict = Field(..., description="Detailed risk information for UI")
    confidence: float = Field(..., description="Confidence score (0-100)")
    timestamp: str = Field(..., description="Timestamp of prediction")
    
    # Feature contributions (for explainability)
    feature_contributions: Optional[dict] = Field(None, description="Feature importance scores")


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Identity Risk Scoring API",
        "version": "2.0.0",
        "status": "operational",
        "model": model_name if model_name else "unknown",
        "endpoints": {
            "health": "/health",
            "score": "/score",
            "dashboard": "/dashboard/stats",
            "models": "/models/comparison",
            "docs": "/docs"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    if model is None or scaler is None:
        raise HTTPException(status_code=503, detail="Model or scaler not loaded")
    
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "scaler_loaded": scaler is not None,
        "model_name": model_name if model_name else "unknown",
        "timestamp": datetime.now().isoformat()
    }


@app.get("/models/comparison")
async def get_model_comparison():
    """Get model comparison data for frontend visualization."""
    if not os.path.exists(MODEL_RESULTS_PATH):
        raise HTTPException(status_code=404, detail="Model comparison data not found")
    
    try:
        with open(MODEL_RESULTS_PATH, 'r') as f:
            results = json.load(f)
        
        # Format for frontend charts
        models_data = []
        for model_data in results['models']:
            models_data.append({
                "name": model_data['model_name'],
                "accuracy": round(model_data['test_accuracy'] * 100, 2),
                "precision": round(model_data['precision'] * 100, 2),
                "recall": round(model_data['recall'] * 100, 2),
                "f1_score": round(model_data['f1_score'] * 100, 2),
                "confusion_matrix": model_data['confusion_matrix']
            })
        
        return {
            "best_model": results['best_model'],
            "models": models_data,
            "chart_data": {
                "labels": [m['name'] for m in models_data],
                "accuracy": [m['accuracy'] for m in models_data],
                "precision": [m['precision'] for m in models_data],
                "recall": [m['recall'] for m in models_data],
                "f1_score": [m['f1_score'] for m in models_data]
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error loading model comparison: {str(e)}")


@app.get("/dashboard/stats")
async def get_dashboard_stats():
    """Get dashboard statistics for visualization."""
    try:
        # Load risk scored sessions if available
        stats = {
            "total_sessions": 0,
            "risk_distribution": {
                "high_risk": 0,
                "medium_risk": 0,
                "low_risk": 0
            },
            "anomaly_rate": 0.0,
            "recent_predictions": []
        }
        
        if os.path.exists("risk_scored_sessions.csv"):
            df = pd.read_csv("risk_scored_sessions.csv")
            stats["total_sessions"] = len(df)
            
            if 'risk_level' in df.columns:
                risk_counts = df['risk_level'].value_counts()
                stats["risk_distribution"] = {
                    "high_risk": int(risk_counts.get("HIGH RISK - BLOCK ACCESS", 0)),
                    "medium_risk": int(risk_counts.get("MEDIUM RISK - REQUIRE MFA", 0)),
                    "low_risk": int(risk_counts.get("LOW RISK - ALLOW ACCESS", 0))
                }
            
            if 'prediction' in df.columns:
                anomalies = (df['prediction'] == -1).sum() if 'prediction' in df.columns else 0
                stats["anomaly_rate"] = round((anomalies / len(df)) * 100, 2)
        
        # Chart data format for frontend
        return {
            "summary": stats,
            "charts": {
                "risk_distribution": {
                    "labels": ["High Risk", "Medium Risk", "Low Risk"],
                    "data": [
                        stats["risk_distribution"]["high_risk"],
                        stats["risk_distribution"]["medium_risk"],
                        stats["risk_distribution"]["low_risk"]
                    ],
                    "colors": ["#dc3545", "#ffc107", "#28a745"]
                }
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error loading dashboard stats: {str(e)}")


@app.post("/score", response_model=RiskScoreResponse)
async def score_access_request(request: AccessRequest):
    """
    Score an access request and return frontend-ready risk assessment.
    """
    if model is None or scaler is None:
        raise HTTPException(
            status_code=503,
            detail="Model or scaler not loaded. Please ensure training has been completed."
        )
    
    try:
        # Convert sessionDuration to seconds
        session_duration_seconds = convert_time_to_seconds(request.sessionDuration)
        
        # Create feature array
        features = np.array([[
            request.failedLoginAttempts,
            request.accessFrequency,
            request.loginConsistency,
            request.deviceConsistency,
            request.accessLocationConsistency,
            request.dwellTime,
            request.mouseMovements,
            request.scrollBehavior,
            request.incidentReports,
            request.passwordResets,
            session_duration_seconds,
            request.mfaEnabled,
            request.failedTransactions,
            request.accessToSensitiveData
        ]])
        
        feature_names = [
            'failedLoginAttempts', 'accessFrequency', 'loginConsistency',
            'deviceConsistency', 'accessLocationConsistency', 'dwellTime',
            'mouseMovements', 'scrollBehavior', 'incidentReports',
            'passwordResets', 'sessionDuration', 'mfaEnabled',
            'failedTransactions', 'accessToSensitiveData'
        ]
        
        df = pd.DataFrame(features, columns=feature_names)
        scaled_features = scaler.transform(df)
        
        # Determine if it's Isolation Forest or other model
        is_isolation_forest = hasattr(model, 'decision_function')
        
        # Get prediction and score
        if is_isolation_forest:
            score = model.decision_function(scaled_features)[0]
            prediction_raw = model.predict(scaled_features)[0]
            # Map: -1 -> 1 (anomaly), 1 -> 0 (normal)
            prediction = 1 if prediction_raw == -1 else 0
            # Normalize score for confidence (0-100)
            confidence = max(0, min(100, (1 - abs(score)) * 100))
        else:
            # For other models (Random Forest, etc.)
            prediction = int(model.predict(scaled_features)[0])
            score = float(model.predict_proba(scaled_features)[0][1])  # Probability of anomaly
            confidence = abs(score) * 100
        
        # Calculate risk level
        risk_level = calculate_risk_level(score, is_isolation_forest)
        risk_details = get_risk_details(risk_level)
        
        # Feature contributions (if model supports it)
        feature_contributions = None
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            feature_contributions = {
                name: float(imp) for name, imp in zip(feature_names, importances)
            }
        
        return RiskScoreResponse(
            anomaly_score=float(score),
            prediction=prediction,
            risk_level=risk_level,
            risk_details=risk_details,
            confidence=round(confidence, 2),
            timestamp=datetime.now().isoformat(),
            feature_contributions=feature_contributions
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing request: {str(e)}"
        )


@app.post("/score/batch", response_model=List[RiskScoreResponse])
async def score_batch_requests(requests: List[AccessRequest]):
    """Score multiple access requests in batch."""
    if model is None or scaler is None:
        raise HTTPException(
            status_code=503,
            detail="Model or scaler not loaded. Please ensure training has been completed."
        )
    
    try:
        results = []
        is_isolation_forest = hasattr(model, 'decision_function')
        
        for request in requests:
            session_duration_seconds = convert_time_to_seconds(request.sessionDuration)
            
            features = np.array([[
                request.failedLoginAttempts,
                request.accessFrequency,
                request.loginConsistency,
                request.deviceConsistency,
                request.accessLocationConsistency,
                request.dwellTime,
                request.mouseMovements,
                request.scrollBehavior,
                request.incidentReports,
                request.passwordResets,
                session_duration_seconds,
                request.mfaEnabled,
                request.failedTransactions,
                request.accessToSensitiveData
            ]])
            
            feature_names = [
                'failedLoginAttempts', 'accessFrequency', 'loginConsistency',
                'deviceConsistency', 'accessLocationConsistency', 'dwellTime',
                'mouseMovements', 'scrollBehavior', 'incidentReports',
                'passwordResets', 'sessionDuration', 'mfaEnabled',
                'failedTransactions', 'accessToSensitiveData'
            ]
            
            df = pd.DataFrame(features, columns=feature_names)
            scaled_features = scaler.transform(df)
            
            if is_isolation_forest:
                score = model.decision_function(scaled_features)[0]
                prediction_raw = model.predict(scaled_features)[0]
                prediction = 1 if prediction_raw == -1 else 0
                confidence = max(0, min(100, (1 - abs(score)) * 100))
            else:
                prediction = int(model.predict(scaled_features)[0])
                score = float(model.predict_proba(scaled_features)[0][1])
                confidence = abs(score) * 100
            
            risk_level = calculate_risk_level(score, is_isolation_forest)
            risk_details = get_risk_details(risk_level)
            
            feature_contributions = None
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
                feature_contributions = {
                    name: float(imp) for name, imp in zip(feature_names, importances)
                }
            
            results.append(RiskScoreResponse(
                anomaly_score=float(score),
                prediction=prediction,
                risk_level=risk_level,
                risk_details=risk_details,
                confidence=round(confidence, 2),
                timestamp=datetime.now().isoformat(),
                feature_contributions=feature_contributions
            ))
        
        return results
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing batch request: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
