# AI-Driven Identity Risk Scoring Engine

An adaptive access control system that detects anomalous user behavior using machine learning models and provides real-time risk scoring through a FastAPI service.

## 🎯 Features

- **Multiple ML Models**: Trains and compares 7 different models (Isolation Forest, Random Forest, Gradient Boosting, SVM, Logistic Regression, LightGBM, XGBoost)
- **Hyperparameter Tuning**: Optimized models with GridSearchCV for better accuracy
- **Real-Time API**: FastAPI service for real-time risk scoring
- **Frontend-Ready**: JSON responses with visualization data for dashboard integration
- **Model Comparison**: Comprehensive comparison with accuracy, precision, recall, F1-score, and AUC-ROC metrics

## 📊 Model Performance

### Best Model: XGBoost (Optimized)
- **Accuracy**: 62.50%
- **Precision**: 60.78%
- **Recall**: 70.45%
- **F1-Score**: 65.26%
- **AUC-ROC**: 63.43%

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train Models

**Standard Training:**
```bash
python train_multiple_models.py
```

**Optimized Training (with hyperparameter tuning):**
```bash
python train_optimized_models.py
```

### 3. Start API Server

```bash
uvicorn api:app --reload
```

### 4. Access API Documentation

- Swagger UI: http://127.0.0.1:8000/docs
- ReDoc: http://127.0.0.1:8000/redoc

## 📁 Project Structure

```
.
├── api.py                          # FastAPI service for real-time scoring
├── train_model.py                  # Basic Isolation Forest training
├── train_multiple_models.py        # Multi-model training with comparison
├── train_optimized_models.py       # Optimized training with hyperparameter tuning
├── evaluate_model.py               # Model evaluation script
├── requirements.txt                 # Python dependencies
├── user_activity_data.json         # Training dataset
├── MODEL_TRAINING_SUMMARY.md       # Detailed training summary
└── README.md                       # This file
```

## 🔌 API Endpoints

### Score Access Request
```bash
POST /score
```

**Request Body:**
```json
{
  "failedLoginAttempts": 1,
  "accessFrequency": 2,
  "loginConsistency": 10,
  "deviceConsistency": 0,
  "accessLocationConsistency": 0,
  "dwellTime": 217.58,
  "mouseMovements": 274.25,
  "scrollBehavior": 149.62,
  "incidentReports": 5,
  "passwordResets": 3,
  "sessionDuration": "1:16:01",
  "mfaEnabled": 1,
  "failedTransactions": 7,
  "accessToSensitiveData": 1
}
```

**Response:**
```json
{
  "anomaly_score": 0.75,
  "prediction": 1,
  "risk_level": "HIGH_RISK",
  "risk_details": {
    "level": "HIGH_RISK",
    "label": "High Risk - Block Access",
    "color": "#dc3545",
    "action": "BLOCK_ACCESS",
    "severity": 3,
    "icon": "danger"
  },
  "confidence": 75.0,
  "timestamp": "2024-03-13T14:30:00",
  "feature_contributions": {...}
}
```

### Other Endpoints

- `GET /` - API information
- `GET /health` - Health check
- `GET /dashboard/stats` - Dashboard statistics
- `GET /models/comparison` - Model comparison data
- `POST /score/batch` - Batch scoring

## 🧪 Model Training

### Standard Training
Trains multiple models with default parameters:
- Isolation Forest
- Random Forest
- Gradient Boosting
- SVM
- Logistic Regression
- LightGBM
- XGBoost

### Optimized Training
Trains models with:
- Hyperparameter tuning (GridSearchCV)
- 5-fold cross-validation
- Feature engineering
- Best parameter selection

## 📈 Risk Levels

- **HIGH_RISK**: Score < -0.2 (Isolation Forest) or > 0.7 (Other models)
  - Action: BLOCK_ACCESS
  - Color: Red (#dc3545)

- **MEDIUM_RISK**: -0.2 ≤ Score < 0 (Isolation Forest) or 0.4 < Score ≤ 0.7
  - Action: REQUIRE_MFA
  - Color: Yellow (#ffc107)

- **LOW_RISK**: Score ≥ 0 (Isolation Forest) or ≤ 0.4
  - Action: ALLOW_ACCESS
  - Color: Green (#28a745)

## 🔧 Configuration

Models are automatically saved after training:
- `*_model.pkl` - Trained model files
- `scaler.pkl` - Feature scaler
- `model_results.json` - Detailed metrics
- `model_comparison_summary.csv` - Comparison table

## 📝 Features

The system analyzes 14 behavioral security features:
- Failed login attempts
- Access frequency
- Login consistency
- Device consistency
- Access location consistency
- Dwell time
- Mouse movements
- Scroll behavior
- Incident reports
- Password resets
- Session duration
- MFA enabled
- Failed transactions
- Access to sensitive data

## 🎨 Frontend Integration

The API provides frontend-ready responses with:
- Risk level with color codes
- Confidence scores
- Feature contributions
- Visualization-ready data
- Dashboard statistics

## 📊 Evaluation Metrics

- **Accuracy**: Overall correctness
- **Precision**: Of predicted anomalies, how many were actually anomalies
- **Recall**: Of actual anomalies, how many were detected
- **F1-Score**: Harmonic mean of precision and recall
- **AUC-ROC**: Area under the ROC curve

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📄 License

This project is part of the Atos Hackathon.

## 👥 Authors

- Harini S

## 🙏 Acknowledgments

- Atos Hackathon organizers
- Scikit-learn, LightGBM, XGBoost communities
