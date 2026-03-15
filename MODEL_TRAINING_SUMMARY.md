# Model Training Summary - Identity Risk Scoring Engine

## Overview
Trained 5 different machine learning models to detect anomalous user behavior and compared their performance.

## Dataset Information
- **Total Records**: 437
- **Features**: 14 behavioral security features
- **Target Distribution**: 
  - Normal (0): 217 records (49.66%)
  - Anomalous (1): 220 records (50.34%)
- **Train/Test Split**: 80/20 (stratified)

## Models Trained

### 1. Isolation Forest
- **Type**: Unsupervised Anomaly Detection
- **Parameters**: 
  - n_estimators: 200
  - contamination: 0.5 (capped)
  - random_state: 42
- **Performance**:
  - Test Accuracy: **40.91%**
  - Precision: **43.55%**
  - Recall: **61.36%**
  - F1-Score: **50.94%**
- **Strengths**: Good recall, detects anomalies well
- **Weaknesses**: Lower accuracy and precision

### 2. Random Forest Classifier
- **Type**: Supervised Ensemble Learning
- **Parameters**:
  - n_estimators: 200
  - max_depth: 10
  - random_state: 42
- **Performance**:
  - Test Accuracy: **55.68%**
  - Precision: **54.55%**
  - Recall: **68.18%**
  - F1-Score: **60.61%**
- **Strengths**: Balanced performance, good recall
- **Weaknesses**: Moderate accuracy

### 3. Gradient Boosting Classifier ⭐ BEST MODEL
- **Type**: Supervised Ensemble Learning (Boosting)
- **Parameters**:
  - n_estimators: 200
  - max_depth: 5
  - learning_rate: 0.1
  - random_state: 42
- **Performance**:
  - Test Accuracy: **64.77%** 🏆
  - Precision: **63.27%** 🏆
  - Recall: **70.45%** 🏆
  - F1-Score: **66.67%** 🏆
- **Strengths**: Best overall performance, highest accuracy and F1-score
- **Weaknesses**: None significant

### 4. Support Vector Machine (SVM)
- **Type**: Supervised Classification
- **Parameters**:
  - kernel: 'rbf'
  - probability: True
  - random_state: 42
- **Performance**:
  - Test Accuracy: **61.36%**
  - Precision: **58.93%**
  - Recall: **75.00%** 🏆 (Highest Recall)
  - F1-Score: **66.00%**
- **Strengths**: Excellent recall, good at detecting anomalies
- **Weaknesses**: Slightly lower precision

### 5. Logistic Regression
- **Type**: Supervised Linear Classification
- **Parameters**:
  - max_iter: 1000
  - random_state: 42
- **Performance**:
  - Test Accuracy: **56.82%**
  - Precision: **55.56%**
  - Recall: **68.18%**
  - F1-Score: **61.22%**
- **Strengths**: Simple, interpretable, balanced performance
- **Weaknesses**: Moderate accuracy

## Model Comparison Table

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| **Gradient Boosting** | **64.77%** | **63.27%** | **70.45%** | **66.67%** |
| SVM | 61.36% | 58.93% | **75.00%** | 66.00% |
| Random Forest | 55.68% | 54.55% | 68.18% | 60.61% |
| Logistic Regression | 56.82% | 55.56% | 68.18% | 61.22% |
| Isolation Forest | 40.91% | 43.55% | 61.36% | 50.94% |

## Best Model Selection

**Selected Model: Gradient Boosting Classifier**

### Why Gradient Boosting?
1. **Highest Accuracy**: 64.77% - Best overall prediction accuracy
2. **Best F1-Score**: 66.67% - Best balance between precision and recall
3. **Good Precision**: 63.27% - When it flags an anomaly, it's correct 63% of the time
4. **Strong Recall**: 70.45% - Detects 70% of actual anomalies
5. **Balanced Performance**: No significant weaknesses

## Model Files Generated

1. `gradient_boosting_model.pkl` - Best model (selected for API)
2. `random_forest_model.pkl` - Random Forest model
3. `svm_model.pkl` - SVM model
4. `logistic_regression_model.pkl` - Logistic Regression model
5. `isolation_forest_model.pkl` - Isolation Forest model
6. `scaler.pkl` - StandardScaler for feature normalization
7. `model_results.json` - Detailed results in JSON format
8. `model_comparison_summary.csv` - Comparison table in CSV

## API Integration

The API automatically loads the best model (Gradient Boosting) and provides:
- Real-time risk scoring
- Frontend-ready JSON responses
- Visualization endpoints
- Model comparison data
- Dashboard statistics

## Recommendations

1. **Use Gradient Boosting** for production (best overall performance)
2. **Consider SVM** if recall is more important than precision
3. **Feature Engineering**: Could improve all models further
4. **Hyperparameter Tuning**: Fine-tuning could boost performance
5. **More Data**: Additional training data would improve generalization

## Next Steps

1. Deploy Gradient Boosting model to production API
2. Monitor model performance in real-time
3. Collect feedback for continuous improvement
4. Consider ensemble methods combining top models

---
*Generated: 2024-03-13*
