"""
Employee Attrition Prediction using K-Nearest Neighbors (KNN) Classification
Predicts whether an employee will leave the organization based on various factors
"""

import sys
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (classification_report, confusion_matrix, accuracy_score,
                             precision_score, recall_score, f1_score, roc_auc_score,
                             roc_curve)
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (16, 10)

# Load data from CSV file
def load_csv_data(file_path):
    """
    Load employee data from CSV file and validate required columns.

    Args:
        file_path: Path to the CSV file

    Returns:
        DataFrame with validated data

    Raises:
        FileNotFoundError: If the file doesn't exist
        ValueError: If required columns are missing
    """
    # Check if file exists
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Error: File not found at '{file_path}'")

    # Check if it's a file (not a directory)
    if not os.path.isfile(file_path):
        raise ValueError(f"Error: '{file_path}' is not a file")

    # Try to read the CSV file
    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        raise ValueError(f"Error reading CSV file: {str(e)}")

    # Required columns
    required_columns = ['Age', 'JobRole', 'MonthlyIncome', 'JobSatisfaction', 'YearsAtCompany', 'Attrition']

    # Check if all required columns are present
    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        raise ValueError(f"Error: Missing required columns: {', '.join(missing_columns)}\n"
                        f"Required columns: {', '.join(required_columns)}\n"
                        f"Found columns: {', '.join(df.columns.tolist())}")

    print(f"✓ Successfully loaded data from '{file_path}'")
    print(f"✓ All required columns present: {', '.join(required_columns)}")

    return df

# Get file path from command line argument or prompt user
if len(sys.argv) > 1:
    csv_file_path = sys.argv[1]
else:
    print("=" * 90)
    print("EMPLOYEE ATTRITION PREDICTION - DATA INPUT")
    print("=" * 90)
    print("\nPlease provide the path to your CSV file.")
    print("The CSV file must contain the following columns:")
    print("  - Age")
    print("  - JobRole")
    print("  - MonthlyIncome")
    print("  - JobSatisfaction")
    print("  - YearsAtCompany")
    print("  - Attrition")
    print("\n" + "-" * 90)
    csv_file_path = input("Enter CSV file path: ").strip()

    # Remove quotes if user wrapped the path in quotes
    if csv_file_path.startswith('"') and csv_file_path.endswith('"'):
        csv_file_path = csv_file_path[1:-1]
    elif csv_file_path.startswith("'") and csv_file_path.endswith("'"):
        csv_file_path = csv_file_path[1:-1]

# Load and validate data
try:
    df = load_csv_data(csv_file_path)
except (FileNotFoundError, ValueError) as e:
    print(f"\n{str(e)}")
    sys.exit(1)

print("=" * 90)
print("EMPLOYEE ATTRITION PREDICTION - K-NEAREST NEIGHBORS (KNN) CLASSIFICATION")
print("=" * 90)
print("\n1. DATASET OVERVIEW")
print("-" * 90)
print(df)
print(f"\nDataset Shape: {df.shape[0]} samples, {df.shape[1]} columns")

# Class distribution
print("\n2. CLASS DISTRIBUTION")
print("-" * 90)
attrition_counts = df['Attrition'].value_counts()
print(f"No Attrition (0): {attrition_counts[0]} employees ({attrition_counts[0]/len(df)*100:.1f}%)")
print(f"Attrition (1):    {attrition_counts[1]} employees ({attrition_counts[1]/len(df)*100:.1f}%)")
print(f"\nClass Balance Ratio: {attrition_counts[0]/attrition_counts[1]:.2f}:1")

# Statistical summary
print("\n3. STATISTICAL SUMMARY")
print("-" * 90)
print(df.describe())

# Categorical analysis
print("\n4. CATEGORICAL FEATURE ANALYSIS")
print("-" * 90)
print("\nAttrition by Job Role:")
print(df.groupby(['JobRole', 'Attrition']).size().unstack(fill_value=0))
print("\nAttrition Rate by Job Role:")
role_attrition = df.groupby('JobRole')['Attrition'].agg(['mean', 'count'])
role_attrition.columns = ['Attrition Rate', 'Count']
print(role_attrition)

# Encode categorical variable
print("\n5. DATA PREPROCESSING")
print("-" * 90)
df_encoded = df.copy()
le = LabelEncoder()
df_encoded['JobRole_Encoded'] = le.fit_transform(df_encoded['JobRole'])

print("Job Role Encoding:")
for i, role in enumerate(le.classes_):
    print(f"  {i}: {role}")

# Prepare features and target
X = df_encoded[['Age', 'JobRole_Encoded', 'MonthlyIncome', 'JobSatisfaction', 'YearsAtCompany']]
y = df_encoded['Attrition']

feature_names = ['Age', 'JobRole', 'MonthlyIncome', 'JobSatisfaction', 'YearsAtCompany']

print(f"\nFeatures shape: {X.shape}")
print(f"Target shape: {y.shape}")

# Feature correlation with attrition
print("\n6. FEATURE CORRELATION WITH ATTRITION")
print("-" * 90)
correlation_with_target = X.copy()
correlation_with_target['Attrition'] = y
correlations = correlation_with_target.corr()['Attrition'].sort_values(ascending=False)
print(correlations)

# Split data (70-30 split for small dataset)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

print(f"\n7. TRAIN-TEST SPLIT")
print("-" * 90)
print(f"Training set: {len(X_train)} samples")
print(f"  - No Attrition: {(y_train == 0).sum()}")
print(f"  - Attrition: {(y_train == 1).sum()}")
print(f"Testing set: {len(X_test)} samples")
print(f"  - No Attrition: {(y_test == 0).sum()}")
print(f"  - Attrition: {(y_test == 1).sum()}")

# Feature Scaling (important for KNN)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
X_scaled = scaler.transform(X)

print("\n8. FEATURE SCALING (STANDARDIZATION)")
print("-" * 90)
print("Features have been scaled to have mean=0 and std=1")
print("\nScaling parameters:")
print(f"Feature means: {scaler.mean_}")
print(f"Feature stds:  {scaler.scale_}")

# Find optimal K using cross-validation
print("\n9. HYPERPARAMETER TUNING - FINDING OPTIMAL K")
print("-" * 90)
k_range = range(1, min(8, len(X_train)))
k_scores = []

for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    scores = cross_val_score(knn, X_train_scaled, y_train, cv=3, scoring='accuracy')
    k_scores.append(scores.mean())
    print(f"K={k}: Cross-validation accuracy = {scores.mean():.4f} (+/- {scores.std()*2:.4f})")

optimal_k = k_range[np.argmax(k_scores)]
print(f"\nOptimal K: {optimal_k} (Accuracy: {max(k_scores):.4f})")

# Train KNN model with optimal K
print("\n10. TRAINING KNN MODEL")
print("-" * 90)
knn = KNeighborsClassifier(n_neighbors=optimal_k, metric='euclidean')
knn.fit(X_train_scaled, y_train)
print(f"Model trained with K={optimal_k}")
print(f"Distance metric: Euclidean")
print(f"Algorithm: Auto (best algorithm selected automatically)")

# Make predictions
y_train_pred = knn.predict(X_train_scaled)
y_test_pred = knn.predict(X_test_scaled)
y_pred_all = knn.predict(X_scaled)

# Get prediction probabilities
y_train_proba = knn.predict_proba(X_train_scaled)[:, 1]
y_test_proba = knn.predict_proba(X_test_scaled)[:, 1]

# Model evaluation
print("\n11. MODEL PERFORMANCE METRICS")
print("-" * 90)
print("Training Set:")
print(f"  Accuracy:  {accuracy_score(y_train, y_train_pred):.4f}")
print(f"  Precision: {precision_score(y_train, y_train_pred, zero_division=0):.4f}")
print(f"  Recall:    {recall_score(y_train, y_train_pred, zero_division=0):.4f}")
print(f"  F1-Score:  {f1_score(y_train, y_train_pred, zero_division=0):.4f}")

print("\nTesting Set:")
print(f"  Accuracy:  {accuracy_score(y_test, y_test_pred):.4f}")
print(f"  Precision: {precision_score(y_test, y_test_pred, zero_division=0):.4f}")
print(f"  Recall:    {recall_score(y_test, y_test_pred, zero_division=0):.4f}")
print(f"  F1-Score:  {f1_score(y_test, y_test_pred, zero_division=0):.4f}")

# Confusion Matrix
print("\n12. CONFUSION MATRIX (Test Set)")
print("-" * 90)
cm = confusion_matrix(y_test, y_test_pred)
print(cm)
print("\nInterpretation:")
print(f"  True Negatives (TN):  {cm[0][0]} - Correctly predicted No Attrition")
print(f"  False Positives (FP): {cm[0][1]} - Incorrectly predicted Attrition")
print(f"  False Negatives (FN): {cm[1][0]} - Incorrectly predicted No Attrition")
print(f"  True Positives (TP):  {cm[1][1]} - Correctly predicted Attrition")

# Classification Report
print("\n13. DETAILED CLASSIFICATION REPORT (Test Set)")
print("-" * 90)
print(classification_report(y_test, y_test_pred, target_names=['No Attrition', 'Attrition']))

# Predictions on all data
print("\n14. PREDICTIONS ON ALL DATA")
print("-" * 90)
results_df = df.copy()
results_df['Predicted_Attrition'] = y_pred_all
results_df['Attrition_Probability'] = knn.predict_proba(X_scaled)[:, 1]
results_df['Correct_Prediction'] = (results_df['Attrition'] == results_df['Predicted_Attrition'])
results_df['Risk_Level'] = pd.cut(results_df['Attrition_Probability'],
                                   bins=[0, 0.3, 0.7, 1.0],
                                   labels=['Low', 'Medium', 'High'])

print(results_df.to_string(index=False))

accuracy_all = accuracy_score(y, y_pred_all)
print(f"\nOverall Accuracy on All Data: {accuracy_all:.4f} ({accuracy_all*100:.1f}%)")

# Feature importance analysis (using correlation)
print("\n15. FEATURE IMPORTANCE ANALYSIS")
print("-" * 90)
feature_importance = pd.DataFrame({
    'Feature': feature_names,
    'Correlation_with_Attrition': correlations[:-1].values,
    'Abs_Correlation': np.abs(correlations[:-1].values)
}).sort_values('Abs_Correlation', ascending=False)
print(feature_importance.to_string(index=False))

# Scenario Testing
print("\n16. SCENARIO TESTING - NEW EMPLOYEE PREDICTIONS")
print("-" * 90)

scenarios = {
    'Young High Earner': [30, le.transform(['Manager'])[0], 9000, 4, 3],
    'Unsatisfied Junior': [26, le.transform(['Sales Executive'])[0], 3500, 1, 1],
    'Experienced Scientist': [40, le.transform(['Research Scientist'])[0], 7000, 4, 12],
    'Mid-Career Low Satisfaction': [35, le.transform(['Laboratory Technician'])[0], 3500, 2, 5],
    'Senior Manager': [50, le.transform(['Manager'])[0], 15000, 4, 20],
    'New Sales Executive': [28, le.transform(['Sales Executive'])[0], 4000, 3, 1],
    'Veteran Technician': [45, le.transform(['Laboratory Technician'])[0], 4500, 3, 15]
}

print(f"{'Scenario':<30} {'Age':<5} {'Role':<25} {'Income':<8} {'Satisfaction':<13} {'Years':<6} {'Prediction':<12} {'Probability':<12} {'Risk'}")
print("-" * 140)

scenario_results = []
for scenario_name, features in scenarios.items():
    # Get role name
    role_name = le.inverse_transform([features[1]])[0]

    # Scale features
    features_scaled = scaler.transform([features])

    # Predict
    prediction = knn.predict(features_scaled)[0]
    probability = knn.predict_proba(features_scaled)[0][1]

    pred_label = 'Attrition' if prediction == 1 else 'No Attrition'
    if probability < 0.3:
        risk = 'Low'
    elif probability < 0.7:
        risk = 'Medium'
    else:
        risk = 'High'

    scenario_results.append({
        'Scenario': scenario_name,
        'Prediction': pred_label,
        'Probability': probability,
        'Risk': risk
    })

    print(f"{scenario_name:<30} {features[0]:<5} {role_name:<25} {features[2]:<8} {features[3]:<13} {features[4]:<6} {pred_label:<12} {probability:<12.2%} {risk}")

# Risk analysis
print("\n17. RISK ANALYSIS")
print("-" * 90)
risk_distribution = results_df['Risk_Level'].value_counts().sort_index()
print("Employee Risk Distribution:")
for risk_level in ['Low', 'Medium', 'High']:
    if risk_level in risk_distribution.index:
        count = risk_distribution[risk_level]
        print(f"  {risk_level} Risk:    {count} employees ({count/len(df)*100:.1f}%)")

high_risk = results_df[results_df['Risk_Level'] == 'High']
if len(high_risk) > 0:
    print(f"\nHigh-Risk Employees (Attrition Probability > 70%):")
    print(high_risk[['Age', 'JobRole', 'MonthlyIncome', 'JobSatisfaction',
                     'YearsAtCompany', 'Attrition_Probability']].to_string(index=False))

# Recommendations
print("\n18. RETENTION RECOMMENDATIONS")
print("-" * 90)
print("Based on the model analysis:")

# Identify patterns
low_satisfaction = results_df[results_df['JobSatisfaction'] <= 2]
low_tenure = results_df[results_df['YearsAtCompany'] <= 3]
low_income = results_df[results_df['MonthlyIncome'] <= 4000]

print(f"\n1. Job Satisfaction Impact:")
print(f"   - {len(low_satisfaction)} employees with low satisfaction (≤2)")
print(f"   - {low_satisfaction['Attrition'].sum()} of them left")
print(f"   - Recommendation: Focus on improving satisfaction through engagement programs")

print(f"\n2. Tenure Consideration:")
print(f"   - {len(low_tenure)} employees with ≤3 years at company")
print(f"   - {low_tenure['Attrition'].sum()} of them left")
print(f"   - Recommendation: Strengthen onboarding and early career development")

print(f"\n3. Compensation Review:")
print(f"   - {len(low_income)} employees earning ≤$4000")
print(f"   - {low_income['Attrition'].sum()} of them left")
print(f"   - Recommendation: Review compensation for competitive market rates")

print("\n" + "=" * 90)
print("GENERATING VISUALIZATIONS...")
print("=" * 90)

# Create comprehensive visualizations
fig = plt.figure(figsize=(18, 14))

# 1. Class Distribution
ax1 = plt.subplot(3, 4, 1)
attrition_counts.plot(kind='bar', color=['green', 'red'], alpha=0.7, edgecolor='black')
plt.title('Attrition Distribution', fontsize=12, fontweight='bold')
plt.xlabel('Attrition (0=No, 1=Yes)')
plt.ylabel('Count')
plt.xticks(rotation=0)
for i, v in enumerate(attrition_counts):
    plt.text(i, v + 0.1, str(v), ha='center', fontweight='bold')
plt.grid(alpha=0.3, axis='y')

# 2. K value vs Accuracy
ax2 = plt.subplot(3, 4, 2)
plt.plot(list(k_range), k_scores, marker='o', linewidth=2, markersize=8)
plt.axvline(x=optimal_k, color='r', linestyle='--', linewidth=2, label=f'Optimal K={optimal_k}')
plt.xlabel('K Value')
plt.ylabel('Cross-Validation Accuracy')
plt.title('KNN Hyperparameter Tuning', fontsize=12, fontweight='bold')
plt.legend()
plt.grid(alpha=0.3)

# 3. Confusion Matrix Heatmap
ax3 = plt.subplot(3, 4, 3)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, square=True,
            xticklabels=['No Attrition', 'Attrition'],
            yticklabels=['No Attrition', 'Attrition'])
plt.title('Confusion Matrix (Test Set)', fontsize=12, fontweight='bold')
plt.ylabel('Actual')
plt.xlabel('Predicted')

# 4. Feature Correlation with Attrition
ax4 = plt.subplot(3, 4, 4)
colors_corr = ['green' if c > 0 else 'red' for c in correlations[:-1]]
plt.barh(feature_names, correlations[:-1].values, color=colors_corr, alpha=0.7, edgecolor='black')
plt.xlabel('Correlation with Attrition')
plt.title('Feature Correlation Analysis', fontsize=12, fontweight='bold')
plt.axvline(x=0, color='black', linestyle='--', linewidth=0.8)
plt.grid(alpha=0.3, axis='x')

# 5. Age vs Attrition
ax5 = plt.subplot(3, 4, 5)
attrition_yes = df[df['Attrition'] == 1]
attrition_no = df[df['Attrition'] == 0]
plt.scatter(attrition_no['Age'], attrition_no['MonthlyIncome'],
           label='No Attrition', s=100, alpha=0.6, edgecolors='black', linewidth=1)
plt.scatter(attrition_yes['Age'], attrition_yes['MonthlyIncome'],
           label='Attrition', s=100, alpha=0.6, marker='^', edgecolors='black', linewidth=1)
plt.xlabel('Age')
plt.ylabel('Monthly Income ($)')
plt.title('Age vs Income by Attrition', fontsize=12, fontweight='bold')
plt.legend()
plt.grid(alpha=0.3)

# 6. Job Satisfaction Distribution
ax6 = plt.subplot(3, 4, 6)
satisfaction_attrition = df.groupby(['JobSatisfaction', 'Attrition']).size().unstack(fill_value=0)
satisfaction_attrition.plot(kind='bar', ax=ax6, color=['green', 'red'], alpha=0.7, edgecolor='black')
plt.title('Job Satisfaction vs Attrition', fontsize=12, fontweight='bold')
plt.xlabel('Job Satisfaction Level')
plt.ylabel('Count')
plt.xticks(rotation=0)
plt.legend(['No Attrition', 'Attrition'])
plt.grid(alpha=0.3, axis='y')

# 7. Years at Company Distribution
ax7 = plt.subplot(3, 4, 7)
plt.hist([attrition_no['YearsAtCompany'], attrition_yes['YearsAtCompany']],
         bins=5, label=['No Attrition', 'Attrition'], color=['green', 'red'],
         alpha=0.6, edgecolor='black')
plt.xlabel('Years at Company')
plt.ylabel('Count')
plt.title('Tenure Distribution', fontsize=12, fontweight='bold')
plt.legend()
plt.grid(alpha=0.3, axis='y')

# 8. Attrition by Job Role
ax8 = plt.subplot(3, 4, 8)
role_attrition_plot = df.groupby(['JobRole', 'Attrition']).size().unstack(fill_value=0)
role_attrition_plot.plot(kind='barh', ax=ax8, color=['green', 'red'], alpha=0.7, edgecolor='black')
plt.title('Attrition by Job Role', fontsize=12, fontweight='bold')
plt.xlabel('Count')
plt.ylabel('Job Role')
plt.legend(['No Attrition', 'Attrition'])
plt.grid(alpha=0.3, axis='x')

# 9. Attrition Probability Distribution
ax9 = plt.subplot(3, 4, 9)
plt.hist(results_df['Attrition_Probability'], bins=6, edgecolor='black', alpha=0.7, color='orange')
plt.xlabel('Attrition Probability')
plt.ylabel('Frequency')
plt.title('Attrition Probability Distribution', fontsize=12, fontweight='bold')
plt.axvline(x=0.5, color='r', linestyle='--', linewidth=2, label='Decision Boundary')
plt.legend()
plt.grid(alpha=0.3, axis='y')

# 10. Risk Level Distribution
ax10 = plt.subplot(3, 4, 10)
risk_colors = {'Low': 'green', 'Medium': 'orange', 'High': 'red'}
risk_counts = results_df['Risk_Level'].value_counts()
colors = [risk_colors[level] for level in risk_counts.index]
plt.bar(range(len(risk_counts)), risk_counts.values, color=colors, alpha=0.7,
        edgecolor='black', tick_label=risk_counts.index)
plt.title('Employee Risk Level Distribution', fontsize=12, fontweight='bold')
plt.xlabel('Risk Level')
plt.ylabel('Count')
for i, v in enumerate(risk_counts.values):
    plt.text(i, v + 0.1, str(v), ha='center', fontweight='bold')
plt.grid(alpha=0.3, axis='y')

# 11. Model Performance Comparison
ax11 = plt.subplot(3, 4, 11)
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
train_metrics = [
    accuracy_score(y_train, y_train_pred),
    precision_score(y_train, y_train_pred, zero_division=0),
    recall_score(y_train, y_train_pred, zero_division=0),
    f1_score(y_train, y_train_pred, zero_division=0)
]
test_metrics = [
    accuracy_score(y_test, y_test_pred),
    precision_score(y_test, y_test_pred, zero_division=0),
    recall_score(y_test, y_test_pred, zero_division=0),
    f1_score(y_test, y_test_pred, zero_division=0)
]
x = np.arange(len(metrics))
width = 0.35
plt.bar(x - width/2, train_metrics, width, label='Train', alpha=0.7, edgecolor='black')
plt.bar(x + width/2, test_metrics, width, label='Test', alpha=0.7, edgecolor='black')
plt.ylabel('Score')
plt.title('Model Performance Metrics', fontsize=12, fontweight='bold')
plt.xticks(x, metrics, rotation=45)
plt.legend()
plt.ylim(0, 1.1)
plt.grid(alpha=0.3, axis='y')

# 12. Prediction Results
ax12 = plt.subplot(3, 4, 12)
correct = results_df['Correct_Prediction'].value_counts()
plt.pie(correct.values, labels=['Correct', 'Incorrect'], autopct='%1.1f%%',
        colors=['lightgreen', 'lightcoral'], startangle=90,
        wedgeprops={'edgecolor': 'black', 'linewidth': 1.5})
plt.title('Prediction Accuracy', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('employee_attrition_knn_analysis.png', dpi=300, bbox_inches='tight')
print("\n✓ Comprehensive visualization saved as 'employee_attrition_knn_analysis.png'")

# Additional detailed visualization
fig2 = plt.figure(figsize=(16, 6))

# Feature distributions by attrition
for idx, feature in enumerate(['Age', 'MonthlyIncome', 'JobSatisfaction', 'YearsAtCompany'], 1):
    ax = plt.subplot(1, 4, idx)
    attrition_no[feature].hist(bins=5, alpha=0.6, label='No Attrition', color='green', edgecolor='black')
    attrition_yes[feature].hist(bins=5, alpha=0.6, label='Attrition', color='red', edgecolor='black')
    plt.xlabel(feature)
    plt.ylabel('Frequency')
    plt.title(f'{feature} Distribution', fontweight='bold')
    plt.legend()
    plt.grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('employee_attrition_feature_distributions.png', dpi=300, bbox_inches='tight')
print("✓ Feature distribution visualization saved as 'employee_attrition_feature_distributions.png'")

print("\n" + "=" * 90)
print("ANALYSIS COMPLETE!")
print("=" * 90)
print("\nGenerated Files:")
print("  1. employee_attrition_knn_analysis.png (12-panel comprehensive analysis)")
print("  2. employee_attrition_feature_distributions.png (feature distributions)")
print("\nKey Insights:")
print(f"  • Model Accuracy: {accuracy_score(y_test, y_test_pred):.1%}")
print(f"  • Optimal K value: {optimal_k}")
print(f"  • Most predictive features: {feature_importance.iloc[0]['Feature']}")
print(f"  • High-risk employees: {len(high_risk)} out of {len(df)}")
print(f"  • Attrition rate: {df['Attrition'].mean():.1%}")
print("=" * 90)
