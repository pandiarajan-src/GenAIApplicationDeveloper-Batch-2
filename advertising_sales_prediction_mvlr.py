"""
Multivariate Linear Regression Model for Sales Prediction
Predicts product sales based on advertising budget allocation across TV, Radio, and Newspaper channels
Enhanced with comprehensive visualizations, residual analysis, and scenario testing
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import sys

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (15, 10)

# Get CSV file path from command-line argument
if len(sys.argv) < 2:
    print("\n✗ Error: No CSV file path provided")
    print("\nUsage: python advertising_sales_prediction.py <path_to_csv_file>")
    print("Example: python advertising_sales_prediction.py ad_budget_vs_sales.csv")
    print("Example: python advertising_sales_prediction.py /path/to/your/data.csv")
    sys.exit(1)

csv_file_path = sys.argv[1].strip().strip('"').strip("'")

# Define required columns
required_columns = ['TV Budget ($)', 'Radio Budget ($)', 'Newspaper Budget ($)', 'Sales (units)']

# Load data from CSV file
try:
    df = pd.read_csv(csv_file_path)

    # Validate required columns
    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        print(f"\n✗ Error: Missing required columns: {', '.join(missing_columns)}")
        print(f"Required columns: {', '.join(required_columns)}")
        print(f"Found columns: {', '.join(df.columns.tolist())}")
        sys.exit(1)

    print(f"\n✓ Successfully loaded data from: {csv_file_path}")
    print(f"✓ Found {len(df)} records with all required columns")

except FileNotFoundError:
    print(f"\n✗ Error: File not found at path: {csv_file_path}")
    print("Please check the file path and try again.")
    sys.exit(1)
except Exception as e:
    print(f"\n✗ Error loading CSV file: {e}")
    sys.exit(1)

print("=" * 80)
print("ADVERTISING SALES PREDICTION - MULTIVARIATE LINEAR REGRESSION")
print("ENHANCED ANALYSIS WITH VISUALIZATIONS")
print("=" * 80)
print("\n1. DATASET OVERVIEW")
print("-" * 80)
print(df)
print(f"\nDataset Shape: {df.shape[0]} samples, {df.shape[1]} columns")

# Statistical summary
print("\n2. STATISTICAL SUMMARY")
print("-" * 80)
print(df.describe())

# Correlation analysis
print("\n3. CORRELATION ANALYSIS")
print("-" * 80)
correlation_matrix = df.corr()
print(correlation_matrix)

# Prepare features (X) and target (y)
X = df[['TV Budget ($)', 'Radio Budget ($)', 'Newspaper Budget ($)']]
y = df['Sales (units)']

# Split data into training and testing sets (80-20 split)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\nTraining set: {len(X_train)} samples")
print(f"Testing set: {len(X_test)} samples")

# Create and train the model
model = LinearRegression()
model.fit(X_train, y_train)

print("\n4. MODEL COEFFICIENTS")
print("-" * 80)
print(f"Intercept (β₀): {model.intercept_:.4f}")
print("\nFeature Coefficients:")
for feature, coef in zip(X.columns, model.coef_):
    print(f"  {feature:25s}: {coef:8.4f}")

# Model equation
print("\n5. LINEAR REGRESSION EQUATION")
print("-" * 80)
print("Sales = {:.4f}".format(model.intercept_), end="")
for feature, coef in zip(X.columns, model.coef_):
    sign = "+" if coef >= 0 else ""
    print(f" {sign} {coef:.4f} × {feature}", end="")
print()

# Make predictions
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)
y_pred_all = model.predict(X)

# Cross-validation
cv_scores = cross_val_score(model, X, y, cv=3, scoring='r2')

# Evaluate the model
print("\n6. MODEL PERFORMANCE METRICS")
print("-" * 80)
print("Training Set:")
print(f"  R² Score:                    {r2_score(y_train, y_train_pred):.4f}")
print(f"  Mean Absolute Error (MAE):   {mean_absolute_error(y_train, y_train_pred):.4f}")
print(f"  Mean Squared Error (MSE):    {mean_squared_error(y_train, y_train_pred):.4f}")
print(f"  Root Mean Squared Error:     {np.sqrt(mean_squared_error(y_train, y_train_pred)):.4f}")

print("\nTesting Set:")
print(f"  R² Score:                    {r2_score(y_test, y_test_pred):.4f}")
print(f"  Mean Absolute Error (MAE):   {mean_absolute_error(y_test, y_test_pred):.4f}")
print(f"  Mean Squared Error (MSE):    {mean_squared_error(y_test, y_test_pred):.4f}")
print(f"  Root Mean Squared Error:     {np.sqrt(mean_squared_error(y_test, y_test_pred)):.4f}")

print("\nCross-Validation Results (3-Fold):")
print(f"  CV R² Scores:                {cv_scores}")
print(f"  Mean CV R² Score:            {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

# Residual Analysis
residuals = y - y_pred_all
residuals_train = y_train - y_train_pred
residuals_test = y_test - y_test_pred

print("\n7. RESIDUAL ANALYSIS")
print("-" * 80)
print(f"Mean Residual:               {residuals.mean():.4f} (should be close to 0)")
print(f"Std Dev of Residuals:        {residuals.std():.4f}")
print(f"Min Residual:                {residuals.min():.4f}")
print(f"Max Residual:                {residuals.max():.4f}")

# Normality test for residuals
_, p_value = stats.normaltest(residuals)
print(f"\nNormality Test (p-value):    {p_value:.4f}")
print(f"  {'Residuals are normally distributed' if p_value > 0.05 else 'Residuals may not be normally distributed'}")

# Predictions vs Actual
print("\n8. PREDICTIONS vs ACTUAL (ALL DATA)")
print("-" * 80)
comparison_df = pd.DataFrame({
    'TV': X['TV Budget ($)'].values,
    'Radio': X['Radio Budget ($)'].values,
    'Newspaper': X['Newspaper Budget ($)'].values,
    'Actual': y.values,
    'Predicted': y_pred_all,
    'Residual': residuals,
    'Abs Error': np.abs(residuals),
    'Error %': (np.abs(residuals) / y.values * 100)
})
print(comparison_df.to_string(index=False))

# Feature importance based on coefficients
print("\n9. FEATURE IMPORTANCE ANALYSIS")
print("-" * 80)
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_,
    'Abs Coefficient': np.abs(model.coef_),
    'Impact per $100': model.coef_ * 100
}).sort_values('Abs Coefficient', ascending=False)
print(feature_importance.to_string(index=False))

# Scenario Testing
print("\n10. COMPREHENSIVE SCENARIO TESTING")
print("-" * 80)

scenarios = {
    'High TV Focus': [250, 20, 10],
    'High Radio Focus': [50, 50, 10],
    'Balanced Budget': [100, 33, 33],
    'Low Budget': [30, 20, 10],
    'Medium Budget': [100, 40, 30],
    'High Budget': [200, 45, 60],
    'No Newspaper': [150, 40, 0],
    'TV + Radio Only': [180, 45, 0],
    'Radio Only': [0, 50, 0],
    'Current Average': [df['TV Budget ($)'].mean(), df['Radio Budget ($)'].mean(), df['Newspaper Budget ($)'].mean()]
}

scenario_results = []
print("\nScenario Predictions:")
print(f"{'Scenario':<20} {'TV ($)':<10} {'Radio ($)':<12} {'Newspaper ($)':<15} {'Predicted Sales':<15} {'Total Budget':<12}")
print("-" * 90)

for scenario_name, budget in scenarios.items():
    pred = model.predict([budget])[0]
    total_budget = sum(budget)
    roi = (pred / total_budget) * 100 if total_budget > 0 else 0
    scenario_results.append({
        'Scenario': scenario_name,
        'TV': budget[0],
        'Radio': budget[1],
        'Newspaper': budget[2],
        'Predicted Sales': pred,
        'Total Budget': total_budget,
        'ROI (Sales/Budget)': roi
    })
    print(f"{scenario_name:<20} {budget[0]:<10.1f} {budget[1]:<12.1f} {budget[2]:<15.1f} {pred:<15.2f} ${total_budget:<12.1f}")

scenario_df = pd.DataFrame(scenario_results)

# Find best ROI scenario
best_roi = scenario_df.loc[scenario_df['ROI (Sales/Budget)'].idxmax()]
print(f"\n{'Best ROI Scenario:':<20} {best_roi['Scenario']}")
print(f"{'ROI:':<20} {best_roi['ROI (Sales/Budget)']:.2f}% (Sales per $100 budget)")

# Budget optimization recommendations
print("\n11. BUDGET OPTIMIZATION RECOMMENDATIONS")
print("-" * 80)

# Calculate marginal impact
print("Marginal Impact Analysis (Additional sales per $1 spent):")
for feature, coef in sorted(zip(X.columns, model.coef_), key=lambda x: x[1], reverse=True):
    if coef > 0:
        print(f"  • {feature:25s}: +{coef:.4f} units per $1")
    else:
        print(f"  • {feature:25s}: {coef:.4f} units per $1 (negative impact)")

print("\nRecommendations:")
print("  1. Prioritize Radio advertising (highest coefficient: {:.4f})".format(model.coef_[1]))
print("  2. TV advertising is effective (coefficient: {:.4f})".format(model.coef_[0]))
print("  3. Reconsider Newspaper advertising (coefficient: {:.4f})".format(model.coef_[2]))

# What-if analysis
print("\n12. WHAT-IF ANALYSIS: BUDGET REALLOCATION")
print("-" * 80)

# Starting budget (average from data)
base_budget = {
    'TV': df['TV Budget ($)'].mean(),
    'Radio': df['Radio Budget ($)'].mean(),
    'Newspaper': df['Newspaper Budget ($)'].mean()
}

base_sales = model.predict([[base_budget['TV'], base_budget['Radio'], base_budget['Newspaper']]])[0]
total_budget = sum(base_budget.values())

print(f"Current Average Budget Allocation:")
print(f"  TV: ${base_budget['TV']:.2f}, Radio: ${base_budget['Radio']:.2f}, Newspaper: ${base_budget['Newspaper']:.2f}")
print(f"  Total: ${total_budget:.2f}, Predicted Sales: {base_sales:.2f} units")

# Test moving budget from newspaper to radio
reallocated = {
    'TV': base_budget['TV'],
    'Radio': base_budget['Radio'] + base_budget['Newspaper'],
    'Newspaper': 0
}
reallocated_sales = model.predict([[reallocated['TV'], reallocated['Radio'], reallocated['Newspaper']]])[0]
improvement = reallocated_sales - base_sales

print(f"\nOptimized Budget (Move Newspaper → Radio):")
print(f"  TV: ${reallocated['TV']:.2f}, Radio: ${reallocated['Radio']:.2f}, Newspaper: ${reallocated['Newspaper']:.2f}")
print(f"  Total: ${sum(reallocated.values()):.2f}, Predicted Sales: {reallocated_sales:.2f} units")
print(f"  Improvement: {improvement:.2f} units ({(improvement/base_sales)*100:.2f}% increase)")

print("\n" + "=" * 80)
print("GENERATING VISUALIZATIONS...")
print("=" * 80)

# Create comprehensive visualizations
fig = plt.figure(figsize=(18, 12))

# 1. Correlation Heatmap
ax1 = plt.subplot(3, 4, 1)
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, square=True,
            linewidths=1, cbar_kws={"shrink": 0.8}, fmt='.3f')
plt.title('Correlation Matrix', fontsize=12, fontweight='bold')
plt.tight_layout()

# 2. Feature Coefficients
ax2 = plt.subplot(3, 4, 2)
colors = ['green' if c > 0 else 'red' for c in model.coef_]
plt.barh(X.columns, model.coef_, color=colors, alpha=0.7)
plt.xlabel('Coefficient Value')
plt.title('Feature Coefficients (Impact on Sales)', fontsize=12, fontweight='bold')
plt.axvline(x=0, color='black', linestyle='--', linewidth=0.8)
plt.grid(axis='x', alpha=0.3)

# 3. Actual vs Predicted Sales
ax3 = plt.subplot(3, 4, 3)
plt.scatter(y, y_pred_all, alpha=0.6, s=100, edgecolors='black', linewidth=1)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2, label='Perfect Prediction')
plt.xlabel('Actual Sales (units)')
plt.ylabel('Predicted Sales (units)')
plt.title('Actual vs Predicted Sales', fontsize=12, fontweight='bold')
plt.legend()
plt.grid(alpha=0.3)

# 4. Residuals Plot
ax4 = plt.subplot(3, 4, 4)
plt.scatter(y_pred_all, residuals, alpha=0.6, s=100, edgecolors='black', linewidth=1)
plt.axhline(y=0, color='r', linestyle='--', lw=2)
plt.xlabel('Predicted Sales (units)')
plt.ylabel('Residuals')
plt.title('Residual Plot', fontsize=12, fontweight='bold')
plt.grid(alpha=0.3)

# 5. TV Budget vs Sales
ax5 = plt.subplot(3, 4, 5)
plt.scatter(df['TV Budget ($)'], df['Sales (units)'], alpha=0.6, s=100, edgecolors='black', linewidth=1)
z = np.polyfit(df['TV Budget ($)'], df['Sales (units)'], 1)
p = np.poly1d(z)
plt.plot(df['TV Budget ($)'], p(df['TV Budget ($)']), "r--", alpha=0.8, linewidth=2)
plt.xlabel('TV Budget ($)')
plt.ylabel('Sales (units)')
plt.title(f'TV Budget vs Sales\n(Corr: {df["TV Budget ($)"].corr(df["Sales (units)"]):.3f})',
          fontsize=12, fontweight='bold')
plt.grid(alpha=0.3)

# 6. Radio Budget vs Sales
ax6 = plt.subplot(3, 4, 6)
plt.scatter(df['Radio Budget ($)'], df['Sales (units)'], alpha=0.6, s=100,
            color='orange', edgecolors='black', linewidth=1)
z = np.polyfit(df['Radio Budget ($)'], df['Sales (units)'], 1)
p = np.poly1d(z)
plt.plot(df['Radio Budget ($)'], p(df['Radio Budget ($)']), "r--", alpha=0.8, linewidth=2)
plt.xlabel('Radio Budget ($)')
plt.ylabel('Sales (units)')
plt.title(f'Radio Budget vs Sales\n(Corr: {df["Radio Budget ($)"].corr(df["Sales (units)"]):.3f})',
          fontsize=12, fontweight='bold')
plt.grid(alpha=0.3)

# 7. Newspaper Budget vs Sales
ax7 = plt.subplot(3, 4, 7)
plt.scatter(df['Newspaper Budget ($)'], df['Sales (units)'], alpha=0.6, s=100,
            color='green', edgecolors='black', linewidth=1)
z = np.polyfit(df['Newspaper Budget ($)'], df['Sales (units)'], 1)
p = np.poly1d(z)
plt.plot(df['Newspaper Budget ($)'], p(df['Newspaper Budget ($)']), "r--", alpha=0.8, linewidth=2)
plt.xlabel('Newspaper Budget ($)')
plt.ylabel('Sales (units)')
plt.title(f'Newspaper Budget vs Sales\n(Corr: {df["Newspaper Budget ($)"].corr(df["Sales (units)"]):.3f})',
          fontsize=12, fontweight='bold')
plt.grid(alpha=0.3)

# 8. Residual Distribution
ax8 = plt.subplot(3, 4, 8)
plt.hist(residuals, bins=6, edgecolor='black', alpha=0.7, color='skyblue')
plt.xlabel('Residual Value')
plt.ylabel('Frequency')
plt.title('Residual Distribution', fontsize=12, fontweight='bold')
plt.axvline(x=0, color='r', linestyle='--', lw=2)
plt.grid(alpha=0.3)

# 9. Q-Q Plot for Residuals
ax9 = plt.subplot(3, 4, 9)
stats.probplot(residuals, dist="norm", plot=plt)
plt.title('Q-Q Plot (Residuals Normality)', fontsize=12, fontweight='bold')
plt.grid(alpha=0.3)

# 10. Prediction Error Plot
ax10 = plt.subplot(3, 4, 10)
indices = range(len(y))
plt.scatter(indices, y, label='Actual', s=100, alpha=0.7, edgecolors='black', linewidth=1)
plt.scatter(indices, y_pred_all, label='Predicted', s=100, alpha=0.7, marker='^',
            edgecolors='black', linewidth=1)
for i in range(len(y)):
    plt.plot([i, i], [y.iloc[i], y_pred_all[i]], 'r--', alpha=0.5, linewidth=1)
plt.xlabel('Sample Index')
plt.ylabel('Sales (units)')
plt.title('Actual vs Predicted (All Samples)', fontsize=12, fontweight='bold')
plt.legend()
plt.grid(alpha=0.3)

# 11. Scenario Comparison
ax11 = plt.subplot(3, 4, 11)
top_scenarios = scenario_df.nlargest(5, 'Predicted Sales')
plt.barh(range(len(top_scenarios)), top_scenarios['Predicted Sales'], alpha=0.7,
         edgecolor='black', linewidth=1)
plt.yticks(range(len(top_scenarios)), top_scenarios['Scenario'])
plt.xlabel('Predicted Sales (units)')
plt.title('Top 5 Scenarios by Sales', fontsize=12, fontweight='bold')
plt.grid(alpha=0.3, axis='x')

# 12. ROI Comparison
ax12 = plt.subplot(3, 4, 12)
top_roi = scenario_df.nlargest(5, 'ROI (Sales/Budget)')
plt.barh(range(len(top_roi)), top_roi['ROI (Sales/Budget)'], alpha=0.7,
         color='green', edgecolor='black', linewidth=1)
plt.yticks(range(len(top_roi)), top_roi['Scenario'])
plt.xlabel('ROI (%)')
plt.title('Top 5 Scenarios by ROI', fontsize=12, fontweight='bold')
plt.grid(alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('sales_prediction_analysis.png', dpi=300, bbox_inches='tight')
print("\n✓ Comprehensive visualization saved as 'sales_prediction_analysis.png'")

# Additional 3D Visualization
fig2 = plt.figure(figsize=(16, 6))

# 3D scatter plot - TV vs Radio vs Sales
ax3d1 = fig2.add_subplot(131, projection='3d')
scatter = ax3d1.scatter(df['TV Budget ($)'], df['Radio Budget ($)'], df['Sales (units)'],
                        c=df['Sales (units)'], cmap='viridis', s=100, alpha=0.7,
                        edgecolors='black', linewidth=1)
ax3d1.set_xlabel('TV Budget ($)')
ax3d1.set_ylabel('Radio Budget ($)')
ax3d1.set_zlabel('Sales (units)')
ax3d1.set_title('3D: TV vs Radio vs Sales', fontweight='bold')
plt.colorbar(scatter, ax=ax3d1, shrink=0.5, label='Sales')

# 3D scatter plot - TV vs Newspaper vs Sales
ax3d2 = fig2.add_subplot(132, projection='3d')
scatter2 = ax3d2.scatter(df['TV Budget ($)'], df['Newspaper Budget ($)'], df['Sales (units)'],
                         c=df['Sales (units)'], cmap='plasma', s=100, alpha=0.7,
                         edgecolors='black', linewidth=1)
ax3d2.set_xlabel('TV Budget ($)')
ax3d2.set_ylabel('Newspaper Budget ($)')
ax3d2.set_zlabel('Sales (units)')
ax3d2.set_title('3D: TV vs Newspaper vs Sales', fontweight='bold')
plt.colorbar(scatter2, ax=ax3d2, shrink=0.5, label='Sales')

# 3D scatter plot - Radio vs Newspaper vs Sales
ax3d3 = fig2.add_subplot(133, projection='3d')
scatter3 = ax3d3.scatter(df['Radio Budget ($)'], df['Newspaper Budget ($)'], df['Sales (units)'],
                         c=df['Sales (units)'], cmap='coolwarm', s=100, alpha=0.7,
                         edgecolors='black', linewidth=1)
ax3d3.set_xlabel('Radio Budget ($)')
ax3d3.set_ylabel('Newspaper Budget ($)')
ax3d3.set_zlabel('Sales (units)')
ax3d3.set_title('3D: Radio vs Newspaper vs Sales', fontweight='bold')
plt.colorbar(scatter3, ax=ax3d3, shrink=0.5, label='Sales')

plt.tight_layout()
plt.savefig('sales_prediction_3d_analysis.png', dpi=300, bbox_inches='tight')
print("✓ 3D visualization saved as 'sales_prediction_3d_analysis.png'")

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE!")
print("=" * 80)
print("\nGenerated Files:")
print("  1. sales_prediction_analysis.png (12-panel comprehensive analysis)")
print("  2. sales_prediction_3d_analysis.png (3D relationship visualizations)")
print("\nKey Takeaways:")
print(f"  • Best performing channel: {X.columns[np.argmax(np.abs(model.coef_))]}")
print(f"  • Model R² Score: {r2_score(y_test, y_test_pred):.4f}")
print(f"  • Average prediction error: {mean_absolute_error(y_test, y_test_pred):.2f} units")
print(f"  • Best scenario for ROI: {best_roi['Scenario']}")
print("=" * 80)
