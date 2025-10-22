"""
Multivariate Linear Regression Model for Sales Prediction

This module provides a comprehensive framework for predicting product sales based on
advertising budget allocation across TV, Radio, and Newspaper channels. It includes
data loading, model training, evaluation, visualization, and scenario testing capabilities.

The module can be used as a standalone script or imported for use in other projects.

Author: Machine Learning Module
Date: 2025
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
from typing import Tuple, Dict, List, Optional

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (15, 10)


def load_and_validate_data(csv_file_path: str, required_columns: List[str]) -> pd.DataFrame:
    """
    Load and validate CSV data for sales prediction.

    Args:
        csv_file_path: Path to the CSV file containing advertising and sales data
        required_columns: List of column names that must be present in the CSV

    Returns:
        pandas DataFrame with validated data

    Raises:
        FileNotFoundError: If the CSV file doesn't exist
        SystemExit: If required columns are missing or other validation errors occur

    Example:
        >>> columns = ['TV Budget ($)', 'Radio Budget ($)', 'Newspaper Budget ($)', 'Sales (units)']
        >>> df = load_and_validate_data('sales_data.csv', columns)
    """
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

        return df

    except FileNotFoundError:
        print(f"\n✗ Error: File not found at path: {csv_file_path}")
        print("Please check the file path and try again.")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ Error loading CSV file: {e}")
        sys.exit(1)


def print_dataset_overview(df: pd.DataFrame) -> None:
    """
    Print comprehensive overview of the dataset including shape and statistics.

    Args:
        df: pandas DataFrame containing the dataset

    Example:
        >>> print_dataset_overview(df)
    """
    print("=" * 80)
    print("ADVERTISING SALES PREDICTION - MULTIVARIATE LINEAR REGRESSION")
    print("ENHANCED ANALYSIS WITH VISUALIZATIONS")
    print("=" * 80)
    print("\n1. DATASET OVERVIEW")
    print("-" * 80)
    print(df)
    print(f"\nDataset Shape: {df.shape[0]} samples, {df.shape[1]} columns")


def print_statistical_summary(df: pd.DataFrame) -> None:
    """
    Print statistical summary of the dataset.

    Args:
        df: pandas DataFrame containing the dataset

    Example:
        >>> print_statistical_summary(df)
    """
    print("\n2. STATISTICAL SUMMARY")
    print("-" * 80)
    print(df.describe())


def analyze_correlations(df: pd.DataFrame) -> pd.DataFrame:
    """
    Analyze and print correlation matrix for the dataset.

    Args:
        df: pandas DataFrame containing the dataset

    Returns:
        Correlation matrix as pandas DataFrame

    Example:
        >>> corr_matrix = analyze_correlations(df)
    """
    print("\n3. CORRELATION ANALYSIS")
    print("-" * 80)
    correlation_matrix = df.corr()
    print(correlation_matrix)
    return correlation_matrix


def prepare_train_test_split(df: pd.DataFrame,
                            feature_columns: List[str],
                            target_column: str,
                            test_size: float = 0.2,
                            random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Prepare features and target, then split into training and testing sets.

    Args:
        df: pandas DataFrame containing the dataset
        feature_columns: List of column names to use as features (X)
        target_column: Column name to use as target (y)
        test_size: Proportion of dataset to include in test split (default: 0.2)
        random_state: Random seed for reproducibility (default: 42)

    Returns:
        Tuple of (X_train, X_test, y_train, y_test)

    Example:
        >>> features = ['TV Budget ($)', 'Radio Budget ($)', 'Newspaper Budget ($)']
        >>> X_train, X_test, y_train, y_test = prepare_train_test_split(df, features, 'Sales (units)')
    """
    X = df[feature_columns]
    y = df[target_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    print(f"\nTraining set: {len(X_train)} samples")
    print(f"Testing set: {len(X_test)} samples")

    return X_train, X_test, y_train, y_test


def train_linear_regression_model(X_train: pd.DataFrame, y_train: pd.Series) -> LinearRegression:
    """
    Train a Linear Regression model on the training data.

    Args:
        X_train: Training features
        y_train: Training target values

    Returns:
        Trained LinearRegression model

    Example:
        >>> model = train_linear_regression_model(X_train, y_train)
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def print_model_coefficients(model: LinearRegression, feature_columns: List[str]) -> None:
    """
    Print model coefficients and the linear regression equation.

    Args:
        model: Trained LinearRegression model
        feature_columns: List of feature column names

    Example:
        >>> print_model_coefficients(model, ['TV Budget ($)', 'Radio Budget ($)', 'Newspaper Budget ($)'])
    """
    print("\n4. MODEL COEFFICIENTS")
    print("-" * 80)
    print(f"Intercept (β₀): {model.intercept_:.4f}")
    print("\nFeature Coefficients:")
    for feature, coef in zip(feature_columns, model.coef_):
        print(f"  {feature:25s}: {coef:8.4f}")

    print("\n5. LINEAR REGRESSION EQUATION")
    print("-" * 80)
    print("Sales = {:.4f}".format(model.intercept_), end="")
    for feature, coef in zip(feature_columns, model.coef_):
        sign = "+" if coef >= 0 else ""
        print(f" {sign} {coef:.4f} × {feature}", end="")
    print()


def evaluate_model_performance(model: LinearRegression,
                              X_train: pd.DataFrame, y_train: pd.Series,
                              X_test: pd.DataFrame, y_test: pd.Series,
                              X: pd.DataFrame, y: pd.Series) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate model performance on training and testing sets with cross-validation.

    Args:
        model: Trained LinearRegression model
        X_train: Training features
        y_train: Training target values
        X_test: Testing features
        y_test: Testing target values
        X: All features (for cross-validation)
        y: All target values (for cross-validation)

    Returns:
        Tuple of (y_train_pred, y_test_pred, y_pred_all)

    Example:
        >>> y_train_pred, y_test_pred, y_pred_all = evaluate_model_performance(
        ...     model, X_train, y_train, X_test, y_test, X, y
        ... )
    """
    # Make predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    y_pred_all = model.predict(X)

    # Cross-validation
    cv_scores = cross_val_score(model, X, y, cv=3, scoring='r2')

    # Print performance metrics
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

    return y_train_pred, y_test_pred, y_pred_all


def analyze_residuals(y: pd.Series, y_pred: np.ndarray) -> np.ndarray:
    """
    Perform residual analysis including normality tests.

    Args:
        y: Actual target values
        y_pred: Predicted target values

    Returns:
        numpy array of residuals

    Example:
        >>> residuals = analyze_residuals(y, y_pred_all)
    """
    residuals = y - y_pred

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

    return residuals


def print_predictions_comparison(X: pd.DataFrame, y: pd.Series,
                                y_pred: np.ndarray, residuals: np.ndarray,
                                feature_columns: List[str]) -> None:
    """
    Print detailed comparison of predictions vs actual values.

    Args:
        X: Feature DataFrame
        y: Actual target values
        y_pred: Predicted target values
        residuals: Residual values
        feature_columns: List of feature column names

    Example:
        >>> print_predictions_comparison(X, y, y_pred_all, residuals, features)
    """
    print("\n8. PREDICTIONS vs ACTUAL (ALL DATA)")
    print("-" * 80)
    comparison_df = pd.DataFrame({
        'TV': X[feature_columns[0]].values,
        'Radio': X[feature_columns[1]].values,
        'Newspaper': X[feature_columns[2]].values,
        'Actual': y.values,
        'Predicted': y_pred,
        'Residual': residuals,
        'Abs Error': np.abs(residuals),
        'Error %': (np.abs(residuals) / y.values * 100)
    })
    print(comparison_df.to_string(index=False))


def analyze_feature_importance(model: LinearRegression, feature_columns: List[str]) -> pd.DataFrame:
    """
    Analyze and display feature importance based on model coefficients.

    Args:
        model: Trained LinearRegression model
        feature_columns: List of feature column names

    Returns:
        DataFrame containing feature importance metrics

    Example:
        >>> importance_df = analyze_feature_importance(model, features)
    """
    print("\n9. FEATURE IMPORTANCE ANALYSIS")
    print("-" * 80)
    feature_importance = pd.DataFrame({
        'Feature': feature_columns,
        'Coefficient': model.coef_,
        'Abs Coefficient': np.abs(model.coef_),
        'Impact per $100': model.coef_ * 100
    }).sort_values('Abs Coefficient', ascending=False)
    print(feature_importance.to_string(index=False))
    return feature_importance


def run_scenario_testing(model: LinearRegression, df: pd.DataFrame,
                        feature_columns: List[str]) -> pd.DataFrame:
    """
    Run comprehensive scenario testing with different budget allocations.

    Args:
        model: Trained LinearRegression model
        df: Original DataFrame (for calculating average values)
        feature_columns: List of feature column names

    Returns:
        DataFrame containing scenario results with predictions and ROI

    Example:
        >>> scenario_df = run_scenario_testing(model, df, features)
    """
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
        'Current Average': [
            df[feature_columns[0]].mean(),
            df[feature_columns[1]].mean(),
            df[feature_columns[2]].mean()
        ]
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

    return scenario_df


def print_optimization_recommendations(model: LinearRegression,
                                      feature_columns: List[str]) -> None:
    """
    Print budget optimization recommendations based on model coefficients.

    Args:
        model: Trained LinearRegression model
        feature_columns: List of feature column names

    Example:
        >>> print_optimization_recommendations(model, features)
    """
    print("\n11. BUDGET OPTIMIZATION RECOMMENDATIONS")
    print("-" * 80)

    print("Marginal Impact Analysis (Additional sales per $1 spent):")
    for feature, coef in sorted(zip(feature_columns, model.coef_), key=lambda x: x[1], reverse=True):
        if coef > 0:
            print(f"  • {feature:25s}: +{coef:.4f} units per $1")
        else:
            print(f"  • {feature:25s}: {coef:.4f} units per $1 (negative impact)")

    print("\nRecommendations:")
    print("  1. Prioritize Radio advertising (highest coefficient: {:.4f})".format(model.coef_[1]))
    print("  2. TV advertising is effective (coefficient: {:.4f})".format(model.coef_[0]))
    print("  3. Reconsider Newspaper advertising (coefficient: {:.4f})".format(model.coef_[2]))


def run_what_if_analysis(model: LinearRegression, df: pd.DataFrame,
                        feature_columns: List[str]) -> None:
    """
    Run what-if analysis for budget reallocation scenarios.

    Args:
        model: Trained LinearRegression model
        df: Original DataFrame (for calculating average values)
        feature_columns: List of feature column names

    Example:
        >>> run_what_if_analysis(model, df, features)
    """
    print("\n12. WHAT-IF ANALYSIS: BUDGET REALLOCATION")
    print("-" * 80)

    # Starting budget (average from data)
    base_budget = {
        'TV': df[feature_columns[0]].mean(),
        'Radio': df[feature_columns[1]].mean(),
        'Newspaper': df[feature_columns[2]].mean()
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


def create_comprehensive_visualizations(df: pd.DataFrame, X: pd.DataFrame, y: pd.Series,
                                       y_pred: np.ndarray, residuals: np.ndarray,
                                       model: LinearRegression,
                                       correlation_matrix: pd.DataFrame,
                                       scenario_df: pd.DataFrame,
                                       feature_columns: List[str],
                                       save_path: str = 'sales_prediction_analysis.png') -> None:
    """
    Create and save comprehensive 12-panel visualization.

    Args:
        df: Original DataFrame
        X: Feature DataFrame
        y: Actual target values
        y_pred: Predicted target values
        residuals: Residual values
        model: Trained LinearRegression model
        correlation_matrix: Correlation matrix DataFrame
        scenario_df: Scenario testing results DataFrame
        feature_columns: List of feature column names
        save_path: Path to save the visualization (default: 'sales_prediction_analysis.png')

    Example:
        >>> create_comprehensive_visualizations(df, X, y, y_pred_all, residuals,
        ...                                      model, corr_matrix, scenario_df, features)
    """
    print("\n" + "=" * 80)
    print("GENERATING VISUALIZATIONS...")
    print("=" * 80)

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
    plt.barh(feature_columns, model.coef_, color=colors, alpha=0.7)
    plt.xlabel('Coefficient Value')
    plt.title('Feature Coefficients (Impact on Sales)', fontsize=12, fontweight='bold')
    plt.axvline(x=0, color='black', linestyle='--', linewidth=0.8)
    plt.grid(axis='x', alpha=0.3)

    # 3. Actual vs Predicted Sales
    ax3 = plt.subplot(3, 4, 3)
    plt.scatter(y, y_pred, alpha=0.6, s=100, edgecolors='black', linewidth=1)
    plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2, label='Perfect Prediction')
    plt.xlabel('Actual Sales (units)')
    plt.ylabel('Predicted Sales (units)')
    plt.title('Actual vs Predicted Sales', fontsize=12, fontweight='bold')
    plt.legend()
    plt.grid(alpha=0.3)

    # 4. Residuals Plot
    ax4 = plt.subplot(3, 4, 4)
    plt.scatter(y_pred, residuals, alpha=0.6, s=100, edgecolors='black', linewidth=1)
    plt.axhline(y=0, color='r', linestyle='--', lw=2)
    plt.xlabel('Predicted Sales (units)')
    plt.ylabel('Residuals')
    plt.title('Residual Plot', fontsize=12, fontweight='bold')
    plt.grid(alpha=0.3)

    # 5. TV Budget vs Sales
    ax5 = plt.subplot(3, 4, 5)
    plt.scatter(df[feature_columns[0]], df['Sales (units)'], alpha=0.6, s=100, edgecolors='black', linewidth=1)
    z = np.polyfit(df[feature_columns[0]], df['Sales (units)'], 1)
    p = np.poly1d(z)
    plt.plot(df[feature_columns[0]], p(df[feature_columns[0]]), "r--", alpha=0.8, linewidth=2)
    plt.xlabel(feature_columns[0])
    plt.ylabel('Sales (units)')
    plt.title(f'{feature_columns[0]} vs Sales\n(Corr: {df[feature_columns[0]].corr(df["Sales (units)"]):.3f})',
              fontsize=12, fontweight='bold')
    plt.grid(alpha=0.3)

    # 6. Radio Budget vs Sales
    ax6 = plt.subplot(3, 4, 6)
    plt.scatter(df[feature_columns[1]], df['Sales (units)'], alpha=0.6, s=100,
                color='orange', edgecolors='black', linewidth=1)
    z = np.polyfit(df[feature_columns[1]], df['Sales (units)'], 1)
    p = np.poly1d(z)
    plt.plot(df[feature_columns[1]], p(df[feature_columns[1]]), "r--", alpha=0.8, linewidth=2)
    plt.xlabel(feature_columns[1])
    plt.ylabel('Sales (units)')
    plt.title(f'{feature_columns[1]} vs Sales\n(Corr: {df[feature_columns[1]].corr(df["Sales (units)"]):.3f})',
              fontsize=12, fontweight='bold')
    plt.grid(alpha=0.3)

    # 7. Newspaper Budget vs Sales
    ax7 = plt.subplot(3, 4, 7)
    plt.scatter(df[feature_columns[2]], df['Sales (units)'], alpha=0.6, s=100,
                color='green', edgecolors='black', linewidth=1)
    z = np.polyfit(df[feature_columns[2]], df['Sales (units)'], 1)
    p = np.poly1d(z)
    plt.plot(df[feature_columns[2]], p(df[feature_columns[2]]), "r--", alpha=0.8, linewidth=2)
    plt.xlabel(feature_columns[2])
    plt.ylabel('Sales (units)')
    plt.title(f'{feature_columns[2]} vs Sales\n(Corr: {df[feature_columns[2]].corr(df["Sales (units)"]):.3f})',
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
    plt.scatter(indices, y_pred, label='Predicted', s=100, alpha=0.7, marker='^',
                edgecolors='black', linewidth=1)
    for i in range(len(y)):
        plt.plot([i, i], [y.iloc[i], y_pred[i]], 'r--', alpha=0.5, linewidth=1)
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
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Comprehensive visualization saved as '{save_path}'")


def create_3d_visualizations(df: pd.DataFrame, feature_columns: List[str],
                            save_path: str = 'sales_prediction_3d_analysis.png') -> None:
    """
    Create and save 3D relationship visualizations.

    Args:
        df: Original DataFrame
        feature_columns: List of feature column names
        save_path: Path to save the visualization (default: 'sales_prediction_3d_analysis.png')

    Example:
        >>> create_3d_visualizations(df, features)
    """
    fig2 = plt.figure(figsize=(16, 6))

    # 3D scatter plot - TV vs Radio vs Sales
    ax3d1 = fig2.add_subplot(131, projection='3d')
    scatter = ax3d1.scatter(df[feature_columns[0]], df[feature_columns[1]], df['Sales (units)'],
                            c=df['Sales (units)'], cmap='viridis', s=100, alpha=0.7,
                            edgecolors='black', linewidth=1)
    ax3d1.set_xlabel(feature_columns[0])
    ax3d1.set_ylabel(feature_columns[1])
    ax3d1.set_zlabel('Sales (units)')
    ax3d1.set_title(f'3D: {feature_columns[0]} vs {feature_columns[1]} vs Sales', fontweight='bold')
    plt.colorbar(scatter, ax=ax3d1, shrink=0.5, label='Sales')

    # 3D scatter plot - TV vs Newspaper vs Sales
    ax3d2 = fig2.add_subplot(132, projection='3d')
    scatter2 = ax3d2.scatter(df[feature_columns[0]], df[feature_columns[2]], df['Sales (units)'],
                             c=df['Sales (units)'], cmap='plasma', s=100, alpha=0.7,
                             edgecolors='black', linewidth=1)
    ax3d2.set_xlabel(feature_columns[0])
    ax3d2.set_ylabel(feature_columns[2])
    ax3d2.set_zlabel('Sales (units)')
    ax3d2.set_title(f'3D: {feature_columns[0]} vs {feature_columns[2]} vs Sales', fontweight='bold')
    plt.colorbar(scatter2, ax=ax3d2, shrink=0.5, label='Sales')

    # 3D scatter plot - Radio vs Newspaper vs Sales
    ax3d3 = fig2.add_subplot(133, projection='3d')
    scatter3 = ax3d3.scatter(df[feature_columns[1]], df[feature_columns[2]], df['Sales (units)'],
                             c=df['Sales (units)'], cmap='coolwarm', s=100, alpha=0.7,
                             edgecolors='black', linewidth=1)
    ax3d3.set_xlabel(feature_columns[1])
    ax3d3.set_ylabel(feature_columns[2])
    ax3d3.set_zlabel('Sales (units)')
    ax3d3.set_title(f'3D: {feature_columns[1]} vs {feature_columns[2]} vs Sales', fontweight='bold')
    plt.colorbar(scatter3, ax=ax3d3, shrink=0.5, label='Sales')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ 3D visualization saved as '{save_path}'")


def print_final_summary(model: LinearRegression, X: pd.DataFrame,
                       y_test: pd.Series, y_test_pred: np.ndarray,
                       best_roi_scenario: Dict, feature_columns: List[str]) -> None:
    """
    Print final analysis summary with key takeaways.

    Args:
        model: Trained LinearRegression model
        X: Feature DataFrame
        y_test: Testing target values
        y_test_pred: Testing predictions
        best_roi_scenario: Dictionary containing best ROI scenario details
        feature_columns: List of feature column names

    Example:
        >>> print_final_summary(model, X, y_test, y_test_pred, best_roi, features)
    """
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE!")
    print("=" * 80)
    print("\nGenerated Files:")
    print("  1. sales_prediction_analysis.png (12-panel comprehensive analysis)")
    print("  2. sales_prediction_3d_analysis.png (3D relationship visualizations)")
    print("\nKey Takeaways:")
    print(f"  • Best performing channel: {feature_columns[np.argmax(np.abs(model.coef_))]}")
    print(f"  • Model R² Score: {r2_score(y_test, y_test_pred):.4f}")
    print(f"  • Average prediction error: {mean_absolute_error(y_test, y_test_pred):.2f} units")
    print(f"  • Best scenario for ROI: {best_roi_scenario['Scenario']}")
    print("=" * 80)


def main():
    """
    Main function to orchestrate the complete sales prediction analysis workflow.

    This function coordinates all steps of the analysis:
    1. Load and validate data from CSV file
    2. Perform exploratory data analysis
    3. Train linear regression model
    4. Evaluate model performance
    5. Run scenario testing
    6. Generate visualizations
    7. Provide optimization recommendations

    Usage:
        python advertising_sales_prediction_mvlr.py <path_to_csv_file>

    Example:
        python advertising_sales_prediction_mvlr.py ad_budget_vs_sales.csv
    """
    # Get CSV file path from command-line argument
    if len(sys.argv) < 2:
        print("\n✗ Error: No CSV file path provided")
        print("\nUsage: python advertising_sales_prediction.py <path_to_csv_file>")
        print("Example: python advertising_sales_prediction.py ad_budget_vs_sales.csv")
        print("Example: python advertising_sales_prediction.py /path/to/your/data.csv")
        sys.exit(1)

    csv_file_path = sys.argv[1].strip().strip('"').strip("'")

    # Define required columns and feature columns
    required_columns = ['TV Budget ($)', 'Radio Budget ($)', 'Newspaper Budget ($)', 'Sales (units)']
    feature_columns = ['TV Budget ($)', 'Radio Budget ($)', 'Newspaper Budget ($)']
    target_column = 'Sales (units)'

    # Load and validate data
    df = load_and_validate_data(csv_file_path, required_columns)

    # Print dataset overview and statistics
    print_dataset_overview(df)
    print_statistical_summary(df)
    correlation_matrix = analyze_correlations(df)

    # Prepare train-test split
    X_train, X_test, y_train, y_test = prepare_train_test_split(
        df, feature_columns, target_column
    )

    # Train model
    model = train_linear_regression_model(X_train, y_train)

    # Print model details
    print_model_coefficients(model, feature_columns)

    # Evaluate model
    X = df[feature_columns]
    y = df[target_column]
    y_train_pred, y_test_pred, y_pred_all = evaluate_model_performance(
        model, X_train, y_train, X_test, y_test, X, y
    )

    # Residual analysis
    residuals = analyze_residuals(y, y_pred_all)

    # Print predictions comparison
    print_predictions_comparison(X, y, y_pred_all, residuals, feature_columns)

    # Feature importance analysis
    analyze_feature_importance(model, feature_columns)

    # Scenario testing
    scenario_df = run_scenario_testing(model, df, feature_columns)

    # Optimization recommendations
    print_optimization_recommendations(model, feature_columns)

    # What-if analysis
    run_what_if_analysis(model, df, feature_columns)

    # Create visualizations
    create_comprehensive_visualizations(
        df, X, y, y_pred_all, residuals, model,
        correlation_matrix, scenario_df, feature_columns
    )
    create_3d_visualizations(df, feature_columns)

    # Final summary
    best_roi = scenario_df.loc[scenario_df['ROI (Sales/Budget)'].idxmax()]
    print_final_summary(model, X, y_test, y_test_pred, best_roi, feature_columns)


if __name__ == "__main__":
    main()
