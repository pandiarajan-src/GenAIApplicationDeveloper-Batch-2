#!/usr/bin/env python3
"""
House Price Prediction 3D Visualization
This script trains a linear regression model on house price data and creates
a 3D visualization showing the relationship between square feet, bedrooms, and price.

Usage: python house_price_prediction_3d_plot.py <path_to_csv_file>
Example: python house_price_prediction_3d_plot.py ./data/home.csv
"""

import sys
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def load_data(csv_file):
    """
    Load house price data from CSV file.

    Args:
        csv_file (str): Path to CSV file

    Returns:
        pd.DataFrame: Loaded data
    """
    try:
        # Load CSV file without header (based on the data structure)
        data = pd.read_csv(csv_file, header=None, names=['square_feet', 'bedrooms', 'price'])
        print(f"Data loaded successfully from {csv_file}")
        print(f"Number of records: {len(data)}")
        print(f"\nData summary:")
        print(data.describe())
        return data
    except FileNotFoundError:
        print(f"Error: File '{csv_file}' not found.")
        sys.exit(1)
    except Exception as e:
        print(f"Error loading data: {e}")
        sys.exit(1)


def train_model(X_train, y_train):
    """
    Train a linear regression model.

    Args:
        X_train: Training features
        y_train: Training target

    Returns:
        LinearRegression: Trained model
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """
    Evaluate model performance.

    Args:
        model: Trained model
        X_test: Test features
        y_test: Test target
    """
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print(f"\nModel Performance:")
    print(f"Mean Squared Error: ${mse:,.2f}")
    print(f"Root Mean Squared Error: ${rmse:,.2f}")
    print(f"R² Score: {r2:.4f}")

    return y_pred


def create_3d_plot(model, X, y, data):
    """
    Create 3D visualization of house price prediction.

    Args:
        model: Trained model
        X: Feature data
        y: Target data
        data: Original dataframe
    """
    # Create figure and 3D axis
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')

    # Create mesh grid for the prediction surface
    square_feet_range = np.linspace(data['square_feet'].min(), data['square_feet'].max(), 50)
    bedrooms_range = np.linspace(data['bedrooms'].min(), data['bedrooms'].max(), 50)
    square_feet_mesh, bedrooms_mesh = np.meshgrid(square_feet_range, bedrooms_range)

    # Predict prices for the mesh grid
    mesh_features = np.c_[square_feet_mesh.ravel(), bedrooms_mesh.ravel()]
    price_mesh = model.predict(mesh_features)
    price_mesh = price_mesh.reshape(square_feet_mesh.shape)

    # Plot the prediction surface
    surface = ax.plot_surface(square_feet_mesh, bedrooms_mesh, price_mesh,
                              cmap='viridis', alpha=0.7, edgecolor='none')

    # Plot actual data points
    ax.scatter(data['square_feet'], data['bedrooms'], data['price'],
              c='red', marker='o', s=50, label='Actual Data', depthshade=True)

    # Set labels and title
    ax.set_xlabel('Square Feet', fontsize=12, labelpad=10)
    ax.set_ylabel('Number of Bedrooms', fontsize=12, labelpad=10)
    ax.set_zlabel('Price ($)', fontsize=12, labelpad=10)
    ax.set_title('House Price Prediction - 3D Visualization\nLinear Regression Model',
                 fontsize=14, fontweight='bold', pad=20)

    # Add colorbar
    cbar = fig.colorbar(surface, ax=ax, shrink=0.5, aspect=5)
    cbar.set_label('Predicted Price ($)', rotation=270, labelpad=20, fontsize=10)

    # Set viewing angle for better perspective
    ax.view_init(elev=20, azim=45)

    # Add legend
    ax.legend(loc='upper left', fontsize=10)

    # Add grid
    ax.grid(True, alpha=0.3)

    # Display model coefficients on the plot
    coef_text = f'Model: Price = {model.intercept_:,.0f} + {model.coef_[0]:,.2f}×SqFt + {model.coef_[1]:,.2f}×Bedrooms'
    fig.text(0.5, 0.02, coef_text, ha='center', fontsize=10,
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()

    return fig, ax


def create_additional_plots(data, model, X_test, y_test, y_pred):
    """
    Create additional 2D plots for better understanding.

    Args:
        data: Original dataframe
        model: Trained model
        X_test: Test features
        y_test: Test target
        y_pred: Predicted values
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Plot 1: Actual vs Predicted Prices
    axes[0, 0].scatter(y_test, y_pred, alpha=0.6, c='blue')
    axes[0, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
                    'r--', lw=2, label='Perfect Prediction')
    axes[0, 0].set_xlabel('Actual Price ($)', fontsize=10)
    axes[0, 0].set_ylabel('Predicted Price ($)', fontsize=10)
    axes[0, 0].set_title('Actual vs Predicted Prices', fontsize=11, fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Plot 2: Price vs Square Feet
    axes[0, 1].scatter(data['square_feet'], data['price'], alpha=0.6, c='green')
    axes[0, 1].set_xlabel('Square Feet', fontsize=10)
    axes[0, 1].set_ylabel('Price ($)', fontsize=10)
    axes[0, 1].set_title('Price vs Square Feet', fontsize=11, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)

    # Plot 3: Price vs Bedrooms
    axes[1, 0].scatter(data['bedrooms'], data['price'], alpha=0.6, c='orange')
    axes[1, 0].set_xlabel('Number of Bedrooms', fontsize=10)
    axes[1, 0].set_ylabel('Price ($)', fontsize=10)
    axes[1, 0].set_title('Price vs Number of Bedrooms', fontsize=11, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)

    # Plot 4: Residuals
    residuals = y_test - y_pred
    axes[1, 1].scatter(y_pred, residuals, alpha=0.6, c='purple')
    axes[1, 1].axhline(y=0, color='r', linestyle='--', lw=2)
    axes[1, 1].set_xlabel('Predicted Price ($)', fontsize=10)
    axes[1, 1].set_ylabel('Residuals ($)', fontsize=10)
    axes[1, 1].set_title('Residual Plot', fontsize=11, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()

    return fig


def main():
    """Main function to execute the house price prediction and visualization."""

    # Check command line arguments
    if len(sys.argv) != 2:
        print("Usage: python house_price_prediction_3d_plot.py <path_to_csv_file>")
        print("Example: python house_price_prediction_3d_plot.py ./data/home.csv")
        sys.exit(1)

    csv_file = sys.argv[1]

    print("=" * 70)
    print("House Price Prediction - 3D Visualization")
    print("=" * 70)

    # Load data
    data = load_data(csv_file)

    # Prepare features and target
    X = data[['square_feet', 'bedrooms']].values
    y = data['price'].values

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    print(f"\nTraining set size: {len(X_train)}")
    print(f"Testing set size: {len(X_test)}")

    # Train model
    print("\nTraining Linear Regression model...")
    model = train_model(X_train, y_train)

    # Print model coefficients
    print(f"\nModel Coefficients:")
    print(f"Intercept: ${model.intercept_:,.2f}")
    print(f"Square Feet Coefficient: ${model.coef_[0]:,.2f} per sq ft")
    print(f"Bedrooms Coefficient: ${model.coef_[1]:,.2f} per bedroom")

    # Evaluate model
    y_pred = evaluate_model(model, X_test, y_test)

    # Create 3D visualization
    print("\nGenerating 3D visualization...")
    fig_3d, ax_3d = create_3d_plot(model, X, y, data)

    # Create additional 2D plots
    print("Generating additional analysis plots...")
    fig_2d = create_additional_plots(data, model, X_test, y_test, y_pred)

    # Show all plots
    print("\nDisplaying plots...")
    print("Close the plot windows to exit the program.")
    plt.show()

    print("\n" + "=" * 70)
    print("Visualization complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
