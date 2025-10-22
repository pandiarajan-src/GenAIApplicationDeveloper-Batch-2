"""
Pima Indians Diabetes Prediction using Neural Network
This program builds, trains, and visualizes a neural network for diabetes prediction.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import argparse
import os
import sys

# Validate the CSV file
def validate_csv_file(filepath):
    """
    Validate the CSV file path and contents for Pima Indians diabetes dataset

    Expected format:
    - 9 columns (8 features + 1 target)
    - Features: Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age
    - Target: Outcome (0 or 1)
    - All values should be numeric
    """
    # Check if file exists
    if not os.path.exists(filepath):
        print(f"ERROR: File not found: {filepath}")
        return False

    # Check if it's a file (not a directory)
    if not os.path.isfile(filepath):
        print(f"ERROR: Path is not a file: {filepath}")
        return False

    # Check file extension
    if not filepath.lower().endswith('.csv'):
        print(f"ERROR: File must be a CSV file (got: {filepath})")
        return False

    # Try to read and validate the CSV contents
    try:
        # Read the CSV file
        df = pd.read_csv(filepath, header=None)

        # Check number of columns
        if df.shape[1] != 9:
            print(f"ERROR: Expected 9 columns, found {df.shape[1]} columns")
            print(f"Expected format: 8 feature columns + 1 target column")
            return False

        # Check if file is empty
        if df.shape[0] == 0:
            print(f"ERROR: CSV file is empty")
            return False

        # Check if all values are numeric
        non_numeric_cols = []
        for col_idx in range(df.shape[1]):
            if not pd.api.types.is_numeric_dtype(df.iloc[:, col_idx]):
                # Try to convert to numeric
                try:
                    pd.to_numeric(df.iloc[:, col_idx], errors='raise')
                except:
                    non_numeric_cols.append(col_idx)

        if non_numeric_cols:
            print(f"ERROR: Non-numeric values found in columns: {non_numeric_cols}")
            print(f"All columns must contain numeric values")
            return False

        # Check for target column values (should be 0 or 1)
        target_col = df.iloc[:, 8]
        unique_targets = target_col.unique()
        if not all(val in [0, 1, 0.0, 1.0] for val in unique_targets):
            print(f"ERROR: Target column (column 9) should only contain 0 or 1")
            print(f"Found values: {unique_targets}")
            return False

        # Check for reasonable data ranges (basic sanity checks)
        # Pregnancies should be non-negative
        if (df.iloc[:, 0] < 0).any():
            print(f"WARNING: Negative values found in Pregnancies column")

        # Glucose, BMI should be positive
        if (df.iloc[:, 1] <= 0).any():
            print(f"WARNING: Non-positive values found in Glucose column")

        if (df.iloc[:, 5] <= 0).any():
            print(f"WARNING: Non-positive values found in BMI column")

        print(f"File validation successful!")
        print(f"  - File: {filepath}")
        print(f"  - Rows: {df.shape[0]}")
        print(f"  - Columns: {df.shape[1]}")
        print(f"  - Target distribution: {dict(target_col.value_counts())}")

        return True

    except pd.errors.EmptyDataError:
        print(f"ERROR: CSV file is empty or corrupted")
        return False
    except pd.errors.ParserError as e:
        print(f"ERROR: Failed to parse CSV file: {e}")
        return False
    except Exception as e:
        print(f"ERROR: Unexpected error while validating file: {e}")
        return False

# Load and prepare the dataset
def load_data(filename):
    """Load and split the dataset into features and target"""
    # Load dataset
    dataset = pd.read_csv(filename, header=None)

    # Column names based on Pima Indians diabetes dataset
    column_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
                    'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
    dataset.columns = column_names

    print("\nDataset Info:")
    print(f"Shape: {dataset.shape}")
    print(f"\nFirst few rows:\n{dataset.head()}")
    print(f"\nDataset Statistics:\n{dataset.describe()}")

    # Split into input (X) and output (y) variables
    X = dataset.iloc[:, 0:8].values
    y = dataset.iloc[:, 8].values

    return X, y, dataset

# Build the neural network model
def build_model(input_dim=8):
    """Build a Multi-Layer Perceptron for diabetes prediction"""
    model = Sequential()
    model.add(Dense(12, input_dim=input_dim, activation='relu', name='Hidden_Layer_1'))
    model.add(Dense(8, activation='relu', name='Hidden_Layer_2'))
    model.add(Dense(1, activation='sigmoid', name='Output_Layer'))

    # Compile model
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

    return model

# Visualize the neural network architecture
def visualize_neural_network(model, save_path='pima_diabetes_neural_network.png'):
    """
    Draw a detailed visualization of the neural network architecture
    """
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.axis('off')

    # Network architecture
    layer_sizes = [8, 12, 8, 1]
    layer_names = ['Input Layer\n(8 features)', 'Hidden Layer 1\n(12 neurons)',
                   'Hidden Layer 2\n(8 neurons)', 'Output Layer\n(1 neuron)']
    activations = ['Input Features', 'ReLU', 'ReLU', 'Sigmoid']

    # Feature names
    feature_names = ['Pregnancies', 'Glucose', 'Blood Pressure', 'Skin Thickness',
                     'Insulin', 'BMI', 'Pedigree Func', 'Age']

    # Layout parameters
    left_margin = 0.1
    right_margin = 0.9
    bottom_margin = 0.1
    top_margin = 0.9
    layer_spacing = (right_margin - left_margin) / (len(layer_sizes) - 1)

    # Colors for different layers
    colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12']

    # Draw neurons and connections
    neuron_positions = []

    for layer_idx, (size, name, activation, color) in enumerate(zip(layer_sizes, layer_names, activations, colors)):
        layer_neurons = []
        x = left_margin + layer_idx * layer_spacing

        # Calculate vertical spacing for this layer
        v_spacing = (top_margin - bottom_margin) / (size + 1)

        # Draw neurons in this layer
        for neuron_idx in range(size):
            y = bottom_margin + (neuron_idx + 1) * v_spacing
            layer_neurons.append((x, y))

            # Draw neuron circle
            circle_size = 0.015 if size > 10 else 0.02
            circle = plt.Circle((x, y), circle_size, color=color, ec='black', linewidth=2, zorder=4)
            ax.add_patch(circle)

            # Add feature labels for input layer
            if layer_idx == 0:
                ax.text(x - 0.08, y, feature_names[neuron_idx],
                       fontsize=9, ha='right', va='center', fontweight='bold')

            # Add output label
            if layer_idx == len(layer_sizes) - 1:
                ax.text(x + 0.08, y, 'Diabetes\nPrediction',
                       fontsize=10, ha='left', va='center', fontweight='bold')

        neuron_positions.append(layer_neurons)

        # Draw layer label
        ax.text(x, top_margin + 0.05, name, fontsize=11, ha='center',
               fontweight='bold', bbox=dict(boxstyle='round,pad=0.5', facecolor=color, alpha=0.3))

        # Draw activation function label
        if layer_idx > 0:
            ax.text(x, bottom_margin - 0.05, f'Activation: {activation}',
                   fontsize=9, ha='center', style='italic', color=color)

    # Draw connections between layers
    for layer_idx in range(len(neuron_positions) - 1):
        current_layer = neuron_positions[layer_idx]
        next_layer = neuron_positions[layer_idx + 1]

        # Determine alpha based on number of connections
        num_connections = len(current_layer) * len(next_layer)
        alpha = 0.15 if num_connections > 50 else 0.3

        for x1, y1 in current_layer:
            for x2, y2 in next_layer:
                # Draw connection line
                ax.plot([x1, x2], [y1, y2], 'gray', linewidth=0.5, alpha=alpha, zorder=1)

    # Add title and model information
    plt.title('Neural Network Architecture for Pima Indians Diabetes Prediction',
             fontsize=16, fontweight='bold', pad=20)

    # Add model info box
    model_info = (
        f"Model: Multi-Layer Perceptron (MLP)\n"
        f"Input Features: 8\n"
        f"Hidden Layers: 2 (12 and 8 neurons)\n"
        f"Output: Binary Classification (0: No Diabetes, 1: Diabetes)\n"
        f"Optimizer: Adam\n"
        f"Loss Function: Binary Crossentropy"
    )

    ax.text(0.5, -0.15, model_info, fontsize=10, ha='center', va='top',
           transform=ax.transAxes, bbox=dict(boxstyle='round,pad=1',
           facecolor='lightgray', alpha=0.8))

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nNeural network visualization saved as: {save_path}")
    plt.show()

    return fig

# Plot training history
def plot_training_history(history, save_path='pima_diabetes_training_history.png'):
    """Plot training and validation accuracy/loss"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Plot accuracy
    ax1.plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    ax1.set_title('Model Accuracy', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.legend(loc='lower right')
    ax1.grid(True, alpha=0.3)

    # Plot loss
    ax2.plot(history.history['loss'], label='Training Loss', linewidth=2)
    ax2.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    ax2.set_title('Model Loss', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Training history saved as: {save_path}")
    plt.show()

# Plot ROC curve
def plot_roc_curve(y_test, y_pred_proba, save_path='pima_diabetes_roc_curve.png'):
    """Plot ROC curve for model evaluation"""
    fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2,
             label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"ROC curve saved as: {save_path}")
    plt.show()

# Plot confusion matrix
def plot_confusion_matrix(y_test, y_pred, save_path='pima_diabetes_confusion_matrix.png'):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap='Blues')
    plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
    plt.colorbar()

    classes = ['No Diabetes', 'Diabetes']
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, fontsize=11)
    plt.yticks(tick_marks, classes, fontsize=11)

    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=16, fontweight='bold')

    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Confusion matrix saved as: {save_path}")
    plt.show()

# Main execution
def main():
    """Main function to execute the complete workflow"""
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description='Pima Indians Diabetes Prediction using Neural Network',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:
  python pima_diabetes_neural_network.py --file pima-indians-diabetes.csv
  python pima_diabetes_neural_network.py -f /path/to/dataset.csv

Expected CSV format:
  - 9 columns (no header)
  - Columns 1-8: Features (Pregnancies, Glucose, BloodPressure, SkinThickness,
                           Insulin, BMI, DiabetesPedigreeFunction, Age)
  - Column 9: Target (Outcome: 0 or 1)
  - All values must be numeric
        """
    )
    parser.add_argument(
        '--file', '-f',
        type=str,
        required=True,
        help='Path to the CSV file containing the Pima Indians diabetes dataset'
    )

    args = parser.parse_args()
    csv_filepath = args.file

    print("=" * 70)
    print("Pima Indians Diabetes Prediction - Neural Network")
    print("=" * 70)

    # Validate the CSV file
    print("\nValidating CSV file...")
    if not validate_csv_file(csv_filepath):
        print("\nValidation failed. Please check the file and try again.")
        sys.exit(1)

    # Load dataset
    print("\nLoading dataset...")
    X, y, dataset = load_data(csv_filepath)

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"\nTraining set size: {X_train.shape[0]}")
    print(f"Testing set size: {X_test.shape[0]}")

    # Build the model
    print("\n" + "=" * 70)
    print("Building Neural Network Model")
    print("=" * 70)
    model = build_model(input_dim=8)

    # Display model summary
    print("\nModel Summary:")
    model.summary()

    # Visualize the neural network architecture
    print("\n" + "=" * 70)
    print("Visualizing Neural Network Architecture")
    print("=" * 70)
    visualize_neural_network(model)

    # Train the model
    print("\n" + "=" * 70)
    print("Training Neural Network")
    print("=" * 70)
    history = model.fit(X_train, y_train,
                       validation_data=(X_test, y_test),
                       epochs=150,
                       batch_size=10,
                       verbose=1)

    # Evaluate the model
    print("\n" + "=" * 70)
    print("Evaluating Model Performance")
    print("=" * 70)

    # Make predictions
    y_pred_proba = model.predict(X_test).ravel()
    y_pred = (y_pred_proba > 0.5).astype(int)

    # Calculate accuracy
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest Accuracy: {accuracy * 100:.2f}%")
    print(f"Test Loss: {loss:.4f}")

    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['No Diabetes', 'Diabetes']))

    # Plot training history
    plot_training_history(history)

    # Plot ROC curve
    plot_roc_curve(y_test, y_pred_proba)

    # Plot confusion matrix
    plot_confusion_matrix(y_test, y_pred)

    print("\n" + "=" * 70)
    print("Analysis Complete!")
    print("=" * 70)
    print("\nGenerated Files:")
    print("1. pima_diabetes_neural_network.png - Network architecture visualization")
    print("2. pima_diabetes_training_history.png - Training accuracy and loss curves")
    print("3. pima_diabetes_roc_curve.png - ROC curve for model evaluation")
    print("4. pima_diabetes_confusion_matrix.png - Confusion matrix")
    print("5. pima-indians-diabetes.csv - Dataset file")

if __name__ == "__main__":
    main()
