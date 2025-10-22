"""
Pima Indians Diabetes Neural Network Visualizer
Draws a visual representation of the neural network architecture
"""

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
import numpy as np

def draw_neural_network():
    """
    Draw a detailed visualization of the neural network architecture
    for Pima Indians Diabetes Prediction
    """
    fig, ax = plt.subplots(figsize=(16, 10))
    ax.axis('off')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    # Network architecture
    layer_sizes = [8, 12, 8, 1]
    layer_names = ['Input Layer\n(8 features)', 'Hidden Layer 1\n(12 neurons, ReLU)',
                   'Hidden Layer 2\n(8 neurons, ReLU)', 'Output Layer\n(1 neuron, Sigmoid)']

    # Feature names for input layer
    feature_names = [
        'Pregnancies',
        'Glucose',
        'Blood Pressure',
        'Skin Thickness',
        'Insulin',
        'BMI',
        'Pedigree Function',
        'Age'
    ]

    # Layout parameters
    left_margin = 0.12
    right_margin = 0.88
    bottom_margin = 0.12
    top_margin = 0.88
    layer_spacing = (right_margin - left_margin) / (len(layer_sizes) - 1)

    # Colors for different layers
    colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12']

    # Store neuron positions
    neuron_positions = []

    # Draw connections first (so they appear behind neurons)
    print("Drawing neural network connections...")
    for layer_idx in range(len(layer_sizes) - 1):
        size_current = layer_sizes[layer_idx]
        size_next = layer_sizes[layer_idx + 1]

        x_current = left_margin + layer_idx * layer_spacing
        x_next = left_margin + (layer_idx + 1) * layer_spacing

        v_spacing_current = (top_margin - bottom_margin) / (size_current + 1)
        v_spacing_next = (top_margin - bottom_margin) / (size_next + 1)

        # Determine connection opacity
        num_connections = size_current * size_next
        alpha = 0.08 if num_connections > 60 else 0.15

        for i in range(size_current):
            y_current = bottom_margin + (i + 1) * v_spacing_current
            for j in range(size_next):
                y_next = bottom_margin + (j + 1) * v_spacing_next
                ax.plot([x_current, x_next], [y_current, y_next],
                       'gray', linewidth=0.4, alpha=alpha, zorder=1)

    # Draw neurons
    print("Drawing neurons...")
    for layer_idx, (size, name, color) in enumerate(zip(layer_sizes, layer_names, colors)):
        layer_neurons = []
        x = left_margin + layer_idx * layer_spacing

        # Calculate vertical spacing for this layer
        v_spacing = (top_margin - bottom_margin) / (size + 1)

        # Draw neurons in this layer
        for neuron_idx in range(size):
            y = bottom_margin + (neuron_idx + 1) * v_spacing
            layer_neurons.append((x, y))

            # Draw neuron circle
            if size > 10:
                circle_size = 0.015
                font_size = 8
            else:
                circle_size = 0.022
                font_size = 9

            circle = Circle((x, y), circle_size, color=color, ec='black',
                          linewidth=2, zorder=4)
            ax.add_patch(circle)

            # Add feature labels for input layer
            if layer_idx == 0:
                ax.text(x - 0.095, y, feature_names[neuron_idx],
                       fontsize=10, ha='right', va='center',
                       fontweight='bold', color='#2c3e50')

            # Add output label
            if layer_idx == len(layer_sizes) - 1:
                ax.text(x + 0.10, y, 'Diabetes Risk\n(0 or 1)',
                       fontsize=11, ha='left', va='center',
                       fontweight='bold', color='#2c3e50')

        neuron_positions.append(layer_neurons)

        # Draw layer label at top
        ax.text(x, top_margin + 0.06, name, fontsize=12, ha='center',
               fontweight='bold', color='white',
               bbox=dict(boxstyle='round,pad=0.6', facecolor=color,
                        alpha=0.8, edgecolor='black', linewidth=2))

    # Add title
    title_text = 'Multi-Layer Perceptron for Pima Indians Diabetes Prediction'
    ax.text(0.5, 0.97, title_text, fontsize=18, ha='center',
           fontweight='bold', color='#2c3e50',
           bbox=dict(boxstyle='round,pad=0.8', facecolor='lightblue',
                    alpha=0.3, edgecolor='#2c3e50', linewidth=2))

    # Add model architecture information box
    model_info = (
        "Model Architecture Details:\n\n"
        "• Input: 8 features (patient health metrics)\n"
        "• Hidden Layer 1: 12 neurons with ReLU activation\n"
        "• Hidden Layer 2: 8 neurons with ReLU activation\n"
        "• Output: 1 neuron with Sigmoid activation\n"
        "• Total Parameters: 221\n"
        "  - Layer 1→2: 108 params (8×12 weights + 12 biases)\n"
        "  - Layer 2→3: 104 params (12×8 weights + 8 biases)\n"
        "  - Layer 3→4: 9 params (8×1 weights + 1 bias)\n\n"
        "Compilation Settings:\n"
        "• Optimizer: Adam\n"
        "• Loss: Binary Crossentropy\n"
        "• Metric: Accuracy"
    )

    ax.text(0.5, -0.02, model_info, fontsize=10, ha='center', va='top',
           transform=ax.transAxes,
           bbox=dict(boxstyle='round,pad=1.2', facecolor='#ecf0f1',
                    alpha=0.9, edgecolor='#34495e', linewidth=2),
           family='monospace', color='#2c3e50')

    # Add legend for activation functions
    legend_y = 0.05
    ax.text(0.02, legend_y + 0.06, 'Activation Functions:',
           fontsize=10, fontweight='bold', color='#2c3e50')
    ax.text(0.02, legend_y + 0.03, '• ReLU: Rectified Linear Unit f(x) = max(0, x)',
           fontsize=9, color='#27ae60')
    ax.text(0.02, legend_y, '• Sigmoid: f(x) = 1 / (1 + e^(-x))',
           fontsize=9, color='#e67e22')

    plt.tight_layout()

    # Save the figure
    output_file = 'pima_diabetes_neural_network.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"\n✓ Neural network visualization saved as: {output_file}")

    plt.show()

    return fig

def main():
    """Main function to create the visualization"""
    print("=" * 70)
    print("Pima Indians Diabetes Neural Network Visualizer")
    print("=" * 70)
    print("\nCreating neural network architecture diagram...")
    print(f"\nNetwork Structure:")
    print(f"  Input Layer:    8 neurons (8 patient features)")
    print(f"  Hidden Layer 1: 12 neurons (ReLU activation)")
    print(f"  Hidden Layer 2: 8 neurons (ReLU activation)")
    print(f"  Output Layer:   1 neuron (Sigmoid activation)")
    print(f"\n  Total Parameters: 221")
    print(f"  Problem Type: Binary Classification")
    print(f"  Task: Predict diabetes onset (Yes/No)")

    # Draw the network
    draw_neural_network()

    print("\n" + "=" * 70)
    print("Visualization Complete!")
    print("=" * 70)

if __name__ == "__main__":
    main()
