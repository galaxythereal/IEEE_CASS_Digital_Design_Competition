#!/usr/bin/env python3
"""
IEEE CASS 2025 - LeNet-5 CNN Training for FPGA Implementation
==============================================================

This script trains a LeNet-5 CNN on the MNIST dataset following the 
architecture specified in the reference paper for FPGA implementation.

Architecture:
    Input (28x28x1) -> CONV1 (5x5, 6 filters) -> ReLU -> MaxPool(2x2)
                    -> CONV2 (5x5, 16 filters) -> ReLU -> MaxPool(2x2)
                    -> Flatten (256) -> FC1 (120) -> ReLU
                    -> FC2 (84) -> ReLU -> FC3 (10) -> Softmax

Target: >98% accuracy on MNIST test set

For Google Colab: Upload this file and run cells, or convert to notebook format.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import os
import struct

# ============================================================================
# CONFIGURATION
# ============================================================================

CONFIG = {
    'epochs': 15,
    'batch_size': 128,
    'learning_rate': 0.001,
    'target_accuracy': 0.98,
    'quantization_bits': 7,  # Q3.4 fixed-point format per reference paper
    'output_dir': './weights_export'
}

# ============================================================================
# DATA LOADING AND PREPROCESSING
# ============================================================================

def load_mnist_data():
    """
    Load and preprocess MNIST dataset.
    
    Returns:
        Tuple of (x_train, y_train, x_test, y_test)
        Images normalized to [0, 1] and reshaped to (N, 28, 28, 1)
    """
    print("Loading MNIST dataset...")
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    
    # Normalize pixel values to [0, 1]
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    
    # Reshape to add channel dimension (28, 28) -> (28, 28, 1)
    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)
    
    print(f"Training samples: {x_train.shape[0]}")
    print(f"Test samples: {x_test.shape[0]}")
    print(f"Image shape: {x_train.shape[1:]}")
    
    return x_train, y_train, x_test, y_test

def visualize_samples(x_data, y_data, num_samples=10):
    """Display sample images from the dataset."""
    plt.figure(figsize=(15, 2))
    for i in range(num_samples):
        plt.subplot(1, num_samples, i + 1)
        plt.imshow(x_data[i].squeeze(), cmap='gray')
        plt.title(f'Label: {y_data[i]}')
        plt.axis('off')
    plt.tight_layout()
    plt.savefig('mnist_samples.png', dpi=150)
    plt.show()
    print("Saved sample visualization to 'mnist_samples.png'")

# ============================================================================
# LENET-5 MODEL DEFINITION
# ============================================================================

def build_lenet5_model():
    """
    Build LeNet-5 CNN architecture per reference paper specifications.
    
    Architecture follows the paper exactly:
    - CONV1: 6 filters, 5x5 kernel, valid padding
    - MaxPool1: 2x2, stride 2
    - CONV2: 16 filters, 5x5 kernel, valid padding  
    - MaxPool2: 2x2, stride 2
    - FC1: 120 neurons
    - FC2: 84 neurons
    - FC3: 10 neurons (output)
    
    All hidden layers use ReLU activation (as recommended in paper for
    faster convergence and simpler hardware implementation).
    
    Returns:
        Compiled Keras model
    """
    model = models.Sequential([
        # Input layer - 28x28x1 grayscale images
        layers.InputLayer(input_shape=(28, 28, 1)),
        
        # CONV1: 6 filters, 5x5 kernel
        # Output: (28-5+1) x (28-5+1) x 6 = 24x24x6
        layers.Conv2D(
            filters=6, 
            kernel_size=(5, 5), 
            strides=(1, 1),
            padding='valid',
            activation='relu',
            name='conv1',
            kernel_initializer='he_normal'
        ),
        
        # MAXPOOL1: 2x2 pooling
        # Output: 12x12x6
        layers.MaxPooling2D(
            pool_size=(2, 2), 
            strides=(2, 2),
            name='pool1'
        ),
        
        # CONV2: 16 filters, 5x5 kernel
        # Output: (12-5+1) x (12-5+1) x 16 = 8x8x16
        layers.Conv2D(
            filters=16, 
            kernel_size=(5, 5), 
            strides=(1, 1),
            padding='valid',
            activation='relu',
            name='conv2',
            kernel_initializer='he_normal'
        ),
        
        # MAXPOOL2: 2x2 pooling
        # Output: 4x4x16 = 256 features
        layers.MaxPooling2D(
            pool_size=(2, 2), 
            strides=(2, 2),
            name='pool2'
        ),
        
        # Flatten layer
        # Output: 256
        layers.Flatten(name='flatten'),
        
        # FC1: 256 -> 120
        layers.Dense(
            units=120, 
            activation='relu',
            name='fc1',
            kernel_initializer='he_normal'
        ),
        
        # FC2: 120 -> 84
        layers.Dense(
            units=84, 
            activation='relu',
            name='fc2',
            kernel_initializer='he_normal'
        ),
        
        # FC3 (Output): 84 -> 10
        layers.Dense(
            units=10, 
            activation='softmax',
            name='fc3',
            kernel_initializer='he_normal'
        )
    ], name='LeNet5')
    
    return model

def compile_model(model):
    """
    Compile the model with optimizer and loss function.
    
    Uses:
    - Adam optimizer (better than SGD for this task)
    - Sparse categorical crossentropy (per paper, Eq. 5)
    """
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=CONFIG['learning_rate']),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

def print_model_summary(model):
    """Print model architecture and parameter count."""
    model.summary()
    
    # Calculate total parameters per layer
    print("\n" + "="*60)
    print("PARAMETER COUNT PER LAYER (for FPGA memory allocation)")
    print("="*60)
    
    total_params = 0
    for layer in model.layers:
        if hasattr(layer, 'kernel'):
            weights = layer.get_weights()
            if weights:
                kernel_params = np.prod(weights[0].shape)
                bias_params = np.prod(weights[1].shape) if len(weights) > 1 else 0
                layer_params = kernel_params + bias_params
                total_params += layer_params
                print(f"{layer.name:15} | Weights: {weights[0].shape} | "
                      f"Bias: {weights[1].shape if len(weights) > 1 else 'N/A':15} | "
                      f"Total: {layer_params:,}")
    
    print("="*60)
    print(f"TOTAL TRAINABLE PARAMETERS: {total_params:,}")
    print(f"Memory required (float32): {total_params * 4 / 1024:.2f} KB")
    print(f"Memory required (7-bit fixed): {total_params * 7 / 8 / 1024:.2f} KB")
    print("="*60)

# ============================================================================
# MODEL TRAINING
# ============================================================================

def train_model(model, x_train, y_train, x_test, y_test):
    """
    Train the LeNet-5 model on MNIST.
    
    Returns:
        Training history
    """
    print("\n" + "="*60)
    print("STARTING MODEL TRAINING")
    print("="*60)
    
    # Callbacks for training
    callbacks = [
        # Early stopping if accuracy plateaus
        keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        # Reduce learning rate on plateau
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1
        )
    ]
    
    # Train the model
    history = model.fit(
        x_train, y_train,
        epochs=CONFIG['epochs'],
        batch_size=CONFIG['batch_size'],
        validation_data=(x_test, y_test),
        callbacks=callbacks,
        verbose=1
    )
    
    return history

def evaluate_model(model, x_test, y_test):
    """
    Evaluate model on test set.
    
    Returns:
        Tuple of (test_loss, test_accuracy)
    """
    print("\n" + "="*60)
    print("EVALUATING MODEL ON TEST SET")
    print("="*60)
    
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    
    if test_accuracy >= CONFIG['target_accuracy']:
        print(f"✓ TARGET ACHIEVED: Accuracy >= {CONFIG['target_accuracy']*100}%")
    else:
        print(f"✗ Below target. Need {CONFIG['target_accuracy']*100}% accuracy")
    
    return test_loss, test_accuracy

def plot_training_history(history):
    """Plot training curves for accuracy and loss."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Accuracy plot
    axes[0].plot(history.history['accuracy'], label='Training', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], label='Validation', linewidth=2)
    axes[0].axhline(y=CONFIG['target_accuracy'], color='r', linestyle='--', 
                    label=f'Target ({CONFIG["target_accuracy"]*100}%)')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_title('Model Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Loss plot
    axes[1].plot(history.history['loss'], label='Training', linewidth=2)
    axes[1].plot(history.history['val_loss'], label='Validation', linewidth=2)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('Model Loss (Cross-Entropy)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=150)
    plt.show()
    print("Saved training curves to 'training_curves.png'")

# ============================================================================
# FIXED-POINT QUANTIZATION
# ============================================================================

def float_to_fixed_point(value, total_bits=7, frac_bits=4):
    """
    Convert floating point value to fixed-point representation (Q3.4 format).
    
    Per reference paper: 7-bit fixed-point (3 integer bits, 4 fractional bits)
    Range: [-8, 7.9375] with resolution of 0.0625
    
    Args:
        value: Float value to convert
        total_bits: Total bits (including sign)
        frac_bits: Number of fractional bits
        
    Returns:
        Fixed-point integer representation
    """
    int_bits = total_bits - frac_bits - 1  # -1 for sign bit
    
    # Calculate range
    max_val = (2 ** (total_bits - 1) - 1) / (2 ** frac_bits)
    min_val = -(2 ** (total_bits - 1)) / (2 ** frac_bits)
    
    # Clamp value to representable range
    clamped = np.clip(value, min_val, max_val)
    
    # Scale to fixed-point
    fixed = np.round(clamped * (2 ** frac_bits)).astype(np.int8)
    
    return fixed

def fixed_to_float(fixed_val, frac_bits=4):
    """Convert fixed-point back to float for verification."""
    return fixed_val / (2 ** frac_bits)

def quantize_weights(model, total_bits=7, frac_bits=4):
    """
    Quantize all model weights to fixed-point format.
    
    Args:
        model: Trained Keras model
        total_bits: Total bits for fixed-point representation
        frac_bits: Number of fractional bits
        
    Returns:
        Dictionary with quantized weights and statistics
    """
    print("\n" + "="*60)
    print(f"QUANTIZING WEIGHTS TO {total_bits}-BIT FIXED-POINT (Q{total_bits-frac_bits-1}.{frac_bits})")
    print("="*60)
    
    quantized_weights = {}
    statistics = {}
    
    for layer in model.layers:
        if hasattr(layer, 'kernel') and layer.get_weights():
            weights = layer.get_weights()
            layer_name = layer.name
            
            # Quantize kernel weights
            kernel = weights[0]
            kernel_fixed = float_to_fixed_point(kernel, total_bits, frac_bits)
            
            # Quantize biases
            bias = weights[1] if len(weights) > 1 else None
            bias_fixed = float_to_fixed_point(bias, total_bits, frac_bits) if bias is not None else None
            
            # Store quantized weights
            quantized_weights[layer_name] = {
                'kernel': kernel_fixed,
                'bias': bias_fixed,
                'kernel_shape': kernel.shape,
                'bias_shape': bias.shape if bias is not None else None
            }
            
            # Calculate quantization error
            kernel_reconstructed = fixed_to_float(kernel_fixed, frac_bits)
            kernel_error = np.mean(np.abs(kernel - kernel_reconstructed))
            
            statistics[layer_name] = {
                'original_range': (kernel.min(), kernel.max()),
                'quantized_range': (kernel_fixed.min(), kernel_fixed.max()),
                'mean_abs_error': kernel_error,
                'num_params': np.prod(kernel.shape) + (np.prod(bias.shape) if bias is not None else 0)
            }
            
            print(f"\n{layer_name}:")
            print(f"  Original range: [{kernel.min():.4f}, {kernel.max():.4f}]")
            print(f"  Quantized range: [{kernel_fixed.min()}, {kernel_fixed.max()}] (fixed-point)")
            print(f"  Mean absolute error: {kernel_error:.6f}")
    
    return quantized_weights, statistics

def evaluate_quantized_model(model, quantized_weights, x_test, y_test, frac_bits=4):
    """
    Evaluate model accuracy with quantized weights.
    
    This simulates the FPGA inference by using quantized weights.
    """
    print("\n" + "="*60)
    print("EVALUATING QUANTIZED MODEL")
    print("="*60)
    
    # Create a copy of the model
    quantized_model = keras.models.clone_model(model)
    quantized_model.set_weights(model.get_weights())
    
    # Replace weights with quantized versions
    for layer in quantized_model.layers:
        if layer.name in quantized_weights:
            q_weights = quantized_weights[layer.name]
            
            # Convert fixed-point back to float for Keras
            kernel_float = fixed_to_float(q_weights['kernel'], frac_bits)
            bias_float = fixed_to_float(q_weights['bias'], frac_bits) if q_weights['bias'] is not None else None
            
            if bias_float is not None:
                layer.set_weights([kernel_float, bias_float])
            else:
                layer.set_weights([kernel_float])
    
    # Compile and evaluate
    quantized_model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    q_loss, q_accuracy = quantized_model.evaluate(x_test, y_test, verbose=0)
    
    print(f"Quantized Test Loss: {q_loss:.4f}")
    print(f"Quantized Test Accuracy: {q_accuracy:.4f} ({q_accuracy*100:.2f}%)")
    
    return q_accuracy, quantized_model

# ============================================================================
# WEIGHT EXPORT FOR FPGA
# ============================================================================

def export_weights_to_mem(quantized_weights, output_dir):
    """
    Export quantized weights to .mem files for Verilog $readmemh().
    
    File format: One hex value per line (signed 2's complement)
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "="*60)
    print(f"EXPORTING WEIGHTS TO VERILOG .MEM FILES")
    print(f"Output directory: {output_dir}")
    print("="*60)
    
    for layer_name, weights in quantized_weights.items():
        # Export kernel weights
        kernel = weights['kernel']
        kernel_flat = kernel.flatten()
        
        # Convert to unsigned for hex representation (2's complement)
        kernel_unsigned = kernel_flat.astype(np.uint8) & 0x7F  # 7-bit mask
        
        kernel_file = os.path.join(output_dir, f'weights_{layer_name}.mem')
        with open(kernel_file, 'w') as f:
            f.write(f"// {layer_name} kernel weights\n")
            f.write(f"// Shape: {weights['kernel_shape']}\n")
            f.write(f"// Total values: {len(kernel_flat)}\n")
            for val in kernel_unsigned:
                f.write(f"{val:02X}\n")
        
        print(f"Exported {layer_name} kernel: {kernel_file} ({len(kernel_flat)} values)")
        
        # Export biases
        if weights['bias'] is not None:
            bias = weights['bias']
            bias_flat = bias.flatten()
            bias_unsigned = bias_flat.astype(np.uint8) & 0x7F
            
            bias_file = os.path.join(output_dir, f'bias_{layer_name}.mem')
            with open(bias_file, 'w') as f:
                f.write(f"// {layer_name} bias values\n")
                f.write(f"// Shape: {weights['bias_shape']}\n")
                f.write(f"// Total values: {len(bias_flat)}\n")
                for val in bias_unsigned:
                    f.write(f"{val:02X}\n")
            
            print(f"Exported {layer_name} bias: {bias_file} ({len(bias_flat)} values)")

def export_test_images(x_test, y_test, output_dir, num_images=100):
    """
    Export test images for FPGA verification.
    
    Format: Grayscale pixels as hex values (0-255)
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "="*60)
    print(f"EXPORTING TEST IMAGES FOR FPGA VERIFICATION")
    print("="*60)
    
    # Export images
    images_file = os.path.join(output_dir, 'test_images.mem')
    labels_file = os.path.join(output_dir, 'test_labels.mem')
    
    with open(images_file, 'w') as img_f, open(labels_file, 'w') as lbl_f:
        img_f.write(f"// MNIST test images (first {num_images})\n")
        img_f.write(f"// Each image: 784 bytes (28x28)\n")
        lbl_f.write(f"// MNIST test labels (first {num_images})\n")
        
        for i in range(num_images):
            # Quantize image to 8-bit (0-255)
            img = (x_test[i].squeeze() * 255).astype(np.uint8)
            
            # Write image pixels
            img_f.write(f"// Image {i}, Label: {y_test[i]}\n")
            for pixel in img.flatten():
                img_f.write(f"{pixel:02X}\n")
            
            # Write label
            lbl_f.write(f"{y_test[i]:X}\n")
    
    print(f"Exported {num_images} test images to: {images_file}")
    print(f"Exported {num_images} test labels to: {labels_file}")

def generate_weight_summary(quantized_weights, output_dir):
    """Generate a summary file for weight allocation."""
    summary_file = os.path.join(output_dir, 'weight_summary.txt')
    
    with open(summary_file, 'w') as f:
        f.write("="*60 + "\n")
        f.write("LeNet-5 Quantized Weight Summary for FPGA\n")
        f.write("="*60 + "\n\n")
        
        total_values = 0
        for layer_name, weights in quantized_weights.items():
            kernel_count = np.prod(weights['kernel_shape'])
            bias_count = np.prod(weights['bias_shape']) if weights['bias_shape'] else 0
            layer_total = kernel_count + bias_count
            total_values += layer_total
            
            f.write(f"Layer: {layer_name}\n")
            f.write(f"  Kernel shape: {weights['kernel_shape']}\n")
            f.write(f"  Kernel values: {kernel_count}\n")
            if weights['bias_shape']:
                f.write(f"  Bias shape: {weights['bias_shape']}\n")
                f.write(f"  Bias values: {bias_count}\n")
            f.write(f"  Layer total: {layer_total}\n\n")
        
        f.write("="*60 + "\n")
        f.write(f"TOTAL PARAMETER VALUES: {total_values}\n")
        f.write(f"Memory required (7-bit): {total_values * 7 / 8:.0f} bytes\n")
        f.write(f"Memory required (8-bit aligned): {total_values} bytes\n")
        f.write("="*60 + "\n")
    
    print(f"Generated weight summary: {summary_file}")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """
    Main execution flow for training and exporting LeNet-5 model.
    """
    print("\n" + "="*70)
    print("  IEEE CASS 2025 - LeNet-5 CNN Training for FPGA Implementation  ")
    print("="*70)
    
    # Step 1: Load data
    x_train, y_train, x_test, y_test = load_mnist_data()
    
    # Step 2: Visualize samples
    visualize_samples(x_train, y_train)
    
    # Step 3: Build model
    model = build_lenet5_model()
    model = compile_model(model)
    print_model_summary(model)
    
    # Step 4: Train model
    history = train_model(model, x_train, y_train, x_test, y_test)
    
    # Step 5: Evaluate model
    test_loss, test_accuracy = evaluate_model(model, x_test, y_test)
    
    # Step 6: Plot training curves
    plot_training_history(history)
    
    # Step 7: Save full-precision model
    model.save('lenet5_mnist.keras')
    print("\nSaved full-precision model to 'lenet5_mnist.keras'")
    
    # Step 8: Quantize weights
    quantized_weights, stats = quantize_weights(
        model, 
        total_bits=CONFIG['quantization_bits'],
        frac_bits=4
    )
    
    # Step 9: Evaluate quantized model
    q_accuracy, q_model = evaluate_quantized_model(
        model, quantized_weights, x_test, y_test, frac_bits=4
    )
    
    accuracy_drop = (test_accuracy - q_accuracy) * 100
    print(f"\nAccuracy drop after quantization: {accuracy_drop:.2f}%")
    
    if accuracy_drop < 1.0:
        print("✓ Quantization acceptable (drop < 1%)")
    else:
        print("⚠ Warning: Significant accuracy drop. Consider adjusting quantization.")
    
    # Step 10: Export weights for FPGA
    export_weights_to_mem(quantized_weights, CONFIG['output_dir'])
    export_test_images(x_test, y_test, CONFIG['output_dir'], num_images=100)
    generate_weight_summary(quantized_weights, CONFIG['output_dir'])
    
    # Final summary
    print("\n" + "="*70)
    print("  TRAINING COMPLETE - SUMMARY  ")
    print("="*70)
    print(f"Full-precision accuracy: {test_accuracy*100:.2f}%")
    print(f"Quantized accuracy:      {q_accuracy*100:.2f}%")
    print(f"Accuracy drop:           {accuracy_drop:.2f}%")
    print(f"Target accuracy:         {CONFIG['target_accuracy']*100:.2f}%")
    print(f"\nExported files in: {CONFIG['output_dir']}/")
    print("="*70)
    
    return model, quantized_weights, test_accuracy, q_accuracy

if __name__ == "__main__":
    model, quantized_weights, test_acc, q_acc = main()
