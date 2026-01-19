#!/usr/bin/env python3
"""
IEEE CASS 2025 - LeNet-5 CNN FPGA Implementation
UART Host Communication Script
==============================================================

This script handles PC-to-FPGA communication for:
1. Sending MNIST test images to FPGA
2. Receiving classification results
3. Computing accuracy statistics

Usage:
    python uart_host.py --port /dev/ttyUSB1 --mnist-test
    python uart_host.py --port /dev/ttyUSB1 --single-image image.png

Requirements:
    pip install pyserial numpy pillow tensorflow

Author: IEEE CASS 2025 Competition Entry
Date: January 2026
"""

import serial
import time
import argparse
import numpy as np
from pathlib import Path
import sys

# Optional imports (graceful degradation)
try:
    from tensorflow import keras
    HAS_TF = True
except ImportError:
    HAS_TF = False
    print("Warning: TensorFlow not available. MNIST dataset loading disabled.")

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False
    print("Warning: Pillow not available. Custom image loading disabled.")


# ============================================================================
# CONFIGURATION
# ============================================================================

CONFIG = {
    'baud_rate': 115200,
    'timeout': 2.0,          # Serial timeout in seconds
    'image_size': 784,       # 28 x 28 pixels
    'num_classes': 10,
    'inter_byte_delay': 0.0001,  # Delay between bytes (100us)
}


# ============================================================================
# UART COMMUNICATION CLASS
# ============================================================================

class FPGAInterface:
    """
    Interface class for UART communication with FPGA LeNet-5 implementation.
    """
    
    def __init__(self, port, baud_rate=115200, timeout=2.0):
        """
        Initialize UART connection to FPGA.
        
        Args:
            port: Serial port (e.g., '/dev/ttyUSB1', 'COM3')
            baud_rate: UART baud rate (default 115200)
            timeout: Read timeout in seconds
        """
        self.port = port
        self.baud_rate = baud_rate
        self.timeout = timeout
        self.serial = None
        
    def connect(self):
        """Establish serial connection."""
        try:
            self.serial = serial.Serial(
                port=self.port,
                baudrate=self.baud_rate,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                timeout=self.timeout
            )
            # Clear any pending data
            self.serial.reset_input_buffer()
            self.serial.reset_output_buffer()
            print(f"Connected to {self.port} at {self.baud_rate} baud")
            return True
        except serial.SerialException as e:
            print(f"Error: Could not open serial port {self.port}: {e}")
            return False
    
    def disconnect(self):
        """Close serial connection."""
        if self.serial and self.serial.is_open:
            self.serial.close()
            print("Disconnected from FPGA")
    
    def send_image(self, image_data):
        """
        Send a 28x28 grayscale image to FPGA.
        
        Args:
            image_data: numpy array of shape (28, 28) or (784,), values 0-255
            
        Returns:
            True if successful, False otherwise
        """
        if self.serial is None or not self.serial.is_open:
            print("Error: Serial port not connected")
            return False
        
        # Flatten and ensure uint8
        img_flat = image_data.flatten().astype(np.uint8)
        
        if len(img_flat) != CONFIG['image_size']:
            print(f"Error: Image must be {CONFIG['image_size']} bytes")
            return False
        
        # Send image bytes
        for byte in img_flat:
            self.serial.write(bytes([byte]))
            time.sleep(CONFIG['inter_byte_delay'])
        
        self.serial.flush()
        return True
    
    def receive_result(self):
        """
        Wait for and receive classification result from FPGA.
        
        Returns:
            Classification result (0-9) or -1 on error
        """
        if self.serial is None or not self.serial.is_open:
            print("Error: Serial port not connected")
            return -1
        
        # Wait for result byte
        result = self.serial.read(1)
        
        if len(result) == 0:
            print("Error: Timeout waiting for result")
            return -1
        
        return result[0] & 0x0F  # Only lower 4 bits contain class
    
    def classify_image(self, image_data):
        """
        Send image to FPGA and wait for classification result.
        
        Args:
            image_data: numpy array of shape (28, 28) or (784,), values 0-255
            
        Returns:
            Tuple of (classification, latency_ms) or (-1, 0) on error
        """
        start_time = time.time()
        
        if not self.send_image(image_data):
            return -1, 0
        
        result = self.receive_result()
        
        latency_ms = (time.time() - start_time) * 1000
        
        return result, latency_ms
    
    def test_loopback(self):
        """
        Test UART loopback (requires FPGA loopback mode).
        
        Returns:
            True if loopback test passes
        """
        test_data = bytes([0x55, 0xAA, 0x00, 0xFF])
        
        self.serial.write(test_data)
        self.serial.flush()
        time.sleep(0.1)
        
        received = self.serial.read(len(test_data))
        
        if received == test_data:
            print("Loopback test PASSED")
            return True
        else:
            print(f"Loopback test FAILED")
            print(f"  Sent: {test_data.hex()}")
            print(f"  Received: {received.hex()}")
            return False


# ============================================================================
# TEST FUNCTIONS
# ============================================================================

def load_mnist_dataset():
    """Load MNIST test dataset."""
    if not HAS_TF:
        print("Error: TensorFlow required for MNIST dataset")
        return None, None
    
    print("Loading MNIST dataset...")
    (_, _), (x_test, y_test) = keras.datasets.mnist.load_data()
    
    # Keep as uint8 (0-255)
    print(f"Loaded {len(x_test)} test images")
    return x_test, y_test


def load_custom_image(image_path):
    """
    Load a custom image and preprocess for MNIST.
    
    Args:
        image_path: Path to image file
        
    Returns:
        numpy array of shape (28, 28), values 0-255
    """
    if not HAS_PIL:
        print("Error: Pillow required for custom images")
        return None
    
    # Load image
    img = Image.open(image_path)
    
    # Convert to grayscale
    img = img.convert('L')
    
    # Resize to 28x28
    img = img.resize((28, 28), Image.Resampling.LANCZOS)
    
    # Convert to numpy array
    img_array = np.array(img, dtype=np.uint8)
    
    # MNIST expects white digits on black background
    # If image appears inverted, uncomment:
    # img_array = 255 - img_array
    
    return img_array


def run_mnist_test(fpga, num_images=1000, verbose=True):
    """
    Run MNIST test set through FPGA and compute accuracy.
    
    Args:
        fpga: FPGAInterface instance
        num_images: Number of test images to use
        verbose: Print progress updates
        
    Returns:
        Dictionary with test statistics
    """
    x_test, y_test = load_mnist_dataset()
    if x_test is None:
        return None
    
    num_images = min(num_images, len(x_test))
    
    correct = 0
    total = 0
    latencies = []
    errors = []
    
    print(f"\nRunning classification on {num_images} MNIST images...")
    print("-" * 50)
    
    for i in range(num_images):
        image = x_test[i]
        label = y_test[i]
        
        result, latency = fpga.classify_image(image)
        
        if result == -1:
            errors.append(i)
            continue
        
        total += 1
        latencies.append(latency)
        
        if result == label:
            correct += 1
        
        if verbose and (i + 1) % 100 == 0:
            accuracy = correct / total * 100 if total > 0 else 0
            avg_latency = np.mean(latencies) if latencies else 0
            print(f"Progress: {i+1}/{num_images} | "
                  f"Accuracy: {accuracy:.2f}% | "
                  f"Avg Latency: {avg_latency:.2f} ms")
    
    # Final statistics
    final_accuracy = correct / total * 100 if total > 0 else 0
    avg_latency = np.mean(latencies) if latencies else 0
    throughput = 1000 / avg_latency if avg_latency > 0 else 0
    
    stats = {
        'total_images': num_images,
        'processed': total,
        'correct': correct,
        'accuracy': final_accuracy,
        'avg_latency_ms': avg_latency,
        'min_latency_ms': min(latencies) if latencies else 0,
        'max_latency_ms': max(latencies) if latencies else 0,
        'throughput_fps': throughput,
        'errors': len(errors)
    }
    
    print("\n" + "=" * 50)
    print("MNIST TEST RESULTS")
    print("=" * 50)
    print(f"Images Processed: {total}/{num_images}")
    print(f"Correct: {correct}")
    print(f"Accuracy: {final_accuracy:.2f}%")
    print(f"Average Latency: {avg_latency:.2f} ms")
    print(f"Throughput: {throughput:.1f} images/sec")
    if errors:
        print(f"Communication Errors: {len(errors)}")
    print("=" * 50)
    
    return stats


def run_single_image(fpga, image_path):
    """
    Classify a single custom image.
    
    Args:
        fpga: FPGAInterface instance
        image_path: Path to image file
    """
    image = load_custom_image(image_path)
    if image is None:
        return
    
    print(f"Loaded image: {image_path}")
    print(f"Image shape: {image.shape}")
    print(f"Value range: [{image.min()}, {image.max()}]")
    
    result, latency = fpga.classify_image(image)
    
    if result != -1:
        print(f"\nClassification Result: {result}")
        print(f"Latency: {latency:.2f} ms")
    else:
        print("Classification failed")


def run_custom_directory(fpga, directory):
    """
    Classify all images in a directory.
    
    Args:
        fpga: FPGAInterface instance
        directory: Path to directory containing images
    """
    dir_path = Path(directory)
    
    if not dir_path.is_dir():
        print(f"Error: {directory} is not a valid directory")
        return
    
    # Find all image files
    image_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff'}
    image_files = [f for f in dir_path.iterdir() 
                   if f.suffix.lower() in image_extensions]
    
    if not image_files:
        print(f"No image files found in {directory}")
        return
    
    print(f"Found {len(image_files)} images in {directory}")
    print("-" * 50)
    
    results = []
    for img_path in sorted(image_files):
        image = load_custom_image(img_path)
        if image is None:
            continue
        
        result, latency = fpga.classify_image(image)
        
        if result != -1:
            results.append((img_path.name, result, latency))
            print(f"{img_path.name}: Classified as {result} ({latency:.2f} ms)")
        else:
            print(f"{img_path.name}: Classification failed")
    
    print("-" * 50)
    print(f"Processed {len(results)}/{len(image_files)} images")


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='IEEE CASS 2025 - FPGA LeNet-5 Host Interface',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --port /dev/ttyUSB1 --mnist-test
  %(prog)s --port COM3 --mnist-test --count 100
  %(prog)s --port /dev/ttyUSB1 --single-image digit.png
  %(prog)s --port /dev/ttyUSB1 --custom-images ./my_digits/
  %(prog)s --port /dev/ttyUSB1 --test-loopback
        """
    )
    
    # Required arguments
    parser.add_argument('--port', '-p', required=True,
                       help='Serial port (e.g., /dev/ttyUSB1, COM3)')
    
    # Test modes
    parser.add_argument('--mnist-test', action='store_true',
                       help='Run MNIST test set classification')
    parser.add_argument('--single-image', metavar='FILE',
                       help='Classify a single image file')
    parser.add_argument('--custom-images', metavar='DIR',
                       help='Classify all images in a directory')
    parser.add_argument('--test-loopback', action='store_true',
                       help='Run UART loopback test')
    
    # Options
    parser.add_argument('--count', '-n', type=int, default=1000,
                       help='Number of MNIST images to test (default: 1000)')
    parser.add_argument('--baud', type=int, default=115200,
                       help='Baud rate (default: 115200)')
    parser.add_argument('--quiet', '-q', action='store_true',
                       help='Reduce output verbosity')
    
    args = parser.parse_args()
    
    # Create FPGA interface
    fpga = FPGAInterface(args.port, args.baud)
    
    # Connect to FPGA
    if not fpga.connect():
        sys.exit(1)
    
    try:
        if args.test_loopback:
            fpga.test_loopback()
        
        elif args.mnist_test:
            run_mnist_test(fpga, args.count, verbose=not args.quiet)
        
        elif args.single_image:
            run_single_image(fpga, args.single_image)
        
        elif args.custom_images:
            run_custom_directory(fpga, args.custom_images)
        
        else:
            parser.print_help()
            print("\nError: Please specify a test mode")
    
    finally:
        fpga.disconnect()


if __name__ == "__main__":
    main()
