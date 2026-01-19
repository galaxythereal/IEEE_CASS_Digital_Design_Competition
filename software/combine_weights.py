#!/usr/bin/env python3
"""
Combine individual weight files into single ROM files for FPGA.
"""
import os

MEM_DIR = "/home/galaxy/cass/mem"

# Combine all weights
all_weights = []
all_biases = []

# Order matters: conv1, conv2, fc1, fc2, fc3
for layer in ['conv1', 'conv2', 'fc1', 'fc2', 'fc3']:
    weight_file = os.path.join(MEM_DIR, f'weights_{layer}.mem')
    bias_file = os.path.join(MEM_DIR, f'bias_{layer}.mem')
    
    # Read weights
    with open(weight_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('//'):
                all_weights.append(line)
    
    # Read biases
    with open(bias_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('//'):
                all_biases.append(line)

# Write combined weight file
with open(os.path.join(MEM_DIR, 'all_weights.mem'), 'w') as f:
    f.write(f"// Combined weights for LeNet-5 - Total: {len(all_weights)} values\n")
    f.write(f"// Order: conv1, conv2, fc1, fc2, fc3\n")
    for val in all_weights:
        f.write(f"{val}\n")

# Write combined bias file
with open(os.path.join(MEM_DIR, 'all_biases.mem'), 'w') as f:
    f.write(f"// Combined biases for LeNet-5 - Total: {len(all_biases)} values\n")
    f.write(f"// Order: conv1, conv2, fc1, fc2, fc3\n")
    for val in all_biases:
        f.write(f"{val}\n")

print(f"Created all_weights.mem: {len(all_weights)} values")
print(f"Created all_biases.mem: {len(all_biases)} values")
