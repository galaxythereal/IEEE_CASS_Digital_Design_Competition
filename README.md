# IEEE CASS 2025 - LeNet-5 CNN FPGA Implementation

[![CI](https://github.com/galaxythereal/IEEE_CASS_Digital_Design_Competition/actions/workflows/ci.yml/badge.svg)](https://github.com/galaxythereal/IEEE_CASS_Digital_Design_Competition/actions/workflows/ci.yml)

Implementation of a Convolutional Neural Network on Arty A7 FPGA for MNIST handwritten digit classification.

## Project Structure

```
├── software/           # Python training and host scripts
│   ├── train_lenet5.py         # CNN training script (run on Colab)
│   ├── uart_host.py            # PC-FPGA communication
│   └── requirements.txt        # Python dependencies
├── rtl/               # Verilog HDL source files
│   ├── processing_element.v    # PE for systolic array
│   ├── mac_unit.v              # MAC for FC layers
│   ├── pe_matrix_5x5.v         # 5x5 PE matrix
│   ├── conv_layer.v            # Convolution layer
│   ├── maxpool_layer.v         # Max pooling layer
│   ├── fc_layer.v              # Fully connected layer
│   ├── control_unit.v          # Master FSM controller
│   ├── uart_rx.v               # UART receiver
│   ├── uart_tx.v               # UART transmitter
│   └── lenet5_top.v            # Top-level design
├── tb/                # Testbenches
│   └── tb_pe.v                 # PE testbench
├── constraints/       # FPGA constraints
│   └── arty_a7.xdc             # Arty A7 pin constraints
├── mem/               # Memory initialization files
│   └── (generated after training)
├── vivado/            # Vivado project files
│   └── create_project.tcl      # Project creation script
└── docs/              # Documentation
```

## Quick Start

### Step 1: Train the CNN Model

1. Upload `software/train_lenet5.py` to Google Colab
2. Run all cells
3. Download the generated weight files from `weights_export/`
4. Place `.mem` files in the `mem/` directory

### Step 2: Create Vivado Project

```bash
cd vivado
vivado -mode batch -source create_project.tcl
```

### Step 3: Synthesize and Implement

In Vivado:
```tcl
launch_runs synth_1 -jobs 4
wait_on_run synth_1
launch_runs impl_1 -jobs 4
wait_on_run impl_1
write_bitstream -force lenet5_cnn.bit
```

### Step 4: Program FPGA

1. Connect Arty A7 via USB
2. Open Hardware Manager
3. Program device with `lenet5_cnn.bit`

### Step 5: Test Classification

```bash
cd software
pip install -r requirements.txt
python uart_host.py --port /dev/ttyUSB1 --mnist-test
```

## Architecture

Following the reference paper architecture:
- **LeNet-5 CNN**: Input(28x28) → CONV1(6) → Pool → CONV2(16) → Pool → FC1(120) → FC2(84) → FC3(10)
- **Systolic Array**: 5x5 PE matrix for convolution
- **Sequential MAC**: For fully connected layers
- **Fixed-Point**: 7-bit Q3.4 format for weights

## Target FPGA

- **Board**: Digilent Arty A7-35T or A7-100T
- **Clock**: 100 MHz
- **UART**: 115200 baud

## Competition Deadline

**Submission**: March 20th, 2026

## License

IEEE CASS 2025 Competition Entry
