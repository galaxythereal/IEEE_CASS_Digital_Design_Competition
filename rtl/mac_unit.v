//==============================================================================
// IEEE CASS 2025 - LeNet-5 CNN FPGA Implementation
// Multiply-Accumulate (MAC) Unit for Fully Connected Layers
//==============================================================================
//
// Description:
//   Sequential MAC unit for fully connected layer computation.
//   Following reference paper architecture (Figure 5).
//   Designed for serial processing with minimal resource usage.
//
// Operation:
//   1. Load bias value into accumulator
//   2. Perform N MAC operations (N = neurons in previous layer)
//   3. Apply ReLU activation
//   4. Output result
//
// Author: IEEE CASS 2025 Competition Entry
// Date: January 2026
//==============================================================================

`timescale 1ns / 1ps

module mac_unit #(
    parameter DATA_WIDTH   = 8,     // Input activation width
    parameter WEIGHT_WIDTH = 7,     // Weight width (7-bit fixed-point)
    parameter ACC_WIDTH    = 24,    // Accumulator width
    parameter FRAC_BITS    = 4      // Fractional bits
)(
    //--------------------------------------------------------------------------
    // Clock and Reset
    //--------------------------------------------------------------------------
    input  wire                     clk,
    input  wire                     rst_n,
    
    //--------------------------------------------------------------------------
    // Data Inputs
    //--------------------------------------------------------------------------
    input  wire [DATA_WIDTH-1:0]    feature_in,     // Input feature value
    input  wire [WEIGHT_WIDTH-1:0]  weight_in,      // Weight coefficient
    input  wire [WEIGHT_WIDTH-1:0]  bias_in,        // Bias value
    
    //--------------------------------------------------------------------------
    // Control Signals
    //--------------------------------------------------------------------------
    input  wire                     load_bias,      // Load bias to accumulator
    input  wire                     mac_en,         // Enable MAC operation
    input  wire                     apply_relu,     // Apply ReLU activation
    input  wire                     output_en,      // Enable output
    
    //--------------------------------------------------------------------------
    // Outputs
    //--------------------------------------------------------------------------
    output reg  [DATA_WIDTH-1:0]    result_out,     // Final result after ReLU
    output reg                      result_valid    // Result is valid
);

    //--------------------------------------------------------------------------
    // Internal Signals
    //--------------------------------------------------------------------------
    
    // Accumulator register
    reg signed [ACC_WIDTH-1:0] accumulator;
    
    // Pipeline registers for multiplication
    reg signed [DATA_WIDTH:0]   feature_reg;
    reg signed [WEIGHT_WIDTH:0] weight_reg;
    wire signed [DATA_WIDTH+WEIGHT_WIDTH+1:0] mult_result;
    
    // ReLU output
    wire [DATA_WIDTH-1:0] relu_out;
    
    // Sign extension for weights (they are in Q3.4 format)
    wire signed [WEIGHT_WIDTH:0] bias_signed;
    
    //--------------------------------------------------------------------------
    // Sign Extensions
    //--------------------------------------------------------------------------
    
    // Feature is unsigned, weights/bias are signed
    assign bias_signed = {bias_in[WEIGHT_WIDTH-1], bias_in};
    assign mult_result = feature_reg * weight_reg;
    
    //--------------------------------------------------------------------------
    // Pipeline Stage 1: Input Registration
    //--------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            feature_reg <= {(DATA_WIDTH+1){1'b0}};
            weight_reg  <= {(WEIGHT_WIDTH+1){1'b0}};
        end else if (mac_en) begin
            feature_reg <= {1'b0, feature_in};  // Unsigned extension
            weight_reg  <= {weight_in[WEIGHT_WIDTH-1], weight_in}; // Sign extension
        end
    end
    
    //--------------------------------------------------------------------------
    // Accumulator Operation
    //--------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            accumulator <= {ACC_WIDTH{1'b0}};
        end else if (load_bias) begin
            // Initialize accumulator with bias value (sign extended and scaled)
            // Bias is in Q3.4 format, need to align with accumulator format
            accumulator <= {{(ACC_WIDTH-WEIGHT_WIDTH-1){bias_signed[WEIGHT_WIDTH]}}, bias_signed} << FRAC_BITS;
        end else if (mac_en) begin
            // Accumulate multiplication result
            accumulator <= accumulator + {{(ACC_WIDTH-DATA_WIDTH-WEIGHT_WIDTH-2){mult_result[DATA_WIDTH+WEIGHT_WIDTH+1]}}, mult_result};
        end
    end
    
    //--------------------------------------------------------------------------
    // ReLU Activation
    //--------------------------------------------------------------------------
    // ReLU: max(0, x)
    // If accumulator is negative (MSB = 1), output 0
    // Otherwise, scale back and saturate to DATA_WIDTH bits
    //--------------------------------------------------------------------------
    
    // Scale accumulator back (right shift by FRAC_BITS) and apply ReLU
    wire signed [ACC_WIDTH-1:0] scaled_acc;
    assign scaled_acc = accumulator >>> FRAC_BITS;
    
    // ReLU and saturation
    assign relu_out = (scaled_acc[ACC_WIDTH-1]) ? {DATA_WIDTH{1'b0}} :  // Negative -> 0
                      (|scaled_acc[ACC_WIDTH-2:DATA_WIDTH]) ? {DATA_WIDTH{1'b1}} :  // Overflow -> max
                      scaled_acc[DATA_WIDTH-1:0];  // Normal -> truncate
    
    //--------------------------------------------------------------------------
    // Output Registration
    //--------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            result_out   <= {DATA_WIDTH{1'b0}};
            result_valid <= 1'b0;
        end else if (apply_relu && output_en) begin
            result_out   <= relu_out;
            result_valid <= 1'b1;
        end else begin
            result_valid <= 1'b0;
        end
    end

endmodule
