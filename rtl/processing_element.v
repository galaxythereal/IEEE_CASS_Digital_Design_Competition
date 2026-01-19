//==============================================================================
// IEEE CASS 2025 - LeNet-5 CNN FPGA Implementation
// Processing Element (PE) Module
//==============================================================================
//
// Description:
//   Basic computational unit for systolic array architecture.
//   Performs multiply-accumulate (MAC) operations with pipelining.
//   Following the reference paper architecture (Figure 9a).
//
// Features:
//   - Pipelined multiplication and accumulation
//   - Data forwarding for systolic data flow
//   - Configurable data widths
//   - Control signals for synchronized operation
//
// Author: IEEE CASS 2025 Competition Entry
// Date: January 2026
//==============================================================================

`timescale 1ns / 1ps

module processing_element #(
    parameter DATA_WIDTH    = 8,    // Input data width (8-bit for images)
    parameter WEIGHT_WIDTH  = 7,    // Weight width (7-bit fixed-point Q3.4)
    parameter ACC_WIDTH     = 20,   // Accumulator width (prevent overflow)
    parameter FRAC_BITS     = 4     // Fractional bits in fixed-point
)(
    //--------------------------------------------------------------------------
    // Clock and Reset
    //--------------------------------------------------------------------------
    input  wire                     clk,        // System clock
    input  wire                     rst_n,      // Active-low reset
    
    //--------------------------------------------------------------------------
    // Data Inputs
    //--------------------------------------------------------------------------
    input  wire [DATA_WIDTH-1:0]    data_in,    // Input feature/pixel data
    input  wire [WEIGHT_WIDTH-1:0]  weight_in,  // Kernel weight value
    input  wire [ACC_WIDTH-1:0]     psum_in,    // Partial sum from previous PE
    
    //--------------------------------------------------------------------------
    // Control Signals
    //--------------------------------------------------------------------------
    input  wire                     sel_n,      // Select next: pass data to next PE
    input  wire                     sel_p,      // Select previous: receive from previous PE
    input  wire                     clr,        // Clear accumulator
    input  wire                     load_weight,// Load new weight value
    input  wire                     en,         // Enable operation
    
    //--------------------------------------------------------------------------
    // Data Outputs
    //--------------------------------------------------------------------------
    output reg  [DATA_WIDTH-1:0]    data_out,   // Data forwarded to next PE
    output reg  [ACC_WIDTH-1:0]     psum_out,   // Partial sum output
    output wire                     valid_out   // Output valid flag
);

    //--------------------------------------------------------------------------
    // Internal Registers
    //--------------------------------------------------------------------------
    
    // Weight register (static during convolution operation)
    reg [WEIGHT_WIDTH-1:0] weight_reg;
    
    // Pipeline registers
    reg [DATA_WIDTH-1:0]  data_reg;         // Stage 1: data input register
    reg [2*DATA_WIDTH-1:0] mult_result;     // Stage 2: multiplication result
    reg [ACC_WIDTH-1:0]   acc_reg;          // Stage 3: accumulator
    
    // Valid pipeline (tracks data through stages)
    reg [2:0] valid_pipe;
    
    //--------------------------------------------------------------------------
    // Signed extension for multiplication
    //--------------------------------------------------------------------------
    
    // Sign-extend inputs for signed multiplication
    wire signed [DATA_WIDTH:0]   data_signed;
    wire signed [WEIGHT_WIDTH:0] weight_signed;
    wire signed [DATA_WIDTH+WEIGHT_WIDTH:0] mult_signed;
    
    // Sign extension
    assign data_signed   = {1'b0, data_reg};  // Data is unsigned (0-255)
    assign weight_signed = {weight_reg[WEIGHT_WIDTH-1], weight_reg}; // Weights are signed
    
    // Signed multiplication
    assign mult_signed = data_signed * weight_signed;
    
    //--------------------------------------------------------------------------
    // Weight Loading
    //--------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            weight_reg <= {WEIGHT_WIDTH{1'b0}};
        end else if (load_weight) begin
            weight_reg <= weight_in;
        end
    end
    
    //--------------------------------------------------------------------------
    // Pipeline Stage 1: Data Input Register
    //--------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            data_reg <= {DATA_WIDTH{1'b0}};
        end else if (en) begin
            data_reg <= data_in;
        end
    end
    
    //--------------------------------------------------------------------------
    // Pipeline Stage 2: Multiplication
    //--------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            mult_result <= {(2*DATA_WIDTH){1'b0}};
        end else if (en) begin
            // Truncate multiplication result to fit register
            mult_result <= mult_signed[2*DATA_WIDTH-1:0];
        end
    end
    
    //--------------------------------------------------------------------------
    // Pipeline Stage 3: Accumulation
    //--------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc_reg <= {ACC_WIDTH{1'b0}};
        end else if (clr) begin
            // Clear accumulator
            acc_reg <= {ACC_WIDTH{1'b0}};
        end else if (en) begin
            if (sel_p) begin
                // Add incoming partial sum from previous PE
                acc_reg <= $signed(psum_in) + $signed({{(ACC_WIDTH-2*DATA_WIDTH){mult_result[2*DATA_WIDTH-1]}}, mult_result});
            end else begin
                // Continue local accumulation
                acc_reg <= $signed(acc_reg) + $signed({{(ACC_WIDTH-2*DATA_WIDTH){mult_result[2*DATA_WIDTH-1]}}, mult_result});
            end
        end
    end
    
    //--------------------------------------------------------------------------
    // Data Forwarding (Systolic Flow)
    //--------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            data_out <= {DATA_WIDTH{1'b0}};
        end else if (en && sel_n) begin
            // Forward data to next PE
            data_out <= data_reg;
        end
    end
    
    //--------------------------------------------------------------------------
    // Partial Sum Output
    //--------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            psum_out <= {ACC_WIDTH{1'b0}};
        end else if (en) begin
            psum_out <= acc_reg;
        end
    end
    
    //--------------------------------------------------------------------------
    // Valid Pipeline
    //--------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_pipe <= 3'b000;
        end else if (clr) begin
            valid_pipe <= 3'b000;
        end else begin
            valid_pipe <= {valid_pipe[1:0], en};
        end
    end
    
    assign valid_out = valid_pipe[2];

endmodule
