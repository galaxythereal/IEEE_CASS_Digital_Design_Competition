//==============================================================================
// IEEE CASS 2025 - LeNet-5 CNN FPGA Implementation
// 5x5 Processing Element Matrix (Systolic Array)
//==============================================================================
//
// Description:
//   5x5 matrix of Processing Elements for convolution operations.
//   Implements systolic array architecture per reference paper (Figure 9c).
//   16 such matrices operate in parallel for CONV layers.
//
// Data Flow:
//   - Input data flows horizontally (left to right)
//   - Partial sums flow vertically (top to bottom)
//   - Weights are pre-loaded before convolution
//
// Timing:
//   - 5 clock cycles per output value (one row of PE operations)
//   - Total latency for one convolution: 5 clocks
//
// Author: IEEE CASS 2025 Competition Entry
// Date: January 2026
//==============================================================================

`timescale 1ns / 1ps

module pe_matrix_5x5 #(
    parameter DATA_WIDTH   = 8,
    parameter WEIGHT_WIDTH = 7,
    parameter ACC_WIDTH    = 20,
    parameter FRAC_BITS    = 4
)(
    //--------------------------------------------------------------------------
    // Clock and Reset
    //--------------------------------------------------------------------------
    input  wire                     clk,
    input  wire                     rst_n,
    
    //--------------------------------------------------------------------------
    // Control Signals
    //--------------------------------------------------------------------------
    input  wire                     start,          // Start convolution
    input  wire                     load_weights,   // Load weight mode
    input  wire                     clear,          // Clear all accumulators
    
    //--------------------------------------------------------------------------
    // Data Inputs - 5 parallel inputs for 5x5 kernel
    //--------------------------------------------------------------------------
    input  wire [5*DATA_WIDTH-1:0]  data_row_in,    // 5 pixels of input row
    
    //--------------------------------------------------------------------------
    // Weight Inputs - 25 weights for 5x5 kernel
    //--------------------------------------------------------------------------
    input  wire [25*WEIGHT_WIDTH-1:0] weights_in,   // 5x5 = 25 weights
    input  wire [WEIGHT_WIDTH-1:0]    bias_in,      // Bias for this filter
    
    //--------------------------------------------------------------------------
    // Outputs
    //--------------------------------------------------------------------------
    output wire [ACC_WIDTH-1:0]     conv_result,    // Convolution result
    output wire                     result_valid,   // Result is valid
    output wire                     ready           // Ready for new input
);

    //--------------------------------------------------------------------------
    // Internal Signals
    //--------------------------------------------------------------------------
    
    // Weight storage (5x5 = 25 weights)
    reg [WEIGHT_WIDTH-1:0] weight_regs [0:4][0:4];
    
    // Bias register
    reg [WEIGHT_WIDTH-1:0] bias_reg;
    
    // Data registers for each row (shift registers)
    reg [DATA_WIDTH-1:0] data_shift [0:4][0:4];
    
    // Partial sum wires between PEs
    wire [ACC_WIDTH-1:0] psum [0:4][0:4];
    wire [ACC_WIDTH-1:0] psum_zero;
    
    // Output of each PE row
    wire [ACC_WIDTH-1:0] row_sum [0:4];
    
    // Control state machine
    reg [2:0] cycle_count;
    reg       computing;
    reg       valid_delay;
    
    // Final accumulator
    reg [ACC_WIDTH-1:0] final_acc;
    
    //--------------------------------------------------------------------------
    // Constant
    //--------------------------------------------------------------------------
    assign psum_zero = {ACC_WIDTH{1'b0}};
    
    //--------------------------------------------------------------------------
    // Weight Loading
    //--------------------------------------------------------------------------
    integer i, j;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (i = 0; i < 5; i = i + 1) begin
                for (j = 0; j < 5; j = j + 1) begin
                    weight_regs[i][j] <= {WEIGHT_WIDTH{1'b0}};
                end
            end
            bias_reg <= {WEIGHT_WIDTH{1'b0}};
        end else if (load_weights) begin
            // Unpack weights from input vector
            for (i = 0; i < 5; i = i + 1) begin
                for (j = 0; j < 5; j = j + 1) begin
                    weight_regs[i][j] <= weights_in[(i*5+j+1)*WEIGHT_WIDTH-1 -: WEIGHT_WIDTH];
                end
            end
            bias_reg <= bias_in;
        end
    end
    
    //--------------------------------------------------------------------------
    // Data Shift Registers (Systolic Data Flow)
    //--------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (i = 0; i < 5; i = i + 1) begin
                for (j = 0; j < 5; j = j + 1) begin
                    data_shift[i][j] <= {DATA_WIDTH{1'b0}};
                end
            end
        end else if (clear) begin
            for (i = 0; i < 5; i = i + 1) begin
                for (j = 0; j < 5; j = j + 1) begin
                    data_shift[i][j] <= {DATA_WIDTH{1'b0}};
                end
            end
        end else if (computing) begin
            // Shift data across each row
            for (i = 0; i < 5; i = i + 1) begin
                // First column gets new input data
                data_shift[i][0] <= data_row_in[(i+1)*DATA_WIDTH-1 -: DATA_WIDTH];
                // Other columns shift from previous column
                for (j = 1; j < 5; j = j + 1) begin
                    data_shift[i][j] <= data_shift[i][j-1];
                end
            end
        end
    end
    
    //--------------------------------------------------------------------------
    // Generate PE Array
    //--------------------------------------------------------------------------
    genvar row, col;
    generate
        for (row = 0; row < 5; row = row + 1) begin : PE_ROW
            for (col = 0; col < 5; col = col + 1) begin : PE_COL
                
                // Local wires for this PE
                wire [DATA_WIDTH-1:0]  pe_data_in;
                wire [ACC_WIDTH-1:0]   pe_psum_in;
                wire [ACC_WIDTH-1:0]   pe_psum_out;
                
                // Data comes from shift register
                assign pe_data_in = data_shift[row][col];
                
                // Partial sum from row above (or zero for first row)
                assign pe_psum_in = (row == 0) ? psum_zero : psum[row-1][col];
                
                // MAC operation: data * weight + psum_in
                // Using simple behavioral model here
                reg [ACC_WIDTH-1:0] pe_acc;
                wire signed [DATA_WIDTH:0] data_ext;
                wire signed [WEIGHT_WIDTH:0] weight_ext;
                wire signed [DATA_WIDTH+WEIGHT_WIDTH+1:0] mult;
                
                assign data_ext = {1'b0, pe_data_in};
                assign weight_ext = {weight_regs[row][col][WEIGHT_WIDTH-1], weight_regs[row][col]};
                assign mult = data_ext * weight_ext;
                
                always @(posedge clk or negedge rst_n) begin
                    if (!rst_n) begin
                        pe_acc <= {ACC_WIDTH{1'b0}};
                    end else if (clear) begin
                        pe_acc <= {ACC_WIDTH{1'b0}};
                    end else if (computing) begin
                        pe_acc <= $signed(pe_psum_in) + 
                                  $signed({{(ACC_WIDTH-DATA_WIDTH-WEIGHT_WIDTH-2){mult[DATA_WIDTH+WEIGHT_WIDTH+1]}}, mult});
                    end
                end
                
                assign psum[row][col] = pe_acc;
                
            end
        end
    endgenerate
    
    //--------------------------------------------------------------------------
    // Control State Machine
    //--------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cycle_count <= 3'd0;
            computing   <= 1'b0;
            valid_delay <= 1'b0;
        end else if (clear) begin
            cycle_count <= 3'd0;
            computing   <= 1'b0;
            valid_delay <= 1'b0;
        end else if (start && !computing) begin
            computing   <= 1'b1;
            cycle_count <= 3'd0;
        end else if (computing) begin
            if (cycle_count == 3'd4) begin
                // Convolution complete
                cycle_count <= 3'd0;
                computing   <= 1'b0;
                valid_delay <= 1'b1;
            end else begin
                cycle_count <= cycle_count + 1'b1;
                valid_delay <= 1'b0;
            end
        end else begin
            valid_delay <= 1'b0;
        end
    end
    
    //--------------------------------------------------------------------------
    // Final Accumulation (Sum all columns of bottom row + bias)
    //--------------------------------------------------------------------------
    wire signed [ACC_WIDTH-1:0] col_sum;
    wire signed [ACC_WIDTH-1:0] bias_extended;
    
    // Sum of bottom row columns
    assign col_sum = $signed(psum[4][0]) + $signed(psum[4][1]) + 
                     $signed(psum[4][2]) + $signed(psum[4][3]) + $signed(psum[4][4]);
    
    // Bias sign extension and scaling
    assign bias_extended = {{(ACC_WIDTH-WEIGHT_WIDTH){bias_reg[WEIGHT_WIDTH-1]}}, bias_reg} << FRAC_BITS;
    
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            final_acc <= {ACC_WIDTH{1'b0}};
        end else if (valid_delay) begin
            final_acc <= col_sum + bias_extended;
        end
    end
    
    //--------------------------------------------------------------------------
    // Output Assignment
    //--------------------------------------------------------------------------
    assign conv_result   = final_acc;
    assign result_valid  = valid_delay;
    assign ready         = !computing;

endmodule
