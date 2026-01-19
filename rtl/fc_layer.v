//==============================================================================
// IEEE CASS 2025 - LeNet-5 CNN FPGA Implementation
// Fully Connected Layer Module
//==============================================================================
//
// Description:
//   Sequential fully connected layer using single MAC unit for minimal area.
//   Processes neuron outputs one at a time.
//   Follows reference paper architecture (Figure 4).
//
// FC Layers in LeNet-5:
//   FC1: 256 inputs  -> 120 outputs
//   FC2: 120 inputs  -> 84 outputs  
//   FC3: 84 inputs   -> 10 outputs (no ReLU, for softmax)
//
// Author: IEEE CASS 2025 Competition Entry
// Date: January 2026
//==============================================================================

`timescale 1ns / 1ps

module fc_layer #(
    parameter DATA_WIDTH    = 8,
    parameter WEIGHT_WIDTH  = 7,
    parameter ACC_WIDTH     = 24,
    parameter FRAC_BITS     = 4,
    parameter NUM_INPUTS    = 256,      // Number of input features
    parameter NUM_OUTPUTS   = 120,      // Number of output neurons
    parameter APPLY_RELU    = 1         // 1 = ReLU, 0 = no activation (for output layer)
)(
    //--------------------------------------------------------------------------
    // Clock and Reset
    //--------------------------------------------------------------------------
    input  wire                         clk,
    input  wire                         rst_n,
    
    //--------------------------------------------------------------------------
    // Control Interface
    //--------------------------------------------------------------------------
    input  wire                         start,          // Start FC operation
    output wire                         done,           // Layer complete
    output wire                         ready,          // Ready for operation
    
    //--------------------------------------------------------------------------
    // Weight Memory Interface
    //--------------------------------------------------------------------------
    input  wire [WEIGHT_WIDTH-1:0]      weight_data,    // Weight from ROM
    output wire [15:0]                  weight_addr,    // Weight ROM address
    input  wire [WEIGHT_WIDTH-1:0]      bias_data,      // Bias from ROM
    output wire [7:0]                   bias_addr,      // Bias ROM address
    
    //--------------------------------------------------------------------------
    // Input Feature Interface
    //--------------------------------------------------------------------------
    input  wire [DATA_WIDTH-1:0]        input_data,     // Input feature
    output wire [15:0]                  input_addr,     // Input address
    output wire                         input_rd_en,    // Read enable
    
    //--------------------------------------------------------------------------
    // Output Interface
    //--------------------------------------------------------------------------
    output reg  [DATA_WIDTH-1:0]        output_data,    // Output neuron value
    output reg  [15:0]                  output_addr,    // Output neuron address  
    output reg                          output_wr_en    // Write enable
);

    //--------------------------------------------------------------------------
    // State Machine
    //--------------------------------------------------------------------------
    localparam [2:0]
        IDLE         = 3'd0,
        LOAD_BIAS    = 3'd1,
        ACCUMULATE   = 3'd2,
        APPLY_ACT    = 3'd3,
        WRITE_OUT    = 3'd4,
        NEXT_NEURON  = 3'd5,
        DONE_STATE   = 3'd6;
    
    reg [2:0] state, next_state;
    
    //--------------------------------------------------------------------------
    // Counters
    //--------------------------------------------------------------------------
    reg [15:0] neuron_idx;      // Current output neuron [0, NUM_OUTPUTS-1]
    reg [15:0] input_idx;       // Current input index [0, NUM_INPUTS-1]
    
    //--------------------------------------------------------------------------
    // MAC Accumulator
    //--------------------------------------------------------------------------
    reg signed [ACC_WIDTH-1:0] accumulator;
    reg [WEIGHT_WIDTH-1:0]     bias_reg;
    reg [WEIGHT_WIDTH-1:0]     weight_reg;
    reg [DATA_WIDTH-1:0]       input_reg;
    
    // Pipeline delay registers
    reg weight_valid, input_valid, mac_valid;
    
    //--------------------------------------------------------------------------
    // Address Generation
    //--------------------------------------------------------------------------
    // Weight address: neuron_idx * NUM_INPUTS + input_idx
    assign weight_addr = neuron_idx * NUM_INPUTS + input_idx;
    
    // Bias address: neuron_idx
    assign bias_addr = neuron_idx[7:0];
    
    // Input address: input_idx
    assign input_addr = input_idx;
    
    // Read enable during accumulation
    assign input_rd_en = (state == ACCUMULATE);
    
    //--------------------------------------------------------------------------
    // Signed Multiplication
    //--------------------------------------------------------------------------
    wire signed [DATA_WIDTH:0]   input_ext;
    wire signed [WEIGHT_WIDTH:0] weight_ext;
    wire signed [DATA_WIDTH+WEIGHT_WIDTH+1:0] mult_result;
    
    assign input_ext  = {1'b0, input_reg};  // Unsigned extension for input
    assign weight_ext = {weight_reg[WEIGHT_WIDTH-1], weight_reg};  // Sign extension
    assign mult_result = input_ext * weight_ext;
    
    //--------------------------------------------------------------------------
    // State Machine - Sequential
    //--------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
        end else begin
            state <= next_state;
        end
    end
    
    //--------------------------------------------------------------------------
    // State Machine - Combinational
    //--------------------------------------------------------------------------
    always @(*) begin
        next_state = state;
        
        case (state)
            IDLE: begin
                if (start)
                    next_state = LOAD_BIAS;
            end
            
            LOAD_BIAS: begin
                next_state = ACCUMULATE;
            end
            
            ACCUMULATE: begin
                // Stay in accumulate until all inputs processed
                // Account for pipeline delay
                if (input_idx == NUM_INPUTS + 1)
                    next_state = APPLY_ACT;
            end
            
            APPLY_ACT: begin
                next_state = WRITE_OUT;
            end
            
            WRITE_OUT: begin
                next_state = NEXT_NEURON;
            end
            
            NEXT_NEURON: begin
                if (neuron_idx == NUM_OUTPUTS - 1)
                    next_state = DONE_STATE;
                else
                    next_state = LOAD_BIAS;
            end
            
            DONE_STATE: begin
                next_state = IDLE;
            end
            
            default: next_state = IDLE;
        endcase
    end
    
    //--------------------------------------------------------------------------
    // Datapath Operations
    //--------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            neuron_idx    <= 16'd0;
            input_idx     <= 16'd0;
            accumulator   <= {ACC_WIDTH{1'b0}};
            bias_reg      <= {WEIGHT_WIDTH{1'b0}};
            weight_reg    <= {WEIGHT_WIDTH{1'b0}};
            input_reg     <= {DATA_WIDTH{1'b0}};
            weight_valid  <= 1'b0;
            input_valid   <= 1'b0;
            mac_valid     <= 1'b0;
            output_data   <= {DATA_WIDTH{1'b0}};
            output_addr   <= 16'd0;
            output_wr_en  <= 1'b0;
        end else begin
            // Default
            output_wr_en <= 1'b0;
            
            // Pipeline control
            weight_valid <= (state == ACCUMULATE) && (input_idx < NUM_INPUTS);
            input_valid  <= weight_valid;
            mac_valid    <= input_valid;
            
            case (state)
                IDLE: begin
                    if (start) begin
                        neuron_idx <= 16'd0;
                    end
                end
                
                LOAD_BIAS: begin
                    // Load bias and initialize accumulator
                    bias_reg <= bias_data;
                    accumulator <= {{(ACC_WIDTH-WEIGHT_WIDTH){bias_data[WEIGHT_WIDTH-1]}}, bias_data} << FRAC_BITS;
                    input_idx <= 16'd0;
                end
                
                ACCUMULATE: begin
                    // Register weight and input data from memory
                    weight_reg <= weight_data;
                    input_reg  <= input_data;
                    
                    // Increment input index
                    if (input_idx <= NUM_INPUTS)
                        input_idx <= input_idx + 1'b1;
                    
                    // Accumulate when MAC is valid (pipeline delay)
                    if (mac_valid) begin
                        accumulator <= accumulator + 
                            {{(ACC_WIDTH-DATA_WIDTH-WEIGHT_WIDTH-2){mult_result[DATA_WIDTH+WEIGHT_WIDTH+1]}}, mult_result};
                    end
                end
                
                APPLY_ACT: begin
                    // Apply ReLU if enabled
                    if (APPLY_RELU) begin
                        if (accumulator[ACC_WIDTH-1]) begin
                            // Negative -> 0 (ReLU)
                            output_data <= {DATA_WIDTH{1'b0}};
                        end else begin
                            // Scale down and saturate
                            if (|accumulator[ACC_WIDTH-2:DATA_WIDTH+FRAC_BITS]) begin
                                output_data <= {DATA_WIDTH{1'b1}};  // Saturation
                            end else begin
                                output_data <= accumulator[DATA_WIDTH+FRAC_BITS-1:FRAC_BITS];
                            end
                        end
                    end else begin
                        // No ReLU (output layer) - just scale
                        // For softmax, we need full precision output
                        // Truncate to DATA_WIDTH, keep sign in separate logic if needed
                        if (accumulator[ACC_WIDTH-1]) begin
                            output_data <= {DATA_WIDTH{1'b0}};  // Negative = 0 for prob
                        end else begin
                            output_data <= accumulator[DATA_WIDTH+FRAC_BITS-1:FRAC_BITS];
                        end
                    end
                end
                
                WRITE_OUT: begin
                    output_addr  <= neuron_idx;
                    output_wr_en <= 1'b1;
                end
                
                NEXT_NEURON: begin
                    neuron_idx <= neuron_idx + 1'b1;
                    input_idx  <= 16'd0;
                end
                
                DONE_STATE: begin
                    neuron_idx <= 16'd0;
                end
            endcase
        end
    end
    
    //--------------------------------------------------------------------------
    // Output Signals
    //--------------------------------------------------------------------------
    assign done  = (state == DONE_STATE);
    assign ready = (state == IDLE);

endmodule
