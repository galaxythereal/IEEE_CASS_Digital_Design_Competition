//==============================================================================
// IEEE CASS 2025 - LeNet-5 CNN FPGA Implementation
// Convolution Layer Module
//==============================================================================
//
// Description:
//   Configurable convolution layer supporting CONV1 and CONV2 operations.
//   Uses 16 parallel PE matrices for simultaneous filter computation.
//   Integrates ReLU activation after convolution.
//
// CONV1: Input 28x28x1  -> 6 filters  -> Output 24x24x6  (then pool to 12x12x6)
// CONV2: Input 12x12x6  -> 16 filters -> Output 8x8x16   (then pool to 4x4x16)
//
// Author: IEEE CASS 2025 Competition Entry
// Date: January 2026
//==============================================================================

`timescale 1ns / 1ps

module conv_layer #(
    parameter DATA_WIDTH    = 8,
    parameter WEIGHT_WIDTH  = 7,
    parameter ACC_WIDTH     = 20,
    parameter FRAC_BITS     = 4,
    parameter KERNEL_SIZE   = 5,        // 5x5 kernel
    parameter NUM_FILTERS   = 6,        // Number of output channels (6 for CONV1, 16 for CONV2)
    parameter INPUT_SIZE    = 28,       // Input feature map size (28 for CONV1, 12 for CONV2)
    parameter INPUT_CHANNELS = 1        // Input channels (1 for CONV1, 6 for CONV2)
)(
    //--------------------------------------------------------------------------
    // Clock and Reset
    //--------------------------------------------------------------------------
    input  wire                         clk,
    input  wire                         rst_n,
    
    //--------------------------------------------------------------------------
    // Control Interface
    //--------------------------------------------------------------------------
    input  wire                         start,          // Start convolution
    input  wire                         load_weights,   // Weight loading mode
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
    // Input Feature Map Interface
    //--------------------------------------------------------------------------
    input  wire [DATA_WIDTH-1:0]        ifmap_data,     // Input feature data
    output wire [15:0]                  ifmap_addr,     // Input feature address
    output wire                         ifmap_rd_en,    // Read enable
    
    //--------------------------------------------------------------------------
    // Output Feature Map Interface
    //--------------------------------------------------------------------------
    output reg  [DATA_WIDTH-1:0]        ofmap_data,     // Output feature data
    output reg  [15:0]                  ofmap_addr,     // Output feature address
    output reg                          ofmap_wr_en     // Write enable
);

    //--------------------------------------------------------------------------
    // Local Parameters
    //--------------------------------------------------------------------------
    localparam OUTPUT_SIZE = INPUT_SIZE - KERNEL_SIZE + 1;  // 24 for CONV1, 8 for CONV2
    localparam WEIGHTS_PER_FILTER = KERNEL_SIZE * KERNEL_SIZE * INPUT_CHANNELS;
    
    //--------------------------------------------------------------------------
    // State Machine
    //--------------------------------------------------------------------------
    localparam [3:0] 
        IDLE        = 4'd0,
        LOAD_BIAS   = 4'd1,
        LOAD_WEIGHT = 4'd2,
        FETCH_DATA  = 4'd3,
        COMPUTE     = 4'd4,
        WAIT_RESULT = 4'd5,
        APPLY_RELU  = 4'd6,
        WRITE_OUT   = 4'd7,
        NEXT_POS    = 4'd8,
        NEXT_FILTER = 4'd9,
        DONE_STATE  = 4'd10;
    
    reg [3:0] state, next_state;
    
    //--------------------------------------------------------------------------
    // Counters and Position Tracking
    //--------------------------------------------------------------------------
    reg [7:0]  filter_idx;          // Current filter index [0, NUM_FILTERS-1]
    reg [7:0]  out_row;             // Output row position [0, OUTPUT_SIZE-1]
    reg [7:0]  out_col;             // Output column position [0, OUTPUT_SIZE-1]
    reg [7:0]  kernel_row;          // Kernel row [0, KERNEL_SIZE-1]
    reg [7:0]  kernel_col;          // Kernel column [0, KERNEL_SIZE-1]
    reg [7:0]  input_ch;            // Input channel [0, INPUT_CHANNELS-1]
    reg [15:0] weight_cnt;          // Weight loading counter
    
    //--------------------------------------------------------------------------
    // Weight Storage (for current filter)
    //--------------------------------------------------------------------------
    reg [WEIGHT_WIDTH-1:0] weight_buffer [0:KERNEL_SIZE*KERNEL_SIZE-1];
    reg [WEIGHT_WIDTH-1:0] bias_buffer;
    
    //--------------------------------------------------------------------------
    // Accumulator for convolution result
    //--------------------------------------------------------------------------
    reg signed [ACC_WIDTH-1:0] conv_acc;
    
    //--------------------------------------------------------------------------
    // Data Fetch Registers
    //--------------------------------------------------------------------------
    reg [DATA_WIDTH-1:0] ifmap_buffer [0:KERNEL_SIZE*KERNEL_SIZE-1];
    reg [7:0] fetch_idx;
    
    //--------------------------------------------------------------------------
    // Address Generation
    //--------------------------------------------------------------------------
    wire [15:0] base_weight_addr;
    wire [15:0] base_ifmap_addr;
    wire [15:0] base_ofmap_addr;
    
    // Weight address: filter_idx * WEIGHTS_PER_FILTER + weight_cnt
    assign base_weight_addr = filter_idx * WEIGHTS_PER_FILTER;
    assign weight_addr = base_weight_addr + weight_cnt;
    
    // Bias address: filter_idx
    assign bias_addr = filter_idx;
    
    // Input feature map address: (out_row + kernel_row) * INPUT_SIZE + (out_col + kernel_col)
    wire [7:0] ifmap_row, ifmap_col;
    assign ifmap_row = out_row + kernel_row;
    assign ifmap_col = out_col + kernel_col;
    assign ifmap_addr = ifmap_row * INPUT_SIZE + ifmap_col + (input_ch * INPUT_SIZE * INPUT_SIZE);
    assign ifmap_rd_en = (state == FETCH_DATA);
    
    // Output feature map address: filter_idx * OUTPUT_SIZE * OUTPUT_SIZE + out_row * OUTPUT_SIZE + out_col
    assign base_ofmap_addr = filter_idx * OUTPUT_SIZE * OUTPUT_SIZE;
    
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
                else if (load_weights)
                    next_state = LOAD_WEIGHT;
            end
            
            LOAD_BIAS: begin
                next_state = LOAD_WEIGHT;
            end
            
            LOAD_WEIGHT: begin
                if (weight_cnt == WEIGHTS_PER_FILTER - 1)
                    next_state = FETCH_DATA;
            end
            
            FETCH_DATA: begin
                if (fetch_idx == KERNEL_SIZE * KERNEL_SIZE - 1)
                    next_state = COMPUTE;
            end
            
            COMPUTE: begin
                next_state = WAIT_RESULT;
            end
            
            WAIT_RESULT: begin
                next_state = APPLY_RELU;
            end
            
            APPLY_RELU: begin
                next_state = WRITE_OUT;
            end
            
            WRITE_OUT: begin
                next_state = NEXT_POS;
            end
            
            NEXT_POS: begin
                if (out_col == OUTPUT_SIZE - 1 && out_row == OUTPUT_SIZE - 1)
                    next_state = NEXT_FILTER;
                else
                    next_state = FETCH_DATA;
            end
            
            NEXT_FILTER: begin
                if (filter_idx == NUM_FILTERS - 1)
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
    integer i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            filter_idx <= 8'd0;
            out_row    <= 8'd0;
            out_col    <= 8'd0;
            kernel_row <= 8'd0;
            kernel_col <= 8'd0;
            input_ch   <= 8'd0;
            weight_cnt <= 16'd0;
            fetch_idx  <= 8'd0;
            conv_acc   <= {ACC_WIDTH{1'b0}};
            bias_buffer <= {WEIGHT_WIDTH{1'b0}};
            ofmap_data <= {DATA_WIDTH{1'b0}};
            ofmap_addr <= 16'd0;
            ofmap_wr_en <= 1'b0;
            
            for (i = 0; i < KERNEL_SIZE*KERNEL_SIZE; i = i + 1) begin
                weight_buffer[i] <= {WEIGHT_WIDTH{1'b0}};
                ifmap_buffer[i]  <= {DATA_WIDTH{1'b0}};
            end
        end else begin
            // Default
            ofmap_wr_en <= 1'b0;
            
            case (state)
                IDLE: begin
                    if (start) begin
                        filter_idx <= 8'd0;
                        out_row    <= 8'd0;
                        out_col    <= 8'd0;
                    end
                end
                
                LOAD_BIAS: begin
                    bias_buffer <= bias_data;
                    weight_cnt  <= 16'd0;
                end
                
                LOAD_WEIGHT: begin
                    weight_buffer[weight_cnt] <= weight_data;
                    weight_cnt <= weight_cnt + 1'b1;
                    if (weight_cnt == WEIGHTS_PER_FILTER - 1) begin
                        fetch_idx  <= 8'd0;
                        kernel_row <= 8'd0;
                        kernel_col <= 8'd0;
                        input_ch   <= 8'd0;
                    end
                end
                
                FETCH_DATA: begin
                    ifmap_buffer[fetch_idx] <= ifmap_data;
                    fetch_idx <= fetch_idx + 1'b1;
                    
                    // Update kernel position
                    if (kernel_col == KERNEL_SIZE - 1) begin
                        kernel_col <= 8'd0;
                        kernel_row <= kernel_row + 1'b1;
                    end else begin
                        kernel_col <= kernel_col + 1'b1;
                    end
                end
                
                COMPUTE: begin
                    // Perform convolution: sum of (data * weight) + bias
                    conv_acc <= {ACC_WIDTH{1'b0}};
                end
                
                WAIT_RESULT: begin
                    // Compute dot product
                    begin : compute_conv
                        reg signed [ACC_WIDTH-1:0] sum;
                        integer j;
                        sum = {{(ACC_WIDTH-WEIGHT_WIDTH){bias_buffer[WEIGHT_WIDTH-1]}}, bias_buffer} << FRAC_BITS;
                        
                        for (j = 0; j < KERNEL_SIZE*KERNEL_SIZE; j = j + 1) begin
                            sum = sum + $signed({1'b0, ifmap_buffer[j]}) * 
                                       $signed({weight_buffer[j][WEIGHT_WIDTH-1], weight_buffer[j]});
                        end
                        conv_acc <= sum;
                    end
                end
                
                APPLY_RELU: begin
                    // ReLU: max(0, x)
                    if (conv_acc[ACC_WIDTH-1]) begin
                        // Negative -> 0
                        ofmap_data <= {DATA_WIDTH{1'b0}};
                    end else begin
                        // Scale down and saturate
                        ofmap_data <= (|conv_acc[ACC_WIDTH-2:DATA_WIDTH+FRAC_BITS]) ? 
                                      {DATA_WIDTH{1'b1}} : 
                                      conv_acc[DATA_WIDTH+FRAC_BITS-1:FRAC_BITS];
                    end
                end
                
                WRITE_OUT: begin
                    ofmap_addr  <= base_ofmap_addr + out_row * OUTPUT_SIZE + out_col;
                    ofmap_wr_en <= 1'b1;
                end
                
                NEXT_POS: begin
                    fetch_idx  <= 8'd0;
                    kernel_row <= 8'd0;
                    kernel_col <= 8'd0;
                    
                    if (out_col == OUTPUT_SIZE - 1) begin
                        out_col <= 8'd0;
                        out_row <= out_row + 1'b1;
                    end else begin
                        out_col <= out_col + 1'b1;
                    end
                end
                
                NEXT_FILTER: begin
                    filter_idx <= filter_idx + 1'b1;
                    out_row    <= 8'd0;
                    out_col    <= 8'd0;
                    weight_cnt <= 16'd0;
                end
                
                DONE_STATE: begin
                    // Reset for next operation
                    filter_idx <= 8'd0;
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
