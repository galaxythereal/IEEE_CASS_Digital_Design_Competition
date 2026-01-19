//==============================================================================
// IEEE CASS 2025 - LeNet-5 CNN FPGA Implementation
// Max Pooling Layer Module
//==============================================================================
//
// Description:
//   2x2 max pooling with stride 2 for feature map downsampling.
//   Reduces spatial dimensions by factor of 2.
//   Operates on all input channels in parallel.
//
// MAXPOOL1: 24x24x6  -> 12x12x6
// MAXPOOL2: 8x8x16   -> 4x4x16
//
// Author: IEEE CASS 2025 Competition Entry
// Date: January 2026
//==============================================================================

`timescale 1ns / 1ps

module maxpool_layer #(
    parameter DATA_WIDTH     = 8,
    parameter INPUT_SIZE     = 24,      // Input spatial size (24 for POOL1, 8 for POOL2)
    parameter NUM_CHANNELS   = 6,       // Number of channels (6 for POOL1, 16 for POOL2)
    parameter POOL_SIZE      = 2,       // 2x2 pooling window
    parameter STRIDE         = 2        // Stride of 2
)(
    //--------------------------------------------------------------------------
    // Clock and Reset
    //--------------------------------------------------------------------------
    input  wire                     clk,
    input  wire                     rst_n,
    
    //--------------------------------------------------------------------------
    // Control Interface
    //--------------------------------------------------------------------------
    input  wire                     start,          // Start pooling
    output wire                     done,           // Pooling complete
    output wire                     ready,          // Ready for operation
    
    //--------------------------------------------------------------------------
    // Input Feature Map Interface
    //--------------------------------------------------------------------------
    input  wire [DATA_WIDTH-1:0]    ifmap_data,     // Input feature data
    output wire [15:0]              ifmap_addr,     // Input feature address
    output wire                     ifmap_rd_en,    // Read enable
    
    //--------------------------------------------------------------------------
    // Output Feature Map Interface
    //--------------------------------------------------------------------------
    output reg  [DATA_WIDTH-1:0]    ofmap_data,     // Output feature data (max value)
    output reg  [15:0]              ofmap_addr,     // Output feature address
    output reg                      ofmap_wr_en     // Write enable
);

    //--------------------------------------------------------------------------
    // Local Parameters
    //--------------------------------------------------------------------------
    localparam OUTPUT_SIZE = INPUT_SIZE / STRIDE;  // 12 for POOL1, 4 for POOL2
    
    //--------------------------------------------------------------------------
    // State Machine
    //--------------------------------------------------------------------------
    localparam [2:0]
        IDLE        = 3'd0,
        FETCH_TL    = 3'd1,     // Top-left
        FETCH_TR    = 3'd2,     // Top-right
        FETCH_BL    = 3'd3,     // Bottom-left
        FETCH_BR    = 3'd4,     // Bottom-right
        COMPUTE_MAX = 3'd5,
        WRITE_OUT   = 3'd6,
        NEXT_POS    = 3'd7;
    
    reg [2:0] state, next_state;
    
    //--------------------------------------------------------------------------
    // Counters and Position
    //--------------------------------------------------------------------------
    reg [7:0] channel_idx;          // Current channel [0, NUM_CHANNELS-1]
    reg [7:0] out_row;              // Output row [0, OUTPUT_SIZE-1]
    reg [7:0] out_col;              // Output column [0, OUTPUT_SIZE-1]
    
    //--------------------------------------------------------------------------
    // Pool Window Buffer (2x2 values)
    //--------------------------------------------------------------------------
    reg [DATA_WIDTH-1:0] pool_buffer [0:3];  // TL, TR, BL, BR
    reg [1:0] fetch_idx;
    
    //--------------------------------------------------------------------------
    // Address Generation
    //--------------------------------------------------------------------------
    wire [7:0] in_row_base, in_col_base;
    wire [7:0] in_row, in_col;
    reg  [15:0] ifmap_addr_reg;
    
    // Base position in input (multiply output position by stride)
    assign in_row_base = out_row * STRIDE;
    assign in_col_base = out_col * STRIDE;
    
    // Current fetch position within 2x2 window
    assign in_row = in_row_base + fetch_idx[1];
    assign in_col = in_col_base + fetch_idx[0];
    
    // Input address: channel * INPUT_SIZE^2 + row * INPUT_SIZE + col
    assign ifmap_addr = channel_idx * INPUT_SIZE * INPUT_SIZE + in_row * INPUT_SIZE + in_col;
    
    // Read enable during fetch states
    assign ifmap_rd_en = (state >= FETCH_TL && state <= FETCH_BR);
    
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
                    next_state = FETCH_TL;
            end
            
            FETCH_TL: next_state = FETCH_TR;
            FETCH_TR: next_state = FETCH_BL;
            FETCH_BL: next_state = FETCH_BR;
            FETCH_BR: next_state = COMPUTE_MAX;
            COMPUTE_MAX: next_state = WRITE_OUT;
            
            WRITE_OUT: next_state = NEXT_POS;
            
            NEXT_POS: begin
                if (out_col == OUTPUT_SIZE - 1 && 
                    out_row == OUTPUT_SIZE - 1 && 
                    channel_idx == NUM_CHANNELS - 1) begin
                    next_state = IDLE;
                end else begin
                    next_state = FETCH_TL;
                end
            end
            
            default: next_state = IDLE;
        endcase
    end
    
    //--------------------------------------------------------------------------
    // Datapath Operations
    //--------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            channel_idx <= 8'd0;
            out_row     <= 8'd0;
            out_col     <= 8'd0;
            fetch_idx   <= 2'd0;
            ofmap_data  <= {DATA_WIDTH{1'b0}};
            ofmap_addr  <= 16'd0;
            ofmap_wr_en <= 1'b0;
            pool_buffer[0] <= {DATA_WIDTH{1'b0}};
            pool_buffer[1] <= {DATA_WIDTH{1'b0}};
            pool_buffer[2] <= {DATA_WIDTH{1'b0}};
            pool_buffer[3] <= {DATA_WIDTH{1'b0}};
        end else begin
            // Default
            ofmap_wr_en <= 1'b0;
            
            case (state)
                IDLE: begin
                    if (start) begin
                        channel_idx <= 8'd0;
                        out_row     <= 8'd0;
                        out_col     <= 8'd0;
                        fetch_idx   <= 2'd0;
                    end
                end
                
                FETCH_TL: begin
                    pool_buffer[0] <= ifmap_data;
                    fetch_idx <= 2'd1;
                end
                
                FETCH_TR: begin
                    pool_buffer[1] <= ifmap_data;
                    fetch_idx <= 2'd2;
                end
                
                FETCH_BL: begin
                    pool_buffer[2] <= ifmap_data;
                    fetch_idx <= 2'd3;
                end
                
                FETCH_BR: begin
                    pool_buffer[3] <= ifmap_data;
                    fetch_idx <= 2'd0;
                end
                
                COMPUTE_MAX: begin
                    // Find maximum of 4 values
                    // Uses comparator tree for efficiency
                    begin : max_computation
                        reg [DATA_WIDTH-1:0] max01, max23, max_final;
                        
                        // First level comparison
                        max01 = (pool_buffer[0] > pool_buffer[1]) ? pool_buffer[0] : pool_buffer[1];
                        max23 = (pool_buffer[2] > pool_buffer[3]) ? pool_buffer[2] : pool_buffer[3];
                        
                        // Second level comparison
                        max_final = (max01 > max23) ? max01 : max23;
                        
                        ofmap_data <= max_final;
                    end
                    
                    // Calculate output address
                    ofmap_addr <= channel_idx * OUTPUT_SIZE * OUTPUT_SIZE + 
                                  out_row * OUTPUT_SIZE + out_col;
                end
                
                WRITE_OUT: begin
                    ofmap_wr_en <= 1'b1;
                end
                
                NEXT_POS: begin
                    // Update position counters
                    if (out_col == OUTPUT_SIZE - 1) begin
                        out_col <= 8'd0;
                        if (out_row == OUTPUT_SIZE - 1) begin
                            out_row <= 8'd0;
                            channel_idx <= channel_idx + 1'b1;
                        end else begin
                            out_row <= out_row + 1'b1;
                        end
                    end else begin
                        out_col <= out_col + 1'b1;
                    end
                end
            endcase
        end
    end
    
    //--------------------------------------------------------------------------
    // Output Signals
    //--------------------------------------------------------------------------
    assign done  = (state == NEXT_POS) && 
                   (out_col == OUTPUT_SIZE - 1) && 
                   (out_row == OUTPUT_SIZE - 1) && 
                   (channel_idx == NUM_CHANNELS - 1);
    assign ready = (state == IDLE);

endmodule
