//==============================================================================
// IEEE CASS 2025 - LeNet-5 CNN FPGA Implementation
// Master Control Unit
//==============================================================================
//
// Description:
//   Master FSM controller that coordinates the entire CNN pipeline.
//   Orchestrates CONV1 -> POOL1 -> CONV2 -> POOL2 -> FC1 -> FC2 -> FC3.
//   Handles UART communication for receiving images and sending results.
//   Based on reference paper control architecture (Figure 10).
//
// Operation Flow:
//   1. Wait for UART to receive complete image (784 bytes)
//   2. Execute CNN layers sequentially
//   3. Determine classification result (argmax)
//   4. Send result via UART
//   5. Return to wait state
//
// Author: IEEE CASS 2025 Competition Entry
// Date: January 2026
//==============================================================================

`timescale 1ns / 1ps

module control_unit #(
    parameter DATA_WIDTH   = 8,
    parameter IMAGE_SIZE   = 784,       // 28x28 pixels
    parameter NUM_CLASSES  = 10
)(
    //--------------------------------------------------------------------------
    // Clock and Reset
    //--------------------------------------------------------------------------
    input  wire                     clk,
    input  wire                     rst_n,
    
    //--------------------------------------------------------------------------
    // UART Interface
    //--------------------------------------------------------------------------
    input  wire [7:0]               uart_rx_data,
    input  wire                     uart_rx_valid,
    output reg  [7:0]               uart_tx_data,
    output reg                      uart_tx_start,
    input  wire                     uart_tx_busy,
    
    //--------------------------------------------------------------------------
    // Layer Control Signals
    //--------------------------------------------------------------------------
    // CONV1
    output reg                      conv1_start,
    input  wire                     conv1_done,
    input  wire                     conv1_ready,
    
    // POOL1
    output reg                      pool1_start,
    input  wire                     pool1_done,
    input  wire                     pool1_ready,
    
    // CONV2
    output reg                      conv2_start,
    input  wire                     conv2_done,
    input  wire                     conv2_ready,
    
    // POOL2
    output reg                      pool2_start,
    input  wire                     pool2_done,
    input  wire                     pool2_ready,
    
    // FC1
    output reg                      fc1_start,
    input  wire                     fc1_done,
    input  wire                     fc1_ready,
    
    // FC2
    output reg                      fc2_start,
    input  wire                     fc2_done,
    input  wire                     fc2_ready,
    
    // FC3
    output reg                      fc3_start,
    input  wire                     fc3_done,
    input  wire                     fc3_ready,
    
    //--------------------------------------------------------------------------
    // Image Buffer Control
    //--------------------------------------------------------------------------
    output reg  [DATA_WIDTH-1:0]    img_buf_wdata,
    output reg  [15:0]              img_buf_waddr,
    output reg                      img_buf_wen,
    
    //--------------------------------------------------------------------------
    // Result Buffer Interface
    //--------------------------------------------------------------------------
    input  wire [DATA_WIDTH-1:0]    result_data,
    output reg  [3:0]               result_addr,    // 10 classes
    output reg                      result_rd_en,
    
    //--------------------------------------------------------------------------
    // Status and Debug
    //--------------------------------------------------------------------------
    output reg  [3:0]               classification, // Final class (0-9)
    output reg                      result_valid,   // Classification complete
    output reg  [3:0]               current_state,  // For debug LEDs
    output reg                      busy            // Processing in progress
);

    //--------------------------------------------------------------------------
    // State Machine
    //--------------------------------------------------------------------------
    localparam [3:0]
        S_IDLE          = 4'd0,
        S_RECEIVE_IMG   = 4'd1,
        S_CONV1         = 4'd2,
        S_WAIT_CONV1    = 4'd3,
        S_POOL1         = 4'd4,
        S_WAIT_POOL1    = 4'd5,
        S_CONV2         = 4'd6,
        S_WAIT_CONV2    = 4'd7,
        S_POOL2         = 4'd8,
        S_WAIT_POOL2    = 4'd9,
        S_FC1           = 4'd10,
        S_WAIT_FC1      = 4'd11,
        S_FC2           = 4'd12,
        S_WAIT_FC2      = 4'd13,
        S_FC3           = 4'd14,
        S_WAIT_FC3      = 4'd15;
        
    localparam [3:0]
        S_ARGMAX        = 4'd0,     // Extended states (use sub-FSM)
        S_SEND_RESULT   = 4'd1,
        S_WAIT_TX       = 4'd2;
    
    reg [3:0] state, next_state;
    reg [1:0] final_state;          // Sub-FSM for argmax and transmit
    
    //--------------------------------------------------------------------------
    // Counters
    //--------------------------------------------------------------------------
    reg [15:0] pixel_count;         // Received pixel counter
    reg [3:0]  argmax_idx;          // Argmax scan index
    reg [DATA_WIDTH-1:0] max_value; // Current maximum value
    reg [3:0]  max_class;           // Class with maximum value
    
    //--------------------------------------------------------------------------
    // Main State Machine - Sequential
    //--------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE;
        end else begin
            state <= next_state;
        end
    end
    
    //--------------------------------------------------------------------------
    // Main State Machine - Combinational
    //--------------------------------------------------------------------------
    always @(*) begin
        next_state = state;
        
        case (state)
            S_IDLE: begin
                if (uart_rx_valid)
                    next_state = S_RECEIVE_IMG;
            end
            
            S_RECEIVE_IMG: begin
                if (pixel_count == IMAGE_SIZE - 1 && uart_rx_valid)
                    next_state = S_CONV1;
            end
            
            S_CONV1:      next_state = S_WAIT_CONV1;
            S_WAIT_CONV1: if (conv1_done) next_state = S_POOL1;
            
            S_POOL1:      next_state = S_WAIT_POOL1;
            S_WAIT_POOL1: if (pool1_done) next_state = S_CONV2;
            
            S_CONV2:      next_state = S_WAIT_CONV2;
            S_WAIT_CONV2: if (conv2_done) next_state = S_POOL2;
            
            S_POOL2:      next_state = S_WAIT_POOL2;
            S_WAIT_POOL2: if (pool2_done) next_state = S_FC1;
            
            S_FC1:        next_state = S_WAIT_FC1;
            S_WAIT_FC1:   if (fc1_done) next_state = S_FC2;
            
            S_FC2:        next_state = S_WAIT_FC2;
            S_WAIT_FC2:   if (fc2_done) next_state = S_FC3;
            
            S_FC3:        next_state = S_WAIT_FC3;
            S_WAIT_FC3: begin
                if (fc3_done) begin
                    // Continue processing in sub-FSM
                    // Stay in this state until done
                end
            end
            
            default: next_state = S_IDLE;
        endcase
    end
    
    //--------------------------------------------------------------------------
    // Datapath and Control Signals
    //--------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            // Reset all outputs
            conv1_start   <= 1'b0;
            pool1_start   <= 1'b0;
            conv2_start   <= 1'b0;
            pool2_start   <= 1'b0;
            fc1_start     <= 1'b0;
            fc2_start     <= 1'b0;
            fc3_start     <= 1'b0;
            
            img_buf_wdata <= {DATA_WIDTH{1'b0}};
            img_buf_waddr <= 16'd0;
            img_buf_wen   <= 1'b0;
            
            uart_tx_data  <= 8'd0;
            uart_tx_start <= 1'b0;
            
            result_addr   <= 4'd0;
            result_rd_en  <= 1'b0;
            
            pixel_count   <= 16'd0;
            argmax_idx    <= 4'd0;
            max_value     <= {DATA_WIDTH{1'b0}};
            max_class     <= 4'd0;
            
            classification <= 4'd0;
            result_valid   <= 1'b0;
            current_state  <= 4'd0;
            busy           <= 1'b0;
            final_state    <= 2'd0;
        end else begin
            // Default values
            conv1_start   <= 1'b0;
            pool1_start   <= 1'b0;
            conv2_start   <= 1'b0;
            pool2_start   <= 1'b0;
            fc1_start     <= 1'b0;
            fc2_start     <= 1'b0;
            fc3_start     <= 1'b0;
            img_buf_wen   <= 1'b0;
            uart_tx_start <= 1'b0;
            result_rd_en  <= 1'b0;
            result_valid  <= 1'b0;
            
            current_state <= state;
            
            case (state)
                //--------------------------------------------------
                // Idle - Wait for incoming image
                //--------------------------------------------------
                S_IDLE: begin
                    busy <= 1'b0;
                    pixel_count <= 16'd0;
                    
                    if (uart_rx_valid) begin
                        // First pixel received
                        img_buf_wdata <= uart_rx_data;
                        img_buf_waddr <= 16'd0;
                        img_buf_wen   <= 1'b1;
                        pixel_count   <= 16'd1;
                        busy          <= 1'b1;
                    end
                end
                
                //--------------------------------------------------
                // Receive Image - Store incoming pixels
                //--------------------------------------------------
                S_RECEIVE_IMG: begin
                    busy <= 1'b1;
                    
                    if (uart_rx_valid && pixel_count < IMAGE_SIZE) begin
                        img_buf_wdata <= uart_rx_data;
                        img_buf_waddr <= pixel_count;
                        img_buf_wen   <= 1'b1;
                        pixel_count   <= pixel_count + 1'b1;
                    end
                end
                
                //--------------------------------------------------
                // Layer Execution States
                //--------------------------------------------------
                S_CONV1: begin
                    conv1_start <= 1'b1;
                end
                
                S_WAIT_CONV1: begin
                    // Wait for CONV1 done
                end
                
                S_POOL1: begin
                    pool1_start <= 1'b1;
                end
                
                S_WAIT_POOL1: begin
                    // Wait for POOL1 done
                end
                
                S_CONV2: begin
                    conv2_start <= 1'b1;
                end
                
                S_WAIT_CONV2: begin
                    // Wait for CONV2 done
                end
                
                S_POOL2: begin
                    pool2_start <= 1'b1;
                end
                
                S_WAIT_POOL2: begin
                    // Wait for POOL2 done
                end
                
                S_FC1: begin
                    fc1_start <= 1'b1;
                end
                
                S_WAIT_FC1: begin
                    // Wait for FC1 done
                end
                
                S_FC2: begin
                    fc2_start <= 1'b1;
                end
                
                S_WAIT_FC2: begin
                    // Wait for FC2 done
                end
                
                S_FC3: begin
                    fc3_start   <= 1'b1;
                    final_state <= S_ARGMAX;
                    argmax_idx  <= 4'd0;
                    max_value   <= {DATA_WIDTH{1'b0}};
                    max_class   <= 4'd0;
                end
                
                //--------------------------------------------------
                // Post-FC3: Argmax and Transmit Result
                //--------------------------------------------------
                S_WAIT_FC3: begin
                    if (fc3_done || final_state != S_ARGMAX) begin
                        case (final_state)
                            S_ARGMAX: begin
                                // Read output values and find maximum
                                result_addr  <= argmax_idx;
                                result_rd_en <= 1'b1;
                                
                                // Compare with current max (1 cycle delay for read)
                                if (argmax_idx > 4'd0) begin
                                    if (result_data > max_value) begin
                                        max_value <= result_data;
                                        max_class <= argmax_idx - 1'b1;
                                    end
                                end
                                
                                if (argmax_idx == NUM_CLASSES) begin
                                    // Final comparison
                                    if (result_data > max_value) begin
                                        classification <= argmax_idx - 1'b1;
                                    end else begin
                                        classification <= max_class;
                                    end
                                    final_state <= S_SEND_RESULT;
                                end else begin
                                    argmax_idx <= argmax_idx + 1'b1;
                                end
                            end
                            
                            S_SEND_RESULT: begin
                                // Send classification result via UART
                                if (!uart_tx_busy) begin
                                    uart_tx_data  <= {4'd0, classification};
                                    uart_tx_start <= 1'b1;
                                    final_state   <= S_WAIT_TX;
                                end
                            end
                            
                            S_WAIT_TX: begin
                                // Wait for transmission to complete
                                if (!uart_tx_busy && !uart_tx_start) begin
                                    result_valid <= 1'b1;
                                    busy         <= 1'b0;
                                    // Return to idle on next clock
                                end
                            end
                            
                            default: final_state <= S_ARGMAX;
                        endcase
                    end
                end
            endcase
        end
    end

endmodule
