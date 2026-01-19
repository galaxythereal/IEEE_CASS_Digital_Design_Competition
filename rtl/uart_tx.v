//==============================================================================
// IEEE CASS 2025 - LeNet-5 CNN FPGA Implementation
// UART Transmitter Module
//==============================================================================
//
// Description:
//   UART transmitter for sending classification results to host PC.
//   8N1 format (8 data bits, no parity, 1 stop bit).
//
// For Arty A7: UART on USB-UART bridge (pins A9/D10)
// Default baud rate: 115200
//
// Author: IEEE CASS 2025 Competition Entry
// Date: January 2026
//==============================================================================

`timescale 1ns / 1ps

module uart_tx #(
    parameter CLK_FREQ  = 100_000_000,  // System clock frequency (100 MHz for Arty)
    parameter BAUD_RATE = 115200        // UART baud rate
)(
    //--------------------------------------------------------------------------
    // Clock and Reset
    //--------------------------------------------------------------------------
    input  wire         clk,
    input  wire         rst_n,
    
    //--------------------------------------------------------------------------
    // Data Interface
    //--------------------------------------------------------------------------
    input  wire [7:0]   tx_data,        // Data to transmit
    input  wire         tx_start,       // Start transmission
    output reg          tx_busy,        // Transmitter busy
    output wire         tx_done,        // Transmission complete
    
    //--------------------------------------------------------------------------
    // UART Interface
    //--------------------------------------------------------------------------
    output reg          tx              // UART transmit pin
);

    //--------------------------------------------------------------------------
    // Baud Rate Generation
    //--------------------------------------------------------------------------
    localparam integer TICKS_PER_BIT = CLK_FREQ / BAUD_RATE;
    localparam COUNTER_WIDTH = $clog2(TICKS_PER_BIT + 1);
    
    //--------------------------------------------------------------------------
    // State Machine
    //--------------------------------------------------------------------------
    localparam [2:0]
        IDLE      = 3'd0,
        START_BIT = 3'd1,
        DATA_BITS = 3'd2,
        STOP_BIT  = 3'd3,
        CLEANUP   = 3'd4;
    
    reg [2:0] state;
    
    //--------------------------------------------------------------------------
    // Registers
    //--------------------------------------------------------------------------
    reg [COUNTER_WIDTH-1:0] tick_cnt;   // Counter for bit timing
    reg [2:0]               bit_idx;    // Current bit index (0-7)
    reg [7:0]               tx_shift;   // Shift register for transmit data
    reg                     done_flag;  // Transmission complete flag
    
    //--------------------------------------------------------------------------
    // Output Assignment
    //--------------------------------------------------------------------------
    assign tx_done = done_flag;
    
    //--------------------------------------------------------------------------
    // UART Transmitter State Machine
    //--------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state     <= IDLE;
            tick_cnt  <= {COUNTER_WIDTH{1'b0}};
            bit_idx   <= 3'd0;
            tx_shift  <= 8'hFF;
            tx        <= 1'b1;          // Idle high
            tx_busy   <= 1'b0;
            done_flag <= 1'b0;
        end else begin
            // Default
            done_flag <= 1'b0;
            
            case (state)
                //---------------------------------------------------------
                // IDLE: Wait for transmit request
                //---------------------------------------------------------
                IDLE: begin
                    tx       <= 1'b1;   // Line idle high
                    tick_cnt <= {COUNTER_WIDTH{1'b0}};
                    bit_idx  <= 3'd0;
                    
                    if (tx_start) begin
                        tx_shift <= tx_data;
                        tx_busy  <= 1'b1;
                        state    <= START_BIT;
                    end else begin
                        tx_busy <= 1'b0;
                    end
                end
                
                //---------------------------------------------------------
                // START_BIT: Send start bit (low)
                //---------------------------------------------------------
                START_BIT: begin
                    tx <= 1'b0;     // Start bit is low
                    
                    if (tick_cnt == TICKS_PER_BIT - 1) begin
                        tick_cnt <= {COUNTER_WIDTH{1'b0}};
                        state    <= DATA_BITS;
                    end else begin
                        tick_cnt <= tick_cnt + 1'b1;
                    end
                end
                
                //---------------------------------------------------------
                // DATA_BITS: Send 8 data bits (LSB first)
                //---------------------------------------------------------
                DATA_BITS: begin
                    tx <= tx_shift[0];  // Send LSB
                    
                    if (tick_cnt == TICKS_PER_BIT - 1) begin
                        tick_cnt <= {COUNTER_WIDTH{1'b0}};
                        
                        // Shift to next bit
                        tx_shift <= {1'b1, tx_shift[7:1]};  // Shift right, fill with 1
                        
                        if (bit_idx == 3'd7) begin
                            // All 8 bits sent
                            bit_idx <= 3'd0;
                            state   <= STOP_BIT;
                        end else begin
                            bit_idx <= bit_idx + 1'b1;
                        end
                    end else begin
                        tick_cnt <= tick_cnt + 1'b1;
                    end
                end
                
                //---------------------------------------------------------
                // STOP_BIT: Send stop bit (high)
                //---------------------------------------------------------
                STOP_BIT: begin
                    tx <= 1'b1;     // Stop bit is high
                    
                    if (tick_cnt == TICKS_PER_BIT - 1) begin
                        tick_cnt  <= {COUNTER_WIDTH{1'b0}};
                        done_flag <= 1'b1;
                        state     <= CLEANUP;
                    end else begin
                        tick_cnt <= tick_cnt + 1'b1;
                    end
                end
                
                //---------------------------------------------------------
                // CLEANUP: One cycle before returning to IDLE
                //---------------------------------------------------------
                CLEANUP: begin
                    tx_busy <= 1'b0;
                    state   <= IDLE;
                end
                
                default: state <= IDLE;
            endcase
        end
    end

endmodule
