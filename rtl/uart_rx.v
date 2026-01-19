//==============================================================================
// IEEE CASS 2025 - LeNet-5 CNN FPGA Implementation
// UART Receiver Module
//==============================================================================
//
// Description:
//   UART receiver for receiving MNIST images from host PC.
//   Configurable baud rate, 8N1 format (8 data bits, no parity, 1 stop bit).
//   Includes oversampling for reliable data recovery.
//
// Protocol:
//   - Start bit (low)
//   - 8 data bits (LSB first)
//   - Stop bit (high)
//
// For Arty A7: UART on USB-UART bridge (pins A9/D10)
// Default baud rate: 115200
//
// Author: IEEE CASS 2025 Competition Entry
// Date: January 2026
//==============================================================================

`timescale 1ns / 1ps

module uart_rx #(
    parameter CLK_FREQ    = 100_000_000,    // System clock frequency (100 MHz for Arty)
    parameter BAUD_RATE   = 115200,         // UART baud rate
    parameter OVERSAMPLE  = 16              // Oversampling factor
)(
    //--------------------------------------------------------------------------
    // Clock and Reset
    //--------------------------------------------------------------------------
    input  wire         clk,
    input  wire         rst_n,
    
    //--------------------------------------------------------------------------
    // UART Interface
    //--------------------------------------------------------------------------
    input  wire         rx,             // UART receive pin
    
    //--------------------------------------------------------------------------
    // Data Interface
    //--------------------------------------------------------------------------
    output reg  [7:0]   rx_data,        // Received byte
    output reg          rx_valid,       // Data valid pulse
    output wire         rx_busy         // Currently receiving
);

    //--------------------------------------------------------------------------
    // Baud Rate Generation
    //--------------------------------------------------------------------------
    // Ticks per bit = CLK_FREQ / BAUD_RATE
    // Ticks per sample = Ticks per bit / OVERSAMPLE
    localparam integer TICKS_PER_BIT = CLK_FREQ / BAUD_RATE;
    localparam integer TICKS_PER_SAMPLE = TICKS_PER_BIT / OVERSAMPLE;
    
    // Counter widths
    localparam SAMPLE_CNT_WIDTH = $clog2(TICKS_PER_SAMPLE + 1);
    localparam OVERSAMPLE_CNT_WIDTH = $clog2(OVERSAMPLE + 1);
    
    //--------------------------------------------------------------------------
    // State Machine
    //--------------------------------------------------------------------------
    localparam [2:0]
        IDLE       = 3'd0,
        START_BIT  = 3'd1,
        DATA_BITS  = 3'd2,
        STOP_BIT   = 3'd3,
        CLEANUP    = 3'd4;
    
    reg [2:0] state;
    
    //--------------------------------------------------------------------------
    // Registers
    //--------------------------------------------------------------------------
    reg [SAMPLE_CNT_WIDTH-1:0]      sample_cnt;     // Ticks counter for sampling
    reg [OVERSAMPLE_CNT_WIDTH-1:0]  oversample_cnt; // Oversample counter
    reg [2:0]                       bit_idx;        // Current bit index (0-7)
    reg [7:0]                       rx_shift;       // Shift register for received data
    
    // Metastability protection (double flip-flop)
    reg rx_sync1, rx_sync2;
    wire rx_data_in;
    
    //--------------------------------------------------------------------------
    // Input Synchronization (Metastability Protection)
    //--------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rx_sync1 <= 1'b1;
            rx_sync2 <= 1'b1;
        end else begin
            rx_sync1 <= rx;
            rx_sync2 <= rx_sync1;
        end
    end
    
    assign rx_data_in = rx_sync2;
    
    //--------------------------------------------------------------------------
    // UART Receiver State Machine
    //--------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state          <= IDLE;
            sample_cnt     <= {SAMPLE_CNT_WIDTH{1'b0}};
            oversample_cnt <= {OVERSAMPLE_CNT_WIDTH{1'b0}};
            bit_idx        <= 3'd0;
            rx_shift       <= 8'h00;
            rx_data        <= 8'h00;
            rx_valid       <= 1'b0;
        end else begin
            // Default: clear valid pulse
            rx_valid <= 1'b0;
            
            case (state)
                //---------------------------------------------------------
                // IDLE: Wait for start bit (falling edge)
                //---------------------------------------------------------
                IDLE: begin
                    sample_cnt     <= {SAMPLE_CNT_WIDTH{1'b0}};
                    oversample_cnt <= {OVERSAMPLE_CNT_WIDTH{1'b0}};
                    bit_idx        <= 3'd0;
                    
                    if (rx_data_in == 1'b0) begin
                        // Start bit detected
                        state <= START_BIT;
                    end
                end
                
                //---------------------------------------------------------
                // START_BIT: Sample at middle of start bit
                //---------------------------------------------------------
                START_BIT: begin
                    if (sample_cnt == TICKS_PER_SAMPLE - 1) begin
                        sample_cnt <= {SAMPLE_CNT_WIDTH{1'b0}};
                        
                        if (oversample_cnt == (OVERSAMPLE / 2) - 1) begin
                            // Middle of start bit
                            if (rx_data_in == 1'b0) begin
                                // Valid start bit, proceed to data
                                oversample_cnt <= {OVERSAMPLE_CNT_WIDTH{1'b0}};
                                state <= DATA_BITS;
                            end else begin
                                // False start, go back to idle
                                state <= IDLE;
                            end
                        end else begin
                            oversample_cnt <= oversample_cnt + 1'b1;
                        end
                    end else begin
                        sample_cnt <= sample_cnt + 1'b1;
                    end
                end
                
                //---------------------------------------------------------
                // DATA_BITS: Sample 8 data bits at center of each bit
                //---------------------------------------------------------
                DATA_BITS: begin
                    if (sample_cnt == TICKS_PER_SAMPLE - 1) begin
                        sample_cnt <= {SAMPLE_CNT_WIDTH{1'b0}};
                        
                        if (oversample_cnt == OVERSAMPLE - 1) begin
                            // Center of bit - sample data
                            oversample_cnt <= {OVERSAMPLE_CNT_WIDTH{1'b0}};
                            
                            // Shift in received bit (LSB first)
                            rx_shift <= {rx_data_in, rx_shift[7:1]};
                            
                            if (bit_idx == 3'd7) begin
                                // All 8 bits received
                                bit_idx <= 3'd0;
                                state   <= STOP_BIT;
                            end else begin
                                bit_idx <= bit_idx + 1'b1;
                            end
                        end else begin
                            oversample_cnt <= oversample_cnt + 1'b1;
                        end
                    end else begin
                        sample_cnt <= sample_cnt + 1'b1;
                    end
                end
                
                //---------------------------------------------------------
                // STOP_BIT: Verify stop bit and output data
                //---------------------------------------------------------
                STOP_BIT: begin
                    if (sample_cnt == TICKS_PER_SAMPLE - 1) begin
                        sample_cnt <= {SAMPLE_CNT_WIDTH{1'b0}};
                        
                        if (oversample_cnt == OVERSAMPLE - 1) begin
                            // Middle of stop bit
                            if (rx_data_in == 1'b1) begin
                                // Valid stop bit - output received data
                                rx_data  <= rx_shift;
                                rx_valid <= 1'b1;
                            end
                            // Proceed to cleanup regardless
                            state <= CLEANUP;
                        end else begin
                            oversample_cnt <= oversample_cnt + 1'b1;
                        end
                    end else begin
                        sample_cnt <= sample_cnt + 1'b1;
                    end
                end
                
                //---------------------------------------------------------
                // CLEANUP: One cycle delay before returning to IDLE
                //---------------------------------------------------------
                CLEANUP: begin
                    state <= IDLE;
                end
                
                default: state <= IDLE;
            endcase
        end
    end
    
    //--------------------------------------------------------------------------
    // Busy Signal
    //--------------------------------------------------------------------------
    assign rx_busy = (state != IDLE);

endmodule
