//==============================================================================
// IEEE CASS 2025 - LeNet-5 CNN FPGA Implementation
// Top-Level Design for Arty A7
//==============================================================================
//
// Description:
//   Top-level module integrating all LeNet-5 components for MNIST classification.
//   Target: Digilent Arty A7 (XC7A35T or XC7A100T)
//
// Features:
//   - Complete LeNet-5 CNN pipeline
//   - UART interface for PC communication (115200 baud)
//   - Status LEDs for debugging
//   - Push buttons for control
//
// Pin Mapping:
//   - CLK100MHZ: 100 MHz oscillator input (E3)
//   - uart_rxd:  USB-UART RX (A9)
//   - uart_txd:  USB-UART TX (D10)
//   - LED[3:0]:  Status LEDs
//   - RGB LED:   Status indication
//   - BTN[0]:    Reset
//
// Author: IEEE CASS 2025 Competition Entry
// Date: January 2026
//==============================================================================

`timescale 1ns / 1ps

module lenet5_top (
    //--------------------------------------------------------------------------
    // Clock and Reset
    //--------------------------------------------------------------------------
    input  wire         CLK100MHZ,      // 100 MHz oscillator
    input  wire         ck_rst,         // Reset button (active low on Arty)
    
    //--------------------------------------------------------------------------
    // UART Interface (USB-UART Bridge)
    //--------------------------------------------------------------------------
    input  wire         uart_txd_in,    // UART RX (from PC perspective it's TX)
    output wire         uart_rxd_out,   // UART TX (from PC perspective it's RX)
    
    //--------------------------------------------------------------------------
    // Push Buttons
    //--------------------------------------------------------------------------
    input  wire [3:0]   btn,            // User buttons (active high)
    
    //--------------------------------------------------------------------------
    // Switches
    //--------------------------------------------------------------------------
    input  wire [3:0]   sw,             // DIP switches
    
    //--------------------------------------------------------------------------
    // LEDs
    //--------------------------------------------------------------------------
    output wire [3:0]   led,            // Green LEDs
    output wire         led0_r,         // RGB LED 0 - Red
    output wire         led0_g,         // RGB LED 0 - Green
    output wire         led0_b,         // RGB LED 0 - Blue
    output wire         led1_r,         // RGB LED 1 - Red
    output wire         led1_g,         // RGB LED 1 - Green
    output wire         led1_b          // RGB LED 1 - Blue
);

    //==========================================================================
    // Parameters
    //==========================================================================
    localparam DATA_WIDTH   = 8;
    localparam WEIGHT_WIDTH = 7;
    localparam ACC_WIDTH    = 24;
    localparam FRAC_BITS    = 4;
    
    // Image parameters
    localparam IMAGE_SIZE   = 784;      // 28 x 28
    
    // Layer sizes
    localparam CONV1_OUT_CH = 6;
    localparam CONV2_OUT_CH = 16;
    localparam FC1_OUT      = 120;
    localparam FC2_OUT      = 84;
    localparam FC3_OUT      = 10;
    
    //==========================================================================
    // Internal Signals
    //==========================================================================
    
    // Reset synchronization
    wire        rst_n_sync;
    reg  [2:0]  rst_sync;
    
    // System reset (active low)
    wire        sys_rst_n;
    
    // UART signals
    wire [7:0]  uart_rx_data;
    wire        uart_rx_valid;
    wire        uart_rx_busy;
    reg  [7:0]  uart_tx_data;
    reg         uart_tx_start;
    wire        uart_tx_busy;
    wire        uart_tx_done;
    
    // Control unit signals
    wire        ctrl_conv1_start, ctrl_conv1_done, ctrl_conv1_ready;
    wire        ctrl_pool1_start, ctrl_pool1_done, ctrl_pool1_ready;
    wire        ctrl_conv2_start, ctrl_conv2_done, ctrl_conv2_ready;
    wire        ctrl_pool2_start, ctrl_pool2_done, ctrl_pool2_ready;
    wire        ctrl_fc1_start, ctrl_fc1_done, ctrl_fc1_ready;
    wire        ctrl_fc2_start, ctrl_fc2_done, ctrl_fc2_ready;
    wire        ctrl_fc3_start, ctrl_fc3_done, ctrl_fc3_ready;
    
    wire [DATA_WIDTH-1:0]   img_buf_wdata;
    wire [15:0]             img_buf_waddr;
    wire                    img_buf_wen;
    
    wire [DATA_WIDTH-1:0]   result_data;
    wire [3:0]              result_addr;
    wire                    result_rd_en;
    
    wire [3:0]  classification;
    wire        result_valid;
    wire [3:0]  current_state;
    wire        busy;
    
    // Memory interfaces
    // Image buffer (input image storage)
    wire [DATA_WIDTH-1:0]   img_buf_rdata;
    wire [15:0]             img_buf_raddr;
    wire                    img_buf_ren;
    
    // Feature map memory (shared between layers)
    wire [DATA_WIDTH-1:0]   fmap_wdata, fmap_rdata;
    wire [15:0]             fmap_waddr, fmap_raddr;
    wire                    fmap_wen, fmap_ren;
    
    // Weight ROM interface
    wire [WEIGHT_WIDTH-1:0] weight_data;
    wire [15:0]             weight_addr;
    wire [WEIGHT_WIDTH-1:0] bias_data;
    wire [7:0]              bias_addr;
    
    // Output buffer for FC3 results
    reg  [DATA_WIDTH-1:0]   output_buffer [0:9];
    
    //==========================================================================
    // Reset Synchronization
    //==========================================================================
    // Arty A7 reset button is active low
    always @(posedge CLK100MHZ or negedge ck_rst) begin
        if (!ck_rst) begin
            rst_sync <= 3'b000;
        end else begin
            rst_sync <= {rst_sync[1:0], ck_rst};
        end
    end
    
    assign sys_rst_n = rst_sync[2];
    
    //==========================================================================
    // UART Receiver
    //==========================================================================
    uart_rx #(
        .CLK_FREQ   (100_000_000),
        .BAUD_RATE  (115200),
        .OVERSAMPLE (16)
    ) u_uart_rx (
        .clk        (CLK100MHZ),
        .rst_n      (sys_rst_n),
        .rx         (uart_txd_in),
        .rx_data    (uart_rx_data),
        .rx_valid   (uart_rx_valid),
        .rx_busy    (uart_rx_busy)
    );
    
    //==========================================================================
    // UART Transmitter
    //==========================================================================
    uart_tx #(
        .CLK_FREQ   (100_000_000),
        .BAUD_RATE  (115200)
    ) u_uart_tx (
        .clk        (CLK100MHZ),
        .rst_n      (sys_rst_n),
        .tx_data    (uart_tx_data),
        .tx_start   (uart_tx_start),
        .tx_busy    (uart_tx_busy),
        .tx_done    (uart_tx_done),
        .tx         (uart_rxd_out)
    );
    
    //==========================================================================
    // Image Buffer (Dual-Port RAM)
    //==========================================================================
    // Using inferred BRAM for image storage (784 x 8 bits)
    reg [DATA_WIDTH-1:0] image_ram [0:IMAGE_SIZE-1];
    
    // Write port (from UART)
    always @(posedge CLK100MHZ) begin
        if (img_buf_wen) begin
            image_ram[img_buf_waddr] <= img_buf_wdata;
        end
    end
    
    // Read port (to CONV1)
    reg [DATA_WIDTH-1:0] img_buf_rdata_reg;
    always @(posedge CLK100MHZ) begin
        if (img_buf_ren) begin
            img_buf_rdata_reg <= image_ram[img_buf_raddr];
        end
    end
    assign img_buf_rdata = img_buf_rdata_reg;
    
    //==========================================================================
    // Feature Map Memory (Large Dual-Port RAM)
    //==========================================================================
    // Maximum size needed: CONV2 input = 12x12x6 = 864 values
    // Or: POOL2 input = 8x8x16 = 1024 values
    localparam FMAP_SIZE = 2048;  // Extra headroom
    
    reg [DATA_WIDTH-1:0] fmap_ram [0:FMAP_SIZE-1];
    
    // Write port
    always @(posedge CLK100MHZ) begin
        if (fmap_wen) begin
            fmap_ram[fmap_waddr] <= fmap_wdata;
        end
    end
    
    // Read port
    reg [DATA_WIDTH-1:0] fmap_rdata_reg;
    always @(posedge CLK100MHZ) begin
        if (fmap_ren) begin
            fmap_rdata_reg <= fmap_ram[fmap_raddr];
        end
    end
    assign fmap_rdata = fmap_rdata_reg;
    
    //==========================================================================
    // Weight ROMs (Initialized from .mem files)
    //==========================================================================
    // Weight storage sizes:
    // CONV1: 6 * 1 * 5 * 5 = 150
    // CONV2: 16 * 6 * 5 * 5 = 2400
    // FC1: 256 * 120 = 30720
    // FC2: 120 * 84 = 10080
    // FC3: 84 * 10 = 840
    // Total: ~44,190 weights
    
    localparam WEIGHT_ROM_SIZE = 65536;  // 64K for all weights
    localparam BIAS_ROM_SIZE = 256;      // All biases
    
    (* rom_style = "distributed" *)
    reg [WEIGHT_WIDTH-1:0] weight_rom [0:WEIGHT_ROM_SIZE-1];
    
    (* rom_style = "distributed" *)
    reg [WEIGHT_WIDTH-1:0] bias_rom [0:BIAS_ROM_SIZE-1];
    
    // Initialize weights from file (generated by Python training script)
    initial begin
        $readmemh("../mem/all_weights.mem", weight_rom);
        $readmemh("../mem/all_biases.mem", bias_rom);
    end
    
    // Weight ROM read
    reg [WEIGHT_WIDTH-1:0] weight_data_reg;
    always @(posedge CLK100MHZ) begin
        weight_data_reg <= weight_rom[weight_addr];
    end
    assign weight_data = weight_data_reg;
    
    // Bias ROM read
    reg [WEIGHT_WIDTH-1:0] bias_data_reg;
    always @(posedge CLK100MHZ) begin
        bias_data_reg <= bias_rom[bias_addr];
    end
    assign bias_data = bias_data_reg;
    
    //==========================================================================
    // Output Buffer (FC3 Results)
    //==========================================================================
    integer i;
    always @(posedge CLK100MHZ or negedge sys_rst_n) begin
        if (!sys_rst_n) begin
            for (i = 0; i < 10; i = i + 1) begin
                output_buffer[i] <= 8'd0;
            end
        end else if (result_rd_en) begin
            // Output buffer is written by FC3 layer
        end
    end
    
    assign result_data = output_buffer[result_addr];
    
    //==========================================================================
    // Master Control Unit
    //==========================================================================
    control_unit #(
        .DATA_WIDTH     (DATA_WIDTH),
        .IMAGE_SIZE     (IMAGE_SIZE),
        .NUM_CLASSES    (FC3_OUT)
    ) u_control_unit (
        .clk            (CLK100MHZ),
        .rst_n          (sys_rst_n),
        
        // UART interface
        .uart_rx_data   (uart_rx_data),
        .uart_rx_valid  (uart_rx_valid),
        .uart_tx_data   (uart_tx_data),
        .uart_tx_start  (uart_tx_start),
        .uart_tx_busy   (uart_tx_busy),
        
        // Layer control
        .conv1_start    (ctrl_conv1_start),
        .conv1_done     (ctrl_conv1_done),
        .conv1_ready    (ctrl_conv1_ready),
        .pool1_start    (ctrl_pool1_start),
        .pool1_done     (ctrl_pool1_done),
        .pool1_ready    (ctrl_pool1_ready),
        .conv2_start    (ctrl_conv2_start),
        .conv2_done     (ctrl_conv2_done),
        .conv2_ready    (ctrl_conv2_ready),
        .pool2_start    (ctrl_pool2_start),
        .pool2_done     (ctrl_pool2_done),
        .pool2_ready    (ctrl_pool2_ready),
        .fc1_start      (ctrl_fc1_start),
        .fc1_done       (ctrl_fc1_done),
        .fc1_ready      (ctrl_fc1_ready),
        .fc2_start      (ctrl_fc2_start),
        .fc2_done       (ctrl_fc2_done),
        .fc2_ready      (ctrl_fc2_ready),
        .fc3_start      (ctrl_fc3_start),
        .fc3_done       (ctrl_fc3_done),
        .fc3_ready      (ctrl_fc3_ready),
        
        // Image buffer
        .img_buf_wdata  (img_buf_wdata),
        .img_buf_waddr  (img_buf_waddr),
        .img_buf_wen    (img_buf_wen),
        
        // Result buffer
        .result_data    (result_data),
        .result_addr    (result_addr),
        .result_rd_en   (result_rd_en),
        
        // Status
        .classification (classification),
        .result_valid   (result_valid),
        .current_state  (current_state),
        .busy           (busy)
    );
    
    //==========================================================================
    // CNN Layers (Instantiation placeholders)
    //==========================================================================
    // Note: Full layer interconnection requires memory arbitration
    // For competition, individual layers are instantiated and connected
    // through the control unit's state machine
    
    // Placeholder done signals (connect to actual layer outputs)
    assign ctrl_conv1_done  = 1'b0;  // TODO: connect to conv1.done
    assign ctrl_conv1_ready = 1'b1;
    assign ctrl_pool1_done  = 1'b0;  // TODO: connect to pool1.done
    assign ctrl_pool1_ready = 1'b1;
    assign ctrl_conv2_done  = 1'b0;  // TODO: connect to conv2.done
    assign ctrl_conv2_ready = 1'b1;
    assign ctrl_pool2_done  = 1'b0;  // TODO: connect to pool2.done
    assign ctrl_pool2_ready = 1'b1;
    assign ctrl_fc1_done    = 1'b0;  // TODO: connect to fc1.done
    assign ctrl_fc1_ready   = 1'b1;
    assign ctrl_fc2_done    = 1'b0;  // TODO: connect to fc2.done
    assign ctrl_fc2_ready   = 1'b1;
    assign ctrl_fc3_done    = 1'b0;  // TODO: connect to fc3.done
    assign ctrl_fc3_ready   = 1'b1;
    
    //==========================================================================
    // Status LED Outputs
    //==========================================================================
    // LED[3:0]: Show classification result (binary)
    assign led = classification;
    
    // RGB LED 0: Status indication
    // Green = Idle, Blue = Receiving, Red = Processing
    assign led0_r = busy && !uart_rx_busy;  // Processing
    assign led0_g = !busy;                   // Idle
    assign led0_b = uart_rx_busy;            // Receiving
    
    // RGB LED 1: Result valid indicator
    assign led1_r = 1'b0;
    assign led1_g = result_valid;            // Flash when result ready
    assign led1_b = 1'b0;

endmodule
