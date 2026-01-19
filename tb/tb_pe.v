//==============================================================================
// IEEE CASS 2025 - LeNet-5 CNN FPGA Implementation
// Processing Element Testbench
//==============================================================================
//
// Description:
//   Testbench for verifying the Processing Element (PE) module.
//   Tests MAC operation, pipelining, and data forwarding.
//
// Author: IEEE CASS 2025 Competition Entry
// Date: January 2026
//==============================================================================

`timescale 1ns / 1ps

module tb_pe();

    //--------------------------------------------------------------------------
    // Parameters
    //--------------------------------------------------------------------------
    parameter DATA_WIDTH   = 8;
    parameter WEIGHT_WIDTH = 7;
    parameter ACC_WIDTH    = 20;
    parameter FRAC_BITS    = 4;
    parameter CLK_PERIOD   = 10;  // 100 MHz
    
    //--------------------------------------------------------------------------
    // Signals
    //--------------------------------------------------------------------------
    reg                      clk;
    reg                      rst_n;
    reg  [DATA_WIDTH-1:0]    data_in;
    reg  [WEIGHT_WIDTH-1:0]  weight_in;
    reg  [ACC_WIDTH-1:0]     psum_in;
    reg                      sel_n;
    reg                      sel_p;
    reg                      clr;
    reg                      load_weight;
    reg                      en;
    wire [DATA_WIDTH-1:0]    data_out;
    wire [ACC_WIDTH-1:0]     psum_out;
    wire                     valid_out;
    
    //--------------------------------------------------------------------------
    // DUT Instantiation
    //--------------------------------------------------------------------------
    processing_element #(
        .DATA_WIDTH    (DATA_WIDTH),
        .WEIGHT_WIDTH  (WEIGHT_WIDTH),
        .ACC_WIDTH     (ACC_WIDTH),
        .FRAC_BITS     (FRAC_BITS)
    ) dut (
        .clk           (clk),
        .rst_n         (rst_n),
        .data_in       (data_in),
        .weight_in     (weight_in),
        .psum_in       (psum_in),
        .sel_n         (sel_n),
        .sel_p         (sel_p),
        .clr           (clr),
        .load_weight   (load_weight),
        .en            (en),
        .data_out      (data_out),
        .psum_out      (psum_out),
        .valid_out     (valid_out)
    );
    
    //--------------------------------------------------------------------------
    // Clock Generation
    //--------------------------------------------------------------------------
    initial begin
        clk = 0;
        forever #(CLK_PERIOD/2) clk = ~clk;
    end
    
    //--------------------------------------------------------------------------
    // Test Variables
    //--------------------------------------------------------------------------
    integer test_count = 0;
    integer pass_count = 0;
    integer fail_count = 0;
    
    //--------------------------------------------------------------------------
    // Test Tasks
    //--------------------------------------------------------------------------
    task reset_dut;
        begin
            rst_n = 0;
            data_in = 0;
            weight_in = 0;
            psum_in = 0;
            sel_n = 0;
            sel_p = 0;
            clr = 0;
            load_weight = 0;
            en = 0;
            repeat(5) @(posedge clk);
            rst_n = 1;
            repeat(2) @(posedge clk);
        end
    endtask
    
    task load_weight_value(input [WEIGHT_WIDTH-1:0] weight);
        begin
            weight_in = weight;
            load_weight = 1;
            @(posedge clk);
            load_weight = 0;
            @(posedge clk);
        end
    endtask
    
    task run_mac_cycle(input [DATA_WIDTH-1:0] data, input [ACC_WIDTH-1:0] psum);
        begin
            data_in = data;
            psum_in = psum;
            en = 1;
            @(posedge clk);
        end
    endtask
    
    task check_result(input [ACC_WIDTH-1:0] expected, input string test_name);
        begin
            test_count = test_count + 1;
            if (psum_out === expected) begin
                $display("PASS: %s - Got %d, Expected %d", test_name, psum_out, expected);
                pass_count = pass_count + 1;
            end else begin
                $display("FAIL: %s - Got %d, Expected %d", test_name, psum_out, expected);
                fail_count = fail_count + 1;
            end
        end
    endtask
    
    //--------------------------------------------------------------------------
    // Main Test Sequence
    //--------------------------------------------------------------------------
    initial begin
        $display("========================================");
        $display("Processing Element Testbench");
        $display("========================================");
        
        // Test 1: Basic reset
        $display("\nTest 1: Reset");
        reset_dut();
        
        // Test 2: Weight loading
        $display("\nTest 2: Weight Loading");
        load_weight_value(7'h10);  // Weight = 1.0 in Q3.4
        
        // Test 3: Simple MAC operation
        $display("\nTest 3: Simple MAC (128 * 1.0)");
        clr = 1;
        @(posedge clk);
        clr = 0;
        
        run_mac_cycle(8'd128, {ACC_WIDTH{1'b0}});
        repeat(3) @(posedge clk);  // Wait for pipeline
        en = 0;
        repeat(2) @(posedge clk);
        
        // Expected: 128 * 16 = 2048 in fixed-point (weight 0x10 = 16)
        $display("Result: psum_out = %d", psum_out);
        
        // Test 4: Accumulation with multiple inputs
        $display("\nTest 4: Accumulation");
        clr = 1;
        @(posedge clk);
        clr = 0;
        
        // Send multiple data values
        run_mac_cycle(8'd10, {ACC_WIDTH{1'b0}});
        run_mac_cycle(8'd20, {ACC_WIDTH{1'b0}});
        run_mac_cycle(8'd30, {ACC_WIDTH{1'b0}});
        repeat(5) @(posedge clk);
        en = 0;
        
        $display("Accumulated result: psum_out = %d", psum_out);
        
        // Test 5: Negative weight
        $display("\nTest 5: Negative Weight");
        load_weight_value(7'h70);  // Negative weight (-1.0 in Q3.4)
        clr = 1;
        @(posedge clk);
        clr = 0;
        
        run_mac_cycle(8'd100, {ACC_WIDTH{1'b0}});
        repeat(5) @(posedge clk);
        en = 0;
        
        $display("Result with negative weight: psum_out = %d (signed)", $signed(psum_out));
        
        // Test 6: Data forwarding
        $display("\nTest 6: Data Forwarding");
        sel_n = 1;
        data_in = 8'hAB;
        en = 1;
        @(posedge clk);
        @(posedge clk);
        en = 0;
        sel_n = 0;
        
        if (data_out == 8'hAB) begin
            $display("PASS: Data forwarded correctly (0x%02X)", data_out);
            pass_count = pass_count + 1;
        end else begin
            $display("FAIL: Data forwarding - Got 0x%02X, Expected 0xAB", data_out);
            fail_count = fail_count + 1;
        end
        test_count = test_count + 1;
        
        // Test Summary
        repeat(10) @(posedge clk);
        
        $display("\n========================================");
        $display("TEST SUMMARY");
        $display("========================================");
        $display("Total Tests: %d", test_count);
        $display("Passed: %d", pass_count);
        $display("Failed: %d", fail_count);
        $display("========================================");
        
        if (fail_count == 0) begin
            $display("ALL TESTS PASSED!");
        end else begin
            $display("SOME TESTS FAILED!");
        end
        
        $finish;
    end
    
    //--------------------------------------------------------------------------
    // Waveform Dump
    //--------------------------------------------------------------------------
    initial begin
        $dumpfile("tb_pe.vcd");
        $dumpvars(0, tb_pe);
    end
    
    //--------------------------------------------------------------------------
    // Timeout
    //--------------------------------------------------------------------------
    initial begin
        #100000;
        $display("ERROR: Testbench timeout!");
        $finish;
    end

endmodule
