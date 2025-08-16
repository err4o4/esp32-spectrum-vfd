
//#define SPI_SSD1332                                 // Uncomment if using a SPI SSD1306 OLED, also injects an interp routine for 3x the "frame rate"

#include <driver/i2s.h>
#include <Arduino.h>
#include <SPI.h>
#include <Wire.h>
#include <U8g2lib.h>
#include "AudioTools.h"
#include "esp_heap_caps.h"

#include "./libraries/kernel/buffer.h"
#include "./libraries/kiss-fft/kiss_fftr.h"
#include "./libraries/kernel/cq_kernel.h"

//Button configurations
#define BUTTON_BAR_MODE 17                          // Bar Mode Button Selection Pin
#define BUTTON_PEAK_MODE 16                         // Peak Mode Button Selection Pin
#define DEBOUNCE_DELAY 50                           // Mode Button Debounce (ms)

bool barButtonState = HIGH;                         // Current stable state of the Bar Mode button
bool peakButtonState = HIGH;                        // Current stable state of the Peak Mode button
bool lastBarButtonState = HIGH;                     // Previous state of the Bar Mode button
bool lastPeakButtonState = HIGH;                    // Previous state of the Peak Mode button
unsigned long lastDebounceTime = 0;                 // Last debounce time


const adc1_channel_t adc_channel = ADC1_CHANNEL_0;  // Connect DC-biased line signal to this, see IDF docs for pin nums
const enum window_type window_type = GAUSSIAN;      // shape of CQT kernels

// End-user constants, adjust depending on your electrical configuration
const int dB_min = 20;                              // dB, minimum value to display
const int dB_max = 50;                              // dB, maximum value to display
const float fft_mag_cutoff = 70.0;                  // factor used for cutting off noise in raw spectrum, raise if noise is in the output
const int screen_width = 256;                       // px, width of screen
const int screen_height = 48;                       // px, height of screen

// Critical constants, not intended for end-user modification
const int N_samples = 6000;                         // FFT length, prime factorication should contain as many 2s as possible, affects performance
const int sampling_frequency = 45000;               // Hz, I2S sampling frequency
const int max_freq = 5500;                          // Hz, last CQT center freq to display, ensure CQT kernels aren't degenerated when changing
const int min_freq = 30;                            // Hz, first CQT center freq to display, ensure CQT kernels aren't degenerated when changing

const float min_val = 0.13;                         // see Brown CQT paper for explanation
const int calc_rate = 60;                          // Hz, calcs pinned to this rate, artifacts on tone tests and fails to meet calc_rate if too high

const int bar_count_default = 64;
int bar_count = bar_count_default;                  // number of columns to display 16X15, 32x7, 42X5, 64x3
int bar_width = 3;                                  // px, width of each column
const int bar_refresh_rate = 7;
const int peak_hold_delay = 90;                     // Peak hold time lesser holds longer 
const int peak_gap = 2;                             // Gap between in Peak and Bar (px)

int BAR_MODE = 0;                                   // BAR_MODE 0 = Bar + Peak (default), BAR_MODE 1 = Peak, BAR_MODE 2 = Bar
int PEAK_MODE = 0;                                  // PEAK_MODE

// global variables, accessed during execution
struct cq_kernel_cfg cq_cfg = {                     // accessed before all other tasks are started, so its global
    .samples = N_samples,
    .bands = bar_count_default,
    .fmin = min_freq,
    .fmax = max_freq,
    .fs = sampling_frequency,
    .window_type = window_type,
    .min_val = min_val
};

cq_kernels_t kernels;                               // will point to kernels allocated in dynamic memory
int frames; volatile int refresh;                   // benchmarking variables
fftBuffer<float, N_samples> analogBuffer;           // for samples
volatile bool colBuffer_swap_ready = false; doubleBuffer<float, bar_count_default> colBuffer; // for CQT out before post-processing

// code fo display enable / disable
unsigned long lastSignalTime = 0;
bool displayEnabled = true;
const unsigned long signalTimeout = 1000*60*10; // 10 min in milliseconds
const float silenceThreshold = 0.001; // adjust based on actual signal
// code fo display enable / disable


//U8G2_GP1294AI_256X48_F_4W_SW_SPI u8g2(U8G2_R0, /* clock=*/ 0, /* data=*/ 2, /* cs=*/ 5, /* dc=*/ 10, /* reset=*/ 4);

U8G2_GP1294AI_256X48_F_4W_HW_SPI u8g2(U8G2_R0, 5, 0, 4);


char bar_position[bar_count_default];
char peak_position[bar_count_default];
char peak_timer[bar_count_default];
unsigned long currentPeakMicros[bar_count_default];




void printMemoryStats(const char* label = "") {
  Serial.printf("\n--- Memory Stats %s ---\n", label);
  Serial.printf("Free heap:                %u bytes\n", esp_get_free_heap_size());
  Serial.printf("Minimum free heap ever:   %u bytes\n", esp_get_minimum_free_heap_size());
  Serial.printf("Free internal heap:       %u bytes\n", heap_caps_get_free_size(MALLOC_CAP_8BIT));
  Serial.printf("Largest free block:       %u bytes\n", heap_caps_get_largest_free_block(MALLOC_CAP_8BIT));
  Serial.println("-------------------------------\n");
}



void screen_Task_routine(void *pvParameters){
    colBuffer.alloc();
    u8g2.begin();
    u8g2.setBusClock(10000000);
    u8g2.setContrast(100);
    u8g2.clearBuffer();
    
    unsigned long currentMicros = micros();
    float   *y = (float*)calloc(bar_count, sizeof(float)),
            *y_1 = (float*)calloc(bar_count, sizeof(float)),
            *y_2 = (float*)calloc(bar_count, sizeof(float)),
            *x_1 = (float*)calloc(bar_count, sizeof(float)),
            *x_2 = (float*)calloc(bar_count, sizeof(float));
 

    delay(1000); // give time for the other tasks to allocate memory

    while(true){
       
        if(colBuffer_swap_ready){
            colBuffer.swap();
            colBuffer_swap_ready = false;
        }
        
        if(micros()-currentMicros > 100000/bar_refresh_rate){
            currentMicros = micros();
            for(int i = 0; i < bar_count; i++){
                float x = colBuffer.readBuffer[i]-dB_min;
                if(x < 0) x = 0;
                
                y[i] = 0.081926471866054*x+0.163852943732109*x_1[i]+0.081926471866054*x_2[i] \
                    +1.043326781704508*y_1[i]-0.371032669168726*y_2[i];

                x_2[i] = x_1[i];
                x_1[i] = x;
                y_2[i] = y_1[i];
                y_1[i] = y[i];
            }


            u8g2.clearBuffer();
        const int col_px = screen_width/bar_count;

        // Bars
        if(PEAK_MODE==0 || PEAK_MODE==1)
        {
            for(int i = 0; i < bar_count; i++){
                int length = y[i]*((float)screen_height/(dB_max-dB_min))-peak_gap;

            if(length<1){
                length = 1;
            }
            
            u8g2.drawBox(i*col_px-bar_width, screen_height-length, bar_width, length);
            }
        }
        

         // Peaks
        if(PEAK_MODE==0 || PEAK_MODE==2)
        {
            for(int i = 0; i < bar_count; i++){
            int length = y[i]*((float)screen_height/(dB_max-dB_min));
            if(peak_position[i] < length){
                peak_position[i] = length;
                peak_timer[i] = 1;
                currentPeakMicros[i] = micros();
            }else if(peak_position[i] > length){
                if(peak_timer[i]==0){
                    peak_position[i] -= 1;
                }
            }
            if(micros()-currentPeakMicros[i] > 10000000/peak_hold_delay){
                peak_timer[i] = 0;
            }
            if(peak_position[i]<1){
                peak_position[i] = 1;
            }
            u8g2.drawHLine(i*col_px-bar_width, screen_height-peak_position[i], bar_width);
            }
        }

        unsigned long t0 = micros();
        u8g2.sendBuffer();
        unsigned long t1 = micros();

        if (t1 - t0 > 6500) {
            Serial.printf("[screen] sendBuffer took %lu us\n", t1 - t0);
        }

        refresh++;
        vTaskDelay(1);

        static unsigned long lastPrint = 0;
        if (millis() - lastPrint > 2000) {
            lastPrint = millis();
            Serial.println("[screen] still running...");
        }



        }

        

    }
}





void comp_Task_routine(void *pvParameters){
    // Allocate some large arrays
  
    
    float *in = (float*)heap_caps_malloc(N_samples * sizeof(float), MALLOC_CAP_8BIT);
    kiss_fft_cpx *out = (kiss_fft_cpx*)heap_caps_malloc(N_samples * sizeof(kiss_fft_cpx), MALLOC_CAP_8BIT);
    kiss_fftr_cfg cfg = kiss_fftr_alloc(N_samples, 0, NULL, NULL);
    kiss_fft_cpx *bands_cpx = (kiss_fft_cpx*)heap_caps_malloc(bar_count * sizeof(kiss_fft_cpx), MALLOC_CAP_8BIT);
    

    /*
    float *in = (float*)malloc(N_samples*sizeof(float));
    kiss_fft_cpx *out = (kiss_fft_cpx*)malloc(N_samples*sizeof(kiss_fft_cpx));
    kiss_fftr_cfg cfg = kiss_fftr_alloc(N_samples, 0, NULL, NULL);
    kiss_fft_cpx *bands_cpx = (kiss_fft_cpx*)malloc(bar_count*sizeof(kiss_fft_cpx));
    */

    // Initialize I2S sampling
    const int samples_to_read = sampling_frequency/calc_rate+1; // better to want a sample more than to want too fast
    const int i2s_buffer_size = (1 << (int(log2(samples_to_read))+1));
    const i2s_config_t i2s_cfg = {
        .mode = (i2s_mode_t)( I2S_MODE_MASTER | I2S_MODE_RX | I2S_MODE_ADC_BUILT_IN ),
        .sample_rate = sampling_frequency,
        .bits_per_sample = I2S_BITS_PER_SAMPLE_16BIT,
        .channel_format = I2S_CHANNEL_FMT_RIGHT_LEFT,
        .communication_format = I2S_COMM_FORMAT_STAND_I2S,
        .intr_alloc_flags = ESP_INTR_FLAG_LEVEL1,
        .dma_buf_count = 2,
        .dma_buf_len = i2s_buffer_size,
        .use_apll = false,
        .tx_desc_auto_clear = false,
        .fixed_mclk = 0,
    };
    analogBuffer.alloc();
    int16_t *samples_raw = (int16_t*)malloc(sizeof(int16_t)*i2s_buffer_size);
    float *samples = (float*)malloc(sizeof(float)*i2s_buffer_size);
    i2s_driver_install(I2S_NUM_0, &i2s_cfg, 0, NULL);
    i2s_set_adc_mode(ADC_UNIT_1, ADC1_CHANNEL_3);
    i2s_adc_enable(I2S_NUM_0);

    unsigned long last_clipped = 0;

    delay(1000); // give time for the other tasks to allocate memory

    // Initalize benchmark
    unsigned long currentMillis;
    unsigned long timestamps[5] = {0}; // 0 means not recorded yet
    bool benchmark_started = false;
    bool benchmark_posted = false;

    while(true){
        // begin benchmarking over 5 seconds
        if(!benchmark_posted && !benchmark_started){
            refresh = 0;
            frames = 0;
            currentMillis = millis();
            benchmark_started = true;
        }
        
        if(!timestamps[0]) timestamps[0] = micros(); // run-once timestamping

        size_t bytes_read = 0;
        esp_err_t result = i2s_read(I2S_NUM_0, samples_raw, sizeof(int16_t)*samples_to_read, &bytes_read, portMAX_DELAY); // blocking call
        if (result != ESP_OK) {
            Serial.println("I2S read failed!");
            continue;
        }


        bool clipped = false;
        int samples_read = bytes_read/sizeof(int16_t);
        for(int i = 0; i < samples_read; i++){
            if(samples_raw[i] > 3873 || samples_raw[i] < 223) clipped = true;
            samples[i] = (float)(samples_raw[i]-2048)*(1.0f/2048.0f);
        }

        for(int i = 0; i < samples_read; i += 2){ // even and odd samples are switched for some reason
            float temp = samples[i];
            samples[i] = samples[i+1];
            samples[i+1] = temp;
        }

        analogBuffer.write(samples, samples_read); // write only 308 samples to the buffer...
        
        float sum = 0, avg;
        analogBuffer.read(in); // ...and read the past N_samples out!
        for(int i = 0; i < N_samples; i++) sum += in[i];
        avg = sum*(1.0f/N_samples);

        // code fo display enable / disable

        float energy = 0.0;
        for (int i = 0; i < N_samples; i++) {
            in[i] -= avg;
            energy += in[i] * in[i];
        }
        energy /= N_samples;

        if (energy > silenceThreshold) {
            lastSignalTime = millis();

            // Turn display ON if it was OFF
            if (!displayEnabled) {
                u8g2.setPowerSave(0);
                //PEAK_MODE = 0;
                digitalWrite(2, HIGH);
                displayEnabled = true;
            }

        } else {
            // If no signal for 10s and display is still ON
            if (millis() - lastSignalTime > signalTimeout && displayEnabled) {
                // Clear display before turning off
                u8g2.setPowerSave(1);
                //PEAK_MODE = 3;
                digitalWrite(2, LOW);  // Disable display
                displayEnabled = false;
            }
        }

        // code fo display enable / disable





        for(int i = 0; i < N_samples; i++){
            in[i] -= avg;
            out[i] = (kiss_fft_cpx){0, 0}; // necessary before calling kiss_fftr
        }

        if(!timestamps[1]) timestamps[1] = micros();
      
        kiss_fftr(cfg, in, out);

        if(!timestamps[2]) timestamps[2] = micros();
        
        // Cutting off noise with a threshold inversely proportional to N_samples
        const float minimum_mag = 2048*fft_mag_cutoff/N_samples;
        const float minimum_mag_squared = minimum_mag*minimum_mag;
        for(int i = 0; i < N_samples; i++)
            if(out[i].r*out[i].r+out[i].i*out[i].i < minimum_mag_squared)
                out[i] = (kiss_fft_cpx){0, 0};

        // Convert FFT output to Constant Q output using cq_kernel
        for(int i = 0; i < bar_count; i++) bands_cpx[i] = (kiss_fft_cpx){0, 0};
        apply_kernels(out, bands_cpx, kernels, cq_cfg);

        if(!timestamps[3]) timestamps[3] = micros();

        for(int i = 0; i < bar_count; i++){
            // Finds decibel value of complex magnitude (relative to 1<<14, apparent maximum)
            float mag_squared = bands_cpx[i].r*bands_cpx[i].r+bands_cpx[i].i*bands_cpx[i].i;
            float x = 10.0f*log10(mag_squared); // dB, (squared in ==> 10*log10, not 20*log10), reference level is arbitrary
            colBuffer.writeBuffer[i] = x;
        }
        colBuffer_swap_ready = true;   // Raises flag to indicate buffer is ready to push

        if(!timestamps[4]) timestamps[4] = micros();

        // Outputs benchmark data
        frames++;
        if (millis() - currentMillis > 5000 && benchmark_started && !benchmark_posted) {
            benchmark_started = false;
            benchmark_posted = true;

            Serial.println("==== BENCHMARK RESULTS ====");
            Serial.printf("Frames rendered in 5s: %d\n", frames);
            Serial.printf("Screen refresh count: %d\n", refresh);
            Serial.printf("Timestamps (μs):\n");
            Serial.printf(" - Start: %lu\n", timestamps[0]);
            Serial.printf(" - After analogBuffer.read: %lu\n", timestamps[1]);
            Serial.printf(" - After FFT: %lu\n", timestamps[2]);
            Serial.printf(" - After CQ Kernel: %lu\n", timestamps[3]);
            Serial.printf(" - After Bar Write: %lu\n", timestamps[4]);
        }

        static unsigned long lastPrint = 0;
        if (millis() - lastPrint > 5000) {
            lastPrint = millis();
            printMemoryStats("periodic check");
        }
        vTaskDelay(1);
    }
    
}


void setup() {
    Serial.begin(115200);
    // Generate kernels (memory-intensive!) before starting any other tasks
    printMemoryStats("start");

    kernels = generate_kernels(cq_cfg);
    kernels = reallocate_kernels(kernels, cq_cfg);

    printMemoryStats("after kernel allocation");


    // Filament enable
    pinMode(2, OUTPUT);
    digitalWrite(2, HIGH);


    pinMode(BUTTON_BAR_MODE, INPUT_PULLUP);
    pinMode(BUTTON_PEAK_MODE, INPUT_PULLUP);
    disableCore0WDT(); // disable the watchdog in order to let screen_Task_routine spin-wait
  
    xTaskCreatePinnedToCore(screen_Task_routine, "screen", 2500, NULL, configMAX_PRIORITIES-1, new TaskHandle_t, 0);
    xTaskCreatePinnedToCore(comp_Task_routine, "comp", 9000, NULL, configMAX_PRIORITIES-1, new TaskHandle_t, 1);

}

void loop() {
    vTaskSuspend(NULL); // suspend the arduino loop
    delay(500);
}