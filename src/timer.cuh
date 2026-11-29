#pragma once 
#include "config.cuh"

// A stopwatch for one frame: one lap per state, in the order the stages run.
enum{T_START, T_ASSIGN, T_SORT, T_CELLS, T_BOUNDS, T_REORDER, T_BOIDS, T_PHASE,
     T_FADE, T_DEPTH, T_DRAW, T_RESOLVE, T_GLOW, T_RASTER, T_COPY, NLAP};

struct Timer{
    bool        on = false;         // off: lap() does nothing
    cudaEvent_t ev[NLAP];           // one event per lap
    double      ms[NLAP] = {};      // each stage's time, summed over the frames
    float       best[NLAP];         // each stage's shortest time in any one frame
};
static Timer timer;                 // the only one: simStep and drawFrame both press it

static void timerInit(){
    for(int i = 0; i < NLAP; i++){
        CUDA_CHECK(cudaEventCreate(&timer.ev[i]));
        timer.best[i] = 1e30f;
    }
}

// Press the stopwatch: "stage i dends here". The vent waits i nteh line behind the
// stage's work, and the GPU stamps it with its own clock when it gets there.
static void lap(int i){
    if(timer.on){
        CUDA_CHECK(cudaEventRecord(timer.ev[i]));
    }
}

// After a frame: wait for the last lap, then add up each stasge's time, the
// gap between its lap and the one before it.
static void timerFrame(){
    if(!timer.on){
        return;
    }
    CUDA_CHECK(cudaEventSynchronize(timer.ev[NLAP - 1]));
    for(int i = 1; i < NLAP; i++){
        float gap = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&gap, timer.ev[i - 1], timer.ev[i]));
        timer.ms[i]  += gap;
        timer.best[i] = fminf(timer.best[i], gap);
    }
}

// The table, in ms per frame: every stage's mean and its best frame, then the sums.
static void timerPrint(int frames){
    const char* name[NLAP] = {"", "k_assign", "sort", "clear cells", "k_bounds", "k_reorder", "k_boids",
                              "k_phase", "k_fade", "clear depth", "k_draw_fish", "k_resolve_cells",
                              "glow", "k_rasterize", "copy to host"};
    double mean = 0.0, best = 0.0;
    std::printf("%-16s %10s %10s\n", "ms per frame", "mean", "best");
    for(int i = 1; i < NLAP; i++){
        std::printf("%-16s %10.4f %10.4f\n", name[i], timer.ms[i] / frames, timer.best[i]);
        mean += timer.ms[i] / frames;
        best += timer.best[i];
    }
    std::printf("%-16s %10.4f %10.4f\n", "frame", mean, best);
}  