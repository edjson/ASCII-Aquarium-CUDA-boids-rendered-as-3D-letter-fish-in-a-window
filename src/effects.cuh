#pragma once
#include "fish.cuh"

// Bubbles and glow. Bubbles are points like the box's dots: each one
// works out where it is from its number and the clock. The glow is the
// letters' light, made small, blurred, and added back by k_rasterize.
// Their numbers (NBUBBLE, BUB_RISE, GLOW) are in config.cuh with the others.

// Bubbles: one thread per bubble. Where a bubble is follows from its number
// and the clock: it rises, sways a little, and starts again at the bottom.
// Like the box, a bubble shows only where no koi is.
__global__ void k_draw_bubbles(Screen sc, Camera cam, float3 tank, float time){
    unsigned b = threadIdx.x;                            // this thread's bubble
    float h  = hash01(b + 1000u);                        // three numbers of its own, each 0 to 1
    float hx = hash01(b + 2000u), hz = hash01(b + 3000u);
    float y  = fmodf((h * tank.y) + (BUB_RISE * (0.7f + (0.6f * hx)) * time), tank.y);   // up, and around again
    float3 P = (tank * 0.5f) + make_float3(TANK_X * (hx - 0.5f), y - (0.5f * tank.y), TANK_Z * (hz - 0.5f));
    P.x += 0.6f * sinf((1.7f * time) + (6.2831853f * h));                              // the sway
    int   cx, cy;                                        // the bubble's cell
    float z;                                             // and its depth
    if(!toCell(sc, cam, P, cx, cy, z)){
        return;
    }
    atomicMin(&sc.depth[(cy * sc.cols) + cx], packCell(__float_as_uint(z + 1.0e6f), 0.0f, P_BUBBLE, 0, 0));
}

// Glow, step 1: the frame's light at a quarter of its size. One thread per
// glow pixel: the mean of the 4 x 4 screen pixels under it. Only the letters'
// light counts (ink x cell color), not the water.
__global__ void k_glow_down(Screen sc, const unsigned char* atlas){
    int gx = (blockIdx.x * blockDim.x) + threadIdx.x;
    int gy = (blockIdx.y * blockDim.y) + threadIdx.y;
    if(gx >= sc.gw || gy >= sc.gh){
        return;
    }
    float3 sum = make_float3(0.0f, 0.0f, 0.0f);
    for(int j = 0; j < 4; j++){
        for(int i = 0; i < 4; i++){
            int x = (gx * 4) + i, y = (gy * 4) + j;      // one of the 16 screen pixels
            int cx = x / CW, cy = y / CH;
            if(cx < sc.cols && cy < sc.rows){
                int cell = (cy * sc.cols) + cx;
                sum += sc.color[cell] * (atlas[(((sc.glyph[cell] * CH) + (y % CH)) * CW) + (x % CW)] / 255.0f);
            }
        }
    }
    sc.glow[(gy * sc.gw) + gx] = sum * (1.0f / 16.0f);
}

// Glow, step 2: a Gaussian blur along one direction: (dx, dy) = (1, 0) blurs
// along the rows, (0, 1) along the columns. Two launches of 9 reads each do
// the work of one with 81.
__global__ void k_glow_blur(Screen sc, const float3* in, float3* out, int dx, int dy){
    int gx = (blockIdx.x * blockDim.x) + threadIdx.x;
    int gy = (blockIdx.y * blockDim.y) + threadIdx.y;
    if(gx >= sc.gw || gy >= sc.gh){
        return;
    }
    const float WGT[5] = {0.2270f, 0.1946f, 0.1216f, 0.0541f, 0.0162f};   // a bell: the middle, then 1 to 4 steps out
    float3 sum = in[(gy * sc.gw) + gx] * WGT[0];
    for(int k = 1; k <= 4; k++){
        int xa = min(gx + (k * dx), sc.gw - 1), ya = min(gy + (k * dy), sc.gh - 1);   // k steps one way, clamped at the edge
        int xb = max(gx - (k * dx), 0),         yb = max(gy - (k * dy), 0);           // and k steps the other way
        sum += (in[(ya * sc.gw) + xa] + in[(yb * sc.gw) + xb]) * WGT[k];
    }
    out[(gy * sc.gw) + gx] = sum;
}