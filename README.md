# ASCII Aquarium

A koi pond made of letters. The koi are boids that swim in 3D on the GPU. Each koi is 5,608 points, and one CUDA thread per point decides which letter you see. The CPU reads the keyboard and the mouse and shows the finished frame; everything else is a kernel.

![The pond, turning](docs/koi.gif)

## What is in it

- **Boids in 3D** on a spatial hash: cell ids, a sort, cell ranges, a neighbor scan over 3 x 3 x 3 cells. A million koi take a step in about 2.35 ms.
- **Koi made of points.** One model of 5,608 skin points with normals. Six varieties (Ogon, Kohaku, Tancho, Showa, Shiro Bekko, Calico) with procedural patches, set once per koi.
- **A depth buffer of letters.** Every point finds its character cell and offers a 64-bit word (depth, shade, color) with `atomicMin`. The nearest point wins: no sorting, no locks.
- **Cells to letters.** Brightness picks a letter, the four neighbor cells pick the outline, a fade leaves short trails.
- **Orbit camera.** Drag to turn and tilt, wheel to move in and out. Near koi cover far ones from every side.

## Build and run

It needs the CUDA toolkit, CMake 3.24 or newer, SDL2, SDL2_image, SDL2_ttf and the DejaVu Sans Mono font. Written for an RTX 5060 Ti (`sm_120`) under WSL2.

    cmake -S . -B build
    cmake --build build -j
    ./build/koi

`--fish N` sets the number of koi (64 by default, a million at most; the pond grows with them) and `--size WxH` the window. `--show` poses one koi of each variety. `--bench` and `--time N` run without a window and print timings.

Keys: drag and wheel move the camera, O lets it circle, Space pauses, R reseeds, G snaps the koi to the letter grid, S saves a PNG, V records frames, Esc quits.

## How a frame is made

    k_assign, sort, k_bounds, k_reorder, k_boids   the sim: one thread per koi
    k_visible                                      one thread per koi: a list of the koi in the picture
    k_draw_fish                                    one thread per point of each koi on the list: atomicMin into its cell
    k_resolve_cells                                one thread per cell: letter, outline, color
    k_rasterize                                    one thread per pixel: the letter's ink from a glyph atlas

## Numbers

RTX 5060 Ti, 1280 x 960, whole frames without a window (`--time`), timed with cudaEvents on a quiet desktop. Milliseconds per frame:

| koi | sim | draw | copy to host | frame | frames a second |
|---|---|---|---|---|---|
| 64 | 0.47 | 0.41 | 0.49 | 1.37 | 733 |
| 1,000 | 0.52 | 0.45 | 0.49 | 1.46 | 685 |
| 10,000 | 0.66 | 0.46 | 0.51 | 1.63 | 613 |
| 100,000 | 1.39 | 0.36 | 0.48 | 2.23 | 449 |
| 1,000,000 | 2.35 | 0.52 | 0.46 | 3.32 | 301 |

## One profile, one fix

Nsight Compute on the draw kernel with 100,000 koi: 17,600,000 warps were started, and 18,430 of them had a point on the screen. The fix is a list. A small kernel tests every koi against the picture and collects those that can be in it with `atomicAdd`, and the draw kernel is launched for the koi on the list only. With a million koi the draw stage went from 139 ms to 0.55 ms and the frame from 142 ms to 3.2 ms. Every frame stayed the same, bit for bit.

## Credit

Inspired by GOLDFISH by JIN2 (@jin_22ee). Original implementation; no code from that project is used.