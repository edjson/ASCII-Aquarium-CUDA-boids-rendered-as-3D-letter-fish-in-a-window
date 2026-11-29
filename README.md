# ASCII Aquarium

A koi pond made of letters. The koi are boids that swim in 3D on the GPU. Each koi is 5,608 points, and one CUDA thread per point decides which letter you see. The CPU reads the keyboard and the mouse and shows the finished frame; everything else is a kernel.

![The pond, turning](docs/koi.gif)

![Close up: koi under the lily pads](docs/koi-close.gif)

![From the side, turning: lotus above the water, koi below](docs/koi-side-turn.gif)

![Close up on the koi](docs/koi-fish.gif)

## What is in it

- **Boids in 3D** on a spatial hash: cell ids, a sort, cell ranges, a neighbor scan over 3 x 3 x 3 cells. A million koi take a step in about 1.8 ms.
- **Koi made of points.** One model of 5,608 skin points with normals. Six varieties (Ogon, Kohaku, Tancho, Showa, Shiro Bekko, Calico) with procedural patches, set once per koi.
- **Lily pads and lotus flowers.** The surface is cut into tiles, and a hash of each tile decides its pad: where, how big, which way its notch points, whether a lotus stands on it. Nothing is stored: the biggest pond has half a million pads, and only the tiles near the camera are drawn, through the same depth buffer as the koi.
- **Bubbles and glow.** Bubbles rise from a hash of their number and the clock. The glow is the letters' light at a quarter size, blurred in two passes (rows, then columns), and added back to every pixel.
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
    k_draw_tank, k_draw_pads                       one thread per dot of the pond's box, one block per tile of lily pads
    k_resolve_cells                                one thread per cell: letter, outline, color
    k_glow_down, k_glow_blur x 2                   the letters' light, small and blurred: one thread per glow pixel
    k_rasterize                                    one thread per pixel: the letter's ink from a glyph atlas

## Numbers

RTX 5060 Ti, 1280 x 960, whole frames without a window (`--time`), timed with cudaEvents on a quiet desktop. Milliseconds per frame:

| koi | sim | draw | copy to host | frame | frames a second |
|---|---|---|---|---|---|
| 64 | 0.45 | 0.44 | 0.47 | 1.36 | 734 |
| 1,000 | 0.44 | 0.41 | 0.47 | 1.32 | 759 |
| 10,000 | 0.57 | 0.39 | 0.46 | 1.41 | 709 |
| 100,000 | 1.28 | 0.59 | 0.49 | 2.37 | 422 |
| 1,000,000 | 1.77 | 0.41 | 0.44 | 2.62 | 381 |

## One profile, one fix

Nsight Compute on the draw kernel with 100,000 koi: 17,600,000 warps were started, and 18,430 of them had a point on the screen. The fix is a list. A small kernel tests every koi against the picture and collects those that can be in it with `atomicAdd`, and the draw kernel is launched for the koi on the list only. With a million koi the draw stage went from 139 ms to 0.55 ms and the frame from 142 ms to 3.2 ms. Every frame stayed the same, bit for bit.

## Credit

The idea of an aquarium drawn in letters came from [GOLDFISH by JIN2](https://github.com/JIN2-ASCII/-JIN2-ASCII/tree/main/GOLDFISH) (@jin_22ee). Original implementation; no code from that project is used.

## License

MIT, see [LICENSE](LICENSE).
