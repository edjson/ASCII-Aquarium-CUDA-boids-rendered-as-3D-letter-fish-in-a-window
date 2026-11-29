#include "sim.cuh"
#include <cstring>
#include "screen.cuh"
#include "window.cuh"
#include "atlas.cuh"
#include "fish.cuh"
#include "plants.cuh"
#include "effects.cuh"

// 500 headless frames: time the sim, see how much of the pond is used,
// and follow every fish by its id.
static void runBench(Sim& s){
    const int FRAMES = 500;
    const float dt   = 1.0f / 60.0f;
    std::vector<float3> hp(s.N), last(s.N);   // positions now / last frame, by id
    std::vector<int>    hid(s.N);
    float3 lo = make_float3( 1e30f,  1e30f,  1e30f);
    float3 hi = make_float3(-1e30f, -1e30f, -1e30f);
    float maxStep = 0.0f, totalMs = 0.0f;

    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));

    for(int f = 0; f < FRAMES; f++){
        CUDA_CHECK(cudaEventRecord(t0));
        simStep(s, dt);
        CUDA_CHECK(cudaEventRecord(t1));
        CUDA_CHECK(cudaEventSynchronize(t1)); // wait until the GPU finished the step
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        totalMs += ms;
        CUDA_CHECK(cudaMemcpy(hp.data(), s.pos, s.N * sizeof(float3),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hid.data(), s.fishId, s.N * sizeof(int),
                              cudaMemcpyDeviceToHost));
        for(int k = 0; k < s.N; k++){
            float3 p = hp[k];
            lo.x = fminf(lo.x, p.x); hi.x = fmaxf(hi.x, p.x);
            lo.y = fminf(lo.y, p.y); hi.y = fmaxf(hi.y, p.y);
            lo.z = fminf(lo.z, p.z); hi.z = fmaxf(hi.z, p.z);
            int id = hid[k];
            if(id < 0 || id >= s.N){
                std::printf("bad fishId %d in slot %d\n", id, k);
                std::exit(1);
            }
            if(f > 0){
                maxStep = fmaxf(maxStep, length(p - last[id]));
            }
            last[id] = p;
        }
    }
    std::printf("sim %.3f ms/frame (avg of %d)\n", totalMs / FRAMES, FRAMES);
    std::printf("x  %6.2f .. %6.2f   seeded %.0f .. %.0f\n",
                lo.x, hi.x, WALL_M, s.tank.x - WALL_M);
    std::printf("y  %6.2f .. %6.2f   seeded %.0f .. %.0f\n",
                lo.y, hi.y, WALL_MY, s.tank.y - WALL_MY);
    std::printf("z  %6.2f .. %6.2f   seeded %.0f .. %.0f\n",
                lo.z, hi.z, WALL_M, s.tank.z - WALL_M);
    std::printf("max step %.4f   limit %.4f (SPEED * dt)\n", maxStep, SPEED * dt);
    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
}

// the window: events, sim step, draw, copy to the host, show, 60 times a second.

// Start, or restart, what the window shows: the boids and every koi's pattern.
// With --show the koi are posed instead, in the middle of the pond: two columns
// of three, level, heading +x. The boids never move them, so every run of
// --show draws the same frames.

static void sceneSeed(Sim& s, Patterns& pat, unsigned seed, bool show){
    simSeed(s, seed);
    patternSeed(pat, s.N, seed, show);
    if(!show){
        return;
    }

    std::vector<float3> hp(s.N), hv(s.N);
    for(int k = 0; k < s.N; k++){
        hp[k] = (s.tank * 0.5f) + make_float3(((k % 2) ? 6.6f : -6.6f), 0.0f, 7.2f - (7.2f * (k / 2)));
        hv[k] = make_float3(CRUISE, 0.0f, 0.0f);
    }
    CUDA_CHECK(cudaMemcpy(s.pos, hp.data(), s.N * sizeof(float3), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(s.vel, hv.data(), s.N * sizeof(float3), cudaMemcpyHostToDevice));
}

// Everything the GPU draws in one frame, in order. 
static void drawFrame(const Screen& scr, const Sim& s, const Camera& cam, const Model& koi,
                    const Patterns& pat, unsigned seed, const unsigned char* atlas){
    k_fade<<<blocksFor(scr.cols, scr.rows), TILE>>>(scr, FADE);
    lap(T_FADE);
    size_t cells = (size_t)scr.cols * scr.rows;          // every depth word to all ones: empty
    CUDA_CHECK(cudaMemset(scr.depth, 0xFF, cells * sizeof(unsigned long long)));
    lap(T_DEPTH);
    CUDA_CHECK(cudaMemset(s.nSeen, 0, sizeof(int)));     // the list starts empty, every frame
    k_visible<<<(s.N + 255) / 256, 256>>>(scr, cam, s.pos, s.N, s.seen, s.nSeen);
    int n = 0;                                           // how many koi are in the picture
    CUDA_CHECK(cudaMemcpy(&n, s.nSeen, sizeof(int), cudaMemcpyDeviceToHost));   // waits for the GPU
    if(n > 0){                                           // a launch of no blocks is an error
        k_draw_fish<<<dim3(n, (koi.n + 255) / 256), 256>>>(scr, cam, koi.pts, koi.n, pat, seed,
                                                           s.pos, s.vel, s.fishId, s.seen);
    }
    k_draw_tank<<<12, 256>>>(scr, cam, s.tank);          // the pond's box: 12 edges of 256 dots
    // Lily pads: a block for every tile within CAM_SEE of the camera, in the pond.
    int i0 = max((int)((cam.eye.x - CAM_SEE) / PAD_TILE), 0);
    int i1 = min((int)((cam.eye.x + CAM_SEE) / PAD_TILE), (int)(s.tank.x / PAD_TILE)) + 1;
    int j0 = max((int)((cam.eye.z - CAM_SEE) / PAD_TILE), 0);
    int j1 = min((int)((cam.eye.z + CAM_SEE) / PAD_TILE), (int)(s.tank.z / PAD_TILE)) + 1;
    k_draw_pads<<<dim3(i1 - i0, j1 - j0), 256>>>(scr, cam, s.tank, i0, j0);
    k_draw_bubbles<<<1, NBUBBLE>>>(scr, cam, s.tank, s.time);   // one block: a thread per bubble
    lap(T_DRAW);
    k_resolve_cells<<<blocksFor(scr.cols, scr.rows), TILE>>>(scr);
    lap(T_RESOLVE);
    k_glow_down<<<blocksFor(scr.gw, scr.gh), TILE>>>(scr, atlas);
    k_glow_blur<<<blocksFor(scr.gw, scr.gh), TILE>>>(scr, scr.glow, scr.blur, 1, 0);   // along the rows: glow to blur
    k_glow_blur<<<blocksFor(scr.gw, scr.gh), TILE>>>(scr, scr.blur, scr.glow, 0, 1);   // along the columns: blur back to glow
    lap(T_GLOW);
    k_rasterize<<<blocksFor(scr.W, scr.H), TILE>>>(scr, atlas);
    lap(T_RASTER);
    CUDA_CHECK(cudaGetLastError());
}

static void runWindow(Sim& s, int W, int H, bool show){
    unsigned char* atlas = atlasUpload(atlasBake());
    Window win = winOpen(W, H);

    Screen scr = screenInit(W, H);
    std::printf("atlas %d glyphs of %dx%d px, %dx%d cells\n", NGLYPH, CW, CH, scr.cols, scr.rows);
    std::vector<KoiPoint> points = modelBuild(72, 64);   // the koi, built once on the host
    modelPrint(points);
    Model koi = modelUpload(points);
    Patterns pat = patternInit(s.N);               // one pattern and one tail beat per koi
    sceneSeed(s, pat, 1u, show);
    const float zoom = (0.5f * H) / tanf(0.5f * CAM_FOV);   // the lens: pixels per unit at depth 1
    UI   ui;                       
    const float dt = 1.0f / 60.0f;             // one bench per frame 60 fps
    Uint64 hz = SDL_GetPerformanceFrequency(); // counter ticks per secound
    Uint64 due = SDL_GetPerformanceCounter(); // when the next frame is due
    Uint64 tFps = due;      // when the fps count started
    int frames = 0;         // frames since tFps
    double workMs = 0.0;   // time spent working (not sleeping) since tFps
    int frameNo = 0;       // frames since the window opened

    while (!ui.quit){
        Uint64 t0 = SDL_GetPerformanceCounter();
        pollEvents(ui);
        if(ui.reseed){
            sceneSeed(s, pat, ui.seed, show);
            ui.reseed = false;
        }
        if(!ui.paused){
            if(show){                             // posed koi: only the clock runs
                s.time += dt;
            }
            else{
                simStep(s, dt);
            }
            k_phase<<<(s.N + 255) / 256, 256>>>(s.vel, s.fishId, pat.phase, s.N, dt);
        }

        if(ui.orbit){                                    // O: the camera circles the pond by itself
            ui.yaw  += CAM_ORBIT * dt;
            ui.moved = true;
        }
        if(ui.moved && !show){                           // a trail marks where a koi was in the old view: wipe them all
            CUDA_CHECK(cudaMemset(scr.color, 0, (size_t)scr.cols * scr.rows * sizeof(float3)));
            ui.moved = false;
        }

        // The pond, from where the mouse put the camera. With --show: close to the six posed koi, rocking.
        float  pitch = show ? (1.15f + (0.25f * sinf(0.5f * s.time))) : ui.pitch;
        Camera cam   = camOrbit(s.tank * 0.5f, show ? 0.0f : ui.yaw, pitch, show ? 45.0f : ui.dist, zoom);
        cam.snap     = ui.snap && !show;                 // the six posed koi stay as they are
        cam.pads     = !show;                            // and they swim in open water
        drawFrame(scr, s, cam, koi, pat, ui.seed, atlas);

        screenDownload(scr); //waits for GPU
        if(ui.shot){
            winSave(scr, ui.shots++);
            ui.shot = false;
        }
        if(ui.rec && ((frameNo % 3) == 0)){              // V: every third frame, 20 a second
            winSave(scr, ui.shots++);
            if(ui.shots >= 300){                         // 300 files, 15 s of film: V stops by itself
                ui.rec = false;
            }
        }
        frameNo++;
        winShow(win, scr);

        // 60 fps caps: sleep until the next frame is due, 1/60 s after the last one.
        Uint64 now = SDL_GetPerformanceCounter();
        due += hz / 60;
        if(now < due){
            SDL_Delay((Uint32)((due - now) * 1000 / hz));
        }
        else{
            due = now;
        }
        // once a second: put fps and work time in the title bar
        workMs += (now - t0) * 1000.0 / hz;
        frames++;
        double sec = (now - tFps) / (double)hz;
        if(sec >= 1.0){
            char title[96];
            std::snprintf(title, sizeof title, "koi  %d fish  seed %u  %.0f fps  %.2f ms%s",
                          s.N, ui.seed, frames / sec, workMs / frames, ui.paused ? "  paused" : "");
            SDL_SetWindowTitle(win.win, title);
            frames = 0;
            workMs = 0.0;
            tFps = now;
        }  
    }
    screenFree(scr);
    cudaFree(atlas);
    cudaFree(koi.pts);
    patternFree(pat);
    winClose(win);  
}

// --time N: N frames with no window. Everything a frame does on the GPU runs
// and the frame is copied to the host; it is just never shown.
static void runTime(Sim& s, int W, int H, int frames){
    unsigned char* atlas = atlasUpload(atlasBake());
    Screen   scr = screenInit(W, H);
    Model    koi = modelUpload(modelBuild(72, 64));
    Patterns pat = patternInit(s.N);
    sceneSeed(s, pat, 1u, false);
    const float zoom = (0.5f * H) / tanf(0.5f * CAM_FOV);
    const float dt   = 1.0f / 60.0f;
    Camera cam = camOrbit(s.tank * 0.5f, 0.0f, CAM_PITCH, CAM_DIST, zoom);
    timerInit();
    Uint64 t0 = 0;
    for(int f = -3; f < frames; f++){                    // 3 frames to warm up, then the clock starts
        if(f == 0){
            t0 = SDL_GetPerformanceCounter();
            timer.on = true;
        }
        lap(T_START);
        simStep(s, dt);
        k_phase<<<(s.N + 255) / 256, 256>>>(s.vel, s.fishId, pat.phase, s.N, dt);
        lap(T_PHASE);
        drawFrame(scr, s, cam, koi, pat, 1u, atlas);
        screenDownload(scr);                             // waits for the GPU
        lap(T_COPY);
        timerFrame();
    }
    double ms = ((SDL_GetPerformanceCounter() - t0) * 1000.0) / SDL_GetPerformanceFrequency();
    std::printf("%d koi, %d frames: %.3f ms per frame by the wall clock\n", s.N, frames, ms / frames);
    timerPrint(frames);
    winSave(scr, 0);
    screenFree(scr);
    cudaFree(atlas);
    cudaFree(koi.pts);
    patternFree(pat);
}
int main(int argc, char** argv){
    int nFish = DEFAULT_FISH;
    int W = 1280, H = 960;                          // --size WxH
    bool bench = false, showAtlas = false, show = false;
    int  timeFrames = 0;                            // --time N

    for(int i = 1; i < argc; i++){
        if(!std::strcmp(argv[i], "--bench")){
            bench = true;
        }
        else if(!std::strcmp(argv[i], "--atlas")){
            showAtlas = true;
        }

        else if(!std::strcmp(argv[i], "--show")){
            show = true;
        }

        else if(!std::strcmp(argv[i], "--fish")&& i + 1 < argc){
            nFish = std::atoi(argv[++i]);
        }
        else if(!std::strcmp(argv[i], "--time") && i + 1 < argc){
            timeFrames = std::atoi(argv[++i]);
        }
        else if(!std::strcmp(argv[i], "--size") && i + 1 < argc &&
                std::sscanf(argv[i + 1], "%dx%d", &W, &H) == 2 && W >= 64 && H >= 64){
                i++;
        }
        else{
            std::printf("usage: %s [--fish N] [--bench] [--time N] [--size WxH] [--atlas] [--show]\n", argv[0]);
            return 1;
        }
    }
    if(nFish > MAX_FISH){
        nFish = MAX_FISH;
    }
    if(nFish < 1){
        nFish =1;
    }

    if(show){
        nFish = 6;
    }

    if(showAtlas){
        atlasPrint(atlasBake());
        return 0;
    }

    cudaDeviceProp gpu;
    CUDA_CHECK(cudaGetDeviceProperties(&gpu, 0));
    std::printf("GPU: %s\n", gpu.name);
    Sim s{};
    // More koi, a bigger pond: x and z grow by the same factor, so the pond stays
    // as crowded as with TANK_FISH koi. The depth stays, and no pond is smaller.
    float grow = sqrtf(fmaxf(nFish / TANK_FISH, 1.0f));
    simInit(s, nFish, make_float3(TANK_X * grow, TANK_Y, TANK_Z * grow));
    simSeed(s, 1u);
    std::printf("%d fish, tank %.0fx%.0fx%.0f, grid %dx%dx%d = %d cells\n",
                s.N, s.tank.x, s.tank.y, s.tank.z,
                s.grid.x, s.grid.y, s.grid.z, s.nCells);
    if(bench){
        runBench(s);
    }
    else if(timeFrames > 0){
        runTime(s, W, H, timeFrames);
    }
    else{
        runWindow(s, W, H, show);
    }
    simFree(s);
    return 0;
}

