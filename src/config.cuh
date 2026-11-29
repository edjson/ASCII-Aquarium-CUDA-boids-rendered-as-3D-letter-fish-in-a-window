#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                \
    do {                                                                \
        cudaError_t err_ = (call);                                      \
        if (err_ != cudaSuccess) {                                      \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",            \
                         cudaGetErrorString(err_), __FILE__, __LINE__); \
            std::exit(1);                                               \
        }                                                               \
    } while (0)


// World scale: one koi is 10 units long. Pond = 10 x 3 x 8 koi lengths.
// y is up and shallow; x and z are the surface.
constexpr float TANK_X = 100.0f;
constexpr float TANK_Y = 30.0f;
constexpr float TANK_Z = 80.0f;
constexpr float TANK_FISH = 64.0f;  // the pond above is sized for this many koi

// Boids, tuned for koi: loose, slow, drifting groups. L = one koi length.
constexpr float VIEW_R    = 14.0f;  // 1.4 L: neighbor radius, also the cell size
constexpr float SEP_R     = 10.0f;  // 1.0 L (was 5): koi keep more space
constexpr float SEP_W     = 20.0f;  // push at zero distance, fades to 0 at SEP_R
constexpr float ALI_W     = 0.5f;   // was 8: loose heading match
constexpr float COH_W     = 0.15f;  // was 3: gentle pull to the local center
constexpr float WANDER_W  = 3.5f;   // each koi's own slow nudge
constexpr float MAX_FORCE = 6.0f;   // steering cap: gentle turns
constexpr float SPEED     = 10.0f;  // top speed, 1.0 L/s (was 30)
constexpr float CRUISE    = 7.0f;   // speed a koi settles back to, 0.7 L/s
constexpr float MIN_SPEED = 4.0f;   // never stall, 0.4 L/s
constexpr float CRUISE_W  = 1.5f;   // how fast it eases back to level cruising
constexpr float MAX_CLIMB = 0.5f;   // steepest climb: vertical / horizontal speed
constexpr float WALL_M    = 20.0f;  // soft wall margin on x and z (2 L)
constexpr float WALL_MY   = 8.0f;   // soft wall margin on y (the pond is shallow)
constexpr float WALL_W    = 35.0f;  // soft wall push right at the wall
constexpr int   DEFAULT_FISH = 64;  // --fish N overrides it
constexpr int   MAX_FISH = 1000000; // the most koi --fish will give you
// Character cells. DejaVu Sans Mono at 13 pt draws each glyph below in an
// 8 x 16 box whose rows 0 and 1 are always empty, so a cell keeps rows 2-15.
constexpr int  CW = 8, CH = 14;              // cell width and height in pixels
constexpr int  FONT_PT = 13, FONT_Y0 = 2;    // font size (1 pt = 1 px), first row kept
constexpr char FONT_FILE[] = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf";

// Atlas order. 0-9: brightness ramp, darkest to brightest by measured ink.
// 10-14: edges / | \ - _ (that '-' is the en dash, U+2013). 15: bubble.
constexpr char16_t GLYPHS[] = u" .-:*+=%#@/|\\–_o";   // char16_t: U+2013 does not fit in a char
constexpr int  NGLYPH = 16, NRAMP = 10, G_EDGE = 10, G_BUBBLE = 15;
static_assert(sizeof(GLYPHS) == ((NGLYPH + 1) * sizeof(char16_t)), "one character per glyph");

// The koi model, in the koi's own frame: +x toward the snout, +y up, +z to
// its side. u runs along the body from the snout (0) to the tail tip (1).
constexpr float KOI_LEN = 10.0f;    // snout to tail tip, world units
constexpr float BODY_H  = 1.45f;    // half height at the shoulder: length / height = 3.45
constexpr float BODY_W  = 1.25f;    // half width at the shoulder
constexpr float U_SHO   = 0.30f;    // u of the shoulder, where the body is thickest
constexpr float U_STEM  = 0.78f;    // u where the body ends and the tail fin starts
constexpr float STEM_R  = 0.30f;    // radius of the tail stem, as a fraction of the shoulder's

// The camera. One lens for every view: CAM_FOV is the angle from the top of
// the window to the bottom. The other two say where it stands over the pond.
constexpr float CAM_FOV   = 0.5236f;    // 30 degrees
constexpr float CAM_PITCH = 1.0472f;    // it looks down on the pond at 60 degrees
constexpr float CAM_DIST  = 160.0f;     // from this far away, aimed at the pond's middle

// Swimming: a wave runs down the body, one tail beat per STRIDE koi lengths.
constexpr float WIG_A  = 0.55f;     // tail swing of a koi at rest, world units
constexpr float WIG_B  = 0.07f;     // extra swing per unit of speed
constexpr float WIG_K  = 6.2832f;   // one full wave from snout to tail tip
constexpr float STRIDE = 0.6f;      // koi lengths travelled per tail beat

// The look of the pond.
constexpr float EDGE_Z = 3.0f;      // a neighbor cell this much deeper counts as a gap
constexpr float DEEP   = 0.65f;     // a koi at the bottom is this much darker than one at the top
constexpr float FADE   = 0.88f;     // every frame a cell keeps this much of its color: short trails

// The mouse camera (Step 7b): how a drag turns it, and how far it may go.
constexpr float CAM_DRAG  = 0.005f;     // radians per pixel of drag: 200 pixels turn it by one radian
constexpr float CAM_TILT  = 1.4f;       // the steepest pitch, 80 degrees: straight down has no "right"
constexpr float CAM_NEAR  = 60.0f;      // the wheel stops here: nearer, a koi's points come apart
constexpr float CAM_FAR   = 400.0f;     // and here: farther, a koi is five letters long
constexpr float CAM_ORBIT = 0.2f;       // O key: the camera circles the pond, radians per second
constexpr float CAM_SEE   = 600.0f;     // the picture ends this far from the camera

// lily pads, on square tiles of the water's surface.
constexpr float PAD_TILE = 11.0f;       // a tile's side, world units: one pad at most
constexpr float PAD_ODDS = 0.5f;        // the share of tiles that hold a pad
constexpr float PAD_R0   = 2.0f;        // the smallest pad's radius
constexpr float PAD_R1   = 5.0f;        // and the biggest's: half a koi length
constexpr float PAD_PX   = 4.0f;        // pixels between two points of a pad: no holes, no waste
constexpr float LOTUS    = 0.6f;        // the share of the big pads (radius 4 and more) that carry a flower

// bubbles and glow.
constexpr int   NBUBBLE  = 48;      // bubbles, one thread each
constexpr float BUB_RISE = 5.0f;    // how fast a bubble rises, world units per second
constexpr float GLOW     = 0.8f;    // how much of the blurred light is added to the frame; 0 switches the glow off