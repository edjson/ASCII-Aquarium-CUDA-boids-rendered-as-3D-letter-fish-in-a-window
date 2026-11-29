#pragma once
#include "fish.cuh"

// Lily pads and lotus flowers (Step 7c). They are drawn the way a koi is drawn:
// points, each projected with toCell, lit, packed into a depth word and offered
// with atomicMin. k_resolve_cells turns the winners into letters.
// Their numbers (PAD_TILE and the rest) are in config.cuh with the others.

// One point of a pad or a flower: lit like a koi's skin, offered to its cell
// like a koi's point. Its part is the body's, so k_resolve_cells gives it what
// it gives a koi: letters by brightness, outline letters where it ends.
__device__ inline void padPoint(Screen sc, Camera cam, float3 P, float3 N, float dim, int color, int id){
    int   cx, cy;                                        // the point's cell
    float z;                                             // and its depth
    if(!toCell(sc, cam, P, cx, cy, z)){
        return;
    }
    float nv = -dot(N, cam.fwd);                         // 1 facing the camera, 0 edge-on
    if(nv < 0.0f){                                       // seen from below: light the side we see
        N  = N * -1.0f;
        nv = -nv;
    }
    float3 half  = normalize(cam.light - cam.fwd);       // the koi's light: Lambert, the rim, the highlight
    float  shade = 0.35f + (0.50f * fmaxf(dot(N, cam.light), 0.0f)) + (0.20f * powf(1.0f - nv, 3.0f))
                 + (0.30f * powf(fmaxf(dot(N, half), 0.0f), 14.0f));
    atomicMin(&sc.depth[(cy * sc.cols) + cx], packCell(__float_as_uint(z), shade * dim, P_BODY, color, id));
}

// Lily pads: one block per tile of the surface, one thread per point. A tile
// works out its pad from a hash of its number, as a dot of the box works out
// its place from its own: no array. The launch picks the tiles.
__global__ void k_draw_pads(Screen sc, Camera cam, float3 tank, int i0, int j0){
    int      i = i0 + blockIdx.x, j = j0 + blockIdx.y;   // this block's tile
    unsigned h = hashU(((unsigned)i * 73856093u) ^ ((unsigned)j * 19349663u));    // the tile's own number
    float    R = PAD_R0 + ((PAD_R1 - PAD_R0) * hash01(h + 1u));                    // the pad's radius
    float3   c = make_float3((i + 0.05f + (0.9f * hash01(h + 2u))) * PAD_TILE,    // its middle; neighbors
                             TANK_Y + (0.05f * ((i & 1) + (2 * (j & 1)))),         // float at four heights
                             (j + 0.05f + (0.9f * hash01(h + 3u))) * PAD_TILE);
    if(!cam.pads || (hash01(h) > PAD_ODDS) || (c.x < R) || (c.z < R) || (c.x > (tank.x - R)) || (c.z > (tank.z - R))){
        return;                                          // no pads, no pad here, or one that would hang over a wall
    }
    float3 d = c - cam.eye;                              // in the picture? k_visible's test, with room for a flower
    float  z = dot(d, cam.fwd), halfPx = (0.5f * (z + R)) / cam.zoom;
    if(((z + R) < 1.0f) || ((z - R) > CAM_SEE) || (fabsf(dot(d, cam.right)) > ((2.0f * R) + (sc.W * halfPx))) ||
       (fabsf(dot(d, cam.up)) > ((2.0f * R) + (sc.H * halfPx)))){
        return;
    }
    float px   = (R * cam.zoom) / fmaxf(z - R, 10.0f);   // the pad's radius in pixels, where it is nearest
    int   n    = min((int)(3.14159f * (px / PAD_PX) * (px / PAD_PX)) + 16, 4096);   // its points: PAD_PX apart
    float turn = 6.2831853f * hash01(h + 4u);            // where the notch points
    int   id   = 128 + ((i + (8 * j)) & 63);             // 128 to 191: no two neighbors share one
    for(int p = threadIdx.x; p < n; p += blockDim.x){
        float a = fmodf(p * 2.3999632f, 6.2831853f);     // the golden angle: the points spread evenly
        float r = R * sqrtf((p + 0.5f) / n);
        if((a < 0.35f) || (a > 5.93f)){                  // the notch: a wedge from the rim to the middle
            continue;
        }
        float3 P = c + make_float3(r * cosf(a + turn), 0.0f, r * sinf(a + turn));
        padPoint(sc, cam, P, make_float3(0.0f, 1.0f, 0.0f), (r > (0.75f * R)) ? 0.36f : 0.6f,
                 (h & 16u) ? C_LEAF : C_DARKLEAF, id);   // dimmer letters along the rim
    }
    // A flower on some of the big pads: three rings of 8 petals around a yellow
    // heart. Each ring is a cone that opens upward, cut into pointed petals.
    if((R < 4.0f) || (hash01(h + 5u) > LOTUS)){
        return;
    }
    const float4 RING[4] = {make_float4(0.88f, 0.30f, 0.45f, 0.00f), make_float4(0.80f, 0.90f, 0.45f, 0.00f),
                            make_float4(0.64f, 1.25f, 0.45f, 0.00f), make_float4(0.24f, 0.00f, 0.00f, 0.36f)};
    for(int p = threadIdx.x; p < 2 * n; p += blockDim.x){
        int    ring = p % 4;                             // 0, 1, 2: petals, from the outside in; 3: the heart
        float4 g    = RING[ring];                        // in pad radii and radians: length, slope, curl, lift
        float  t    = sqrtf(((p / 4) + 0.5f) / (n / 2)); // 0 in the middle, 1 at the tip of a petal
        float  a    = fmodf((p / 4) * 2.3999632f, 6.2831853f);
        float  x    = (a * 1.2732395f) + (0.5f * ring);  // 8 / (2 pi): a petal's middle where x is whole
        if((ring < 3) && (fabsf(x - rintf(x)) > fminf(0.375f, 0.7f * (1.0f - t)))){
            continue;                                    // between two petals, or past a pointed tip
        }
        float  e   = g.y + (g.z * t);                    // how steeply it rises here: petals curl up
        float  L   = g.x * R * t;                        // how far out along the petal
        float3 out = make_float3(cosf(a + turn), 0.0f, sinf(a + turn));
        float3 P   = c + (out * (L * cosf(e))) + make_float3(0.0f, (L * sinf(e)) + (g.w * R) + 0.05f, 0.0f);
        float3 N   = (out * -sinf(e)) + make_float3(0.0f, cosf(e), 0.0f);
        padPoint(sc, cam, P, N, 1.0f, (ring == 3) ? C_HEART : ((ring == 1) ? C_BLUSH : C_PETAL), id + 64);
    }
}
