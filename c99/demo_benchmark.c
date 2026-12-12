/* Standalone C99 verification and crowd-size latency microbenchmark for Zero-NN ReID.
 * Build: gcc -O3 -std=c99 -Wall -Wextra -Werror -Ic99 c99/demo_benchmark.c c99/zero_nn_mcu.c -lm -o c99/demo_benchmark
 */
#include "zero_nn_mcu.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
    return (double)clock() / (double)CLOCKS_PER_SEC;
}

int main(void) {
    const int W = 640;
    const int H = 480;
    uint8_t *frame = (uint8_t *)calloc((size_t)(W * H * 3), 1);
    if (!frame) {
        fprintf(stderr, "Failed to allocate synthetic frame\n");
        return 1;
    }

    /* Populate distinct colored person regions */
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            size_t idx = (size_t)((y * W + x) * 3);
            frame[idx + 0] = (uint8_t)((x * 3 + y) & 0xFF);
            frame[idx + 1] = (uint8_t)((y * 2 + 40) & 0xFF);
            frame[idx + 2] = (uint8_t)((x + y * 3) & 0xFF);
        }
    }

    size_t ram = znn_tracker_static_ram_bytes();
    printf("Zero-NN ReID C99 Engine (MAX_TRACKS=%d, MAX_DETS=%d)\n", ZNN_MAX_TRACKS, ZNN_MAX_DETS);
    printf("  sizeof(ZnnTracker) = %zu bytes (%.2f KiB), 0 bytes heap allocation\n\n", ram, (double)ram / 1024.0);

    static ZnnTracker trk;
    ZnnConfig cfg;
    znn_default_config(&cfg, 30.0f);

    const int ns[] = {2, 4, 8, 16, 24, 32};
    const int n_cases = (int)(sizeof(ns) / sizeof(ns[0]));
    printf("| Active N | us / frame | ms / frame |  FPS   |\n");
    printf("|---------:|-----------:|-----------:|-------:|\n");

    ZnnOutput outs[ZNN_MAX_TRACKS];
    for (int c = 0; c < n_cases; ++c) {
        int N = ns[c];
        if (N > ZNN_MAX_DETS) continue;
        znn_tracker_init(&trk, W, H, &cfg);
        ZnnDetection dets[ZNN_MAX_DETS];
        for (int i = 0; i < N; ++i) {
            float cx = 40.0f + (float)(W - 80) * ((float)i + 0.5f) / (float)N;
            float cy = 120.0f + 160.0f * (float)(i % 3) * 0.5f;
            dets[i].x1 = cx - 24.0f;
            dets[i].y1 = cy - 64.0f;
            dets[i].x2 = cx + 24.0f;
            dets[i].y2 = cy + 64.0f;
            dets[i].score = 0.85f;
        }
        /* Warmup */
        for (int s = 0; s < 20; ++s) {
            (void)znn_tracker_update(&trk, frame, W * 3, 0, dets, N, outs, ZNN_MAX_TRACKS);
        }
        const int iters = 300;
        double t0 = now_sec();
        for (int s = 0; s < iters; ++s) {
            float dx = 0.8f * (float)((s % 20) - 10);
            for (int i = 0; i < N; ++i) {
                float cx = 40.0f + (float)(W - 80) * ((float)i + 0.5f) / (float)N + dx;
                dets[i].x1 = cx - 24.0f;
                dets[i].x2 = cx + 24.0f;
            }
            (void)znn_tracker_update(&trk, frame, W * 3, 0, dets, N, outs, ZNN_MAX_TRACKS);
        }
        double dt = now_sec() - t0;
        double us_f = 1e6 * dt / (double)iters;
        printf("| %8d | %10.1f | %10.4f | %6.0f |\n", N, us_f, us_f / 1000.0, (us_f > 0.0) ? (1e6 / us_f) : 0.0);
    }

    free(frame);
    return 0;
}
