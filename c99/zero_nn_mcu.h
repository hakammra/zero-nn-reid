/*
 * zero_nn_mcu.h — Zero-Neural-Network (0 KB weights) Edge Multi-Person Tracker
 *
 * Portable, zero-malloc ANSI C99 reference implementation matching the frozen
 * Python `zero_nn_reid` architecture validated across PersonPath22 (74 test),
 * MOT17 (7 zero-shot), and DanceTrack val (25 zero-shot):
 *   1. Single-resize (12x34) 63-D anatomical 3-zone HSV-6V Hellinger + CIE Lab
 *      descriptor (`0 KB` ReID weights; supports native RGB888, BGR888, RGB565).
 *   2. Depth-consistent BoxGeometry similarity.
 *   3. Confidence-gated Stage-1 Re-ID fusion (blocks fuse_score bypass for s < 0.50).
 *   4. Overlap-frozen clean EMA template update (freezes when min-area overlap > 0.35).
 *   5. Confidence-gated, non-overlapping wider-gate Lost-Track Re-ID with margin >= 0.05.
 *   6. Two-stage ByteTrack/BoT-SORT association with true IoU-only Stage-2 recovery
 *      and strided K_D Kalman predict-only support.
 *
 * Target MCUs: STM32N6 (Cortex-M55 + Neural-ART NPU), ESP32-S3 (Xtensa LX7 240 MHz),
 * and Raspberry Pi 5 / ARM Cortex-A CPUs. Zero dynamic memory allocation.
 */

#ifndef ZERO_NN_MCU_H
#define ZERO_NN_MCU_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* --- Compile-time static capacities (tune per target MCU SRAM budget) --- */
#ifndef ZNN_MAX_TRACKS
#define ZNN_MAX_TRACKS 32
#endif

#ifndef ZNN_MAX_DETS
#define ZNN_MAX_DETS 64
#endif

/* --- Descriptor constants (exact match to FastZoneColorLabExtractor) --- */
#define ZNN_CORE_W       12
#define ZNN_CORE_H       34
#define ZNN_HUE_BINS     12
#define ZNN_ACHROM_BINS   6
#define ZNN_ZONE_BINS    (ZNN_HUE_BINS + ZNN_ACHROM_BINS) /* 18 */
#define ZNN_HIST_DIM     (3 * ZNN_ZONE_BINS)              /* 54 */
#define ZNN_LAB_DIM       9                               /* 3 zones x 3 */
#define ZNN_FEAT_DIM     (ZNN_HIST_DIM + ZNN_LAB_DIM)     /* 63 */

#define ZNN_SAT_THRESH   38
#define ZNN_VAL_THRESH   34

typedef enum {
    ZNN_PIX_BGR888 = 0,
    ZNN_PIX_RGB888 = 1,
    ZNN_PIX_RGB565 = 2   /* Native OV2640 camera format on ESP32-S3-CAM */
} ZnnPixelFormat;

typedef enum {
    ZNN_STATE_FREE    = 0,
    ZNN_STATE_TRACKED = 1,
    ZNN_STATE_LOST    = 2
} ZnnTrackState;

typedef struct {
    float x1, y1, x2, y2;
    float score;
} ZnnDet;

typedef struct {
    float height;
    float width;
    float aspect;
    float y2;
    float cx;
    uint8_t border_clear;
} ZnnBoxGeom;

typedef struct {
    int32_t track_id;
    uint8_t state;           /* ZnnTrackState */
    uint8_t is_activated;
    uint8_t has_feat;
    uint8_t has_geom;
    int32_t frame_id;
    int32_t start_frame;
    float score;

    /* 8-state XYWH Kalman filter: [xc, yc, w, h, vxc, vyc, vw, vh] */
    float kf_mean[8];
    float kf_cov[64];        /* 8x8 row-major */

    /* Appearance & depth-consistent geometry templates */
    float smooth_feat[ZNN_FEAT_DIM];
    ZnnBoxGeom geom;
} ZnnTrack;

typedef struct {
    int32_t track_id;
    float x1, y1, x2, y2;
    float score;
} ZnnOutputTrack;

typedef struct {
    float track_high_thresh;     /* 0.35 */
    float track_low_thresh;      /* 0.10 */
    float new_track_thresh;      /* 0.50 (also confidence gate for Re-ID) */
    float match_thresh;          /* 0.80 */
    float second_match_thresh;   /* 0.50 (true IoU-only Stage-2) */
    float proximity_thresh;      /* 0.50 */
    float appearance_thresh;     /* 0.72 */
    float ema_alpha;             /* 0.90 */
    float overlap_freeze_thresh; /* 0.35 */
    float geom_weight;           /* 0.18 */
    float lost_min_sim;          /* 0.78 */
    float lost_min_margin;       /* 0.05 */
    float lost_max_center_h;     /* 0.90 */
    int32_t max_time_lost;       /* round(fps), e.g., 30 */
} ZnnConfig;

/* Single statically-allocatable tracker workspace (zero heap / zero malloc) */
typedef struct {
    ZnnConfig cfg;
    int32_t img_w;
    int32_t img_h;
    int32_t frame_id;
    int32_t next_track_id;

    ZnnTrack tracks[ZNN_MAX_TRACKS];

    /* Reusable per-frame scratch buffers (no stack overflow, no malloc) */
    float det_feats[ZNN_MAX_DETS][ZNN_FEAT_DIM];
    ZnnBoxGeom det_geoms[ZNN_MAX_DETS];
    uint8_t det_overlapped[ZNN_MAX_DETS];
    float iou_mat[ZNN_MAX_TRACKS][ZNN_MAX_DETS];
    float cost_mat[ZNN_MAX_TRACKS][ZNN_MAX_DETS];

    /* Single 12x34 RGB scratch patch (1,224 bytes) for descriptor extraction */
    uint8_t patch_rgb[ZNN_CORE_H * ZNN_CORE_W * 3];

    /* Runtime diagnostics */
    uint32_t total_boxes_extracted;
    uint32_t total_ema_frozen;
    uint32_t total_lost_reid_candidates;
} ZnnTracker;

/* --- Public API --- */

/* Fill frozen Stage-A validated default configuration for given frame rate. */
void znn_default_config(ZnnConfig *cfg, float fps);

/* Initialize tracker state (zero malloc). */
void znn_tracker_init(ZnnTracker *trk, int32_t img_w, int32_t img_h, const ZnnConfig *cfg);

/* Return exact static RAM footprint of ZnnTracker in bytes. */
size_t znn_tracker_static_ram_bytes(void);

/* Extract single 63-D FastZoneColorLab descriptor directly from raw frame buffer.
 * `frame_ptr`: pointer to image data (BGR888/RGB888: 3 bytes/px; RGB565: 2 bytes/px).
 * `stride_bytes`: bytes per image row (pass 0 for tightly packed rows).
 */
void znn_extract_descriptor(
    const uint8_t *frame_ptr,
    int32_t img_w,
    int32_t img_h,
    int32_t stride_bytes,
    ZnnPixelFormat pix_fmt,
    float x1, float y1, float x2, float y2,
    uint8_t patch_rgb_scratch[ZNN_CORE_H * ZNN_CORE_W * 3],
    float out_feat[ZNN_FEAT_DIM]
);

/* Compute BoxGeometry and border_clear flag matching Python `box_geometry`. */
void znn_compute_box_geom(float x1, float y1, float x2, float y2, int32_t img_w, int32_t img_h, ZnnBoxGeom *out);

/* Compute depth-consistent geometry similarity (returns 1 if valid, 0 otherwise). */
int znn_geometry_similarity(const ZnnBoxGeom *a, const ZnnBoxGeom *b, float *out_sim);

/* Compute fused appearance + geometry similarity in [0, 1]. */
float znn_fused_similarity(
    const float feat_a[ZNN_FEAT_DIM],
    const float feat_b[ZNN_FEAT_DIM],
    const ZnnBoxGeom *geom_a,
    const ZnnBoxGeom *geom_b,
    float geom_weight
);

/* Mark high-confidence detections whose min-area overlap with another > max_overlap. */
void znn_compute_overlapped_mask(
    const ZnnDet *dets,
    int32_t n_dets,
    float max_overlap,
    uint8_t *out_mask
);

/* Run one detector-active update step; writes active tracks into `out_tracks` (up to `max_out`). */
int32_t znn_tracker_update(
    ZnnTracker *trk,
    const uint8_t *frame_ptr,
    int32_t stride_bytes,
    ZnnPixelFormat pix_fmt,
    const ZnnDet *dets,
    int32_t n_dets,
    ZnnOutputTrack *out_tracks,
    int32_t max_out
);

/* Run one detector-skip step (K_D > 1): pure Kalman predict_only, zero descriptor compute. */
int32_t znn_tracker_predict_only(
    ZnnTracker *trk,
    ZnnOutputTrack *out_tracks,
    int32_t max_out
);

#ifdef __cplusplus
}
#endif

#endif /* ZERO_NN_MCU_H */
