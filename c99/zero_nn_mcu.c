/*
 * zero_nn_mcu.c — Zero-Neural-Network (0 KB weights) Edge Multi-Person Tracker
 *
 * 100% portable ANSI C99, zero malloc/free, zero external dependencies beyond
 * standard <math.h> and <string.h>. Designed for STM32N6 (Cortex-M55), ESP32-S3
 * (Xtensa LX7 @ 240 MHz), and Raspberry Pi 5 / ARM Cortex-A CPUs.
 */

#include "zero_nn_mcu.h"

#include <math.h>
#include <string.h>

#define ZNN_MIN(a, b) ((a) < (b) ? (a) : (b))
#define ZNN_MAX(a, b) ((a) > (b) ? (a) : (b))
#define ZNN_CLAMP(v, lo, hi) ((v) < (lo) ? (lo) : ((v) > (hi) ? (hi) : (v)))

/* ============================================================================
 * 1. Exact Pixel Sampling (BGR888, RGB888, RGB565) & Color Space Conversions
 * ========================================================================== */

static inline void _read_pixel_rgb(
    const uint8_t *frame_ptr,
    int32_t stride_bytes,
    ZnnPixelFormat pix_fmt,
    int32_t x,
    int32_t y,
    uint8_t *r,
    uint8_t *g,
    uint8_t *b
) {
    const uint8_t *row = frame_ptr + (size_t)y * (size_t)stride_bytes;
    if (pix_fmt == ZNN_PIX_BGR888) {
        const uint8_t *p = row + (size_t)x * 3u;
        *b = p[0];
        *g = p[1];
        *r = p[2];
    } else if (pix_fmt == ZNN_PIX_RGB888) {
        const uint8_t *p = row + (size_t)x * 3u;
        *r = p[0];
        *g = p[1];
        *b = p[2];
    } else {
        /* RGB565 little-endian (native OV2640 format on ESP32-S3-CAM) */
        const uint8_t *p = row + (size_t)x * 2u;
        uint16_t v = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
        uint8_t r5 = (uint8_t)((v >> 11) & 0x1Fu);
        uint8_t g6 = (uint8_t)((v >> 5) & 0x3Fu);
        uint8_t b5 = (uint8_t)(v & 0x1Fu);
        *r = (uint8_t)((r5 << 3) | (r5 >> 2));
        *g = (uint8_t)((g6 << 2) | (g6 >> 4));
        *b = (uint8_t)((b5 << 3) | (b5 >> 2));
    }
}

/* Exact OpenCV-compatible RGB [0..255] -> HSV (H in [0..179], S,V in [0..255]). */
static inline void _rgb_to_hsv_ocv(uint8_t r, uint8_t g, uint8_t b, uint8_t *out_h, uint8_t *out_s, uint8_t *out_v) {
    uint8_t vmax = ZNN_MAX(r, ZNN_MAX(g, b));
    uint8_t vmin = ZNN_MIN(r, ZNN_MIN(g, b));
    uint8_t diff = (uint8_t)(vmax - vmin);

    *out_v = vmax;
    if (vmax == 0 || diff == 0) {
        *out_s = 0;
        *out_h = 0;
        return;
    }

    int32_t s = ((int32_t)diff * 255 + (int32_t)(vmax >> 1)) / (int32_t)vmax;
    *out_s = (uint8_t)ZNN_CLAMP(s, 0, 255);

    float hf;
    float df = (float)diff;
    if (vmax == r) {
        hf = 60.0f * ((float)((int32_t)g - (int32_t)b) / df);
    } else if (vmax == g) {
        hf = 120.0f + 60.0f * ((float)((int32_t)b - (int32_t)r) / df);
    } else {
        hf = 240.0f + 60.0f * ((float)((int32_t)r - (int32_t)g) / df);
    }
    if (hf < 0.0f) {
        hf += 360.0f;
    }
    int32_t h_ocv = (int32_t)floorf(hf * 0.5f + 0.5f);
    if (h_ocv >= 180) {
        h_ocv -= 180;
    }
    *out_h = (uint8_t)ZNN_CLAMP(h_ocv, 0, 179);
}

static inline float _srgb_to_linear(float u) {
    return (u <= 0.04045f) ? (u / 12.92f) : powf((u + 0.055f) / 1.055f, 2.4f);
}

static inline float _lab_f(float t) {
    return (t > 0.00885645168f) ? cbrtf(t) : (7.787037037f * t + 0.1379310345f);
}

/* Exact OpenCV-compatible sRGB [0..255] -> CIE Lab (D65), scaled to OpenCV 8-bit units:
 * L_ocv in [0..255], a_ocv = a + 128, b_ocv = b + 128.
 */
static inline void _rgb_to_lab_ocv(uint8_t r, uint8_t g, uint8_t b, float *out_L, float *out_a, float *out_b) {
    float rl = _srgb_to_linear((float)r * (1.0f / 255.0f));
    float gl = _srgb_to_linear((float)g * (1.0f / 255.0f));
    float bl = _srgb_to_linear((float)b * (1.0f / 255.0f));

    /* D65 sRGB -> XYZ normalized by reference white (Xn=0.950456, Yn=1.0, Zn=1.088754) */
    float x = (0.412453f * rl + 0.357580f * gl + 0.180423f * bl) * (1.0f / 0.950456f);
    float y = (0.212671f * rl + 0.715160f * gl + 0.072169f * bl);
    float z = (0.019334f * rl + 0.119193f * gl + 0.950227f * bl) * (1.0f / 1.088754f);

    float fx = _lab_f(x);
    float fy = _lab_f(y);
    float fz = _lab_f(z);

    float L = (y > 0.00885645168f) ? (116.0f * fy - 16.0f) : (903.3f * y);
    float a = 500.0f * (fx - fy);
    float bb = 200.0f * (fy - fz);

    *out_L = ZNN_CLAMP(L * 2.55f, 0.0f, 255.0f);
    *out_a = ZNN_CLAMP(a + 128.0f, 0.0f, 255.0f);
    *out_b = ZNN_CLAMP(bb + 128.0f, 0.0f, 255.0f);
}

/* Resize core crop [cy1..cy2, cx1..cx2] into 12x34 RGB patch using box-area (downscale)
 * or bilinear (upscale) sampling directly from the raw image buffer.
 */
static void _resize_core_patch(
    const uint8_t *frame_ptr,
    int32_t stride_bytes,
    ZnnPixelFormat pix_fmt,
    int32_t cx1, int32_t cy1, int32_t cw, int32_t ch,
    uint8_t out_patch[ZNN_CORE_H * ZNN_CORE_W * 3]
) {
    const int downscale = (ch > ZNN_CORE_H) || (cw > ZNN_CORE_W);
    for (int32_t dy = 0; dy < ZNN_CORE_H; ++dy) {
        for (int32_t dx = 0; dx < ZNN_CORE_W; ++dx) {
            uint8_t *dst = &out_patch[(dy * ZNN_CORE_W + dx) * 3];
            if (downscale) {
                /* Box-area average matching cv2.INTER_AREA behavior */
                int32_t sy0 = cy1 + (dy * ch) / ZNN_CORE_H;
                int32_t sy1 = cy1 + ((dy + 1) * ch) / ZNN_CORE_H;
                int32_t sx0 = cx1 + (dx * cw) / ZNN_CORE_W;
                int32_t sx1 = cx1 + ((dx + 1) * cw) / ZNN_CORE_W;
                if (sy1 <= sy0) sy1 = sy0 + 1;
                if (sx1 <= sx0) sx1 = sx0 + 1;
                if (sy1 > cy1 + ch) sy1 = cy1 + ch;
                if (sx1 > cx1 + cw) sx1 = cx1 + cw;

                uint32_t sr = 0, sg = 0, sb = 0, cnt = 0;
                for (int32_t sy = sy0; sy < sy1; ++sy) {
                    for (int32_t sx = sx0; sx < sx1; ++sx) {
                        uint8_t r, g, b;
                        _read_pixel_rgb(frame_ptr, stride_bytes, pix_fmt, sx, sy, &r, &g, &b);
                        sr += r;
                        sg += g;
                        sb += b;
                        ++cnt;
                    }
                }
                dst[0] = (uint8_t)((sr + (cnt >> 1)) / cnt);
                dst[1] = (uint8_t)((sg + (cnt >> 1)) / cnt);
                dst[2] = (uint8_t)((sb + (cnt >> 1)) / cnt);
            } else {
                /* Bilinear interpolation matching cv2.INTER_LINEAR */
                float fy = ((float)dy + 0.5f) * ((float)ch / (float)ZNN_CORE_H) - 0.5f;
                float fx = ((float)dx + 0.5f) * ((float)cw / (float)ZNN_CORE_W) - 0.5f;
                fy = ZNN_CLAMP(fy, 0.0f, (float)(ch - 1));
                fx = ZNN_CLAMP(fx, 0.0f, (float)(cw - 1));
                int32_t y0 = (int32_t)floorf(fy);
                int32_t x0 = (int32_t)floorf(fx);
                int32_t y1 = ZNN_MIN(y0 + 1, ch - 1);
                int32_t x1 = ZNN_MIN(x0 + 1, cw - 1);
                float wy = fy - (float)y0;
                float wx = fx - (float)x0;

                uint8_t r00, g00, b00, r01, g01, b01, r10, g10, b10, r11, g11, b11;
                _read_pixel_rgb(frame_ptr, stride_bytes, pix_fmt, cx1 + x0, cy1 + y0, &r00, &g00, &b00);
                _read_pixel_rgb(frame_ptr, stride_bytes, pix_fmt, cx1 + x1, cy1 + y0, &r01, &g01, &b01);
                _read_pixel_rgb(frame_ptr, stride_bytes, pix_fmt, cx1 + x0, cy1 + y1, &r10, &g10, &b10);
                _read_pixel_rgb(frame_ptr, stride_bytes, pix_fmt, cx1 + x1, cy1 + y1, &r11, &g11, &b11);

                float w00 = (1.0f - wx) * (1.0f - wy);
                float w01 = wx * (1.0f - wy);
                float w10 = (1.0f - wx) * wy;
                float w11 = wx * wy;
                dst[0] = (uint8_t)ZNN_CLAMP(r00 * w00 + r01 * w01 + r10 * w10 + r11 * w11 + 0.5f, 0.0f, 255.0f);
                dst[1] = (uint8_t)ZNN_CLAMP(g00 * w00 + g01 * w01 + g10 * w10 + g11 * w11 + 0.5f, 0.0f, 255.0f);
                dst[2] = (uint8_t)ZNN_CLAMP(b00 * w00 + b01 * w01 + b10 * w10 + b11 * w11 + 0.5f, 0.0f, 255.0f);
            }
        }
    }
}

/* ============================================================================
 * 2. FastZoneColorLabExtractor (63-D, 0 KB Weights)
 * ========================================================================== */

void znn_extract_descriptor(
    const uint8_t *frame_ptr,
    int32_t img_w,
    int32_t img_h,
    int32_t stride_bytes,
    ZnnPixelFormat pix_fmt,
    float x1, float y1, float x2, float y2,
    uint8_t patch_rgb_scratch[ZNN_CORE_H * ZNN_CORE_W * 3],
    float out_feat[ZNN_FEAT_DIM]
) {
    if (stride_bytes <= 0) {
        stride_bytes = img_w * ((pix_fmt == ZNN_PIX_RGB565) ? 2 : 3);
    }

    x1 = ZNN_CLAMP(x1, 0.0f, (float)(img_w - 1));
    x2 = ZNN_CLAMP(x2, x1 + 1.0f, (float)img_w);
    y1 = ZNN_CLAMP(y1, 0.0f, (float)(img_h - 1));
    y2 = ZNN_CLAMP(y2, y1 + 1.0f, (float)img_h);
    float bw = x2 - x1;
    float bh = y2 - y1;

    int32_t cx1 = ZNN_CLAMP((int32_t)floorf(x1 + 0.24f * bw + 0.5f), 0, img_w - 1);
    int32_t cx2 = ZNN_CLAMP((int32_t)floorf(x2 - 0.24f * bw + 0.5f), cx1 + 1, img_w);
    int32_t cy1 = ZNN_CLAMP((int32_t)floorf(y1 + 0.16f * bh + 0.5f), 0, img_h - 1);
    int32_t cy2 = ZNN_CLAMP((int32_t)floorf(y1 + 0.84f * bh + 0.5f), cy1 + 1, img_h);

    _resize_core_patch(frame_ptr, stride_bytes, pix_fmt, cx1, cy1, cx2 - cx1, cy2 - cy1, patch_rgb_scratch);

    /* Exact 3 overlapping anatomical zones matching FastZoneColorLabExtractor */
    static const int32_t zone_r0[3] = {0, 13, 20};
    static const int32_t zone_r1[3] = {15, 24, 34};
    static const float zone_scale[3] = {0.74161985f, 0.44721360f, 0.50000000f}; /* sqrt(0.55, 0.20, 0.25) */

    float h_full[ZNN_HIST_DIM];
    float l_full[ZNN_LAB_DIM];

    for (int z = 0; z < 3; ++z) {
        float hist[ZNN_ZONE_BINS];
        memset(hist, 0, sizeof(hist));
        float sum_L = 0.0f, sum_a = 0.0f, sum_b = 0.0f;
        int32_t count = 0;

        for (int32_t r = zone_r0[z]; r < zone_r1[z]; ++r) {
            for (int32_t c = 0; c < ZNN_CORE_W; ++c) {
                const uint8_t *px = &patch_rgb_scratch[(r * ZNN_CORE_W + c) * 3];
                uint8_t h, s, v;
                _rgb_to_hsv_ocv(px[0], px[1], px[2], &h, &s, &v);
                if (s >= ZNN_SAT_THRESH && v >= ZNN_VAL_THRESH) {
                    int32_t hb = ((int32_t)h * ZNN_HUE_BINS) / 180;
                    if (hb >= ZNN_HUE_BINS) hb = ZNN_HUE_BINS - 1;
                    hist[hb] += 1.0f;
                } else {
                    int32_t vb = ((int32_t)v * ZNN_ACHROM_BINS) / 256;
                    if (vb >= ZNN_ACHROM_BINS) vb = ZNN_ACHROM_BINS - 1;
                    hist[ZNN_HUE_BINS + vb] += 1.0f;
                }

                float L, a, b;
                _rgb_to_lab_ocv(px[0], px[1], px[2], &L, &a, &b);
                sum_L += L;
                sum_a += a;
                sum_b += b;
                ++count;
            }
        }

        float inv_cnt = (count > 0) ? (1.0f / (float)count) : (1.0f / (float)ZNN_ZONE_BINS);
        for (int b_idx = 0; b_idx < ZNN_ZONE_BINS; ++b_idx) {
            float p = (count > 0) ? (hist[b_idx] * inv_cnt) : (1.0f / (float)ZNN_ZONE_BINS);
            h_full[z * ZNN_ZONE_BINS + b_idx] = sqrtf(p) * zone_scale[z];
        }

        float ml = (sum_L * inv_cnt) / 255.0f;
        float ma = ZNN_CLAMP(((sum_a * inv_cnt) - 128.0f) / 64.0f, -1.0f, 1.0f);
        float mb = ZNN_CLAMP(((sum_b * inv_cnt) - 128.0f) / 64.0f, -1.0f, 1.0f);
        float ln = sqrtf(ml * ml + ma * ma + mb * mb);
        if (ln > 1e-6f) {
            float inv_ln = 1.0f / ln;
            ml *= inv_ln;
            ma *= inv_ln;
            mb *= inv_ln;
        }
        l_full[z * 3 + 0] = ml * zone_scale[z];
        l_full[z * 3 + 1] = ma * zone_scale[z];
        l_full[z * 3 + 2] = mb * zone_scale[z];
    }

    float hn2 = 0.0f;
    for (int i = 0; i < ZNN_HIST_DIM; ++i) hn2 += h_full[i] * h_full[i];
    if (hn2 > 1e-16f) {
        float inv_hn = 1.0f / sqrtf(hn2);
        for (int i = 0; i < ZNN_HIST_DIM; ++i) h_full[i] *= inv_hn;
    }

    float ln2 = 0.0f;
    for (int i = 0; i < ZNN_LAB_DIM; ++i) ln2 += l_full[i] * l_full[i];
    if (ln2 > 1e-16f) {
        float inv_ln = 1.0f / sqrtf(ln2);
        for (int i = 0; i < ZNN_LAB_DIM; ++i) l_full[i] *= inv_ln;
    }

    const float hw_scale = 0.91651514f; /* sqrt(0.84) */
    const float lw_scale = 0.40000000f; /* sqrt(0.16) */
    float vn2 = 0.0f;
    for (int i = 0; i < ZNN_HIST_DIM; ++i) {
        out_feat[i] = h_full[i] * hw_scale;
        vn2 += out_feat[i] * out_feat[i];
    }
    for (int i = 0; i < ZNN_LAB_DIM; ++i) {
        out_feat[ZNN_HIST_DIM + i] = l_full[i] * lw_scale;
        vn2 += out_feat[ZNN_HIST_DIM + i] * out_feat[ZNN_HIST_DIM + i];
    }
    if (vn2 > 1e-16f) {
        float inv_vn = 1.0f / sqrtf(vn2);
        for (int i = 0; i < ZNN_FEAT_DIM; ++i) out_feat[i] *= inv_vn;
    }
}

/* ============================================================================
 * 3. BoxGeometry, Similarity, and Overlap Mask
 * ========================================================================== */

void znn_compute_box_geom(float x1, float y1, float x2, float y2, int32_t img_w, int32_t img_h, ZnnBoxGeom *out) {
    float fw = (float)ZNN_MAX(1, img_w);
    float fh = (float)ZNN_MAX(1, img_h);
    float bw = ZNN_MAX(1.0f, x2 - x1);
    float bh = ZNN_MAX(1.0f, y2 - y1);
    out->height = bh / fh;
    out->width = bw / fw;
    out->aspect = bw / bh;
    out->y2 = y2 / fh;
    out->cx = 0.5f * (x1 + x2) / fw;
    const float margin_x = ZNN_MAX(4.0f, 0.01f * fw);
    const float margin_y = ZNN_MAX(4.0f, 0.01f * fh);
    out->border_clear = (x1 >= margin_x && y1 >= margin_y && x2 <= (fw - margin_x) && y2 <= (fh - margin_y)) ? 1u : 0u;
}

int znn_geometry_similarity(const ZnnBoxGeom *a, const ZnnBoxGeom *b, float *out_sim) {
    if (!a || !b || !a->border_clear || !b->border_clear) {
        *out_sim = 0.0f;
        return 0;
    }
    float h_ratio = ZNN_MIN(a->height, b->height) / ZNN_MAX(1e-6f, ZNN_MAX(a->height, b->height));
    float ar_ratio = ZNN_MIN(a->aspect, b->aspect) / ZNN_MAX(1e-6f, ZNN_MAX(a->aspect, b->aspect));
    float mean_h = 0.5f * (a->height + b->height);
    float dy2 = fabsf(a->y2 - b->y2) / ZNN_MAX(0.05f, mean_h);
    float y2_sim = expf(-1.2f * dy2);
    *out_sim = ZNN_CLAMP(0.50f * h_ratio + 0.20f * ar_ratio + 0.30f * y2_sim, 0.0f, 1.0f);
    return 1;
}

float znn_fused_similarity(
    const float feat_a[ZNN_FEAT_DIM],
    const float feat_b[ZNN_FEAT_DIM],
    const ZnnBoxGeom *geom_a,
    const ZnnBoxGeom *geom_b,
    float geom_weight
) {
    float dot = 0.0f;
    for (int i = 0; i < ZNN_FEAT_DIM; ++i) {
        dot += feat_a[i] * feat_b[i];
    }
    float sim = ZNN_CLAMP(dot, 0.0f, 1.0f);
    float gsim = 0.0f;
    if (geom_a && geom_b && znn_geometry_similarity(geom_a, geom_b, &gsim)) {
        sim = (1.0f - geom_weight) * sim + geom_weight * gsim;
    }
    return sim;
}

void znn_compute_overlapped_mask(const ZnnDet *dets, int32_t n_dets, float max_overlap, uint8_t *out_mask) {
    memset(out_mask, 0, (size_t)n_dets);
    for (int32_t i = 0; i < n_dets; ++i) {
        float ai = ZNN_MAX(0.0f, dets[i].x2 - dets[i].x1) * ZNN_MAX(0.0f, dets[i].y2 - dets[i].y1);
        for (int32_t j = i + 1; j < n_dets; ++j) {
            float aj = ZNN_MAX(0.0f, dets[j].x2 - dets[j].x1) * ZNN_MAX(0.0f, dets[j].y2 - dets[j].y1);
            float iw = ZNN_MAX(0.0f, ZNN_MIN(dets[i].x2, dets[j].x2) - ZNN_MAX(dets[i].x1, dets[j].x1));
            float ih = ZNN_MAX(0.0f, ZNN_MIN(dets[i].y2, dets[j].y2) - ZNN_MAX(dets[i].y1, dets[j].y1));
            float smaller = ZNN_MIN(ai, aj);
            if (smaller > 1e-6f && (iw * ih) / smaller > max_overlap) {
                out_mask[i] = 1u;
                out_mask[j] = 1u;
            }
        }
    }
}

/* ============================================================================
 * 4. Compact 8-State XYWH Kalman Filter (BoT-SORT Parameterization, Zero Malloc)
 * ========================================================================== */

static void _kf_init(ZnnTrack *tr, float x1, float y1, float x2, float y2) {
    float w = ZNN_MAX(1.0f, x2 - x1);
    float h = ZNN_MAX(1.0f, y2 - y1);
    tr->kf_mean[0] = x1 + 0.5f * w;
    tr->kf_mean[1] = y1 + 0.5f * h;
    tr->kf_mean[2] = w;
    tr->kf_mean[3] = h;
    tr->kf_mean[4] = 0.0f;
    tr->kf_mean[5] = 0.0f;
    tr->kf_mean[6] = 0.0f;
    tr->kf_mean[7] = 0.0f;

    memset(tr->kf_cov, 0, sizeof(tr->kf_cov));
    const float std_pos = 1.0f / 20.0f;
    const float std_vel = 1.0f / 160.0f;
    float s[8] = {
        2.0f * std_pos * w, 2.0f * std_pos * h,
        2.0f * std_pos * w, 2.0f * std_pos * h,
        10.0f * std_vel * w, 10.0f * std_vel * h,
        10.0f * std_vel * w, 10.0f * std_vel * h
    };
    for (int i = 0; i < 8; ++i) {
        tr->kf_cov[i * 8 + i] = s[i] * s[i];
    }
}

static void _kf_predict(ZnnTrack *tr) {
    /* x = F * x (constant velocity, dt = 1) */
    for (int i = 0; i < 4; ++i) {
        tr->kf_mean[i] += tr->kf_mean[i + 4];
    }
    if (tr->kf_mean[2] < 1.0f) tr->kf_mean[2] = 1.0f;
    if (tr->kf_mean[3] < 1.0f) tr->kf_mean[3] = 1.0f;

    /* P = F * P * F^T + Q */
    float tmp[64];
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) {
            float v = tr->kf_cov[r * 8 + c];
            if (r < 4) v += tr->kf_cov[(r + 4) * 8 + c];
            tmp[r * 8 + c] = v;
        }
    }
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) {
            float v = tmp[r * 8 + c];
            if (c < 4) v += tmp[r * 8 + (c + 4)];
            tr->kf_cov[r * 8 + c] = v;
        }
    }

    const float std_pos = 1.0f / 20.0f;
    const float std_vel = 1.0f / 160.0f;
    float w = tr->kf_mean[2], h = tr->kf_mean[3];
    float q[8] = {
        std_pos * w, std_pos * h, std_pos * w, std_pos * h,
        std_vel * w, std_vel * h, std_vel * w, std_vel * h
    };
    for (int i = 0; i < 8; ++i) {
        tr->kf_cov[i * 8 + i] += q[i] * q[i];
    }
}

/* Invert symmetric positive-definite 4x4 matrix via Gauss-Jordan elimination. */
static int _invert_4x4(const float A[16], float invA[16]) {
    float aug[4][8];
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            aug[r][c] = A[r * 4 + c];
            aug[r][c + 4] = (r == c) ? 1.0f : 0.0f;
        }
    }
    for (int col = 0; col < 4; ++col) {
        int piv = col;
        float best = fabsf(aug[col][col]);
        for (int r = col + 1; r < 4; ++r) {
            if (fabsf(aug[r][col]) > best) {
                best = fabsf(aug[r][col]);
                piv = r;
            }
        }
        if (best < 1e-9f) return 0;
        if (piv != col) {
            for (int c = 0; c < 8; ++c) {
                float t = aug[col][c];
                aug[col][c] = aug[piv][c];
                aug[piv][c] = t;
            }
        }
        float inv_p = 1.0f / aug[col][col];
        for (int c = 0; c < 8; ++c) aug[col][c] *= inv_p;
        for (int r = 0; r < 4; ++r) {
            if (r == col) continue;
            float f = aug[r][col];
            for (int c = 0; c < 8; ++c) aug[r][c] -= f * aug[col][c];
        }
    }
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) invA[r * 4 + c] = aug[r][c + 4];
    }
    return 1;
}

static void _kf_update(ZnnTrack *tr, float x1, float y1, float x2, float y2) {
    float w = ZNN_MAX(1.0f, x2 - x1);
    float h = ZNN_MAX(1.0f, y2 - y1);
    float z[4] = {x1 + 0.5f * w, y1 + 0.5f * h, w, h};
    const float std_pos = 1.0f / 20.0f;
    float r_diag[4] = {
        (std_pos * tr->kf_mean[2]) * (std_pos * tr->kf_mean[2]),
        (std_pos * tr->kf_mean[3]) * (std_pos * tr->kf_mean[3]),
        (std_pos * tr->kf_mean[2]) * (std_pos * tr->kf_mean[2]),
        (std_pos * tr->kf_mean[3]) * (std_pos * tr->kf_mean[3])
    };

    /* S = P[:4,:4] + R */
    float S[16], Sinv[16];
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            S[r * 4 + c] = tr->kf_cov[r * 8 + c] + ((r == c) ? r_diag[r] : 0.0f);
        }
    }
    if (!_invert_4x4(S, Sinv)) return;

    /* K = P[:, :4] * S^-1  (8x4) */
    float K[32];
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 4; ++c) {
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k) sum += tr->kf_cov[r * 8 + k] * Sinv[k * 4 + c];
            K[r * 4 + c] = sum;
        }
    }

    float y_innov[4] = {z[0] - tr->kf_mean[0], z[1] - tr->kf_mean[1], z[2] - tr->kf_mean[2], z[3] - tr->kf_mean[3]};
    for (int r = 0; r < 8; ++r) {
        for (int k = 0; k < 4; ++k) tr->kf_mean[r] += K[r * 4 + k] * y_innov[k];
    }

    /* P = P - K * P[:4, :] */
    float newP[64];
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) {
            float sub = 0.0f;
            for (int k = 0; k < 4; ++k) sub += K[r * 4 + k] * tr->kf_cov[k * 8 + c];
            newP[r * 8 + c] = tr->kf_cov[r * 8 + c] - sub;
        }
    }
    memcpy(tr->kf_cov, newP, sizeof(newP));
}

static inline void _track_xyxy(const ZnnTrack *tr, float *x1, float *y1, float *x2, float *y2) {
    float hw = 0.5f * ZNN_MAX(1.0f, tr->kf_mean[2]);
    float hh = 0.5f * ZNN_MAX(1.0f, tr->kf_mean[3]);
    *x1 = tr->kf_mean[0] - hw;
    *y1 = tr->kf_mean[1] - hh;
    *x2 = tr->kf_mean[0] + hw;
    *y2 = tr->kf_mean[1] + hh;
}

static inline float _iou_xyxy(float ax1, float ay1, float ax2, float ay2, float bx1, float by1, float bx2, float by2) {
    float iw = ZNN_MAX(0.0f, ZNN_MIN(ax2, bx2) - ZNN_MAX(ax1, bx1));
    float ih = ZNN_MAX(0.0f, ZNN_MIN(ay2, by2) - ZNN_MAX(ay1, by1));
    float inter = iw * ih;
    float ua = ZNN_MAX(0.0f, ax2 - ax1) * ZNN_MAX(0.0f, ay2 - ay1) +
               ZNN_MAX(0.0f, bx2 - bx1) * ZNN_MAX(0.0f, by2 - by1) - inter;
    return (ua > 1e-6f) ? (inter / ua) : 0.0f;
}

/* ============================================================================
 * 5. Exact Hungarian Optimal Assignment (Zero Malloc, Static Bounds)
 * ========================================================================== */

static void _hungarian_solve(
    const float cost[ZNN_MAX_TRACKS][ZNN_MAX_DETS],
    int32_t n_rows,
    int32_t n_cols,
    float thresh,
    int32_t row_to_col[ZNN_MAX_TRACKS]
) {
    for (int32_t i = 0; i < n_rows; ++i) row_to_col[i] = -1;
    if (n_rows <= 0 || n_cols <= 0) return;

    /* Exact match to lap.lapjv(cost, extend_cost=True, cost_limit=thresh):
     * Build virtual (n_rows + n_cols) square matrix:
     *   [0..n_rows-1, 0..n_cols-1]         = cost[r][c]
     *   [0..n_rows-1, n_cols..dim-1]       = thresh * 0.5f  (leave row unmatched)
     *   [n_rows..dim-1, 0..n_cols-1]       = thresh * 0.5f  (leave col unmatched)
     *   [n_rows..dim-1, n_cols..dim-1]     = 0.0f
     * Total unmatched penalty for a rejected pair = thresh, guaranteeing exact
     * equivalence to linear_assignment(..., thresh) with zero dynamic memory. */
    const int32_t dim = n_rows + n_cols;
    const float half_thresh = 0.5f * thresh;
    enum { ZNN_H_DIM = (ZNN_MAX_TRACKS + ZNN_MAX_DETS) };
    float u[ZNN_H_DIM + 1];
    float v[ZNN_H_DIM + 1];
    int32_t p[ZNN_H_DIM + 1];
    int32_t way[ZNN_H_DIM + 1];
    float minv[ZNN_H_DIM + 1];
    uint8_t used[ZNN_H_DIM + 1];

    memset(u, 0, sizeof(u));
    memset(v, 0, sizeof(v));
    memset(p, 0, sizeof(p));
    memset(way, 0, sizeof(way));

    for (int32_t i = 1; i <= dim; ++i) {
        p[0] = i;
        int32_t j0 = 0;
        for (int32_t j = 0; j <= dim; ++j) {
            minv[j] = 1e9f;
            used[j] = 0u;
        }
        do {
            used[j0] = 1u;
            int32_t i0 = p[j0];
            float delta = 1e9f;
            int32_t j1 = 0;
            for (int32_t j = 1; j <= dim; ++j) {
                if (used[j]) continue;
                float cij;
                if (i0 <= n_rows && j <= n_cols) {
                    cij = cost[i0 - 1][j - 1];
                } else if (i0 <= n_rows || j <= n_cols) {
                    cij = half_thresh;
                } else {
                    cij = 0.0f;
                }
                float cur = cij - u[i0] - v[j];
                if (cur < minv[j]) {
                    minv[j] = cur;
                    way[j] = j0;
                }
                if (minv[j] < delta) {
                    delta = minv[j];
                    j1 = j;
                }
            }
            for (int32_t j = 0; j <= dim; ++j) {
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (p[j0] != 0);

        do {
            int32_t j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0 != 0);
    }

    for (int32_t j = 1; j <= n_cols; ++j) {
        int32_t r = p[j] - 1;
        if (r >= 0 && r < n_rows && cost[r][j - 1] <= thresh) {
            row_to_col[r] = j - 1;
        }
    }
}

/* ============================================================================
 * 6. Complete Frozen `zero_nn_reid` Tracker State Machine
 * ========================================================================== */

void znn_default_config(ZnnConfig *cfg, float fps) {
    cfg->track_high_thresh = 0.35f;
    cfg->track_low_thresh = 0.10f;
    cfg->new_track_thresh = 0.50f;
    cfg->match_thresh = 0.80f;
    cfg->second_match_thresh = 0.50f;
    cfg->proximity_thresh = 0.50f;
    cfg->appearance_thresh = 0.72f;
    cfg->ema_alpha = 0.90f;
    cfg->overlap_freeze_thresh = 0.35f;
    cfg->geom_weight = 0.18f;
    cfg->lost_min_sim = 0.78f;
    cfg->lost_min_margin = 0.05f;
    cfg->lost_max_center_h = 0.90f;
    /* Exact parity with Python common_config(fps): track_buffer = max(1, floor(0.75 * fps)) */
    int32_t mtl = (int32_t)floorf(0.75f * fps);
    cfg->max_time_lost = (mtl < 1) ? 1 : mtl;
}

void znn_tracker_init(ZnnTracker *trk, int32_t img_w, int32_t img_h, const ZnnConfig *cfg) {
    memset(trk, 0, sizeof(*trk));
    trk->cfg = *cfg;
    trk->img_w = img_w;
    trk->img_h = img_h;
    trk->next_track_id = 1;
}

size_t znn_tracker_static_ram_bytes(void) {
    return sizeof(ZnnTracker);
}

static void _update_track_ema_and_geom(
    ZnnTracker *trk,
    ZnnTrack *tr,
    const float feat[ZNN_FEAT_DIM],
    const ZnnBoxGeom *geom,
    uint8_t is_overlapped
) {
    if (!tr->has_feat) {
        memcpy(tr->smooth_feat, feat, sizeof(tr->smooth_feat));
        tr->has_feat = 1u;
    } else if (is_overlapped) {
        /* Overlap-Frozen Clean EMA & Geometry (exact parity with zero_nn_gated.py L394-397):
         * freeze BOTH smooth_feat AND box geometry whenever a matched box overlaps > 0.35. */
        trk->total_ema_frozen++;
        return;
    } else {
        float a = trk->cfg.ema_alpha;
        float b = 1.0f - a;
        float n2 = 0.0f;
        for (int i = 0; i < ZNN_FEAT_DIM; ++i) {
            tr->smooth_feat[i] = a * tr->smooth_feat[i] + b * feat[i];
            n2 += tr->smooth_feat[i] * tr->smooth_feat[i];
        }
        if (n2 > 1e-16f) {
            float inv = 1.0f / sqrtf(n2);
            for (int i = 0; i < ZNN_FEAT_DIM; ++i) tr->smooth_feat[i] *= inv;
        }
    }

    if (geom && geom->border_clear) {
        if (!tr->has_geom) {
            tr->geom = *geom;
            tr->has_geom = 1u;
        } else {
            const float keep = 0.85f;
            tr->geom.height = keep * tr->geom.height + (1.0f - keep) * geom->height;
            tr->geom.width  = keep * tr->geom.width  + (1.0f - keep) * geom->width;
            tr->geom.aspect = keep * tr->geom.aspect + (1.0f - keep) * geom->aspect;
            tr->geom.y2     = keep * tr->geom.y2     + (1.0f - keep) * geom->y2;
            tr->geom.cx     = geom->cx;
            tr->geom.border_clear = 1u;
        }
    }
}

static int32_t _emit_active_tracks(const ZnnTracker *trk, ZnnOutputTrack *out_tracks, int32_t max_out) {
    int32_t n_out = 0;
    for (int32_t i = 0; i < ZNN_MAX_TRACKS && n_out < max_out; ++i) {
        const ZnnTrack *tr = &trk->tracks[i];
        if (tr->state == ZNN_STATE_TRACKED && tr->is_activated && tr->frame_id == trk->frame_id) {
            float x1, y1, x2, y2;
            _track_xyxy(tr, &x1, &y1, &x2, &y2);
            x1 = ZNN_CLAMP(x1, 0.0f, (float)trk->img_w);
            y1 = ZNN_CLAMP(y1, 0.0f, (float)trk->img_h);
            x2 = ZNN_CLAMP(x2, 0.0f, (float)trk->img_w);
            y2 = ZNN_CLAMP(y2, 0.0f, (float)trk->img_h);
            if ((x2 - x1) >= 2.0f && (y2 - y1) >= 2.0f) {
                out_tracks[n_out].track_id = tr->track_id;
                out_tracks[n_out].x1 = x1;
                out_tracks[n_out].y1 = y1;
                out_tracks[n_out].x2 = x2;
                out_tracks[n_out].y2 = y2;
                out_tracks[n_out].score = tr->score;
                ++n_out;
            }
        }
    }
    return n_out;
}

int32_t znn_tracker_predict_only(ZnnTracker *trk, ZnnOutputTrack *out_tracks, int32_t max_out) {
    trk->frame_id++;
    for (int32_t i = 0; i < ZNN_MAX_TRACKS; ++i) {
        ZnnTrack *tr = &trk->tracks[i];
        if (tr->state == ZNN_STATE_TRACKED || tr->state == ZNN_STATE_LOST) {
            if (tr->state != ZNN_STATE_TRACKED) {
                /* Exact BOTrack.multi_predict parity: zero size velocities for Lost tracks */
                tr->kf_mean[6] = 0.0f;
                tr->kf_mean[7] = 0.0f;
            }
            _kf_predict(tr);
            if (tr->state == ZNN_STATE_TRACKED && tr->is_activated) {
                tr->frame_id = trk->frame_id;
            }
        }
    }
    return _emit_active_tracks(trk, out_tracks, max_out);
}

int32_t znn_tracker_update(
    ZnnTracker *trk,
    const uint8_t *frame_ptr,
    int32_t stride_bytes,
    ZnnPixelFormat pix_fmt,
    const ZnnDet *dets,
    int32_t n_dets,
    ZnnOutputTrack *out_tracks,
    int32_t max_out
) {
    trk->frame_id++;

    /* Split detections into Stage-1 high (>= 0.35) and Stage-2 low ([0.10, 0.35)).
     * If a dense frame exceeds ZNN_MAX_DETS, keep the highest-confidence boxes first
     * so high-confidence pedestrians are never silently dropped. */
    ZnnDet high_dets[ZNN_MAX_DETS];
    ZnnDet low_dets[ZNN_MAX_DETS];
    int32_t n_high = 0, n_low = 0;
    for (int32_t i = 0; i < n_dets; ++i) {
        if (dets[i].score >= trk->cfg.track_high_thresh) {
            if (n_high < ZNN_MAX_DETS) {
                high_dets[n_high++] = dets[i];
            } else {
                int32_t min_k = 0;
                for (int32_t k = 1; k < ZNN_MAX_DETS; ++k) {
                    if (high_dets[k].score < high_dets[min_k].score) min_k = k;
                }
                if (dets[i].score > high_dets[min_k].score) high_dets[min_k] = dets[i];
            }
        } else if (dets[i].score >= trk->cfg.track_low_thresh) {
            if (n_low < ZNN_MAX_DETS) {
                low_dets[n_low++] = dets[i];
            } else {
                int32_t min_k = 0;
                for (int32_t k = 1; k < ZNN_MAX_DETS; ++k) {
                    if (low_dets[k].score < low_dets[min_k].score) min_k = k;
                }
                if (dets[i].score > low_dets[min_k].score) low_dets[min_k] = dets[i];
            }
        }
    }

    /* Extract 63-D FastZoneColorLab + BoxGeometry + overlap mask for high-conf detections */
    for (int32_t j = 0; j < n_high; ++j) {
        znn_extract_descriptor(
            frame_ptr, trk->img_w, trk->img_h, stride_bytes, pix_fmt,
            high_dets[j].x1, high_dets[j].y1, high_dets[j].x2, high_dets[j].y2,
            trk->patch_rgb, trk->det_feats[j]
        );
        znn_compute_box_geom(
            high_dets[j].x1, high_dets[j].y1, high_dets[j].x2, high_dets[j].y2,
            trk->img_w, trk->img_h, &trk->det_geoms[j]
        );
        trk->total_boxes_extracted++;
    }
    znn_compute_overlapped_mask(high_dets, n_high, trk->cfg.overlap_freeze_thresh, trk->det_overlapped);

    /* Split active tracks into confirmed (is_activated == 1) and unconfirmed (is_activated == 0),
     * matching BYTETracker._split_tracked(). Predict confirmed + lost (zeroing vw/vh for Lost). */
    int32_t pool_idx[ZNN_MAX_TRACKS];
    int32_t unconf_idx[ZNN_MAX_TRACKS];
    int32_t n_pool = 0;
    int32_t n_unconf = 0;
    for (int32_t i = 0; i < ZNN_MAX_TRACKS; ++i) {
        ZnnTrack *tr = &trk->tracks[i];
        if (tr->state == ZNN_STATE_TRACKED) {
            if (tr->is_activated) {
                _kf_predict(tr);
                pool_idx[n_pool++] = i;
            } else {
                unconf_idx[n_unconf++] = i;
            }
        } else if (tr->state == ZNN_STATE_LOST) {
            tr->kf_mean[6] = 0.0f;
            tr->kf_mean[7] = 0.0f;
            _kf_predict(tr);
            pool_idx[n_pool++] = i;
        }
    }

    /* Stage-1 Cost Matrix: Confidence-Gated BoT-SORT Fusion + Wider-Gate Lost-Track Re-ID */
    uint8_t det_on_active[ZNN_MAX_DETS];
    memset(det_on_active, 0, sizeof(det_on_active));

    for (int32_t r = 0; r < n_pool; ++r) {
        const ZnnTrack *tr = &trk->tracks[pool_idx[r]];
        float tx1, ty1, tx2, ty2;
        _track_xyxy(tr, &tx1, &ty1, &tx2, &ty2);
        for (int32_t c = 0; c < n_high; ++c) {
            float iou = _iou_xyxy(tx1, ty1, tx2, ty2, high_dets[c].x1, high_dets[c].y1, high_dets[c].x2, high_dets[c].y2);
            trk->iou_mat[r][c] = iou;
            if (tr->state == ZNN_STATE_TRACKED && iou >= 0.50f) {
                det_on_active[c] = 1u;
            }
            /* Base BoT-SORT fuse_score motion cost: 1 - iou * score */
            float cost = 1.0f - iou * high_dets[c].score;
            /* Confidence-gated Stage-1 Re-ID rescue (blocks noisy score < new_track_thresh!) */
            if (tr->has_feat && high_dets[c].score >= trk->cfg.new_track_thresh && iou >= trk->cfg.proximity_thresh) {
                float dot = 0.0f;
                for (int k = 0; k < ZNN_FEAT_DIM; ++k) dot += tr->smooth_feat[k] * trk->det_feats[c][k];
                float emb_dist = 0.5f * ZNN_CLAMP(1.0f - dot, 0.0f, 2.0f);
                if (emb_dist <= (1.0f - trk->cfg.appearance_thresh)) {
                    cost = ZNN_MIN(cost, emb_dist);
                }
            }
            trk->cost_mat[r][c] = cost;
        }
    }

    /* Confidence-gated, non-overlapping Wider-Gate Lost-Track Zero-NN Re-ID */
    for (int32_t r = 0; r < n_pool; ++r) {
        const ZnnTrack *tr = &trk->tracks[pool_idx[r]];
        if (tr->state != ZNN_STATE_LOST || !tr->has_feat) continue;
        float tx1, ty1, tx2, ty2;
        _track_xyxy(tr, &tx1, &ty1, &tx2, &ty2);
        float tr_h = ZNN_MAX(1.0f, ty2 - ty1);
        float tr_cx = 0.5f * (tx1 + tx2);
        float tr_cy = 0.5f * (ty1 + ty2);

        for (int32_t c = 0; c < n_high; ++c) {
            if (high_dets[c].score < trk->cfg.new_track_thresh || det_on_active[c]) continue;
            float iou = trk->iou_mat[r][c];
            if (iou >= trk->cfg.proximity_thresh) continue;

            float dh = ZNN_MAX(1.0f, high_dets[c].y2 - high_dets[c].y1);
            float dcx = 0.5f * (high_dets[c].x1 + high_dets[c].x2);
            float dcy = 0.5f * (high_dets[c].y1 + high_dets[c].y2);
            float max_h = ZNN_MAX(tr_h, dh);
            float h_ratio = dh / tr_h;
            int plausible = (iou >= 0.08f) || (
                fabsf(dcx - tr_cx) <= trk->cfg.lost_max_center_h * max_h &&
                fabsf(dcy - tr_cy) <= 0.55f * max_h &&
                h_ratio >= 0.65f && h_ratio <= 1.50f
            );
            if (!plausible) continue;

            float sim = znn_fused_similarity(
                tr->smooth_feat, trk->det_feats[c],
                tr->has_geom ? &tr->geom : NULL, &trk->det_geoms[c],
                trk->cfg.geom_weight
            );
            if (sim < trk->cfg.lost_min_sim) continue;

            float other_best = -1.0f;
            for (int32_t k = 0; k < n_pool; ++k) {
                if (k == r) continue;
                const ZnnTrack *tk = &trk->tracks[pool_idx[k]];
                if (!tk->has_feat) continue;
                if (trk->iou_mat[k][c] <= 0.05f && tk->state != ZNN_STATE_LOST) continue;
                float sk = znn_fused_similarity(
                    tk->smooth_feat, trk->det_feats[c],
                    tk->has_geom ? &tk->geom : NULL, &trk->det_geoms[c],
                    trk->cfg.geom_weight
                );
                if (sk > other_best) other_best = sk;
            }
            if (other_best < 0.0f || (sim - other_best) >= trk->cfg.lost_min_margin) {
                float app_cost = (1.0f - sim) * 1.5f;
                if (iou >= 0.15f) {
                    trk->cost_mat[r][c] = ZNN_MIN(trk->cost_mat[r][c], 0.45f * trk->cost_mat[r][c] + 0.55f * app_cost);
                } else {
                    float cap = ZNN_MIN(trk->cfg.match_thresh - 0.05f, 0.35f + app_cost);
                    trk->cost_mat[r][c] = ZNN_MIN(trk->cost_mat[r][c], cap);
                }
                trk->total_lost_reid_candidates++;
            }
        }
    }

    int32_t r2c[ZNN_MAX_TRACKS];
    _hungarian_solve(trk->cost_mat, n_pool, n_high, trk->cfg.match_thresh, r2c);

    uint8_t high_matched[ZNN_MAX_DETS];
    uint8_t pool_matched[ZNN_MAX_TRACKS];
    memset(high_matched, 0, sizeof(high_matched));
    memset(pool_matched, 0, sizeof(pool_matched));

    for (int32_t r = 0; r < n_pool; ++r) {
        int32_t c = r2c[r];
        if (c >= 0) {
            ZnnTrack *tr = &trk->tracks[pool_idx[r]];
            _kf_update(tr, high_dets[c].x1, high_dets[c].y1, high_dets[c].x2, high_dets[c].y2);
            _update_track_ema_and_geom(trk, tr, trk->det_feats[c], &trk->det_geoms[c], trk->det_overlapped[c]);
            tr->state = ZNN_STATE_TRACKED;
            tr->is_activated = 1u;
            tr->frame_id = trk->frame_id;
            tr->score = high_dets[c].score;
            high_matched[c] = 1u;
            pool_matched[r] = 1u;
        }
    }

    /* Stage-2 True IoU-Only Low-Confidence Recovery (ByteTrack fix) */
    int32_t u_active[ZNN_MAX_TRACKS];
    int32_t n_u_active = 0;
    for (int32_t r = 0; r < n_pool; ++r) {
        if (!pool_matched[r] && trk->tracks[pool_idx[r]].state == ZNN_STATE_TRACKED) {
            u_active[n_u_active++] = pool_idx[r];
        }
    }
    if (n_u_active > 0 && n_low > 0) {
        for (int32_t r = 0; r < n_u_active; ++r) {
            float tx1, ty1, tx2, ty2;
            _track_xyxy(&trk->tracks[u_active[r]], &tx1, &ty1, &tx2, &ty2);
            for (int32_t c = 0; c < n_low; ++c) {
                trk->cost_mat[r][c] = 1.0f - _iou_xyxy(tx1, ty1, tx2, ty2, low_dets[c].x1, low_dets[c].y1, low_dets[c].x2, low_dets[c].y2);
            }
        }
        int32_t r2c2[ZNN_MAX_TRACKS];
        _hungarian_solve(trk->cost_mat, n_u_active, n_low, trk->cfg.second_match_thresh, r2c2);
        for (int32_t r = 0; r < n_u_active; ++r) {
            ZnnTrack *tr = &trk->tracks[u_active[r]];
            int32_t c = r2c2[r];
            if (c >= 0) {
                _kf_update(tr, low_dets[c].x1, low_dets[c].y1, low_dets[c].x2, low_dets[c].y2);
                tr->state = ZNN_STATE_TRACKED;
                tr->is_activated = 1u;
                tr->frame_id = trk->frame_id;
                tr->score = low_dets[c].score;
            } else {
                tr->state = ZNN_STATE_LOST;
            }
        }
    } else {
        for (int32_t r = 0; r < n_u_active; ++r) {
            trk->tracks[u_active[r]].state = ZNN_STATE_LOST;
        }
    }

    /* Stage-3 Unconfirmed Track Confirmation (exact BYTETracker._unconfirmed_association parity):
     * Match newborn unconfirmed tracks against leftover unmatched high-conf detections (thresh=0.70). */
    if (n_unconf > 0) {
        int32_t rem_high[ZNN_MAX_DETS];
        int32_t n_rem = 0;
        for (int32_t c = 0; c < n_high; ++c) {
            if (!high_matched[c]) rem_high[n_rem++] = c;
        }
        if (n_rem > 0) {
            for (int32_t r = 0; r < n_unconf; ++r) {
                const ZnnTrack *tr = &trk->tracks[unconf_idx[r]];
                float tx1, ty1, tx2, ty2;
                _track_xyxy(tr, &tx1, &ty1, &tx2, &ty2);
                for (int32_t k = 0; k < n_rem; ++k) {
                    int32_t c = rem_high[k];
                    float iou = _iou_xyxy(tx1, ty1, tx2, ty2, high_dets[c].x1, high_dets[c].y1, high_dets[c].x2, high_dets[c].y2);
                    float cost = 1.0f - iou * high_dets[c].score;
                    if (tr->has_feat && high_dets[c].score >= trk->cfg.new_track_thresh && iou >= trk->cfg.proximity_thresh) {
                        float dot = 0.0f;
                        for (int d = 0; d < ZNN_FEAT_DIM; ++d) dot += tr->smooth_feat[d] * trk->det_feats[c][d];
                        float emb_dist = 0.5f * ZNN_CLAMP(1.0f - dot, 0.0f, 2.0f);
                        if (emb_dist <= (1.0f - trk->cfg.appearance_thresh)) {
                            cost = ZNN_MIN(cost, emb_dist);
                        }
                    }
                    trk->cost_mat[r][k] = cost;
                }
            }
            int32_t r2c3[ZNN_MAX_TRACKS];
            _hungarian_solve(trk->cost_mat, n_unconf, n_rem, 0.70f, r2c3);
            for (int32_t r = 0; r < n_unconf; ++r) {
                ZnnTrack *tr = &trk->tracks[unconf_idx[r]];
                int32_t k = r2c3[r];
                if (k >= 0) {
                    int32_t c = rem_high[k];
                    _kf_update(tr, high_dets[c].x1, high_dets[c].y1, high_dets[c].x2, high_dets[c].y2);
                    _update_track_ema_and_geom(trk, tr, trk->det_feats[c], &trk->det_geoms[c], trk->det_overlapped[c]);
                    tr->state = ZNN_STATE_TRACKED;
                    tr->is_activated = 1u;
                    tr->frame_id = trk->frame_id;
                    tr->score = high_dets[c].score;
                    high_matched[c] = 1u;
                } else {
                    tr->state = ZNN_STATE_FREE;
                }
            }
        } else {
            for (int32_t r = 0; r < n_unconf; ++r) {
                trk->tracks[unconf_idx[r]].state = ZNN_STATE_FREE;
            }
        }
    }

    /* Expire stale Lost tracks exceeding max_time_lost */
    for (int32_t i = 0; i < ZNN_MAX_TRACKS; ++i) {
        ZnnTrack *tr = &trk->tracks[i];
        if (tr->state == ZNN_STATE_LOST && (trk->frame_id - tr->frame_id) > trk->cfg.max_time_lost) {
            tr->state = ZNN_STATE_FREE;
        }
    }

    /* Spawn new tracks for unmatched detections with score >= new_track_thresh.
     * Exact STrack.activate parity: activated immediately on frame 1; unconfirmed on frame > 1. */
    for (int32_t c = 0; c < n_high; ++c) {
        if (high_matched[c] || high_dets[c].score < trk->cfg.new_track_thresh) continue;
        int32_t slot = -1;
        for (int32_t i = 0; i < ZNN_MAX_TRACKS; ++i) {
            if (trk->tracks[i].state == ZNN_STATE_FREE) {
                slot = i;
                break;
            }
        }
        if (slot < 0) break; /* Fixed static capacity reached */
        ZnnTrack *tr = &trk->tracks[slot];
        memset(tr, 0, sizeof(*tr));
        tr->track_id = trk->next_track_id++;
        tr->state = ZNN_STATE_TRACKED;
        tr->is_activated = (trk->frame_id == 1) ? 1u : 0u;
        tr->frame_id = trk->frame_id;
        tr->start_frame = trk->frame_id;
        tr->score = high_dets[c].score;
        _kf_init(tr, high_dets[c].x1, high_dets[c].y1, high_dets[c].x2, high_dets[c].y2);
        _update_track_ema_and_geom(trk, tr, trk->det_feats[c], &trk->det_geoms[c], 0u);
    }

    return _emit_active_tracks(trk, out_tracks, max_out);
}
