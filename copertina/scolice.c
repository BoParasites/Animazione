/*
 * scolice.c - G-buffer di uno scolice di tenia renderizzato con ray marching
 * su un campo di distanza (SDF). La resa finale (luce, traslucenza, profondita'
 * di campo) la fa componi.py.
 *
 *   solium   : rostello con doppia corona di 26 uncini (13 grandi + 13
 *              piccoli, alternati), 4 ventose.
 *   saginata : niente rostello, niente uncini (scolice inerme), 4 ventose.
 *
 * Corpo, ventose e collo sono identici nelle due specie, cosi' le due meta'
 * combaciano sul taglio: cambia solo l'apice.
 *
 * Unita': lo scolice e' largo ~1 (circa 1 mm). Asse y = asse dello scolice
 * (apice in alto), la camera guarda da +z. Forme ricavate da immagini al
 * microscopio elettronico e confocale: tegumento rugoso, collo largo, ventose
 * con bordo spesso e apertura contratta, uncini a rosetta adagiati sul
 * rostello con le lame a falce rivolte all'indietro.
 *
 * Uso:    ./scolice solium|saginata W H out.bin
 * Output: int32 W,H,C; float32[12] metadati (3 direzioni di luce, elevazione,
 *         campo visivo verticale, distanza); poi H*W*C float32. Canali:
 *   0 copertura   1-3 normale   4 occlusione ambientale
 *   5-7 ombre (key sinistra, key destra, fill)
 *   8 peso uncini   9 peso cavita' ventose   10 y mondo
 *   11 profondita' nella coppa della ventosa   12 variazione di colore
 *   13 distanza dalla camera   14-15 spessore attraversato verso le due key
 *   16 uncini visti in trasparenza sotto la superficie
 *   17 posizione lungo l'uncino (0 = inizio del manico, 1 = punta)
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { float x, y, z; } v3;
static inline v3 V(float x, float y, float z) { v3 r = {x, y, z}; return r; }
static inline v3 add(v3 a, v3 b) { return V(a.x + b.x, a.y + b.y, a.z + b.z); }
static inline v3 sub(v3 a, v3 b) { return V(a.x - b.x, a.y - b.y, a.z - b.z); }
static inline v3 mul(v3 a, float s) { return V(a.x * s, a.y * s, a.z * s); }
static inline float dot(v3 a, v3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline float len(v3 a) { return sqrtf(dot(a, a)); }
static inline v3 nrm(v3 a) { return mul(a, 1.0f / len(a)); }
static inline v3 cross(v3 a, v3 b) {
    return V(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
static inline float clampf(float x, float a, float b) { return x < a ? a : (x > b ? b : x); }
static inline float smin(float a, float b, float k) {
    float h = fmaxf(k - fabsf(a - b), 0.f) / k;
    return fminf(a, b) - h * h * k * 0.25f;
}
static inline float smax(float a, float b, float k) { return -smin(-a, -b, k); }
static inline float sstep(float e0, float e1, float x) {
    float t = clampf((x - e0) / (e1 - e0), 0.f, 1.f);
    return t * t * (3.f - 2.f * t);
}

/* ------------------------------------------------------------ rumore */
static inline float hash3(int x, int y, int z) {
    unsigned h = (unsigned)x * 374761393u + (unsigned)y * 668265263u + (unsigned)z * 3266489917u;
    h = (h ^ (h >> 13)) * 1274126177u;
    h ^= h >> 16;
    return (float)(h & 0xffffffu) / 16777215.0f;
}
static float vnoise(v3 p) {
    float fx = floorf(p.x), fy = floorf(p.y), fz = floorf(p.z);
    int ix = (int)fx, iy = (int)fy, iz = (int)fz;
    float tx = p.x - fx, ty = p.y - fy, tz = p.z - fz;
    tx = tx * tx * (3 - 2 * tx);
    ty = ty * ty * (3 - 2 * ty);
    tz = tz * tz * (3 - 2 * tz);
    float c000 = hash3(ix, iy, iz), c100 = hash3(ix + 1, iy, iz);
    float c010 = hash3(ix, iy + 1, iz), c110 = hash3(ix + 1, iy + 1, iz);
    float c001 = hash3(ix, iy, iz + 1), c101 = hash3(ix + 1, iy, iz + 1);
    float c011 = hash3(ix, iy + 1, iz + 1), c111 = hash3(ix + 1, iy + 1, iz + 1);
    float a = c000 + (c100 - c000) * tx, b = c010 + (c110 - c010) * tx;
    float c = c001 + (c101 - c001) * tx, d = c011 + (c111 - c011) * tx;
    float e = a + (b - a) * ty, f = c + (d - c) * ty;
    return e + (f - e) * tz;
}

/* ------------------------------------------------------------ geometria */
static int SP; /* 0 = solium, 1 = saginata */
static v3 LOBE_C[4], SUCK_C[4], SUCK_N[4], SUCK_T1[4], SUCK_T2[4], DISH_C[4], AP_C[4];
static float LOBE_R[4], SUCK_S[4];
/* ventosa: bordo muscolare spesso (toro), faccia concava (calotta sferica
 * scavata) e apertura ovale contratta (ellissoide scavato), come nelle foto
 * al microscopio elettronico e confocale */
static const float RIM_R = 0.145f, RIM_r = 0.055f;
static const float DISH_R = 0.30f, DISH_DEPTH = 0.04f;
static const float AP_A1 = 0.034f, AP_A2 = 0.080f, AP_A3 = 0.12f, AP_OFF = -0.06f;
static const float TOP_Y = 0.33f, CAP_R = 0.55f;   /* apice: calotta di sfera */
static const float NECK_R = 0.28f;
/* rostello: cuscinetto a bottone (ellissoide) che sporge dall'apice, con
 * il bordo ben sopra le spalle della testa, come nel SEM; i manici degli
 * uncini ci stanno adagiati sopra, in vista, e dal bordo escono le lame,
 * libere nel vuoto */
static const v3 ROST_C = {0.f, 0.42f, 0.f};
static const float ROST_A = 0.26f, ROST_B = 0.15f;
static const float YAW = 6.f * (float)M_PI / 180.f; /* lo scolice e' girato di poco */
static float CY, SY;

#define MAXP 48
typedef struct {
    int n;
    float u[MAXP], y[MAXP], r[MAXP];
    float cu, cy, crad;
} Hook;
/* ogni uncino e' un individuo: 13 grandi e 13 piccoli, con piccole differenze
 * di inclinazione, curvatura, lunghezza, spessore e posizione */
#define NHK 13
static Hook HV[2][NHK];
static float HJ[2][NHK];
static float DTH, TH0, SH_MIN, SH_MAX;
static const float HOOK_K = 1.8f; /* lama compressa lateralmente */

/* Un uncino giace nel piano meridiano (u = distanza dall'asse, y = quota).
 * Manico: adagiato sulla cupola del rostello (affondato di -off), dal
 * parametro polare bs alla guardia bg, converge verso l'apice. Lama: esce
 * dalla guardia sollevandosi di lift rispetto alla superficie e si incurva
 * all'indietro di turn, con la punta rivolta verso il collo. */
static void build_hook(Hook *h, float bs, float bg, float off, float lift, float Lb, float turn,
                       float r0, float rg, float rtip, int nh, int nb) {
    int n = 0;
    for (int j = 0; j <= nh; j++) {
        float t = (float)j / nh, b = bs + (bg - bs) * t;
        float nu = sinf(b) / ROST_A, ny = cosf(b) / ROST_B, nl = sqrtf(nu * nu + ny * ny);
        h->u[n] = ROST_A * sinf(b) + off * nu / nl;
        h->y[n] = ROST_C.y + ROST_B * cosf(b) + off * ny / nl;
        h->r[n] = r0 + (rg - r0) * sqrtf(t);
        n++;
    }
    float tang = atan2f(-ROST_B * sinf(bg), ROST_A * cosf(bg));
    float u = h->u[n - 1], y = h->y[n - 1], psi0 = tang + lift, ds = Lb / nb;
    for (int j = 1; j <= nb; j++) {
        float t = (float)j / nb;
        float psim = psi0 - turn * (j - 0.5f) / nb;
        u += ds * cosf(psim);
        y += ds * sinf(psim);
        h->u[n] = u;
        h->y[n] = y;
        /* con -ffast-math j/nb puo' superare 1 di un ulp: niente radici di negativi */
        float s = fmaxf(1.f - t, 0.f);
        h->r[n] = rtip + (rg - rtip) * s * sqrtf(sqrtf(s));
        n++;
    }
    h->n = n;
    float cu = 0, cy = 0;
    for (int j = 0; j < n; j++) { cu += h->u[j]; cy += h->y[j]; }
    cu /= n; cy /= n;
    float cr = 0;
    for (int j = 0; j < n; j++) {
        float d = sqrtf((h->u[j] - cu) * (h->u[j] - cu) + (h->y[j] - cy) * (h->y[j] - cy)) + h->r[j];
        if (d > cr) cr = d;
    }
    h->cu = cu; h->cy = cy; h->crad = cr + 0.005f;
}

static float sd_torus(v3 p, v3 c, v3 n, float R, float r) {
    v3 q = sub(p, c);
    float h = dot(q, n);
    float l = len(sub(q, mul(n, h))) - R;
    return sqrtf(l * l + h * h) - r;
}

/* ellissoide (approssimazione di IQ) nel riferimento della ventosa i */
static float sd_aperture(v3 p, int i) {
    float s = SUCK_S[i];
    v3 q = sub(p, AP_C[i]);
    float x = dot(q, SUCK_T1[i]), y = dot(q, SUCK_T2[i]), z = dot(q, SUCK_N[i]);
    float a1 = AP_A1 * s, a2 = AP_A2 * s, a3 = AP_A3 * s;
    float k0 = sqrtf((x / a1) * (x / a1) + (y / a2) * (y / a2) + (z / a3) * (z / a3));
    float k1 = sqrtf((x / (a1 * a1)) * (x / (a1 * a1)) + (y / (a2 * a2)) * (y / (a2 * a2)) +
                     (z / (a3 * a3)) * (z / (a3 * a3)));
    return k0 * (k0 - 1.f) / fmaxf(k1, 1e-6f);
}
static inline float sd_dish(v3 p, int i) { return len(sub(p, DISH_C[i])) - DISH_R * SUCK_S[i]; }

static float sd_rost(v3 p) {
    v3 q = sub(p, ROST_C);
    float k0 = sqrtf((q.x * q.x + q.z * q.z) / (ROST_A * ROST_A) + q.y * q.y / (ROST_B * ROST_B));
    float k1 = sqrtf((q.x * q.x + q.z * q.z) / (ROST_A * ROST_A * ROST_A * ROST_A) +
                     q.y * q.y / (ROST_B * ROST_B * ROST_B * ROST_B));
    return k0 * (k0 - 1.f) / fmaxf(k1, 1e-6f);
}

/* rilievo fine: tegumento molto rugoso (bozze + creste arrotondate su due
 * scale), pieghe trasversali e piccole papille sul collo, striature radiali
 * sulla faccia delle ventose */
static float detail(v3 p) {
    float d = 0.0055f * (vnoise(mul(p, 14.f)) - 0.5f);
    d += 0.0010f * (vnoise(mul(p, 90.f)) - 0.5f);
    /* grana minuta del tegumento: si vede solo ad alta risoluzione */
    d += 0.00050f * (vnoise(mul(p, 230.f)) - 0.5f);
    float e = 2.f * vnoise(mul(p, 20.f)) - 1.f;
    d += 0.0068f * (1.f - (sqrtf(e * e + 0.04f) - 0.2f) / 0.82f);
    float e2 = 2.f * vnoise(mul(add(p, V(3.1f, 1.7f, 2.3f)), 48.f)) - 1.f;
    d += 0.0024f * (1.f - (sqrtf(e2 * e2 + 0.04f) - 0.2f) / 0.82f);
    float wn = sstep(-0.30f, -0.48f, p.y);
    if (wn > 0.f) {
        float ph = 6.2832f * vnoise(V(p.x * 4.f, p.y * 2.f, p.z * 4.f));
        float amp = 0.35f + 0.65f * vnoise(V(p.x * 6.f + 3.f, p.y * 9.f, p.z * 6.f));
        d += wn * amp * (0.0040f * sinf(p.y * 72.f + ph) + 0.0016f * sinf(p.y * 151.f + 2.f * ph));
        d -= wn * 0.0030f * sstep(0.68f, 0.86f, vnoise(mul(p, 42.f)));
    }
    /* la faccia delle ventose e' liscia, con sole striature radiali */
    float smooth = 0.f, stri = 0.f;
    for (int i = 0; i < 4; i++) {
        float s = SUCK_S[i];
        v3 q = sub(p, SUCK_C[i]);
        float h = dot(q, SUCK_N[i]);
        if (h < -0.10f * s || h > 0.08f * s) continue;
        float x = dot(q, SUCK_T1[i]), y = dot(q, SUCK_T2[i]);
        float rr = sqrtf(x * x + y * y);
        if (rr > 0.16f * s) continue;
        smooth = fmaxf(smooth, sstep(0.150f * s, 0.115f * s, rr));
        float w = sstep(0.16f * s, 0.12f * s, rr) * sstep(0.07f * s, 0.10f * s, rr) *
                  (0.4f + 0.6f * vnoise(mul(p, 18.f)));
        stri += w * 0.0009f * sinf(atan2f(y, x) * 40.f + 5.f * vnoise(mul(p, 21.f)));
    }
    return d * (1.f - 0.85f * smooth) + stri;
}

static float sd_body(v3 p, int nz) {
    float d = len(p) - 0.41f;
    for (int i = 0; i < 4; i++) d = smin(d, len(sub(p, LOBE_C[i])) - LOBE_R[i], 0.12f);
    /* apice arrotondato */
    d = smax(d, len(sub(p, V(0.f, TOP_Y - CAP_R, 0.f))) - CAP_R, 0.08f);
    float yc = clampf(p.y, -6.f, -0.25f);
    float dn = sqrtf(p.x * p.x + (p.y - yc) * (p.y - yc) + p.z * p.z) - NECK_R;
    d = smin(d, dn, 0.20f);
    for (int i = 0; i < 4; i++)
        d = smin(d, sd_torus(p, SUCK_C[i], SUCK_N[i], RIM_R * SUCK_S[i], RIM_r * SUCK_S[i]), 0.06f);
    for (int i = 0; i < 4; i++) {
        d = smax(d, -sd_dish(p, i), 0.025f);
        d = smax(d, -sd_aperture(p, i), 0.015f);
    }
    if (SP == 0) d = smin(d, sd_rost(p), 0.06f);
    if (nz && d < 0.03f) d += detail(p);
    return d;
}

static inline float sd_hook_local(const Hook *h, float u, float y, float w, float best, float *tp) {
    float ws = w * HOOK_K, bs = best * HOOK_K;
    float du0 = u - h->cu, dy0 = y - h->cy;
    if (sqrtf(du0 * du0 + dy0 * dy0 + ws * ws) - h->crad > bs) return best;
    float d = bs, w2 = ws * ws;
    for (int j = 0; j < h->n - 1; j++) {
        float au = h->u[j], ay = h->y[j];
        float bau = h->u[j + 1] - au, bay = h->y[j + 1] - ay;
        float pu = u - au, py = y - ay;
        float hh = clampf((pu * bau + py * bay) / (bau * bau + bay * bay), 0.f, 1.f);
        float eu = pu - bau * hh, ey = py - bay * hh;
        float dd = sqrtf(eu * eu + ey * ey + w2) - (h->r[j] + (h->r[j + 1] - h->r[j]) * hh);
        if (dd < d) { d = dd; *tp = (j + hh) / (float)(h->n - 1); }
    }
    return d / HOOK_K;
}

static float sd_hooks_t(v3 p, float *tp) {
    float rr = len(sub(p, ROST_C));
    float bound = fmaxf(SH_MIN - rr, rr - SH_MAX);
    if (bound > 0.02f) return bound;
    float th = atan2f(p.x, p.z), rxz = sqrtf(p.x * p.x + p.z * p.z);
    float d = 1e9f, t = 0.f;
    for (int type = 0; type < 2; type++) {
        float a = th - (TH0 + (type ? 0.5f * DTH : 0.f));
        int k = (int)floorf(a / DTH + 0.5f);
        for (int o = -1; o <= 1; o++) {
            int kk = ((k + o) % NHK + NHK) % NHK;
            float ak = a - (k + o) * DTH - HJ[type][kk];
            d = sd_hook_local(&HV[type][kk], rxz * cosf(ak), p.y, rxz * sinf(ak), d, &t);
        }
    }
    if (tp) *tp = t;
    return d;
}
static inline float sd_hooks(v3 p) { return sd_hooks_t(p, 0); }

/* superficie degli uncini: sclerotizzata ma non levigata, con piccole
 * irregolarita' e ondulazioni di crescita */
static inline float hook_detail(v3 p) {
    return 0.00045f * (vnoise(mul(add(p, V(5.3f, 1.1f, 7.7f)), 85.f)) - 0.5f) +
           0.00018f * (vnoise(mul(p, 260.f)) - 0.5f);
}

/* dal mondo alle coordinate dello scolice (rotazione attorno all'asse y) */
static inline v3 to_local(v3 p) { return V(CY * p.x - SY * p.z, p.y, SY * p.x + CY * p.z); }

static float map_n(v3 pw, int nz) {
    v3 p = to_local(pw);
    float d = sd_body(p, nz);
    if (SP == 0) {
        float dh = sd_hooks(p);
        if (nz && dh < 0.01f) dh += hook_detail(p);
        d = smin(d, dh, 0.010f);
    }
    return d;
}
static inline float map(v3 p) { return map_n(p, 1); }
static inline float map0(v3 p) { return map_n(p, 0); }

static void init(void) {
    const float s = 0.70710678f, deg = (float)M_PI / 180.f;
    const float dirs[4][2] = {{-s, s}, {s, s}, {-s, -s}, {s, -s}};
    /* piccole asimmetrie naturali tra le ventose */
    const float scale[4] = {1.00f, 0.97f, 1.02f, 0.985f};
    const float tilt[4] = {15.f, 12.5f, 17.f, 14.f};
    const float lobe[4] = {0.240f, 0.236f, 0.244f, 0.238f};
    CY = cosf(YAW);
    SY = sinf(YAW);
    for (int i = 0; i < 4; i++) {
        v3 dir = V(dirs[i][0], 0.f, dirs[i][1]);
        float a = tilt[i] * deg, sc = scale[i];
        SUCK_S[i] = sc;
        LOBE_R[i] = lobe[i];
        LOBE_C[i] = V(dir.x * 0.21f, 0.02f, dir.z * 0.21f);
        SUCK_N[i] = nrm(V(dir.x * cosf(a), sinf(a), dir.z * cosf(a)));
        SUCK_C[i] = add(LOBE_C[i], mul(SUCK_N[i], 0.21f));
        SUCK_T1[i] = nrm(cross(SUCK_N[i], V(0, 1, 0)));
        SUCK_T2[i] = cross(SUCK_N[i], SUCK_T1[i]);
        /* la calotta scava la faccia: fondo DISH_DEPTH sotto la cresta del bordo */
        DISH_C[i] = add(SUCK_C[i], mul(SUCK_N[i], sc * (RIM_r - DISH_DEPTH + DISH_R)));
        AP_C[i] = add(SUCK_C[i], mul(SUCK_N[i], sc * AP_OFF));
    }
    DTH = 2.f * (float)M_PI / 13.f;
    TH0 = 0.25f * DTH;
    /* corona come nel SEM: manici adagiati sulla cupola, in vista, che
     * convergono verso l'apice; dal bordo escono lame a falce larghe alla
     * base che partono quasi orizzontali, in fuori, e si piegano all'indietro
     * con la punta verso il collo, sospese ben sopra le spalle della testa
     * (servono ad agganciarsi alla mucosa); i grandi arrivano piu' lontano,
     * i piccoli stanno tra l'uno e l'altro */
    /*            bs     bg     off      lift   Lb     turn   r0      rg      rtip     nh  nb */
    /* valori medi; ogni uncino se ne discosta di poco (r = numeri in [-1, 1]) */
    for (int k = 0; k < NHK; k++) {
        float r[2][6];
        for (int ty = 0; ty < 2; ty++)
            for (int c = 0; c < 6; c++) r[ty][c] = 2.f * hash3(k, ty, 31 + c) - 1.f;
        build_hook(&HV[0][k], 0.30f + 0.03f * r[0][0], 1.38f, -0.006f, 1.45f + 0.06f * r[0][1],
                   0.180f * (1.f + 0.04f * r[0][2]), 1.65f + 0.08f * r[0][3], 0.007f,
                   0.024f * (1.f + 0.05f * r[0][4]), 0.0016f, 12, 28);
        build_hook(&HV[1][k], 0.62f + 0.03f * r[1][0], 1.45f, -0.006f, 1.40f + 0.06f * r[1][1],
                   0.140f * (1.f + 0.04f * r[1][2]), 1.55f + 0.08f * r[1][3], 0.006f,
                   0.020f * (1.f + 0.05f * r[1][4]), 0.0015f, 9, 22);
        HJ[0][k] = 0.025f * r[0][5];
        HJ[1][k] = 0.025f * r[1][5];
    }
    SH_MIN = 1e9f; SH_MAX = -1e9f;
    for (int ty = 0; ty < 2; ty++)
        for (int k = 0; k < NHK; k++) {
            const Hook *h = &HV[ty][k];
            for (int j = 0; j < h->n; j++) {
                float du = h->u[j], dy = h->y[j] - ROST_C.y;
                float d = sqrtf(du * du + dy * dy);
                if (d - h->r[j] < SH_MIN) SH_MIN = d - h->r[j];
                if (d + h->r[j] > SH_MAX) SH_MAX = d + h->r[j];
            }
        }
    SH_MIN -= 0.01f;
    SH_MAX += 0.01f;
}

/* ------------------------------------------------------------ rendering */
static v3 normal_at(v3 p) {
    const float e = 0.0004f;
    v3 k1 = V(1, -1, -1), k2 = V(-1, -1, 1), k3 = V(-1, 1, -1), k4 = V(1, 1, 1);
    v3 n = add(add(mul(k1, map(add(p, mul(k1, e)))), mul(k2, map(add(p, mul(k2, e))))),
               add(mul(k3, map(add(p, mul(k3, e)))), mul(k4, map(add(p, mul(k4, e))))));
    return nrm(n);
}

static float calc_ao(v3 p, v3 n) {
    float occ = 0.f, sca = 1.f;
    for (int i = 0; i < 6; i++) {
        float h = 0.006f + 0.028f * i;
        float d = map(add(p, mul(n, h)));
        occ += (h - d) * sca;
        sca *= 0.8f;
    }
    return clampf(1.f - 3.0f * occ, 0.f, 1.f);
}

static float soft_shadow(v3 ro, v3 rd, float k, float jit) {
    float res = 1.f, t = 0.012f + 0.012f * jit, ph = 1e10f;
    for (int i = 0; i < 220 && t < 3.f; i++) {
        v3 p = add(ro, mul(rd, t));
        if (fabsf(p.x) > 0.8f || fabsf(p.z) > 0.8f || p.y > 0.9f) break;
        float h = map0(p);
        float y = h * h / (2.f * ph), d = sqrtf(fmaxf(h * h - y * y, 0.f));
        res = fminf(res, k * d / fmaxf(1e-4f, t - y));
        ph = h;
        if (res < 0.001f) break;
        t += clampf(h, 0.002f, 0.08f) * (0.75f + 0.25f * jit);
    }
    res = clampf(res, 0.f, 1.f);
    return res * res * (3.f - 2.f * res);
}

/* spessore di tessuto attraversato andando da p verso la luce L */
static float chord(v3 p, v3 n, v3 L) {
    if (dot(n, L) > 0.3f) return 0.f;
    v3 q = sub(p, mul(n, 0.004f));
    float t = 0.f;
    for (int i = 0; i < 80; i++) {
        float d = map0(add(q, mul(L, t)));
        if (d > 0.f) break;
        t += fmaxf(-d, 0.003f);
        if (t > 0.6f) break;
    }
    return fminf(t, 0.6f);
}

/* uncini (manici) sotto la superficie lungo il raggio di vista */
static float embedded_hooks(v3 pw, v3 rd) {
    v3 p = to_local(pw), r = to_local(rd);
    if (len(sub(p, ROST_C)) > SH_MAX + 0.05f) return 0.f;
    float v = 0.f;
    for (int k = 1; k <= 14; k++) {
        float dep = 0.004f * k;
        float dh = sd_hooks(add(p, mul(r, dep)));
        v = fmaxf(v, sstep(0.003f, -0.003f, dh) * expf(-dep / 0.022f));
    }
    return v;
}

static int box_hit(v3 ro, v3 rd, v3 bmin, v3 bmax, float *t0, float *t1) {
    float tn = -1e9f, tf = 1e9f;
    float o[3] = {ro.x, ro.y, ro.z}, d[3] = {rd.x, rd.y, rd.z};
    float lo[3] = {bmin.x, bmin.y, bmin.z}, hi[3] = {bmax.x, bmax.y, bmax.z};
    for (int k = 0; k < 3; k++) {
        float inv = 1.f / d[k];
        float a = (lo[k] - o[k]) * inv, b = (hi[k] - o[k]) * inv;
        if (a > b) { float tmp = a; a = b; b = tmp; }
        if (a > tn) tn = a;
        if (b < tf) tf = b;
    }
    *t0 = fmaxf(tn, 0.f);
    *t1 = tf;
    return tf > fmaxf(tn, 0.f);
}

#define NC 18

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "uso: %s solium|saginata W H out.bin\n", argv[0]);
        return 1;
    }
    SP = strcmp(argv[1], "saginata") == 0 ? 1 : 0;
    int W = atoi(argv[2]), H = atoi(argv[3]);
    init();

    /* camera: teleobiettivo, dall'alto quanto basta per vedere la corona di
     * uncini a rosetta (come nel SEM). ELEV, FOV (gradi) e TGTY (quota del
     * punto mirato) si possono cambiare dall'ambiente per le prove */
    const char *ev = getenv("ELEV"), *fv = getenv("FOV"), *ty = getenv("TGTY");
    const float elev = (ev ? atof(ev) : 46.f) * (float)M_PI / 180.f, dist = 7.f;
    const float fov = (fv ? atof(fv) : 10.f) * (float)M_PI / 180.f;
    v3 ta = V(0.f, ty ? atof(ty) : 0.08f, 0.f);
    v3 ro = V(0.f, ta.y + dist * sinf(elev), dist * cosf(elev));
    v3 fw = nrm(sub(ta, ro));
    v3 rt = nrm(cross(fw, V(0, 1, 0)));
    v3 up = cross(rt, fw);
    float tf = tanf(0.5f * fov), asp = (float)W / H;

    /* due luci a collo di cigno, simmetriche, un po' da dietro, piu' un
     * riempimento frontale debole (direzioni verso la luce) */
    v3 L[3] = {nrm(V(-0.85f, 0.45f, -0.10f)), nrm(V(0.85f, 0.45f, -0.10f)), nrm(V(0.f, 0.55f, 0.85f))};
    float shk[3] = {3.f, 3.f, 4.f};

    float *buf = calloc((size_t)W * H * NC, sizeof(float));
    v3 bmin = V(-0.72f, -6.f, -0.72f), bmax = V(0.72f, 0.85f, 0.72f);

#pragma omp parallel for schedule(dynamic, 2)
    for (int j = 0; j < H; j++) {
        for (int i = 0; i < W; i++) {
            float sx = (2.f * (i + 0.5f) / W - 1.f) * tf * asp;
            float sy = (1.f - 2.f * (j + 0.5f) / H) * tf;
            v3 rd = nrm(add(fw, add(mul(rt, sx), mul(up, sy))));
            float *o = buf + ((size_t)j * W + i) * NC;
            float t0, t1;
            if (!box_hit(ro, rd, bmin, bmax, &t0, &t1)) continue;
            float t = t0;
            int hit = 0;
            for (int s = 0; s < 700 && t < t1; s++) {
                float d = map(add(ro, mul(rd, t)));
                if (d < 0.0003f) { hit = 1; break; }
                t += d * (d < 0.03f ? 0.45f : 0.85f);
            }
            if (!hit) continue;
            v3 p = add(ro, mul(rd, t));
            v3 n = normal_at(p);
            v3 ps = add(p, mul(n, 0.006f));
            /* jitter per pixel: trasforma il banding delle ombre in rumore fine,
             * che il sovracampionamento poi media */
            float jit = hash3(i, j, 7);
            o[0] = 1.f;
            o[1] = n.x; o[2] = n.y; o[3] = n.z;
            o[4] = calc_ao(p, n);
            for (int k = 0; k < 3; k++)
                o[5 + k] = dot(n, L[k]) > -0.2f ? soft_shadow(ps, L[k], shk[k], jit) : 0.f;
            v3 pl = to_local(p);
            float hookw = 0.f;
            float hook_t = 0.f;
            if (SP == 0) hookw = sstep(0.004f, -0.004f, sd_hooks_t(pl, &hook_t) - sd_body(pl, 1));
            o[8] = hookw;
            float cav = 0.f, dep = 0.f;
            for (int k = 0; k < 4; k++) {
                float in = fmaxf(sstep(0.012f, -0.002f, sd_dish(pl, k)), sstep(0.010f, -0.002f, sd_aperture(pl, k)));
                cav = fmaxf(cav, in);
                dep = fmaxf(dep, in * clampf((RIM_r * SUCK_S[k] - dot(sub(pl, SUCK_C[k]), SUCK_N[k])) / 0.13f, 0.f, 1.f));
            }
            o[9] = cav;
            o[10] = p.y;
            o[11] = dep;
            o[12] = 0.65f * vnoise(mul(pl, 7.f)) + 0.35f * vnoise(mul(pl, 19.f));
            o[13] = t;
            o[14] = chord(p, n, L[0]);
            o[15] = chord(p, n, L[1]);
            o[16] = (SP == 0 && hookw < 0.5f) ? embedded_hooks(p, rd) : 0.f;
            o[17] = hookw > 0.f ? hook_t : 0.f;
        }
    }

    FILE *f = fopen(argv[4], "wb");
    int hdr[3] = {W, H, NC};
    fwrite(hdr, sizeof(int), 3, f);
    float meta[12];
    for (int k = 0; k < 3; k++) { meta[3 * k] = L[k].x; meta[3 * k + 1] = L[k].y; meta[3 * k + 2] = L[k].z; }
    meta[9] = elev;
    meta[10] = fov;
    meta[11] = dist;
    fwrite(meta, sizeof(float), 12, f);
    fwrite(buf, sizeof(float), (size_t)W * H * NC, f);
    fclose(f);
    free(buf);
    return 0;
}
