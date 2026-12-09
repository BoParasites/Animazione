/*
 * Renderer volumetrico "a campo scuro" per gli stadi di Fasciola hepatica.
 *
 * Ogni oggetto è una griglia di voxel nello spazio di riposo (asse lungo = z) con NCH canali:
 *   0  distanza con segno dalla superficie esterna (unità di riposo = µm, negativa dentro)
 *   1  densità dei granuli del citoplasma (puntini che brillano, generati qui a qualsiasi scala)
 *   2  pigmento ambrato (assorbe soprattutto il blu)
 *   3  pigmento scuro
 *   4  tinta calda del tessuto
 *   5  goccioline rifrangenti grandi (già nella griglia)
 *   6  distanza con segno dalle membrane interne (organi, cellule)
 *   7  intensità delle membrane interne
 *   8  riempimento lattiginoso diffuso
 *   9  modulazione della luminosità della superficie esterna
 *  10  ciglia (frangia che vibra appena fuori dalla superficie)
 *  11  libero
 * Un oggetto può avere meno canali (nc < 12): quelli mancanti valgono zero.
 * Un oggetto può fondere due griglie (metamorfosi), essere deformato lungo una spina dorsale e
 * avere due sfere che scavano fori.
 *
 * Modello ottico: emissione-assorbimento senza ombre, come in microscopia a campo scuro, dove si
 * raccoglie solo la luce deviata dalle discontinuità di indice di rifrazione. Una superficie
 * diffonde tanto più quanto più è inclinata rispetto all'asse ottico: vista di fronte è quasi
 * buia, di taglio brilla. I granuli sono punti luminosi; i pigmenti assorbono. Un riflesso
 * speculare da una luce direzionale aiuta a leggere la forma.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define SPN 20
#define NCH 12
#define MAXOBJ 128

typedef struct {
    const float *g1;
    const float *g2;
    const float *spine;
    int nx, ny, nz, nc;
    int ns, pad0;
    float h, ox, oy, oz;
    float wa, wb;
    float wia, wib;   /* pesi della fusione per i canali interni (1..): il canale 0 usa wa, wb */
    float R[9];
    float T[3];
    float S;
    float bc[3];
    float br;
    float ca[3], cb[3], cr;
    float carve[4];
    float carve2[4];
    float mat[64];
} Obj;

enum {
    M_KMEM = 0, M_CMEM = 1,          /* membrana esterna: forza, colore 1..3 */
    M_KSC = 4, M_CSC = 5,            /* granuli 5..7 */
    M_KIM = 8, M_CIM = 9,            /* membrane interne 9..11 */
    M_KREF = 12, M_CREF = 13,        /* rifrangenti 13..15 */
    M_A0 = 16, M_AAMB = 17,          /* assorbimento di base, ambra 17..19 */
    M_ADARK = 20,                    /* scuro 20..22 */
    M_KSPEC = 23, M_PSPEC = 24,
    M_WB = 25, M_LN = 26,            /* spessore della membrana, lunghezza di normalizzazione */
    M_KTINT = 27, M_CTINT = 28,      /* tinta 28..30 */
    M_FADE = 31,
    M_KCIL = 32, M_CCIL = 33,        /* ciglia 33..35 */
    M_CILK = 36, M_CILW = 37, M_CILT = 38,
    M_ANISO = 39,
    M_A0RGB = 40,                    /* 40..42 */
    M_F0 = 43, M_PANG = 44,          /* fondo e potenza del fattore angolare */
    M_WBI = 45,                      /* spessore delle membrane interne */
    M_GS = 46, M_GR = 47,            /* passo e raggio dei granuli */
    M_KFILL = 48, M_CFILL = 49,      /* riempimento 49..51 */
    M_STEPIN = 52,                   /* passo all'interno (unità di riposo) */
    M_GSEED = 53,
    M_KSPEC2 = 54, M_PSPEC2 = 55,    /* secondo lobo speculare, largo */
    M_KRIM = 56                      /* bordo in controluce */
};

static inline float clampf(float x, float a, float b) { return x < a ? a : (x > b ? b : x); }

typedef struct {
    float u;
    int init;
} SpState;

static inline void inv_deform(const Obj *o, SpState *st, const float p[3], float r[3], float fr[9], float sc[3])
{
    if (o->ns < 2) {
        r[0] = p[0]; r[1] = p[1]; r[2] = p[2];
        fr[0] = 1; fr[1] = 0; fr[2] = 0;
        fr[3] = 0; fr[4] = 1; fr[5] = 0;
        fr[6] = 0; fr[7] = 0; fr[8] = 1;
        sc[0] = sc[1] = sc[2] = 1;
        return;
    }
    const float *sp = o->spine;
    int ns = o->ns;
    float u;
    if (!st->init) {
        float best = 1e30f; int bi = 0;
        for (int i = 0; i < ns; i++) {
            const float *q = sp + (size_t)i * SPN;
            float dx = p[0] - q[0], dy = p[1] - q[1], dz = p[2] - q[2];
            float dd = dx * dx + dy * dy + dz * dz;
            if (dd < best) { best = dd; bi = i; }
        }
        u = (float)bi;
        st->init = 1;
    } else {
        u = st->u;
    }
    for (int it = 0; it < 3; it++) {
        int i = (int)u;
        if (i > ns - 2) i = ns - 2;
        if (i < 0) i = 0;
        float f = u - i;
        const float *a = sp + (size_t)i * SPN, *b = a + SPN;
        float P0 = a[0] + f * (b[0] - a[0]), P1 = a[1] + f * (b[1] - a[1]), P2 = a[2] + f * (b[2] - a[2]);
        float T0 = a[3] + f * (b[3] - a[3]), T1 = a[4] + f * (b[4] - a[4]), T2 = a[5] + f * (b[5] - a[5]);
        float seg = a[16] + f * (b[16] - a[16]);
        float del = (p[0] - P0) * T0 + (p[1] - P1) * T1 + (p[2] - P2) * T2;
        float du = del / (seg > 1e-6f ? seg : 1e-6f);
        u += du;
        if (u < 0) u = 0;
        if (u > ns - 1) u = (float)(ns - 1);
        if (fabsf(du) < 2e-3f) break;
    }
    st->u = u;
    int i = (int)u;
    if (i > ns - 2) i = ns - 2;
    float f = u - i;
    const float *a = sp + (size_t)i * SPN, *b = a + SPN;
    float v[16];
    for (int k = 0; k < 16; k++) v[k] = a[k] + f * (b[k] - a[k]);
    float q0 = p[0] - v[0], q1 = p[1] - v[1], q2 = p[2] - v[2];
    float al = q0 * v[3] + q1 * v[4] + q2 * v[5];
    float xn = q0 * v[6] + q1 * v[7] + q2 * v[8];
    float yb = q0 * v[9] + q1 * v[10] + q2 * v[11];
    r[0] = xn / v[13];
    r[1] = yb / v[14];
    r[2] = v[12] + al * v[15];
    fr[0] = v[6]; fr[1] = v[7]; fr[2] = v[8];
    fr[3] = v[9]; fr[4] = v[10]; fr[5] = v[11];
    fr[6] = v[3]; fr[7] = v[4]; fr[8] = v[5];
    sc[0] = v[13]; sc[1] = v[14]; sc[2] = 1.0f / (v[15] > 1e-4f ? v[15] : 1e-4f);
}

static inline float outside_d(const Obj *o, float fx, float fy, float fz)
{
    int nx = o->nx, ny = o->ny, nz = o->nz;
    float dx = fx < 0 ? -fx : (fx > nx - 1 ? fx - (nx - 1) : 0);
    float dy = fy < 0 ? -fy : (fy > ny - 1 ? fy - (ny - 1) : 0);
    float dz = fz < 0 ? -fz : (fz > nz - 1 ? fz - (nz - 1) : 0);
    return sqrtf(dx * dx + dy * dy + dz * dz) * o->h + 3.0f * o->mat[M_WB];
}

static inline int sample(const Obj *o, const float r[3], float *v)
{
    float fx = (r[0] - o->ox) / o->h, fy = (r[1] - o->oy) / o->h, fz = (r[2] - o->oz) / o->h;
    int nx = o->nx, ny = o->ny, nz = o->nz, nc = o->nc;
    if (fx < 0 || fy < 0 || fz < 0 || fx >= nx - 1 || fy >= ny - 1 || fz >= nz - 1) {
        v[0] = outside_d(o, fx, fy, fz);
        for (int c = 1; c < NCH; c++) v[c] = 0;
        v[6] = 1e3f;
        return 0;
    }
    int ix = (int)fx, iy = (int)fy, iz = (int)fz;
    float tx = fx - ix, ty = fy - iy, tz = fz - iz;
    size_t sx = nc, sy = (size_t)nx * nc, sz = (size_t)nx * ny * nc;
    size_t base = (((size_t)iz * ny + iy) * nx + ix) * nc;
    float w000 = (1 - tx) * (1 - ty) * (1 - tz), w100 = tx * (1 - ty) * (1 - tz);
    float w010 = (1 - tx) * ty * (1 - tz), w110 = tx * ty * (1 - tz);
    float w001 = (1 - tx) * (1 - ty) * tz, w101 = tx * (1 - ty) * tz;
    float w011 = (1 - tx) * ty * tz, w111 = tx * ty * tz;
    const float *g = o->g1 + base;
    for (int c = nc; c < NCH; c++) v[c] = 0;
    for (int c = 0; c < nc; c++) {
        v[c] = w000 * g[c] + w100 * g[sx + c] + w010 * g[sy + c] + w110 * g[sy + sx + c]
             + w001 * g[sz + c] + w101 * g[sz + sx + c] + w011 * g[sz + sy + c] + w111 * g[sz + sy + sx + c];
    }
    if (o->g2) {
        float w0 = clampf(o->wa + o->wb * r[2], 0.0f, 1.0f);
        float wi = clampf(o->wia + o->wib * r[2], 0.0f, 1.0f);
        if (w0 > 0 || wi > 0) {
            const float *g2 = o->g2 + base;
            for (int c = 0; c < nc; c++) {
                float w = c == 0 ? w0 : wi;
                if (w <= 0) continue;
                float v2 = w000 * g2[c] + w100 * g2[sx + c] + w010 * g2[sy + c] + w110 * g2[sy + sx + c]
                         + w001 * g2[sz + c] + w101 * g2[sz + sx + c] + w011 * g2[sz + sy + c] + w111 * g2[sz + sy + sx + c];
                v[c] += w * (v2 - v[c]);
            }
        }
    }
    return 1;
}

static inline float carve_d(const Obj *o, const float r[3], float d)
{
    if (o->carve[3] > 0) {
        float dx = r[0] - o->carve[0], dy = r[1] - o->carve[1], dz = r[2] - o->carve[2];
        float c = o->carve[3] - sqrtf(dx * dx + dy * dy + dz * dz);
        if (c > d) d = c;
    }
    if (o->carve2[3] > 0) {
        float dx = r[0] - o->carve2[0], dy = r[1] - o->carve2[1], dz = r[2] - o->carve2[2];
        float c = o->carve2[3] - sqrtf(dx * dx + dy * dy + dz * dz);
        if (c > d) d = c;
    }
    return d;
}

/* un solo canale (per le normali) */
static inline float chan_at(const Obj *o, int ch, float x, float y, float z)
{
    float fx = (x - o->ox) / o->h, fy = (y - o->oy) / o->h, fz = (z - o->oz) / o->h;
    int nx = o->nx, ny = o->ny, nz = o->nz, nc = o->nc;
    if (fx < 0 || fy < 0 || fz < 0 || fx >= nx - 1 || fy >= ny - 1 || fz >= nz - 1)
        return ch == 0 ? outside_d(o, fx, fy, fz) : 1e3f;
    int ix = (int)fx, iy = (int)fy, iz = (int)fz;
    float tx = fx - ix, ty = fy - iy, tz = fz - iz;
    size_t sx = nc, sy = (size_t)nx * nc, sz = (size_t)nx * ny * nc;
    size_t base = (((size_t)iz * ny + iy) * nx + ix) * nc + ch;
    const float *g = o->g1 + base;
    float a = (1 - tx) * g[0] + tx * g[sx], b = (1 - tx) * g[sy] + tx * g[sy + sx];
    float c = (1 - tx) * g[sz] + tx * g[sz + sx], e = (1 - tx) * g[sz + sy] + tx * g[sz + sy + sx];
    float d = (1 - tz) * ((1 - ty) * a + ty * b) + tz * ((1 - ty) * c + ty * e);
    if (o->g2) {
        float w = ch == 0 ? clampf(o->wa + o->wb * z, 0.0f, 1.0f) : clampf(o->wia + o->wib * z, 0.0f, 1.0f);
        if (w > 0) {
            const float *g2 = o->g2 + base;
            float a2 = (1 - tx) * g2[0] + tx * g2[sx], b2 = (1 - tx) * g2[sy] + tx * g2[sy + sx];
            float c2 = (1 - tx) * g2[sz] + tx * g2[sz + sx], e2 = (1 - tx) * g2[sz + sy] + tx * g2[sz + sy + sx];
            float d2 = (1 - tz) * ((1 - ty) * a2 + ty * b2) + tz * ((1 - ty) * c2 + ty * e2);
            d += w * (d2 - d);
        }
    }
    if (ch == 0) {
        float r[3] = {x, y, z};
        d = carve_d(o, r, d);
    }
    return d;
}

static inline uint32_t hash3(uint32_t a, uint32_t b, uint32_t c)
{
    uint32_t h = a * 0x8da6b343u ^ b * 0xd8163841u ^ c * 0xcb1ab31fu;
    h ^= h >> 15; h *= 0x2c1b3c6du; h ^= h >> 12; h *= 0x297a2d39u; h ^= h >> 15;
    return h;
}

/* normale nel mondo dal gradiente di un canale */
static inline void normal_w(const Obj *o, int ch, const float r[3], const float fr[9], const float sc[3], float n[3])
{
    float e = 0.5f * o->h;
    float gx = chan_at(o, ch, r[0] + e, r[1], r[2]) - chan_at(o, ch, r[0] - e, r[1], r[2]);
    float gy = chan_at(o, ch, r[0], r[1] + e, r[2]) - chan_at(o, ch, r[0], r[1] - e, r[2]);
    float gz = chan_at(o, ch, r[0], r[1], r[2] + e) - chan_at(o, ch, r[0], r[1], r[2] - e);
    gx /= sc[0]; gy /= sc[1]; gz /= sc[2];
    float l0 = fr[0] * gx + fr[3] * gy + fr[6] * gz;
    float l1 = fr[1] * gx + fr[4] * gy + fr[7] * gz;
    float l2 = fr[2] * gx + fr[5] * gy + fr[8] * gz;
    float w0 = o->R[0] * l0 + o->R[1] * l1 + o->R[2] * l2;
    float w1 = o->R[3] * l0 + o->R[4] * l1 + o->R[5] * l2;
    float w2 = o->R[6] * l0 + o->R[7] * l1 + o->R[8] * l2;
    float nn = 1.0f / sqrtf(w0 * w0 + w1 * w1 + w2 * w2 + 1e-20f);
    n[0] = w0 * nn; n[1] = w1 * nn; n[2] = w2 * nn;
}

/* granuli: un granulo per cella di lato gs, centro e luminosità pseudo-casuali */
static inline float granule(const float r[3], float gs, float gr, float dens, uint32_t seed)
{
    float fx = r[0] / gs, fy = r[1] / gs, fz = r[2] / gs;
    int ix = (int)floorf(fx), iy = (int)floorf(fy), iz = (int)floorf(fz);
    uint32_t h = hash3((uint32_t)ix * 2654435761u + seed, (uint32_t)iy, (uint32_t)iz);
    float pr = (h & 1023) / 1023.0f;
    if (pr > dens) return 0.0f;
    float cx = (ix + 0.25f + 0.5f * ((h >> 10) & 255) / 255.0f) * gs;
    float cy = (iy + 0.25f + 0.5f * ((h >> 18) & 255) / 255.0f) * gs;
    uint32_t h2 = hash3(h, 17u, seed);
    float cz = (iz + 0.25f + 0.5f * (h2 & 255) / 255.0f) * gs;
    float rr = gr * (0.6f + 0.8f * ((h2 >> 8) & 255) / 255.0f);
    float dx = r[0] - cx, dy = r[1] - cy, dz = r[2] - cz;
    float q = (dx * dx + dy * dy + dz * dz) / (rr * rr);
    if (q > 4.0f) return 0.0f;
    float br = 0.35f + 0.65f * ((h2 >> 16) & 255) / 255.0f;
    return br * expf(-q) / rr;
}

/* primo punto di ingresso di un raggio in una capsula (Quilez); -1 se la manca */
static inline float cap_hit(const float ro[3], const float rd[3], const float pa[3], const float pb[3], float r)
{
    float ba[3] = {pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]};
    float oa[3] = {ro[0] - pa[0], ro[1] - pa[1], ro[2] - pa[2]};
    float baba = ba[0] * ba[0] + ba[1] * ba[1] + ba[2] * ba[2];
    float bard = ba[0] * rd[0] + ba[1] * rd[1] + ba[2] * rd[2];
    float baoa = ba[0] * oa[0] + ba[1] * oa[1] + ba[2] * oa[2];
    float rdoa = rd[0] * oa[0] + rd[1] * oa[1] + rd[2] * oa[2];
    float oaoa = oa[0] * oa[0] + oa[1] * oa[1] + oa[2] * oa[2];
    float a = baba - bard * bard;
    float b = baba * rdoa - baoa * bard;
    float c = baba * oaoa - baoa * baoa - r * r * baba;
    float h = b * b - a * c;
    if (baba > 1e-12f && a > 1e-12f && h >= 0) {
        float t = (-b - sqrtf(h)) / a;
        float y = baoa + t * bard;
        if (y > 0 && y < baba) return t;
    }
    /* estremità sferiche */
    float best = -1.0f;
    for (int e = 0; e < 2; e++) {
        const float *pc = e ? pb : pa;
        float oc[3] = {ro[0] - pc[0], ro[1] - pc[1], ro[2] - pc[2]};
        float bb = rd[0] * oc[0] + rd[1] * oc[1] + rd[2] * oc[2];
        float cc = oc[0] * oc[0] + oc[1] * oc[1] + oc[2] * oc[2] - r * r;
        float hh = bb * bb - cc;
        if (hh > 0) {
            float t = -bb - sqrtf(hh);
            if (best < 0 || t < best) best = t;
        }
    }
    if (baba > 1e-12f && a > 1e-12f && h >= 0) {
        /* il cilindro è colpito fuori dal tratto: vale l'estremità */
        return best;
    }
    return best;
}

/*
 * cam: pos[3], right[3], up[3], fwd[3], tanhalf, aspect, light[3] (mondo, verso la luce),
 *      seed, ppx, ppy, step_k
 */
void render(const Obj *objs, int nobj, const float *cam, int W, int H, float *rgb, float *depth)
{
    const float *cp = cam, *cr = cam + 3, *cu = cam + 6, *cf = cam + 9;
    float tanh_ = cam[12], aspect = cam[13];
    const float *ldir = cam + 14;
    uint32_t seed = (uint32_t)cam[17];
    float ppx = cam[18], ppy = cam[19];
    float stepk = cam[20] > 0 ? cam[20] : 0.6f;
    if (nobj > MAXOBJ) nobj = MAXOBJ;

#pragma omp parallel for schedule(dynamic, 2)
    for (int j = 0; j < H; j++) {
        float t0[MAXOBJ], t1[MAXOBJ];
        SpState st[MAXOBJ];
        float v[NCH * 2];
        for (int i = 0; i < W; i++) {
            float sxp = (((i + 0.5f) / W) * 2 - 1 - (ppx - 0.5f) * 2) * tanh_ * aspect;
            float syp = (1 - ((j + 0.5f) / H) * 2 + (ppy - 0.5f) * 2) * tanh_;
            float d0 = cf[0] + sxp * cr[0] + syp * cu[0];
            float d1 = cf[1] + sxp * cr[1] + syp * cu[1];
            float d2 = cf[2] + sxp * cr[2] + syp * cu[2];
            float dn = 1.0f / sqrtf(d0 * d0 + d1 * d1 + d2 * d2);
            d0 *= dn; d1 *= dn; d2 *= dn;
            float hx = ldir[0] - d0, hy = ldir[1] - d1, hz = ldir[2] - d2;
            float hn = 1.0f / sqrtf(hx * hx + hy * hy + hz * hz + 1e-12f);
            hx *= hn; hy *= hn; hz *= hn;

            float tmin = 1e30f, tmax = -1e30f;
            int any = 0;
            for (int k = 0; k < nobj; k++) {
                const Obj *o = objs + k;
                float ox = cp[0] - o->bc[0], oy = cp[1] - o->bc[1], oz = cp[2] - o->bc[2];
                float b = ox * d0 + oy * d1 + oz * d2;
                float c = ox * ox + oy * oy + oz * oz - o->br * o->br;
                float disc = b * b - c;
                if (disc <= 0 || o->mat[M_FADE] <= 0) { t0[k] = 1e30f; t1[k] = -1e30f; continue; }
                float sq = sqrtf(disc);
                t0[k] = -b - sq; t1[k] = -b + sq;
                if (o->cr > 0 && t0[k] > 0) {
                    float rd[3] = {d0, d1, d2};
                    float ti = cap_hit(cp, rd, o->ca, o->cb, o->cr);
                    if (ti < 0) { t0[k] = 1e30f; t1[k] = -1e30f; continue; }
                    /* uscita: dal lato opposto, partendo da un punto certamente fuori dalla capsula */
                    float lab = sqrtf((o->cb[0] - o->ca[0]) * (o->cb[0] - o->ca[0]) + (o->cb[1] - o->ca[1]) * (o->cb[1] - o->ca[1])
                                      + (o->cb[2] - o->ca[2]) * (o->cb[2] - o->ca[2]));
                    float tf = ti + 2.0f * (lab + 2.0f * o->cr) + 1.0f;
                    float far_[3] = {cp[0] + tf * d0, cp[1] + tf * d1, cp[2] + tf * d2};
                    float rr[3] = {-d0, -d1, -d2};
                    float te = cap_hit(far_, rr, o->ca, o->cb, o->cr);
                    if (ti > t0[k]) t0[k] = ti;
                    if (te >= 0 && tf - te < t1[k]) t1[k] = tf - te;
                }
                if (t0[k] < 0) t0[k] = 0;
                if (t1[k] <= t0[k]) { t0[k] = 1e30f; t1[k] = -1e30f; continue; }
                if (t0[k] < tmin) tmin = t0[k];
                if (t1[k] > tmax) tmax = t1[k];
                st[k].init = 0;
                any = 1;
            }
            float L0 = 0, L1 = 0, L2 = 0, Tr0 = 1, Tr1 = 1, Tr2 = 1, dw = 0, dsum = 0;
            int nstep = 0;
            if (any) {
                uint32_t hh = hash3((uint32_t)i, (uint32_t)j, seed);
                float jit = (hh & 0xffffff) / 16777216.0f;
                float t = tmin;
                int fine = 0;
                int guard = 0;
                while (t < tmax && guard++ < 40000) {
                    float px = cp[0] + t * d0, py = cp[1] + t * d1, pz = cp[2] + t * d2;
                    nstep++;
                    float dfar = 1e30f, hstep = 1e30f, hfar = 1e30f;
                    float e0 = 0, e1 = 0, e2 = 0, s0 = 0, s1 = 0, s2 = 0;
                    int active = 0;
                    float tnext = 1e30f;
                    for (int k = 0; k < nobj; k++) {
                        if (t < t0[k]) { if (t0[k] < tnext) tnext = t0[k]; continue; }
                        if (t > t1[k]) continue;
                        const Obj *o = objs + k;
                        active = 1;
                        const float *m = o->mat;
                        float wx = px - o->T[0], wy = py - o->T[1], wz = pz - o->T[2];
                        float iS = 1.0f / o->S;
                        float lp[3] = {(o->R[0] * wx + o->R[3] * wy + o->R[6] * wz) * iS,
                                       (o->R[1] * wx + o->R[4] * wy + o->R[7] * wz) * iS,
                                       (o->R[2] * wx + o->R[5] * wy + o->R[8] * wz) * iS};
                        float r[3], fr[9], sc[3];
                        inv_deform(o, &st[k], lp, r, fr, sc);
                        float wb = m[M_WB], wbi = m[M_WBI] > 0 ? m[M_WBI] : wb;
                        float smin = sc[0] < sc[1] ? sc[0] : sc[1];
                        if (sc[2] < smin) smin = sc[2];
                        float ws = o->S * smin;
                        float cil = m[M_KCIL] > 0 ? m[M_CILT] : 0.0f;
                        float band = 2.6f * wb + cil;
                        float d = chan_at(o, 0, r[0], r[1], r[2]);
                        if (d > band) {
                            float df = (d - band) * ws * 0.85f;
                            if (df < dfar) dfar = df;
                            if (0.6f * wb * ws < hfar) hfar = 0.6f * wb * ws;
                            continue;
                        }
                        sample(o, r, v);
                        float dim = v[6];
                        float hs;
                        if (fabsf(d) < 2.6f * wb)
                            hs = 0.6f * wb * ws;
                        else if (fabsf(dim) < 2.2f * wbi && v[7] > 0.01f && m[M_KIM] > 0 && d < 0)
                            hs = 0.75f * wbi * ws;
                        else if (d > 0)
                            hs = (cil > 0 ? fmaxf(0.6f * wb, cil * 0.11f) : 0.6f * wb) * ws;
                        else
                            hs = (m[M_STEPIN] > 0 ? m[M_STEPIN] : stepk * o->h) * ws;
                        if (hs < hstep) hstep = hs;
                    float fade = m[M_FADE];
                        float iSL = iS / m[M_LN];
                        float occ = clampf(0.5f - d / (2.0f * wb), 0.0f, 1.0f);
                        float tint = m[M_KTINT] * v[4];
                        float ct0 = 1 + tint * (m[M_CTINT] - 1), ct1 = 1 + tint * (m[M_CTINT + 1] - 1), ct2 = 1 + tint * (m[M_CTINT + 2] - 1);
                        /* membrana esterna */
                        float gm = expf(-(d * d) / (wb * wb)) * (0.5642f / wb) * iS;
                        if (gm > 1e-4f * iS) {
                            float n[3];
                            normal_w(o, 0, r, fr, sc, n);
                            float cv = fabsf(n[0] * d0 + n[1] * d1 + n[2] * d2);
                            float s2 = 1.0f - cv * cv;
                            float ang = m[M_F0] + (1.0f - m[M_F0]) * powf(s2 > 0 ? s2 : 0, m[M_PANG]);
                            float nl = n[0] * ldir[0] + n[1] * ldir[1] + n[2] * ldir[2];
                            float an = 1.0f + m[M_ANISO] * nl;
                            if (an < 0) an = 0;
                            float mem = m[M_KMEM] * gm * ang * an * (1.0f + v[9]) * fade;
                            e0 += mem * m[M_CMEM] * ct0; e1 += mem * m[M_CMEM + 1] * ct1; e2 += mem * m[M_CMEM + 2] * ct2;
                            if (m[M_KRIM] > 0) {
                                float rim = m[M_KRIM] * gm * s2 * s2 * (nl < 0 ? -nl : 0) * fade;
                                e0 += rim * m[M_CMEM] * ct0; e1 += rim * m[M_CMEM + 1] * ct1; e2 += rim * m[M_CMEM + 2] * ct2;
                            }
                            float nh = n[0] * hx + n[1] * hy + n[2] * hz;
                            if (nh > 0 && (m[M_KSPEC] > 0 || m[M_KSPEC2] > 0)) {
                                float sp = (m[M_KSPEC] * powf(nh, m[M_PSPEC]) + m[M_KSPEC2] * powf(nh, m[M_PSPEC2])) * gm * fade * (1.0f + v[9]);
                                e0 += sp; e1 += sp * 0.98f; e2 += sp * 0.95f;
                            }
                        }
                        /* membrane interne */
                        if (v[7] > 0.01f && m[M_KIM] > 0 && fabsf(dim) < 2.2f * wbi && d < 0.5f * wb) {
                            float gi = expf(-(dim * dim) / (wbi * wbi)) * (0.5642f / wbi) * iS;
                            float n[3];
                            normal_w(o, 6, r, fr, sc, n);
                            float cv = fabsf(n[0] * d0 + n[1] * d1 + n[2] * d2);
                            float s2 = 1.0f - cv * cv;
                            float ang = m[M_F0] + (1.0f - m[M_F0]) * powf(s2 > 0 ? s2 : 0, m[M_PANG]);
                            float im = m[M_KIM] * v[7] * gi * ang * occ * fade;
                            e0 += im * m[M_CIM] * ct0; e1 += im * m[M_CIM + 1] * ct1; e2 += im * m[M_CIM + 2] * ct2;
                        }
                        /* granuli */
                        if (v[1] > 0.005f && occ > 0) {
                            float gs = m[M_GS], gr = m[M_GR];
                            float gg = granule(r, gs, gr, clampf(v[1], 0.0f, 1.0f), (uint32_t)m[M_GSEED])
                                     + granule(r, gs * 0.73f, gr * 0.8f, clampf(v[1], 0.0f, 1.0f) * 0.8f, (uint32_t)m[M_GSEED] + 911u);
                            float sc_ = m[M_KSC] * gg * occ * iS * fade;
                            e0 += sc_ * m[M_CSC] * ct0; e1 += sc_ * m[M_CSC + 1] * ct1; e2 += sc_ * m[M_CSC + 2] * ct2;
                        }
                        /* riempimento e goccioline */
                        if (v[8] > 0.001f || v[5] > 0.001f) {
                            float fl = m[M_KFILL] * v[8] * occ * iSL * fade;
                            float rf = m[M_KREF] * v[5] * iSL * fade;
                            e0 += fl * m[M_CFILL] * ct0 + rf * m[M_CREF];
                            e1 += fl * m[M_CFILL + 1] * ct1 + rf * m[M_CREF + 1];
                            e2 += fl * m[M_CFILL + 2] * ct2 + rf * m[M_CREF + 2];
                        }
                        /* ciglia */
                        if (m[M_KCIL] > 0 && v[10] > 0.001f) {
                            float ct = m[M_CILT];
                            if (d > -0.5f * wb && d < ct) {
                                float s = d / ct;
                                float prof = (1 - s) * (1 - s) * (s > 0 ? 1.0f : (1 + 2 * s));
                                float an = atan2f(r[1], r[0]);
                                float wave = 0.5f + 0.5f * sinf(m[M_CILK] * r[2] + 3.0f * an - m[M_CILW]);
                                wave = wave * wave;
                                uint32_t hq = hash3((uint32_t)(int)floorf(r[2] * 0.9f + 5000), (uint32_t)(int)floorf((an + 4) * 22), 77);
                                float fib = 0.55f + 0.45f * ((hq & 1023) / 1023.0f);
                                float cl = m[M_KCIL] * v[10] * prof * (0.45f + 0.55f * wave) * fib * iS / ct * fade;
                                e0 += cl * m[M_CCIL]; e1 += cl * m[M_CCIL + 1]; e2 += cl * m[M_CCIL + 2];
                            }
                        }
                        float ab = fade * iSL;
                        s0 += ab * (m[M_A0] * occ * m[M_A0RGB] + m[M_AAMB] * v[2] + m[M_ADARK] * v[3]);
                        s1 += ab * (m[M_A0] * occ * m[M_A0RGB + 1] + m[M_AAMB + 1] * v[2] + m[M_ADARK + 1] * v[3]);
                        s2 += ab * (m[M_A0] * occ * m[M_A0RGB + 2] + m[M_AAMB + 2] * v[2] + m[M_ADARK + 2] * v[3]);
                    }
                    if (!active) {
                        if (tnext >= 1e29f) break;
                        t = tnext;
                        fine = 0;
                        continue;
                    }
                    float dt;
                    if (hstep >= 1e29f) {
                        dt = fmaxf(dfar, hfar);
                        fine = 0;
                    } else {
                        dt = hstep;
                        if (!fine) { dt *= (0.03f + jit); fine = 1; }
                        if (dfar < dt) dt = fmaxf(dfar, 0.3f * hstep);
                    }
                    if (tnext < 1e29f && t + dt > tnext && tnext > t) dt = tnext - t + 1e-6f;
                    float lum = e0 + e1 + e2;
                    if (lum > 0) {
                        L0 += Tr0 * e0 * dt; L1 += Tr1 * e1 * dt; L2 += Tr2 * e2 * dt;
                        float wl = (Tr0 + Tr1 + Tr2) * lum * dt;
                        dw += wl; dsum += wl * t;
                    }
                    if (s0 + s1 + s2 > 0) {
                        Tr0 *= expf(-s0 * dt); Tr1 *= expf(-s1 * dt); Tr2 *= expf(-s2 * dt);
                        if (Tr0 + Tr1 + Tr2 < 3e-3f) break;
                    }
                    t += dt;
                }
            }
            size_t pix = (size_t)j * W + i;
            rgb[pix * 3 + 0] = L0; rgb[pix * 3 + 1] = L1; rgb[pix * 3 + 2] = L2;
            depth[pix] = dw > 0 ? dsum / dw : 0.0f;
            if (cam[21] > 0) depth[pix] = (float)nstep;
        }
    }
}
