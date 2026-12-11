/*
 * scontro.c - variante della copertina: due scolici che si fronteggiano
 * apice contro apice (a sinistra T. saginata, a destra T. solium), con i
 * corpi che scendono dritti in diagonale e una scintilla nel punto di
 * contatto.
 *
 * L'anatomia dello scolice (corpo, ventose, rostello, uncini, rilievo) e'
 * quella di scolice.c, incluso qui sotto; questo file aggiunge la scena:
 * due istanze orientate, il collo liscio e lo strobilo a nastro piatto con
 * le proglottidi (corte e larghe vicino al collo, poi sempre piu' lunghe,
 * col margine posteriore che sporge sopra la successiva), la luce della
 * scintilla e il G-buffer della scena intera. La resa la fa componi_scontro.py.
 *
 * Uso:    ./scontro W H out.bin
 * Output: come scolice.c (stessi canali 0-17), piu'
 *   18 luce diretta della scintilla (con ombra)   19 spessore verso la scintilla
 *   e un file out.bin.txt con la posizione della scintilla sull'immagine
 *   (frazioni di larghezza e altezza).
 */
#define main scolice_main
#include "scolice.c"
#undef main

#define NCS 24

/* ------------------------------------------------------------ scena */
typedef struct {
    int sp;          /* 0 = solium (rostello e uncini), 1 = saginata */
    v3 c;            /* centro dello scolice */
    v3 ex, ey, ez;   /* assi locali nel mondo (ey verso l'apice) */
} Head;
static Head HD[2];

#define TN 240
typedef struct {
    v3 p[TN], t[TN], e1[TN], e2[TN];
    float s[TN];
    int n;
    v3 gc[TN / 10 + 1];
    float gr[TN / 10 + 1];
} Tube;
static Tube TB[2];
static v3 SPARK;

static inline v3 to_head(const Head *h, v3 p) {
    v3 q = sub(p, h->c);
    return V(dot(q, h->ex), dot(q, h->ey), dot(q, h->ez));
}
static inline v3 dir_to_head(const Head *h, v3 d) { return V(dot(d, h->ex), dot(d, h->ey), dot(d, h->ez)); }

/* asse verso l'apice a, poi rotazione attorno all'asse (roll) */
static void make_head(Head *h, int sp, v3 apex, v3 a, float roll) {
    h->sp = sp;
    h->ey = nrm(a);
    v3 z0 = nrm(sub(V(0, 0, 1), mul(h->ey, dot(V(0, 0, 1), h->ey))));
    v3 x0 = cross(h->ey, z0);
    h->ex = add(mul(x0, cosf(roll)), mul(z0, sinf(roll)));
    h->ez = cross(h->ex, h->ey);
    float top = sp == 0 ? ROST_C.y + ROST_B : TOP_Y;
    h->c = sub(apex, mul(h->ey, top));
}

/* sezione del nastro lungo l'ascissa curvilinea s (dall'attacco del collo):
 * semiassi w (larghezza) e th (spessore) */
/* il collo e' lungo: le proglottidi cominciano fuori dall'inquadratura */
static const float S_NECK = 4.6f;
static inline void tube_shape(float s, float *w, float *th) {
    /* dietro le ventose lo scolice si stringe in una breve strozzatura, poi
     * il collo, gia' un po' schiacciato, si allarga e si appiattisce piano
     * per tutta la sua lunghezza */
    float c = 1.f - sstep(0.f, 0.42f, s);
    float x = s - 0.32f, ramp = 0.5f * (x + sqrtf(x * x + 0.03f));
    float r = 0.150f + 0.125f * c;
    r *= 0.55f + 0.45f * sstep(-0.05f, 0.13f, s);    /* inizio ben dentro la testa */
    float u = fmaxf(s - S_NECK, 0.f);
    float g = sstep(-0.15f, 0.55f, s - S_NECK);
    *w = r + 0.056f * ramp + 0.20f * sstep(0.f, 1.7f, u);
    *th = r * (0.86f + 0.14f * c) - 0.030f * sstep(0.3f, 2.6f, s) - 0.04f * g;
}

/* bolle rotonde sparse del tegumento: cupole su centri casuali in 3D, una
 * per cella, presenti con probabilita' dens */
static float tub_bumps(v3 p, float dens) {
    const float cs = 0.090f;
    float qx = p.x / cs, qy = p.y / cs, qz = p.z / cs;
    int ix = (int)floorf(qx), iy = (int)floorf(qy), iz = (int)floorf(qz);
    float b = 0.f;
    for (int k = -1; k <= 1; k++)
        for (int j = -1; j <= 1; j++)
            for (int i = -1; i <= 1; i++) {
                int a = ix + i, bb = iy + j, cc = iz + k;
                if (hash3(a, bb, cc + 7919) > dens) continue;
                float cx = a + hash3(a, bb, cc + 101), cy = bb + hash3(a, bb, cc + 202), cz = cc + hash3(a, bb, cc + 303);
                float rr = 0.30f + 0.14f * hash3(a, bb, cc + 404);
                float dx = qx - cx, dy = qy - cy, dz = qz - cz;
                float t = 1.f - (dx * dx + dy * dy + dz * dz) / (rr * rr);
                if (t > 0.f) b = fmaxf(b, t * t * (3.f - 2.f * t) * (0.6f + 0.4f * hash3(a, bb, cc + 505)));
            }
    return b;
}

/* tegumento screpolato: solchi sottili lungo i bordi delle celle di Voronoi */
static float tub_cracks(v3 p) {
    const float cs = 0.055f;
    float qx = p.x / cs, qy = p.y / cs, qz = p.z / cs;
    int ix = (int)floorf(qx), iy = (int)floorf(qy), iz = (int)floorf(qz);
    float f1 = 9.f, f2 = 9.f;
    for (int k = -1; k <= 1; k++)
        for (int j = -1; j <= 1; j++)
            for (int i = -1; i <= 1; i++) {
                int a = ix + i, bb = iy + j, cc = iz + k;
                float cx = a + hash3(a, bb, cc + 611), cy = bb + hash3(a, bb, cc + 722), cz = cc + hash3(a, bb, cc + 833);
                float dx = qx - cx, dy = qy - cy, dz = qz - cz;
                float dd = sqrtf(dx * dx + dy * dy + dz * dz);
                if (dd < f1) { f2 = f1; f1 = dd; } else if (dd < f2) f2 = dd;
            }
    return 1.f - sstep(0.f, 0.10f, f2 - f1);
}
/* proglottidi: lunghezza che cresce allontanandosi dal collo */
static const float PL0 = 0.030f, PK = 0.90f;
static inline float prog_phase(float s) {
    float u = s - S_NECK;
    if (u <= 0.f) return -1.f;
    return (1.f - expf(-PK * u)) / (PK * PL0);
}

static void build_tube(Tube *tb, v3 p0, v3 d0, float length) {
    /* collo e strobilo dritti lungo l'asse dello scolice, fino a uscire
     * dall'inquadratura */
    enum { NS = 2000 };
    static v3 P[NS];
    int k = 0;
    for (int i = 0; i < NS; i++) P[k++] = add(p0, mul(d0, length * i / (NS - 1)));
    /* ricampiona ad ascissa curvilinea uniforme */
    float L[NS];
    L[0] = 0.f;
    for (int i = 1; i < k; i++) L[i] = L[i - 1] + len(sub(P[i], P[i - 1]));
    tb->n = TN;
    int j = 0;
    for (int i = 0; i < TN; i++) {
        float s = L[k - 1] * i / (TN - 1);
        while (j < k - 2 && L[j + 1] < s) j++;
        float f = (s - L[j]) / fmaxf(L[j + 1] - L[j], 1e-6f);
        tb->p[i] = add(P[j], mul(sub(P[j + 1], P[j]), f));
        tb->s[i] = s;
    }
    for (int i = 0; i < TN; i++) {
        v3 t = sub(tb->p[i < TN - 1 ? i + 1 : i], tb->p[i > 0 ? i - 1 : i]);
        tb->t[i] = nrm(t);
        /* faccia piatta verso la camera: spessore lungo z, ortogonale alla tangente */
        v3 e2 = sub(V(0, 0, 1), mul(tb->t[i], tb->t[i].z));
        tb->e2[i] = nrm(e2);
        tb->e1[i] = cross(tb->t[i], tb->e2[i]);
    }
    for (int g = 0; g * 10 < TN - 1; g++) {
        int i0 = g * 10, i1 = i0 + 10 < TN - 1 ? i0 + 10 : TN - 1;
        v3 c = mul(add(tb->p[i0], tb->p[i1]), 0.5f);
        float r = 0.f, w, th;
        for (int i = i0; i <= i1; i++) {
            tube_shape(tb->s[i], &w, &th);
            r = fmaxf(r, len(sub(tb->p[i], c)) + fmaxf(w, th) * 1.1f + 0.02f);
        }
        tb->gc[g] = c;
        tb->gr[g] = r;
    }
}

/* distanza dal nastro; *sp = ascissa curvilinea del punto piu' vicino */
static float sd_tube(const Tube *tb, v3 p, int nz, float *sp) {
    float best = 1e9f;
    int bi = -1;
    float bh = 0.f;
    int ng = (TN - 1 + 9) / 10;
    for (int g = 0; g < ng; g++) {
        if (len(sub(p, tb->gc[g])) - tb->gr[g] > best) continue;
        int i0 = g * 10, i1 = i0 + 10 < TN - 1 ? i0 + 10 : TN - 1;
        for (int i = i0; i < i1; i++) {
            v3 ab = sub(tb->p[i + 1], tb->p[i]), ap = sub(p, tb->p[i]);
            float h = clampf(dot(ap, ab) / dot(ab, ab), 0.f, 1.f);
            float d = len(sub(ap, mul(ab, h)));
            if (d < best) { best = d; bi = i; bh = h; }
        }
    }
    if (bi < 0) return 1e9f;
    if (best > 0.9f) { if (sp) *sp = 0.f; return best - 0.6f; }
    float s = tb->s[bi] + (tb->s[bi + 1] - tb->s[bi]) * bh;
    v3 c = add(tb->p[bi], mul(sub(tb->p[bi + 1], tb->p[bi]), bh));
    v3 e1 = nrm(add(tb->e1[bi], mul(sub(tb->e1[bi + 1], tb->e1[bi]), bh)));
    v3 e2 = nrm(add(tb->e2[bi], mul(sub(tb->e2[bi + 1], tb->e2[bi]), bh)));
    v3 q = sub(p, c);
    float x = dot(q, e1), y = dot(q, e2);
    float w, th;
    tube_shape(s, &w, &th);
    /* niente cilindro perfetto: larghezza che ondeggia appena e asse che
     * devia di poco, come un corpo molle */
    float sd = tb == &TB[0] ? 0.f : 2.1f;
    w *= 1.f + 0.035f * sinf(3.7f * s + sd) + 0.018f * sinf(9.3f * s + 2.f * sd);
    th *= 1.f + 0.05f * sinf(4.9f * s + 1.3f + sd);
    x -= 0.012f * sinf(2.3f * s + sd) * sstep(0.2f, 1.0f, s);
    /* il nastro ruota piano attorno al proprio asse dritto */
    float tw = (tb == &TB[0] ? 0.30f : -0.26f) * sstep(0.5f, 3.0f, s);
    float ct = cosf(tw), st = sinf(tw);
    float xr = ct * x + st * y;
    y = -st * x + ct * y;
    x = xr;
    /* proglottidi: ciascuna si allarga e si ispessisce verso il margine
     * posteriore, che sporge sopra l'inizio della successiva (margine a
     * dente di sega e gradino su tutta la faccia) */
    float ph = prog_phase(s);
    int idx = 0;
    float seg = PL0 * expf(PK * fmaxf(s - S_NECK, 0.f));
    if (ph > 0.f) {
        idx = (int)floorf(ph);
        float f = ph - idx;
        float amp = sstep(0.f, 0.35f, s - S_NECK);
        float m = sstep(0.f, 0.78f, f) - sstep(0.78f, 1.f, f);
        float jit = 0.8f + 0.4f * hash3(idx, 11, tb == &TB[0] ? 1 : 2);
        float aw = fminf(0.10f, 0.36f * seg / w) * amp * jit;
        float at = fminf(0.36f, 0.36f * seg / th) * amp * jit;
        w *= 1.f + aw * (m - 0.6f);
        th *= 1.f + at * (m - 0.6f);
    }
    float k0 = sqrtf((x / w) * (x / w) + (y / th) * (y / th));
    float k1 = sqrtf((x / (w * w)) * (x / (w * w)) + (y / (th * th)) * (y / (th * th)));
    float d = k0 * (k0 - 1.f) / fmaxf(k1, 1e-6f);
    /* il nastro e' aperto alle estremita': tappi piatti (quello iniziale sta
     * dentro la testa, quello finale fuori dall'inquadratura) */
    if (bi == 0) d = fmaxf(d, -dot(q, tb->t[0]));
    if (bi == TN - 2) d = fmaxf(d, dot(q, tb->t[TN - 1]));
    float fz = 1.f - sstep(0.03f, 0.15f, d);
    if (d < 0.15f) {
        /* piega longitudinale profonda vicino allo scolice, che divide il
         * collo in due cordoni e si spiana allontanandosi, piu' qualche
         * piega minore parallela. Fa parte della forma (anche senza rilievo
         * fine), cosi' la luce trasmessa la segue */
        float xn = x / w;
        float fold = sstep(0.12f, 0.35f, s) * (1.f - sstep(0.9f, 2.0f, s));
        float gx = (xn - 0.12f - 0.05f * sinf(3.1f * s + sd)) / 0.16f;
        d += fz * (0.022f * fold * expf(-gx * gx) + 0.0035f * fold * sinf(xn * 11.f + 2.f * vnoise(mul(p, 5.f)) + sd));
    }
    if (nz && d < 0.15f) {
        float d0 = d;
        /* vicino allo scolice il collo e' liscio, con pieghe morbide; piu'
         * in la' compaiono bolle rotonde sparse e poi il tegumento si screpola */
        float rug = 1.f - 0.65f * sstep(0.10f, 0.55f, s);
        d += rug * 0.0045f * (vnoise(mul(p, 14.f)) - 0.5f) + 0.0007f * (vnoise(mul(p, 80.f)) - 0.5f) +
             0.00035f * (vnoise(mul(p, 230.f)) - 0.5f);
        float e = 2.f * vnoise(mul(add(p, V(1.3f, 4.1f, 0.7f)), 20.f)) - 1.f;
        d += rug * 0.0045f * (1.f - (sqrtf(e * e + 0.04f) - 0.2f) / 0.82f);
        /* rughe trasversali fini dove il collo si attacca */
        float wv = 0.4f + 0.6f * vnoise(mul(p, 7.f));
        d += wv * 0.0011f * sinf(s * 190.f + 4.f * vnoise(mul(p, 9.f))) * sstep(0.25f, 0.45f, s) *
             (1.f - sstep(0.6f, 0.9f, s));
        if (d0 < 0.03f && s > 0.5f) {
            float dens = 0.12f + 0.40f * sstep(0.7f, 2.2f, s);
            d -= 0.0105f * tub_bumps(p, dens) * sstep(0.5f, 0.9f, s);
            float ck = sstep(1.5f, 2.4f, s);
            if (ck > 0.f) d += 0.0028f * ck * tub_cracks(p);
        }
        /* poro genitale sul margine, alternato in modo irregolare, nelle
         * proglottidi piu' grandi */
        if (ph > 0.f && w > 0.33f) {
            float side = hash3(idx, 7, 3) > 0.5f ? 1.f : -1.f;
            float f = ph - idx;
            float ds = (f - 0.55f) * seg;
            float dx = x - side * w * 0.97f;
            d += 0.010f * expf(-(dx * dx + ds * ds + y * y * 0.3f) / (0.018f * 0.018f));
        }
        d = d0 + (d - d0) * fz;
    }
    if (sp) *sp = s;
    return d;
}

/* parti: 0 nastro sx, 1 testa sx, 2 nastro dx, 3 testa dx */
typedef struct { int part; float s, ht; } Hit;

/* corpo dello scolice; gli uncini a parte in *dk (1e9 per la saginata),
 * perche' il raccordo fra le due teste non li impasti col tessuto */
static float sd_head(const Head *h, v3 pw, int nz, float *ht, float *dk) {
    v3 p = to_head(h, pw);
    float r = len(p);
    *dk = 1e9f;
    /* stima grossolana solo lontano: deve restare sopra il raggio dei
     * raccordi (FUSE_K, 0.12 col collo), altrimenti il suo salto a r = soglia
     * diventa una piega sottile sull'altra testa */
    if (r > 1.25f) { *dk = r - 0.9f; return r - 0.9f; }
    float d;
    if (h->sp == 1) {
        /* saginata: niente rostello, e l'apice schiacciato invece che a
         * cupola: la parte centrale alta del corpo e' compressa in verticale
         * (deformazione del dominio, nulla dove stanno le ventose), e la
         * distanza e' corretta per lo stiramento locale */
        float rxz = sqrtf(p.x * p.x + p.z * p.z);
        /* la zona schiacciata arriva piu' in fuori tra le ventose (wa = 1)
         * che verso le ventose (wa = 0, sulle diagonali), cosi' i loro bordi
         * restano tondi */
        float c4 = 0.f;
        if (rxz > 1e-4f) { float cx = p.x / rxz, cz = p.z / rxz, c2 = cx * cx - cz * cz; c4 = 2.f * c2 * c2 - 1.f; }
        float wa = 0.5f + 0.5f * c4;
        const float kq = 12.0f;
        float r0 = 0.15f + 0.07f * wa, r1 = 0.32f + 0.08f * wa;
        /* e limitato: sopra la testa lo spostamento resta costante, cosi' la
         * correzione della distanza non cresce senza fine lontano (una
         * distanza troppo sottostimata ferma la marcia su superfici finte) */
        float e = fminf(fmaxf(p.y - 0.12f, 0.f), 0.30f), wr = 1.f - sstep(r0, r1, rxz);
        v3 pb = V(p.x, p.y + kq * wr * e * e, p.z);
        /* correzione della distanza per lo stiramento: in verticale e di lato,
         * dove wr cambia col raggio e con l'angolo (solo nella transizione) */
        float t = fminf(fmaxf((rxz - r0) / (r1 - r0), 0.f), 1.f);
        float gw = 6.f * t * (1.f - t) / (r1 - r0) * (1.f + 2.f * 0.15f / fmaxf(rxz, 0.05f));
        d = sd_body(pb, 0) / (1.f + 2.f * kq * wr * e + kq * e * e * gw);
    } else {
        d = sd_body(p, 0);
    }
    /* il collo tozzo del modello singolo e' tagliato sotto le ventose: da
     * li' continua il nastro, che si stringe nel collo vero */
    d = smax(d, -(p.y + 0.36f), 0.10f);
    if (h->sp == 0) d = smin(d, sd_rost(p), 0.06f);
    /* il rilievo si spegne piano invece che a soglia: testa e nastro sono
     * fusi con smin largo, e un salto qui diventerebbe una cresta sottile */
    if (nz && d < 0.15f) d += detail(p) * (1.f - sstep(0.03f, 0.15f, d));
    if (h->sp == 0) {
        float t = 0.f;
        float dh = sd_hooks_t(p, &t);
        if (nz && dh < 0.01f) dh += hook_detail(p);
        if (ht) *ht = dh < d ? t : -1.f;
        *dk = dh;
    }
    return d;
}

/* le due teste si compenetrano appena e sono unite con un raccordo morbido,
 * come se si stessero fondendo */
static const float FUSE_K = 0.16f;
static float scene(v3 p, int nz, Hit *hit) {
    float best = 1e9f, db[2], hk = 1e9f;
    for (int k = 0; k < 2; k++) {
        float s = 0.f, t = -1.f, dk;
        float dt = sd_tube(&TB[k], p, nz, &s);
        float dh = sd_head(&HD[k], p, nz, &t, &dk);
        float d = smin(dh, dt, 0.12f);
        db[k] = d;
        hk = fminf(hk, dk);
        float dd = fminf(d, dk);
        if (dd < best) {
            best = dd;
            if (hit) { hit->part = fminf(dh, dk) < dt ? 2 * k + 1 : 2 * k; hit->s = s; hit->ht = t; }
        }
    }
    return smin(smin(db[0], db[1], FUSE_K), hk, 0.010f);
}
static inline float smap(v3 p) { return scene(p, 1, 0); }
static inline float smap0(v3 p) { return scene(p, 0, 0); }

static v3 s_normal(v3 p) {
    const float e = 0.0004f;
    v3 k1 = V(1, -1, -1), k2 = V(-1, -1, 1), k3 = V(-1, 1, -1), k4 = V(1, 1, 1);
    v3 n = add(add(mul(k1, smap(add(p, mul(k1, e)))), mul(k2, smap(add(p, mul(k2, e))))),
               add(mul(k3, smap(add(p, mul(k3, e)))), mul(k4, smap(add(p, mul(k4, e))))));
    return nrm(n);
}
static float s_ao(v3 p, v3 n) {
    float occ = 0.f, sca = 1.f;
    for (int i = 0; i < 6; i++) {
        float h = 0.006f + 0.028f * i;
        occ += (h - smap(add(p, mul(n, h)))) * sca;
        sca *= 0.8f;
    }
    return clampf(1.f - 3.0f * occ, 0.f, 1.f);
}
static float s_shadow(v3 ro, v3 rd, float k, float jit, float tmax) {
    float res = 1.f, t = 0.012f + 0.012f * jit, ph = 1e10f;
    for (int i = 0; i < 260 && t < tmax; i++) {
        v3 p = add(ro, mul(rd, t));
        if (fabsf(p.x) > 4.f || p.z > 1.6f || p.z < -5.f || p.y > 1.6f) break;
        float h = smap0(p);
        float y = h * h / (2.f * ph), d = sqrtf(fmaxf(h * h - y * y, 0.f));
        res = fminf(res, k * d / fmaxf(1e-4f, t - y));
        ph = h;
        if (res < 0.001f) break;
        t += clampf(h, 0.002f, 0.08f) * (0.75f + 0.25f * jit);
    }
    res = clampf(res, 0.f, 1.f);
    return res * res * (3.f - 2.f * res);
}
static float s_chord(v3 p, v3 n, v3 L) {
    if (dot(n, L) > 0.3f) return 0.f;
    v3 q = sub(p, mul(n, 0.004f));
    /* sulle bolle del collo il punto puo' stare fuori dalla superficie senza
     * rilievo: lo si riporta dentro, altrimenti la corda risulta nulla e la
     * bolla si accende come trasparente */
    float d0 = smap0(q);
    if (d0 > 0.f) q = sub(q, mul(n, fminf(d0, 0.03f) + 0.003f));
    float t = 0.f;
    for (int i = 0; i < 80; i++) {
        float d = smap0(add(q, mul(L, t)));
        if (d > 0.f) break;
        t += fmaxf(-d, 0.003f);
        if (t > 0.6f) break;
    }
    return fminf(t, 0.6f);
}
static float s_embedded(const Head *h, v3 pw, v3 rdw) {
    v3 p = to_head(h, pw), r = dir_to_head(h, rdw);
    if (len(sub(p, ROST_C)) > SH_MAX + 0.05f) return 0.f;
    float v = 0.f;
    for (int k = 1; k <= 14; k++) {
        float dep = 0.004f * k;
        float dh = sd_hooks(add(p, mul(r, dep)));
        v = fmaxf(v, sstep(0.003f, -0.003f, dh) * expf(-dep / 0.022f));
    }
    return v;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "uso: %s W H out.bin\n", argv[0]);
        return 1;
    }
    int W = atoi(argv[1]), H = atoi(argv[2]);
    SP = 1;   /* sd_body senza rostello: lo aggiunge sd_head dove serve */
    init();

    /* le due teste: assi in diagonale verso il centro e in su, un po' verso
     * la camera; i corpi scendono dritti lungo gli stessi assi (una V
     * rovesciata). Tra gli apici resta uno spiraglio per la scintilla */
    /* assi a 30 gradi dalla verticale (in proiezione sullo schermo restano
     * fra 29 e 31). Cosi' dritte le teste si toccano di fianco prima che con
     * gli apici: la distanza tra gli apici e' quella che le fa compenetrare
     * di 0.04 al massimo (misurato col campionamento della SDF); il resto lo
     * fa il raccordo di scene() */
    const float tilt = 30.f * (float)M_PI / 180.f, gap = 0.261f;
    v3 hz0 = nrm(V(0.58f, 0.f, 0.36f)), hz1 = nrm(V(-0.55f, 0.f, 0.44f));
    v3 a0 = V(sinf(tilt) * hz0.x, cosf(tilt), sinf(tilt) * hz0.z);
    v3 a1 = V(sinf(tilt) * hz1.x, cosf(tilt), sinf(tilt) * hz1.z);
    make_head(&HD[0], 1, V(-gap, 0.32f, 0.05f), a0, 0.50f);
    make_head(&HD[1], 0, V(gap, 0.32f, 0.05f), a1, -0.50f);
    SPARK = V(0.f, 0.f, 0.f);   /* posta dopo la camera, sul raccordo */
    for (int k = 0; k < 2; k++) {
        const Head *h = &HD[k];
        v3 p0 = add(h->c, mul(h->ey, -0.25f));
        build_tube(&TB[k], p0, mul(h->ey, -1.f), 6.f);
    }

    /* camera un po' dall'alto, quanto basta per vedere la corona di uncini */
    const char *ev = getenv("ELEV"), *fv = getenv("FOV"), *ty = getenv("TGTY");
    const float elev = (ev ? atof(ev) : 26.f) * (float)M_PI / 180.f, dist = 9.f;
    const float fov = (fv ? atof(fv) : 12.1f) * (float)M_PI / 180.f;
    v3 ta = V(0.f, ty ? atof(ty) : 0.0f, 0.f);
    v3 ro = V(0.f, ta.y + dist * sinf(elev), dist * cosf(elev));
    v3 fw = nrm(sub(ta, ro));
    v3 rt = nrm(cross(fw, V(0, 1, 0)));
    v3 up = cross(rt, fw);
    float tf = tanf(0.5f * fov), asp = (float)W / H;

    /* la scintilla sta davanti al raccordo fra le teste: dal centro della
     * zona di contatto si va verso la camera finche' si esce dal tessuto */
    {
        v3 c0 = V(0.022f, -0.06f, -0.06f), dv = nrm(sub(ro, c0));
        float t = 0.f;
        while (t < 2.f && smap0(add(c0, mul(dv, t))) < 0.035f) t += 0.004f;
        SPARK = add(c0, mul(dv, t));
        fprintf(stderr, "scintilla %.3f %.3f %.3f\n", SPARK.x, SPARK.y, SPARK.z);
    }

    /* luci (direzioni verso la luce): due key da dietro in alto, fill frontale */
    v3 L[3] = {nrm(V(-0.75f, 0.60f, -0.25f)), nrm(V(0.75f, 0.60f, -0.25f)), nrm(V(0.f, 0.45f, 0.90f))};
    /* il riempimento frontale e' una luce grande: ombre molto morbide */
    float shk[3] = {3.f, 3.f, 1.6f};

    float *buf = calloc((size_t)W * H * NCS, sizeof(float));
    v3 bmin = V(-4.f, -6.f, -5.f), bmax = V(4.f, 1.6f, 1.6f);

#pragma omp parallel for schedule(dynamic, 2)
    for (int j = 0; j < H; j++) {
        for (int i = 0; i < W; i++) {
            float sx = (2.f * (i + 0.5f) / W - 1.f) * tf * asp;
            float sy = (1.f - 2.f * (j + 0.5f) / H) * tf;
            v3 rd = nrm(add(fw, add(mul(rt, sx), mul(up, sy))));
            float *o = buf + ((size_t)j * W + i) * NCS;
            float t0, t1;
            if (!box_hit(ro, rd, bmin, bmax, &t0, &t1)) continue;
            float t = t0;
            int hit = 0;
            for (int s = 0; s < 900 && t < t1; s++) {
                float d = smap(add(ro, mul(rd, t)));
                if (d < 0.0003f) { hit = 1; break; }
                t += d * (d < 0.03f ? 0.45f : 0.85f);
            }
            if (!hit) continue;
            v3 p = add(ro, mul(rd, t));
            v3 n = s_normal(p);
            v3 ps = add(p, mul(n, 0.006f));
            /* le ombre si calcolano sulla forma senza rilievo: nelle pieghe del
             * tegumento il punto di partenza puo' finirci dentro e l'ombra
             * diventa una chiazza scura. Lo si riporta appena fuori */
            float h0 = smap0(ps);
            if (h0 < 0.006f) ps = add(ps, mul(n, 0.006f - h0));
            float jit = hash3(i, j, 7);
            Hit hi = {0, 0.f, -1.f};
            scene(p, 1, &hi);
            o[0] = 1.f;
            o[1] = n.x; o[2] = n.y; o[3] = n.z;
            o[4] = s_ao(p, n);
            for (int k = 0; k < 3; k++)
                o[5 + k] = dot(n, L[k]) > -0.2f ? s_shadow(ps, L[k], shk[k], jit, 4.f) : 0.f;
            float hookw = 0.f, cav = 0.f, dep = 0.f;
            if (hi.part == 1 || hi.part == 3) {
                const Head *h = &HD[hi.part == 1 ? 0 : 1];
                v3 pl = to_head(h, p);
                if (h->sp == 0) hookw = sstep(0.004f, -0.004f, sd_hooks(pl) - sd_body(pl, 1));
                for (int k = 0; k < 4; k++) {
                    float in = fmaxf(sstep(0.012f, -0.002f, sd_dish(pl, k)), sstep(0.010f, -0.002f, sd_aperture(pl, k)));
                    cav = fmaxf(cav, in);
                    dep = fmaxf(dep, in * clampf((RIM_r * SUCK_S[k] - dot(sub(pl, SUCK_C[k]), SUCK_N[k])) / 0.13f, 0.f, 1.f));
                }
                o[12] = 0.65f * vnoise(mul(pl, 7.f)) + 0.35f * vnoise(mul(pl, 19.f));
                o[16] = (h->sp == 0 && hookw < 0.5f) ? s_embedded(h, p, rd) : 0.f;
                o[17] = hookw > 0.f ? fmaxf(hi.ht, 0.f) : 0.f;
            } else {
                o[12] = 0.65f * vnoise(mul(p, 7.f)) + 0.35f * vnoise(mul(p, 19.f));
            }
            o[8] = hookw;
            o[9] = cav;
            /* canale 10: distanza lungo il corpo dall'attacco del collo, in
             * negativo (0 sulla testa), per spegnere il nastro verso il basso */
            o[10] = (hi.part == 0 || hi.part == 2) ? -hi.s : 0.f;
            o[11] = dep;
            o[13] = t;
            /* la luce trasmessa dipende dalla forma, non dalle micro-pieghe del
             * tegumento: corda e peso si calcolano con la normale della forma
             * senza rilievo (canali 20-22), altrimenti il tessuto si accende a
             * chiazze */
            v3 n0;
            {
                const float e = 0.002f;
                v3 k1 = V(1, -1, -1), k2 = V(-1, -1, 1), k3 = V(-1, 1, -1), k4 = V(1, 1, 1);
                n0 = nrm(add(add(mul(k1, smap0(add(p, mul(k1, e)))), mul(k2, smap0(add(p, mul(k2, e))))),
                             add(mul(k3, smap0(add(p, mul(k3, e)))), mul(k4, smap0(add(p, mul(k4, e)))))));
            }
            o[20] = n0.x; o[21] = n0.y; o[22] = n0.z;
            o[14] = s_chord(p, n0, L[0]);
            o[15] = s_chord(p, n0, L[1]);
            /* scintilla: luce puntiforme calda, con ombra e trasparenza */
            v3 ls = sub(SPARK, p);
            float dl = len(ls);
            ls = mul(ls, 1.f / dl);
            float ndl = dot(n, ls);
            /* senza caduta: la distanza (canale 23) la applica il compositore,
             * cosi' l'ampiezza della luce si regola senza rifare il render */
            o[18] = ndl > -0.2f ? fmaxf(ndl, 0.f) * s_shadow(ps, ls, 6.f, jit, dl - 0.02f) : 0.f;
            o[19] = dl < 0.9f ? s_chord(p, n0, ls) : 0.6f;
            o[23] = dl;
        }
    }

    FILE *f = fopen(argv[3], "wb");
    int hdr[3] = {W, H, NCS};
    fwrite(hdr, sizeof(int), 3, f);
    float meta[12];
    for (int k = 0; k < 3; k++) { meta[3 * k] = L[k].x; meta[3 * k + 1] = L[k].y; meta[3 * k + 2] = L[k].z; }
    meta[9] = elev;
    meta[10] = fov;
    meta[11] = dist;
    fwrite(meta, sizeof(float), 12, f);
    fwrite(buf, sizeof(float), (size_t)W * H * NCS, f);
    fclose(f);
    free(buf);

    /* posizione della scintilla sull'immagine */
    v3 q = sub(SPARK, ro);
    float zc = dot(q, fw);
    float u = dot(q, rt) / zc / (tf * asp), v = dot(q, up) / zc / tf;
    char name[1024];
    snprintf(name, sizeof name, "%s.txt", argv[3]);
    FILE *g = fopen(name, "w");
    fprintf(g, "%f %f\n", 0.5f * (u + 1.f), 0.5f * (1.f - v));
    fclose(g);
    return 0;
}
