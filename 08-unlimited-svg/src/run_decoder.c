/* run_decoder.c - Part 2 (decoder) host harness for the Unlimited-SVG bare-metal port.
 *
 * Loads a UVS1 weights file + .cfg, reads a prompt file of positions
 * (token ids or raw f32 vectors, i.e. the 1057 x 1280 image embeddings produced
 * by Part 1 / DeepEncoder), runs the 12-layer DeepSeek-V2-MoE decoder with
 * causal attention over the prompt, and writes the last-position logits.
 *
 * M2 status: all matvec / norm / activation / router kernels are the NASM
 * kernels in asm/kernels.asm; the layer orchestration + attention here is the
 * temporary C driver that M3 folds into asm/decoder.asm.
 *
 * build: see Makefile   run: ./bin/run_decoder tiny.uvs tiny.prompt out.bin
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>

#define MAX_LAYERS 64
#define MAX_EXPERTS 256

/* ---- asm kernels (asm/kernels.asm) ---- */
extern void uvs_gemv_f32(float *out, const float *x, const float *W, uint64_t out_dim, uint64_t in_dim);
extern void uvs_gemv_q8_0(float *out, const float *x, const void *W, uint64_t out_dim, uint64_t in_dim);
extern void uvs_gemv_q4_0(float *out, const float *x, const void *W, uint64_t out_dim, uint64_t in_dim);
extern void uvs_gemv_q4_0x(float *out, const float *x, const void *W, uint64_t out_dim, uint64_t in_dim);
extern void uvs_rmsnorm(float *out, const float *x, const float *w, uint64_t n, float eps);
extern void uvs_silu_mul(float *out, const float *gate, const float *up, uint64_t n);
extern void uvs_add(float *out, const float *a, const float *b, uint64_t n);
extern void uvs_embed_row(float *out, const void *table, uint64_t token_id, uint64_t dim, uint32_t dtype);
extern void uvs_softmax(float *out, const float *x, uint64_t n);
extern void uvs_topk(uint32_t *idx, float *wt, float *probs, uint64_t n, uint64_t k);
extern uint64_t uvs_argmax(const float *x, uint64_t n);

static void die(const char *m) { fprintf(stderr, "run_decoder: %s\n", m); exit(1); }

typedef struct __attribute__((packed)) {
    char magic[4];
    uint32_t version, n_tensors, table_off;
    uint64_t data_off, flags, file_size;
    uint8_t rsv[24];
} Hdr;

typedef struct __attribute__((packed)) {
    char name[72];
    uint32_t dtype, ndim;
    uint32_t dims[4];
    uint64_t offset, nbytes, r0, r1;
} Ent;

typedef struct { uint32_t dtype; uint64_t n[4]; uint32_t ndim; const uint8_t *data; } Tn;

static const uint8_t *g_map;
static size_t g_size;
static Hdr g_hdr;

static void *map_file(const char *path, size_t *sz, int *fd_out) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) die("cannot open file");
    struct stat st;
    if (fstat(fd, &st)) die("fstat failed");
    void *p = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) die("mmap failed");
    *sz = st.st_size;
    if (fd_out) *fd_out = fd; else close(fd);
    return p;
}

static Tn find_t(const char *name) {
    const Ent *tab = (const Ent *)(g_map + g_hdr.table_off);
    for (uint32_t i = 0; i < g_hdr.n_tensors; i++) {
        if (strncmp(tab[i].name, name, 72) == 0) {
            Tn t;
            t.dtype = tab[i].dtype;
            t.ndim = tab[i].ndim;
            for (int k = 0; k < 4; k++) t.n[k] = tab[i].dims[k];
            t.data = g_map + tab[i].offset;
            return t;
        }
    }
    fprintf(stderr, "run_decoder: missing tensor %s\n", name);
    exit(1);
}

/* ---- cfg (key=value text) ---- */
typedef struct {
    int hidden, n_layers, n_heads, vocab, n_experts, top_k;
    float eps, rope_theta, routed_scaling;
    int norm_topk_prob;
} Cfg;

static int cfg_get(const char *path, const char *key, char *out, size_t n) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    char line[256];
    int found = 0;
    size_t kl = strlen(key);
    while (fgets(line, sizeof line, f)) {
        if (strncmp(line, key, kl) == 0 && line[kl] == '=') {
            char *v = line + kl + 1;
            v[strcspn(v, "\r\n")] = 0;
            snprintf(out, n, "%s", v);
            found = 1;
            break;
        }
    }
    fclose(f);
    return found;
}

typedef struct {
    Tn in_ln, post_ln, q, k, v, o;
    int is_moe;
    Tn gate, up, down;      /* dense layer */
    Tn router, sh_gate, sh_up, sh_down;
    Tn ex_gate[MAX_EXPERTS], ex_up[MAX_EXPERTS], ex_down[MAX_EXPERTS];
} Layer;

typedef struct {
    Tn tok_emb, lm_head, norm;
    Layer L[MAX_LAYERS];
} Model;

static void resolve(Model *m, const Cfg *c) {
    char nm[128];
    m->tok_emb = find_t("model.embed_tokens.weight");
    m->lm_head = find_t("lm_head.weight");
    m->norm = find_t("model.norm.weight");
    if (m->tok_emb.n[0] != (uint64_t)c->vocab || m->tok_emb.n[1] != (uint64_t)c->hidden)
        die("embed shape != cfg");
    for (int l = 0; l < c->n_layers; l++) {
        Layer *L = &m->L[l];
#define GET(fld, fmt) do { snprintf(nm, sizeof nm, fmt, l); L->fld = find_t(nm); } while (0)
        GET(in_ln, "model.layers.%d.input_layernorm.weight");
        GET(post_ln, "model.layers.%d.post_attention_layernorm.weight");
        GET(q, "model.layers.%d.self_attn.q_proj.weight");
        GET(k, "model.layers.%d.self_attn.k_proj.weight");
        GET(v, "model.layers.%d.self_attn.v_proj.weight");
        GET(o, "model.layers.%d.self_attn.o_proj.weight");
        snprintf(nm, sizeof nm, "model.layers.%d.mlp.gate.weight", l);
        L->is_moe = 0;
        {
            /* router tensor exists iff layer is MoE */
            int found = 0;
            const Ent *tab = (const Ent *)(g_map + g_hdr.table_off);
            for (uint32_t i = 0; i < g_hdr.n_tensors; i++)
                if (strncmp(tab[i].name, nm, 72) == 0) { found = 1; break; }
            L->is_moe = found;
        }
        if (!L->is_moe) {
            GET(gate, "model.layers.%d.mlp.gate_proj.weight");
            GET(up, "model.layers.%d.mlp.up_proj.weight");
            GET(down, "model.layers.%d.mlp.down_proj.weight");
        } else {
            L->router = find_t(nm);
            GET(sh_gate, "model.layers.%d.mlp.shared_experts.gate_proj.weight");
            GET(sh_up, "model.layers.%d.mlp.shared_experts.up_proj.weight");
            GET(sh_down, "model.layers.%d.mlp.shared_experts.down_proj.weight");
            if (c->n_experts > MAX_EXPERTS) die("too many experts");
            for (int e = 0; e < c->n_experts; e++) {
                snprintf(nm, sizeof nm, "model.layers.%d.mlp.experts.%d.gate_proj.weight", l, e);
                L->ex_gate[e] = find_t(nm);
                snprintf(nm, sizeof nm, "model.layers.%d.mlp.experts.%d.up_proj.weight", l, e);
                L->ex_up[e] = find_t(nm);
                snprintf(nm, sizeof nm, "model.layers.%d.mlp.experts.%d.down_proj.weight", l, e);
                L->ex_down[e] = find_t(nm);
            }
        }
#undef GET
    }
}

static void matvec(const Tn *w, const float *x, float *y) {
    switch (w->dtype) {
    case 0: uvs_gemv_f32(y, x, (const float *)w->data, w->n[0], w->n[1]); break;
    case 3: uvs_gemv_q8_0(y, x, w->data, w->n[0], w->n[1]); break;
    case 4: uvs_gemv_q4_0(y, x, w->data, w->n[0], w->n[1]); break;
    case 5: uvs_gemv_q4_0x(y, x, w->data, w->n[0], w->n[1]); break;
    default: die("unsupported weight dtype for matvec");
    }
}

static void mlp3(const Tn *g, const Tn *u, const Tn *d, const float *x, float *out,
                 float *gb, float *ub, float *ab) {
    uint64_t inter = g->n[0];
    matvec(g, x, gb);
    matvec(u, x, ub);
    uvs_silu_mul(ab, gb, ub, inter);
    matvec(d, ab, out);
}

static void rope(float *vec, int pos, int n_heads, int head_dim, float theta,
                 const float *inv_freq) {
    int half = head_dim / 2;
    for (int h = 0; h < n_heads; h++) {
        float *x = vec + (size_t)h * head_dim;
        for (int i = 0; i < half; i++) {
            float ang = (float)pos * inv_freq[i];
            float c = cosf(ang), s = sinf(ang);
            float x0 = x[i], x1 = x[i + half];
            x[i] = x0 * c - x1 * s;
            x[i + half] = x1 * c + x0 * s;
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s model.uvs prompt.bin out_logits.bin\n", argv[0]);
        return 2;
    }
    int fd;
    g_map = map_file(argv[1], &g_size, &fd);
    memcpy(&g_hdr, g_map, sizeof g_hdr);
    if (memcmp(g_hdr.magic, "UVS1", 4) || g_hdr.version != 1) die("not a UVS1 file");

    char cfgpath[512];
    snprintf(cfgpath, sizeof cfgpath, "%s.cfg", argv[1]);
    Cfg c;
    char val[64];
#define CFG_INT(k, fld) do { if (!cfg_get(cfgpath, k, val, sizeof val)) die("cfg missing " k); c.fld = atoi(val); } while (0)
#define CFG_FLT(k, fld) do { if (!cfg_get(cfgpath, k, val, sizeof val)) die("cfg missing " k); c.fld = strtof(val, NULL); } while (0)
    CFG_INT("hidden", hidden);
    CFG_INT("n_layers", n_layers);
    CFG_INT("n_heads", n_heads);
    CFG_INT("vocab", vocab);
    CFG_INT("n_experts", n_experts);
    CFG_INT("top_k", top_k);
    CFG_FLT("eps", eps);
    CFG_FLT("rope_theta", rope_theta);
    CFG_FLT("routed_scaling", routed_scaling);
    CFG_INT("norm_topk_prob", norm_topk_prob);
    if (c.n_layers > MAX_LAYERS) die("n_layers > MAX_LAYERS");

    Model *m = calloc(1, sizeof *m);
    resolve(m, &c);

    const int H = c.hidden;
    /* ---- prompt ---- */
    size_t psz;
    int pfd;
    const uint8_t *pm = map_file(argv[2], &psz, &pfd);
    uint32_t L;
    memcpy(&L, pm, 4);
    size_t off = 4;
    float *X = malloc((size_t)L * H * sizeof(float));
    for (uint32_t p = 0; p < L; p++) {
        uint32_t kind;
        memcpy(&kind, pm + off, 4); off += 4;
        if (kind == 0) {
            uint32_t tok;
            memcpy(&tok, pm + off, 4); off += 4;
            if ((int)tok >= c.vocab) die("token id out of range");
            if (m->tok_emb.dtype == 0)
                uvs_embed_row(X + (size_t)p * H, m->tok_emb.data, tok, H, 0);
            else if (m->tok_emb.dtype == 3)
                uvs_embed_row(X + (size_t)p * H, m->tok_emb.data, tok, H, 3);
            else die("embed dtype must be f32 or q8_0");
        } else {
            memcpy(X + (size_t)p * H, pm + off, (size_t)H * 4); off += (size_t)H * 4;
        }
    }

    const int hd = H / c.n_heads;
    const float attn_scale = 1.0f / sqrtf((float)hd);
    float *inv_freq = malloc(sizeof(float) * hd / 2);
    for (int i = 0; i < hd / 2; i++)
        inv_freq[i] = powf(c.rope_theta, -2.0f * (float)i / (float)hd);

    float *kcache = calloc((size_t)c.n_layers * L * H, sizeof(float));
    float *vcache = calloc((size_t)c.n_layers * L * H, sizeof(float));
    float *h = malloc(sizeof(float) * H);
    float *q = malloc(sizeof(float) * H), *k = malloc(sizeof(float) * H), *v = malloc(sizeof(float) * H);
    float *attnv = malloc(sizeof(float) * H), *proj = malloc(sizeof(float) * H);
    float *y = malloc(sizeof(float) * H);
    float *tmp = malloc(sizeof(float) * H);
    int max_inter = 1;
    for (int l = 0; l < c.n_layers; l++) {
        const Tn *gs[2] = { m->L[l].is_moe ? &m->L[l].sh_gate : &m->L[l].gate,
                            m->L[l].is_moe ? &m->L[l].ex_gate[0] : &m->L[l].gate };
        for (int j = 0; j < 2; j++) if ((int)gs[j]->n[0] > max_inter) max_inter = gs[j]->n[0];
    }
    float *gb = malloc(sizeof(float) * max_inter), *ub = malloc(sizeof(float) * max_inter);
    float *ab = malloc(sizeof(float) * max_inter);
    float *rlog = malloc(sizeof(float) * c.n_experts), *rprob = malloc(sizeof(float) * c.n_experts);
    uint32_t ridx[64]; float rwt[64];
    float *scores = malloc(sizeof(float) * L);
    if (c.top_k > 64) die("top_k > 64");

    FILE *dumpf = getenv("UVS_DUMP") ? fopen(getenv("UVS_DUMP"), "wb") : NULL;
    for (uint32_t p = 0; p < L; p++) {
        float *x = X + (size_t)p * H;
        for (int l = 0; l < c.n_layers; l++) {
            Layer *Ly = &m->L[l];
            float *kc = kcache + ((size_t)l * L + p) * H;
            float *vc = vcache + ((size_t)l * L + p) * H;

            uvs_rmsnorm(h, x, (const float *)Ly->in_ln.data, H, c.eps);
            matvec(&Ly->q, h, q);
            matvec(&Ly->k, h, k);
            matvec(&Ly->v, h, v);
            rope(q, (int)p, c.n_heads, hd, c.rope_theta, inv_freq);
            rope(k, (int)p, c.n_heads, hd, c.rope_theta, inv_freq);
            memcpy(kc, k, (size_t)H * 4);
            memcpy(vc, v, (size_t)H * 4);

            for (int hh = 0; hh < c.n_heads; hh++) {
                const float *qh = q + (size_t)hh * hd;
                float best = -1e30f;
                for (uint32_t t = 0; t <= p; t++) {
                    const float *kt = kcache + ((size_t)l * L + t) * H + (size_t)hh * hd;
                    float s = 0;
                    for (int d = 0; d < hd; d++) s += qh[d] * kt[d];
                    s *= attn_scale;
                    scores[t] = s;
                    if (s > best) best = s;
                }
                float sum = 0;
                for (uint32_t t = 0; t <= p; t++) { scores[t] = expf(scores[t] - best); sum += scores[t]; }
                for (int d = 0; d < hd; d++) {
                    float acc = 0;
                    for (uint32_t t = 0; t <= p; t++) {
                        const float *vt = vcache + ((size_t)l * L + t) * H + (size_t)hh * hd;
                        acc += scores[t] * vt[d];
                    }
                    attnv[(size_t)hh * hd + d] = acc / sum;
                }
            }
            matvec(&Ly->o, attnv, proj);
            uvs_add(x, x, proj, H);

            uvs_rmsnorm(h, x, (const float *)Ly->post_ln.data, H, c.eps);
            if (!Ly->is_moe) {
                mlp3(&Ly->gate, &Ly->up, &Ly->down, h, y, gb, ub, ab);
            } else {
                matvec(&Ly->router, h, rlog);
                uvs_softmax(rprob, rlog, c.n_experts);
                uvs_topk(ridx, rwt, rprob, c.n_experts, c.top_k);
                if (c.norm_topk_prob) {
                    float s = 0;
                    for (int t = 0; t < c.top_k; t++) s += rwt[t];
                    for (int t = 0; t < c.top_k; t++) rwt[t] = rwt[t] / (s + 1e-20f) * c.routed_scaling;
                } else {
                    for (int t = 0; t < c.top_k; t++) rwt[t] *= c.routed_scaling;
                }
                memset(y, 0, (size_t)H * 4);
                for (int t = 0; t < c.top_k; t++) {
                    int e = (int)ridx[t];
                    mlp3(&Ly->ex_gate[e], &Ly->ex_up[e], &Ly->ex_down[e], h, tmp, gb, ub, ab);
                    float w = rwt[t];
                    for (int i = 0; i < H; i++) y[i] += w * tmp[i];
                }
                mlp3(&Ly->sh_gate, &Ly->sh_up, &Ly->sh_down, h, tmp, gb, ub, ab);
                for (int i = 0; i < H; i++) y[i] += tmp[i];
            }
            uvs_add(x, x, y, H);
            if (dumpf) { fwrite(x, 4, H, dumpf); }
        }
    }
    if (dumpf) fclose(dumpf);

    float *xn = malloc(sizeof(float) * H);
    uvs_rmsnorm(xn, X + (size_t)(L - 1) * H, (const float *)m->norm.data, H, c.eps);
    float *logits = malloc(sizeof(float) * c.vocab);
    matvec(&m->lm_head, xn, logits);

    FILE *of = fopen(argv[3], "wb");
    if (!of) die("cannot write out logits");
    fwrite(logits, 4, c.vocab, of);
    fclose(of);
    uint64_t am = uvs_argmax(logits, c.vocab);
    fprintf(stderr, "run_decoder: %u positions, layers=%d hidden=%d vocab=%d -> argmax=%llu logit=%g\n",
            L, c.n_layers, H, c.vocab, (unsigned long long)am, logits[am]);
    return 0;
}
