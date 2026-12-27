/* ktest.c - file-driven per-kernel parity probe (reads kt_in.bin, writes kt_out.bin).
 * Layout is mirrored in tests/ktest.py. Temporary test tool, not part of the engine.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern void uvs_gemv_f32(float *, const float *, const float *, uint64_t, uint64_t);
extern void uvs_gemv_q8_0(float *, const float *, const void *, uint64_t, uint64_t);
extern void uvs_gemv_q4_0(float *, const float *, const void *, uint64_t, uint64_t);
extern void uvs_gemv_q4_0x(float *, const float *, const void *, uint64_t, uint64_t);
extern void uvs_rmsnorm(float *, const float *, const float *, uint64_t, float);
extern void uvs_silu_mul(float *, const float *, const float *, uint64_t);
extern void uvs_softmax(float *, const float *, uint64_t);
extern void uvs_topk(uint32_t *, float *, float *, uint64_t, uint64_t);
extern void uvs_embed_row(float *, const void *, uint64_t, uint64_t, uint32_t);
extern uint64_t uvs_argmax(const float *, uint64_t);

int main(void) {
    FILE *f = fopen("build/kt_in.bin", "rb");
    if (!f) { perror("kt_in.bin"); return 1; }
    float x[64], W[17 * 64], g[96], u[96], rl[8];
    uint8_t wq8[17 * 2 * 34], wq4[17 * 2 * 18], wq4x[17 * 34];
    float emb[10 * 64];
    uint8_t embq8[2 * 2 * 34];
    fread(x, 4, 64, f);
    fread(W, 4, 17 * 64, f);
    fread(wq8, 1, sizeof wq8, f);
    fread(wq4, 1, sizeof wq4, f);
    fread(wq4x, 1, sizeof wq4x, f);
    fread(g, 4, 96, f);
    fread(u, 4, 96, f);
    fread(rl, 4, 8, f);
    fread(emb, 4, 10 * 64, f);
    fread(embq8, 1, sizeof embq8, f);
    fclose(f);

    FILE *o = fopen("build/kt_out.bin", "wb");
    float y[17], rms[64], sl[96], sm[8], e1[64], e2[64];
    uint32_t idx[3]; float wt[3];
    uvs_gemv_f32(y, x, W, 17, 64);          fwrite(y, 4, 17, o);
    uvs_gemv_q8_0(y, x, wq8, 17, 64);       fwrite(y, 4, 17, o);
    uvs_gemv_q4_0(y, x, wq4, 17, 64);       fwrite(y, 4, 17, o);
    uvs_gemv_q4_0x(y, x, wq4x, 17, 64);     fwrite(y, 4, 17, o);
    uvs_rmsnorm(rms, x, W, 64, 1e-6f);      fwrite(rms, 4, 64, o);
    uvs_silu_mul(sl, g, u, 96);             fwrite(sl, 4, 96, o);
    uvs_softmax(sm, rl, 8);                 fwrite(sm, 4, 8, o);
    float probs[8]; memcpy(probs, rl, sizeof probs);
    uvs_topk(idx, wt, probs, 8, 3);         fwrite(idx, 4, 3, o); fwrite(wt, 4, 3, o);
    uvs_embed_row(e1, emb, 5, 64, 0);       fwrite(e1, 4, 64, o);
    uvs_embed_row(e2, embq8, 1, 64, 3);     fwrite(e2, 4, 64, o);
    uint64_t am = uvs_argmax(rl, 8);        fwrite(&am, 8, 1, o);
    fclose(o);
    return 0;
}
