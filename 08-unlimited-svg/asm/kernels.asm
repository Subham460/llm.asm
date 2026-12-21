; UVS1 runtime kernels - Unlimited-SVG decoder (x86-64 SysV ABI, AVX2 + FMA + F16C)
; All routines are leaf functions (no libc, no external calls).
; Matrices are row-major [out_dim, in_dim]; in_dim must be a multiple of 32.
;
;   void uvs_gemv_f32 (float *out, const float *x, const float *W, u64 out_dim, u64 in_dim)
;   void uvs_gemv_q8_0(float *out, const float *x, const void  *W, u64 out_dim, u64 in_dim)
;   void uvs_gemv_q4_0(float *out, const float *x, const void  *W, u64 out_dim, u64 in_dim)
;   void uvs_rmsnorm  (float *out, const float *x, const float *w, u64 n, float eps /*xmm0*/)
;   void uvs_silu_mul (float *out, const float *gate, const float *up, u64 n)
;   void uvs_add      (float *out, const float *a, const float *b, u64 n)
;   void uvs_embed_row(float *out, const void *table, u64 token_id, u64 dim, u32 dtype)
;   void uvs_softmax  (float *out, const float *x, u64 n)
;   void uvs_topk     (u32 *idx, float *wt, float *probs, u64 n, u64 k)
;   int  uvs_argmax   (const float *x, u64 n)

default rel

global uvs_gemv_f32
global uvs_gemv_q8_0
global uvs_gemv_q4_0
global uvs_rmsnorm
global uvs_silu_mul
global uvs_add
global uvs_embed_row
global uvs_softmax
global uvs_topk
global uvs_argmax
global uvs_expf

section .rodata
align 32
c_one:      dd 1.0
c_half:     dd 0.5
c_sixth:    dd 0.16666667
c_24:       dd 0.041666668
c_120:      dd 0.008333334
c_720:      dd 0.0013888889
c_5040:     dd 0.00019841270
c_log2e:    dd 1.4426950408889634
c_ln2_hi:   dd 0.693145751953125
c_ln2_lo:   dd 1.428606765330187e-6
c_8f:       dd 8.0
c_nmax:     dd -87.0
c_pmax:     dd 88.0
c_ninf:     dd 0xFF7FFFFF

section .text

; ---------------------------------------------------------------- internal expf
; in/out: xmm0. clobbers xmm0, xmm1, xmm4, eax. (xmm2, xmm3 preserved)
uvs_expf:
    vmovss  xmm4, [c_nmax]
    vmaxss  xmm0, xmm0, xmm4
    vmovss  xmm4, [c_pmax]
    vminss  xmm0, xmm0, xmm4
    vmulss  xmm4, xmm0, [c_log2e]
    vcvtss2si eax, xmm4
    vcvtsi2ss xmm4, xmm4, eax
    vmulss  xmm4, xmm4, [c_ln2_hi]
    vsubss  xmm0, xmm0, xmm4
    vcvtsi2ss xmm4, xmm4, eax
    vmulss  xmm4, xmm4, [c_ln2_lo]
    vsubss  xmm0, xmm0, xmm4          ; r in [-ln2/2, ln2/2]
    vmovss  xmm1, [c_5040]
    vmulss  xmm1, xmm1, xmm0
    vaddss  xmm1, xmm1, [c_720]
    vmulss  xmm1, xmm1, xmm0
    vaddss  xmm1, xmm1, [c_120]
    vmulss  xmm1, xmm1, xmm0
    vaddss  xmm1, xmm1, [c_24]
    vmulss  xmm1, xmm1, xmm0
    vaddss  xmm1, xmm1, [c_sixth]
    vmulss  xmm1, xmm1, xmm0
    vaddss  xmm1, xmm1, [c_half]
    vmulss  xmm1, xmm1, xmm0
    vaddss  xmm1, xmm1, [c_one]
    vmulss  xmm1, xmm1, xmm0
    vaddss  xmm1, xmm1, [c_one]
    add     eax, 127
    shl     eax, 23
    vmovd   xmm4, eax
    vmulss  xmm0, xmm1, xmm4
    ret

; ---------------------------------------------------------------- gemv f32
align 16
uvs_gemv_f32:
    push    rbx
    push    r12
    mov     rbx, rcx                  ; out_dim
    mov     r12, rdx                  ; row
.test_o:
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    mov     rax, rsi                  ; x
    mov     r11, r12                  ; W row
    mov     r10, r8                   ; in_dim
    shr     r10, 5                    ; chunks of 32
.inner:
    vmovups ymm4, [r11]
    vfmadd231ps ymm0, ymm4, [rax]
    vmovups ymm5, [r11+32]
    vfmadd231ps ymm1, ymm5, [rax+32]
    vmovups ymm6, [r11+64]
    vfmadd231ps ymm2, ymm6, [rax+64]
    vmovups ymm7, [r11+96]
    vfmadd231ps ymm3, ymm7, [rax+96]
    add     r11, 128
    add     rax, 128
    dec     r10
    jnz     .inner
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    vmovss  [rdi], xmm0
    add     rdi, 4
    lea     r12, [r12 + r8*4]
    dec     rbx
    jnz     .test_o
    vzeroupper
    pop     r12
    pop     rbx
    ret

; ---------------------------------------------------------------- gemv q8_0
; block = fp16 d + 32 x i8 (34 B); W has (in_dim/32) blocks per row
align 16
uvs_gemv_q8_0:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rcx                  ; out_dim
    mov     r13, r8                   ; in_dim
    mov     rax, r8
    shr     rax, 5
    imul    r12, rax, 34              ; row stride bytes
    mov     r9, rdx                   ; row
.test_o:
    vxorps  ymm7, ymm7, ymm7
    mov     r11, rsi                  ; x
    mov     r10, r13
    shr     r10, 5                    ; blocks left
.blk:
    movzx   eax, word [r9]
    vmovd   xmm6, eax
    vcvtph2ps xmm6, xmm6
    vxorps  ymm0, ymm0, ymm0
    vpmovsxbd ymm1, qword [r9+2]
    vcvtdq2ps ymm1, ymm1
    vfmadd231ps ymm0, ymm1, [r11]
    vpmovsxbd ymm1, qword [r9+10]
    vcvtdq2ps ymm1, ymm1
    vfmadd231ps ymm0, ymm1, [r11+32]
    vpmovsxbd ymm1, qword [r9+18]
    vcvtdq2ps ymm1, ymm1
    vfmadd231ps ymm0, ymm1, [r11+64]
    vpmovsxbd ymm1, qword [r9+26]
    vcvtdq2ps ymm1, ymm1
    vfmadd231ps ymm0, ymm1, [r11+96]
    vbroadcastss ymm6, xmm6
    vfmadd231ps ymm7, ymm0, ymm6
    add     r9, 34
    add     r11, 128
    dec     r10
    jnz     .blk
    vextractf128 xmm0, ymm7, 1
    vaddps  xmm0, xmm0, xmm7
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    vmovss  [rdi], xmm0
    add     rdi, 4
    dec     rbx
    jnz     .test_o
    vzeroupper
    pop     r13
    pop     r12
    pop     rbx
    ret

; ---------------------------------------------------------------- gemv q4_0
; block = fp16 d + 16 packed bytes: low nibble = even idx, high nibble = odd idx
; w = d * (nibble - 8).  18 B per block, (in_dim/32) blocks per row.
align 16
uvs_gemv_q4_0:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 40
    mov     rbx, rcx
    mov     r13, r8
    mov     rax, r8
    shr     rax, 5
    imul    r12, rax, 18
    mov     r9, rdx
    mov     eax, 0x0f0f0f0f
    vmovd   xmm7, eax
    vpbroadcastd xmm7, xmm7
    mov     eax, 0x41000000           ; 8.0f
    vmovd   xmm8, eax
    vbroadcastss ymm8, xmm8
.test_o:
    vxorps  ymm9, ymm9, ymm9          ; total acc (ymm7 unused above)
    mov     r11, rsi
    mov     r10, r13
    shr     r10, 5
.blk:
    movzx   eax, word [r9]
    vmovd   xmm6, eax
    vcvtph2ps xmm6, xmm6
    vmovdqu xmm0, [r9+2]
    vpand   xmm2, xmm0, xmm7          ; lo nibbles
    vpsrlw  xmm3, xmm0, 4
    vpand   xmm3, xmm3, xmm7          ; hi nibbles
    vpunpcklbw xmm4, xmm2, xmm3       ; pairs 0..7
    vpunpckhbw xmm5, xmm2, xmm3       ; pairs 8..15
    vmovdqu [rsp], xmm4
    vmovdqu [rsp+16], xmm5
    vxorps  ymm0, ymm0, ymm0
    vpmovzxbd ymm1, qword [rsp]
    vcvtdq2ps ymm1, ymm1
    vsubps  ymm1, ymm1, ymm8
    vfmadd231ps ymm0, ymm1, [r11]
    vpmovzxbd ymm1, qword [rsp+8]
    vcvtdq2ps ymm1, ymm1
    vsubps  ymm1, ymm1, ymm8
    vfmadd231ps ymm0, ymm1, [r11+32]
    vpmovzxbd ymm1, qword [rsp+16]
    vcvtdq2ps ymm1, ymm1
    vsubps  ymm1, ymm1, ymm8
    vfmadd231ps ymm0, ymm1, [r11+64]
    vpmovzxbd ymm1, qword [rsp+24]
    vcvtdq2ps ymm1, ymm1
    vsubps  ymm1, ymm1, ymm8
    vfmadd231ps ymm0, ymm1, [r11+96]
    vbroadcastss ymm6, xmm6
    vfmadd231ps ymm9, ymm0, ymm6
    add     r9, 18
    add     r11, 128
    dec     r10
    jnz     .blk
    vextractf128 xmm0, ymm9, 1
    vaddps  xmm0, xmm0, xmm9
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    vmovss  [rdi], xmm0
    add     rdi, 4
    dec     rbx
    jnz     .test_o
    vzeroupper
    add     rsp, 40
    pop     r13
    pop     r12
    pop     rbx
    ret

; ---------------------------------------------------------------- rmsnorm
; out[i] = x[i] * rsqrt(mean(x^2) + eps) * w[i]
align 16
uvs_rmsnorm:
    vmovaps xmm6, xmm0                ; eps
    vxorps  ymm0, ymm0, ymm0
    xor     r8, r8
.sum:
    vmovups ymm1, [rsi + r8*4]
    vfmadd231ps ymm0, ymm1, ymm1
    add     r8, 8
    cmp     r8, rcx
    jb      .sum
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    vcvtsi2ss xmm1, xmm1, rcx
    vdivss  xmm0, xmm0, xmm1
    vaddss  xmm0, xmm0, xmm6
    vsqrtss xmm0, xmm0, xmm0
    vmovss  xmm1, [c_one]
    vdivss  xmm1, xmm1, xmm0
    vbroadcastss ymm1, xmm1
    xor     r8, r8
.scale:
    vmovups ymm2, [rsi + r8*4]
    vmulps  ymm2, ymm2, ymm1
    vmulps  ymm2, ymm2, [rdx + r8*4]
    vmovups [rdi + r8*4], ymm2
    add     r8, 8
    cmp     r8, rcx
    jb      .scale
    vzeroupper
    ret

; ---------------------------------------------------------------- silu(gate)*up
align 16
uvs_silu_mul:
    xor     r8, r8
.loop:
    vmovss  xmm2, [rsi + r8*4]        ; g
    vmovss  xmm3, [rdx + r8*4]        ; u
    vxorps  xmm0, xmm0, xmm0
    vsubss  xmm0, xmm0, xmm2          ; -g
    call    uvs_expf
    vaddss  xmm0, xmm0, [c_one]       ; 1 + exp(-g)
    vmulss  xmm2, xmm2, xmm3          ; g*u
    vdivss  xmm2, xmm2, xmm0
    vmovss  [rdi + r8*4], xmm2
    inc     r8
    cmp     r8, rcx
    jb      .loop
    ret

; ---------------------------------------------------------------- add
align 16
uvs_add:
    xor     r8, r8
    mov     r9, rcx
    and     r9, -8
.vec:
    cmp     r8, r9
    jae     .tail
    vmovups ymm0, [rsi + r8*4]
    vaddps  ymm0, ymm0, [rdx + r8*4]
    vmovups [rdi + r8*4], ymm0
    add     r8, 8
    jmp     .vec
.tail:
    cmp     r8, rcx
    jae     .done
    vmovss  xmm0, [rsi + r8*4]
    vaddss  xmm0, xmm0, [rdx + r8*4]
    vmovss  [rdi + r8*4], xmm0
    inc     r8
    jmp     .tail
.done:
    vzeroupper
    ret

; ---------------------------------------------------------------- embed row
; dtype: 0 = f32, 3 = q8_0
align 16
uvs_embed_row:
    cmp     r8d, 0
    jne     .q8
    mov     rax, rdx
    imul    rax, rcx
    lea     rsi, [rsi + rax*4]
    rep movsd                         ; rcx = dim; rdi = out
    ret
.q8:
    mov     rax, rdx                  ; token_id
    mov     r9, rcx
    shr     r9, 5                     ; nblocks
    imul    rax, r9
    imul    rax, 34
    add     rsi, rax
    xor     r10, r10
.blk:
    movzx   eax, word [rsi]
    vmovd   xmm6, eax
    vcvtph2ps xmm6, xmm6
    vbroadcastss ymm6, xmm6
    vpmovsxbd ymm0, qword [rsi+2]
    vcvtdq2ps ymm0, ymm0
    vmulps  ymm0, ymm0, ymm6
    vmovups [rdi + r10*4], ymm0
    vpmovsxbd ymm0, qword [rsi+10]
    vcvtdq2ps ymm0, ymm0
    vmulps  ymm0, ymm0, ymm6
    vmovups [rdi + r10*4 + 32], ymm0
    vpmovsxbd ymm0, qword [rsi+18]
    vcvtdq2ps ymm0, ymm0
    vmulps  ymm0, ymm0, ymm6
    vmovups [rdi + r10*4 + 64], ymm0
    vpmovsxbd ymm0, qword [rsi+26]
    vcvtdq2ps ymm0, ymm0
    vmulps  ymm0, ymm0, ymm6
    vmovups [rdi + r10*4 + 96], ymm0
    add     rsi, 34
    add     r10, 32
    cmp     r10, rcx
    jb      .blk
    vzeroupper
    ret

; ---------------------------------------------------------------- softmax
align 16
uvs_softmax:
    mov     rcx, rdx                  ; n is the 3rd SysV arg
    ; max
    vmovss  xmm6, [rsi]
    mov     r8, 1
.max:
    cmp     r8, rcx
    jae     .maxdone
    vmovss  xmm0, [rsi + r8*4]
    vmaxss  xmm6, xmm6, xmm0
    inc     r8
    jmp     .max
.maxdone:
    ; exp and sum
    vxorps  xmm7, xmm7, xmm7          ; sum
    xor     r8, r8
.exp:
    vmovss  xmm0, [rsi + r8*4]
    vsubss  xmm0, xmm0, xmm6
    call    uvs_expf
    vmovss  [rdi + r8*4], xmm0
    vaddss  xmm7, xmm7, xmm0
    inc     r8
    cmp     r8, rcx
    jb      .exp
    ; divide
    xor     r8, r8
.div:
    vmovss  xmm0, [rdi + r8*4]
    vdivss  xmm0, xmm0, xmm7
    vmovss  [rdi + r8*4], xmm0
    inc     r8
    cmp     r8, rcx
    jb      .div
    ret

; ---------------------------------------------------------------- top-k
; idx (u32[k]), wt (f32[k]); probs is consumed (selected entries -> -FLT_MAX)
align 16
uvs_topk:
    xor     r9, r9                    ; t
.t:
    cmp     r9, r8
    jae     .done
    vmovss  xmm0, [rdx]               ; best
    xor     r10, r10                  ; best idx
    mov     r11, 1
.scan:
    cmp     r11, rcx
    jae     .found
    vmovss  xmm1, [rdx + r11*4]
    vcomiss xmm1, xmm0
    jbe     .next
    vmovaps xmm0, xmm1
    mov     r10, r11
.next:
    inc     r11
    jmp     .scan
.found:
    mov     [rdi + r9*4], r10d
    vmovss  [rsi + r9*4], xmm0
    vmovss  xmm1, [c_ninf]
    vmovss  [rdx + r10*4], xmm1
    inc     r9
    jmp     .t
.done:
    ret

; ---------------------------------------------------------------- argmax
; returns index in rax
align 16
uvs_argmax:
    xor     eax, eax
    vmovss  xmm0, [rdi]
    mov     rcx, rsi
    mov     rdx, 1
.scan:
    cmp     rdx, rcx
    jae     .done
    vmovss  xmm1, [rdi + rdx*4]
    vcomiss xmm1, xmm0
    jbe     .next
    vmovaps xmm0, xmm1
    mov     rax, rdx
.next:
    inc     rdx
    jmp     .scan
.done:
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
