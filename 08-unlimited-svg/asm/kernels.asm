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
global uvs_gemv_q4_0x
global uvs_rmsnorm
global uvs_silu_mul
global uvs_add
global uvs_embed_row
global uvs_softmax
global uvs_topk
global uvs_argmax
global uvs_expf
global uvs_exp_sub

section .rodata
align 32
c_one:      dd 1.0
k_abs:      times 8 dd 0x7FFFFFFF
k_127:      times 8 dd 127
k_m127:     times 8 dd -127
k_inv127:   dd 0.007874015748031496   ; 1 / 127 (unclipped)
k_inv254:   dd 0.003937007874015748   ; 1 / 254
k_tiny:     dd 0.000000000000000000000000000001
k_ones_b:   times 32 db 1
k_ones_w:   times 16 dw 2
k_ones1:    times 16 dw 1
k_perm32:   dd 0, 4, 1, 5, 2, 6, 3, 7
k_perm_a:   times 8 dd 0
k_perm_b:   times 8 dd 1
k_mask0f:   times 32 db 0x0f
k_shuf_even: db 0,2,4,6,8,10,12,14, 0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80, 0,2,4,6,8,10,12,14, 0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80
k_shuf_odd:  db 1,3,5,7,9,11,13,15, 0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80, 1,3,5,7,9,11,13,15, 0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80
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
align 32
c_nmax8:    times 8 dd -87.0
c_pmax8:    times 8 dd 88.0
c_log2e8:   times 8 dd 1.4426950408889634
c_ln2_hi8:  times 8 dd 0.693145751953125
c_ln2_lo8:  times 8 dd 1.428606765330187e-6
c_5040_8:   times 8 dd 0.00019841270
c_720_8:    times 8 dd 0.0013888889
c_120_8:    times 8 dd 0.008333334
c_24_8:     times 8 dd 0.041666668
c_sixth8:   times 8 dd 0.16666667
c_half8:    times 8 dd 0.5
c_one8:     times 8 dd 1.0
c_127_8:    times 8 dd 127

%macro EXP8 0
    vmaxps  ymm0, ymm0, [c_nmax8]
    vminps  ymm0, ymm0, [c_pmax8]
    vmulps  ymm1, ymm0, [c_log2e8]
    vcvtps2dq ymm4, ymm1
    vcvtdq2ps ymm5, ymm4
    vmulps  ymm1, ymm5, [c_ln2_hi8]
    vsubps  ymm6, ymm0, ymm1
    vmulps  ymm1, ymm5, [c_ln2_lo8]
    vsubps  ymm6, ymm6, ymm1
    vmulps  ymm1, ymm6, [c_5040_8]
    vaddps  ymm1, ymm1, [c_720_8]
    vmulps  ymm1, ymm1, ymm6
    vaddps  ymm1, ymm1, [c_120_8]
    vmulps  ymm1, ymm1, ymm6
    vaddps  ymm1, ymm1, [c_24_8]
    vmulps  ymm1, ymm1, ymm6
    vaddps  ymm1, ymm1, [c_sixth8]
    vmulps  ymm1, ymm1, ymm6
    vaddps  ymm1, ymm1, [c_half8]
    vmulps  ymm1, ymm1, ymm6
    vaddps  ymm1, ymm1, [c_one8]
    vmulps  ymm1, ymm1, ymm6
    vaddps  ymm1, ymm1, [c_one8]
    vpaddd  ymm4, ymm4, [c_127_8]
    vpslld  ymm4, ymm4, 23
    vmulps  ymm0, ymm1, ymm4
%endmacro

section .bss
align 32
g_grp:      resb 16384          ; q4_0x scratch: pairs x 384 B + tail at 12288
g_tail:     resq 1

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

; ---------------------------------------------------------------- vector exp helper
; uvs_exp_sub(rdi = buf, rsi = n, xmm0 = max) -> xmm0 = sum
; buf[i] = exp(buf[i] - max) in place; 8-wide AVX2 + scalar tail.
; preserves rdi, rsi, rdx, rcx, rbx, r12-r15; clobbers r8, r9, rax, ymm0-7,ymm1...
uvs_exp_sub:
    vbroadcastss ymm7, xmm0
    vxorps  ymm2, ymm2, ymm2
    xor     r8, r8
    mov     r9, rsi
    and     r9, -8
.vec:
    cmp     r8, r9
    jae     .hsum
    vmovups ymm0, [rdi + r8*4]
    vsubps  ymm0, ymm0, ymm7
    EXP8
    vmovups [rdi + r8*4], ymm0
    vaddps  ymm2, ymm2, ymm0
    add     r8, 8
    jmp     .vec
.hsum:
    vextractf128 xmm3, ymm2, 1
    vaddps  xmm3, xmm2, xmm3
    vhaddps xmm3, xmm3, xmm3
    vhaddps xmm3, xmm3, xmm3
.tail:
    cmp     r8, rsi
    jae     .done
    vmovss  xmm0, [rdi + r8*4]
    vsubss  xmm0, xmm0, xmm7
    call    uvs_expf
    vmovss  [rdi + r8*4], xmm0
    vaddss  xmm3, xmm3, xmm0
    inc     r8
    jmp     .tail
.done:
    vmovaps xmm0, xmm3
    vzeroupper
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


; ---------------------------------------------------------------- gemv q4_0x
; Block-128 symmetric 4-bit (Q4_0X).  Each tensor stores all packed nibble
; rows first, then all scale rows (SoA).  A row of K weights (K % 64 == 0)
; has U = K/128 full units (64 nibble bytes + 2-byte fp16 scale each; a unit
; is four 32-weight blocks) and an optional 64-weight tail (32 bytes + fp16).
; Weight quant: d = fp16(0.88*amax/7.5), w = d*(nibble-7.5).
; Activations are quantized per 128 (or tail 64) to int8 with the same 0.88
; clipping factor.  Runtime scratch, 384 B per pair of 128-weight units:
;   +0   qx_even blocks 0..7 (16 B each)
;   +128 qx_odd  blocks 0..7 (16 B each)
;   +256 bias vector unit A (32 B, lane 0 = -15*sum(q))
;   +288 bias vector unit B
;   +320 f32 scales [dxA/2, dxB/2, 0, 0]
; Tail-64 scratch lives at g_grp + 12288 with unit-A-style offsets.
TAIL_SCR    equ 12288
align 16
uvs_gemv_q4_0x:
    push    rbp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                ; out
    mov     r13, rsi                ; x cursor
    mov     r14, rdx                ; W
    mov     r15, rcx                ; out_dim
    mov     rbx, r8                 ; in_dim

    ; ---- quantize x (128-weight units, then optional 64 tail)
    mov     r9, rbx
    shr     r9, 7                   ; Ufull = in_dim / 128
    mov     r8, rbx
    shr     r8, 6
    and     r8d, 1                  ; tail flag
    mov     [g_tail], r8
    vmovdqu ymm14, [k_abs]
    vmovdqu ymm13, [k_ones_b]
    vmovdqu ymm12, [k_ones1]
    vmovdqu ymm11, [k_perm32]
    vmovdqu ymm10, [k_shuf_even]
    vmovdqu ymm9, [k_shuf_odd]
    xor     r10, r10                ; unit u
    test    r9, r9
    jz      .q_tail
.q_unit:
    ; amax over 128 floats (16 ymm)
    vxorps  ymm0, ymm0, ymm0
    xor     eax, eax
    mov     ecx, 4
.q_amax32:
    vmovups ymm1, [r13 + rax]
    vpand   ymm1, ymm1, ymm14
    vmaxps  ymm0, ymm0, ymm1
    vmovups ymm1, [r13 + rax + 32]
    vpand   ymm1, ymm1, ymm14
    vmaxps  ymm0, ymm0, ymm1
    vmovups ymm1, [r13 + rax + 64]
    vpand   ymm1, ymm1, ymm14
    vmaxps  ymm0, ymm0, ymm1
    vmovups ymm1, [r13 + rax + 96]
    vpand   ymm1, ymm1, ymm14
    vmaxps  ymm0, ymm0, ymm1
    add     eax, 128
    dec     ecx
    jnz     .q_amax32
    vextractf128 xmm5, ymm0, 1
    vmaxps  xmm0, xmm0, xmm5
    vpermilps xmm5, xmm0, 0x4E
    vmaxps  xmm0, xmm0, xmm5
    vpermilps xmm5, xmm0, 0xB1
    vmaxps  xmm0, xmm0, xmm5
    vmulss  xmm5, xmm0, [k_inv127]
    vmulss  xmm8, xmm0, [k_inv254]  ; sx = d_x / 2
    vmaxss  xmm5, xmm5, [k_tiny]
    vmovss  xmm7, [c_one]
    vdivss  xmm7, xmm7, xmm5
    vbroadcastss ymm7, xmm7
    ; scratch base for this unit's pair
    mov     rbp, r10
    shr     rbp, 1
    imul    rbp, rbp, 384
    lea     rax, [rel g_grp]
    add     rbp, rax
    mov     rax, r10
    and     eax, 1
    shl     rax, 6
    lea     rsi, [rbp + rax]        ; qx_even base for unit (4 blocks)
    mov     rax, r10
    and     eax, 1
    shl     eax, 2
    lea     rdx, [rbp + 320]
    add     rdx, rax
    vmovss  [rdx], xmm8
    mov     qword [rbp + 328], 0    ; zero padding lanes
    vxorps  ymm8, ymm8, ymm8        ; q sum accumulator
    xor     edx, edx                ; subblock 0..3
    xor     ecx, ecx                ; byte offset 0,128,256,384
.q_sub:
    vmovups ymm0, [r13 + rcx]
    vmovups ymm1, [r13 + rcx + 32]
    vmovups ymm2, [r13 + rcx + 64]
    vmovups ymm3, [r13 + rcx + 96]
    vmulps  ymm0, ymm0, ymm7
    vmulps  ymm1, ymm1, ymm7
    vmulps  ymm2, ymm2, ymm7
    vmulps  ymm3, ymm3, ymm7
    vcvtps2dq ymm0, ymm0
    vcvtps2dq ymm1, ymm1
    vcvtps2dq ymm2, ymm2
    vcvtps2dq ymm3, ymm3
    vpminsd ymm0, ymm0, [k_127]
    vpminsd ymm1, ymm1, [k_127]
    vpminsd ymm2, ymm2, [k_127]
    vpminsd ymm3, ymm3, [k_127]
    vpmaxsd ymm0, ymm0, [k_m127]
    vpmaxsd ymm1, ymm1, [k_m127]
    vpmaxsd ymm2, ymm2, [k_m127]
    vpmaxsd ymm3, ymm3, [k_m127]
    vpackssdw ymm0, ymm0, ymm1
    vpackssdw ymm2, ymm2, ymm3
    vpacksswb ymm0, ymm0, ymm2
    vpermd  ymm0, ymm11, ymm0
    vpshufb ymm4, ymm0, ymm10
    vextracti128 xmm5, ymm4, 1
    vpunpcklqdq xmm4, xmm4, xmm5    ; even q indices
    vpshufb ymm5, ymm0, ymm9
    vextracti128 xmm6, ymm5, 1
    vpunpcklqdq xmm5, xmm5, xmm6    ; odd q indices
    mov     rax, rdx
    shl     rax, 4
    add     rax, rsi
    vmovdqu [rax], xmm4
    vmovdqu [rax + 128], xmm5
    vpmaddubsw ymm6, ymm13, ymm0
    vpmaddwd ymm6, ymm6, ymm12
    vpaddd  ymm8, ymm8, ymm6
    add     ecx, 128
    inc     edx
    cmp     edx, 4
    jb      .q_sub
    ; bias vector for unit = -15 * sum(q)
    vextracti128 xmm6, ymm8, 1
    vpaddd  xmm6, xmm6, xmm8
    vphaddd xmm6, xmm6, xmm6
    vphaddd xmm6, xmm6, xmm6
    vpslld  xmm7, xmm6, 4
    vpsubd  xmm6, xmm6, xmm7
    vmovd   eax, xmm6
    vpxor   ymm6, ymm6, ymm6
    vmovd   xmm6, eax
    mov     rax, r10
    and     eax, 1
    shl     eax, 5
    lea     rdi, [rbp + 256]
    add     rdi, rax
    vmovdqu [rdi], ymm6
    add     r13, 512
    inc     r10
    cmp     r10, r9
    jb      .q_unit
.q_tail:
    test    r8, r8
    jz      .q_done
    ; 64-float tail unit, block size 64
    vxorps  ymm0, ymm0, ymm0
    xor     eax, eax
    mov     ecx, 2
.qt_amax32:
    vmovups ymm1, [r13 + rax]
    vpand   ymm1, ymm1, ymm14
    vmaxps  ymm0, ymm0, ymm1
    vmovups ymm1, [r13 + rax + 32]
    vpand   ymm1, ymm1, ymm14
    vmaxps  ymm0, ymm0, ymm1
    vmovups ymm1, [r13 + rax + 64]
    vpand   ymm1, ymm1, ymm14
    vmaxps  ymm0, ymm0, ymm1
    vmovups ymm1, [r13 + rax + 96]
    vpand   ymm1, ymm1, ymm14
    vmaxps  ymm0, ymm0, ymm1
    add     eax, 128
    dec     ecx
    jnz     .qt_amax32
    vextractf128 xmm5, ymm0, 1
    vmaxps  xmm0, xmm0, xmm5
    vpermilps xmm5, xmm0, 0x4E
    vmaxps  xmm0, xmm0, xmm5
    vpermilps xmm5, xmm0, 0xB1
    vmaxps  xmm0, xmm0, xmm5
    vmulss  xmm5, xmm0, [k_inv127]
    vmulss  xmm8, xmm0, [k_inv254]
    vmaxss  xmm5, xmm5, [k_tiny]
    vmovss  xmm7, [c_one]
    vdivss  xmm7, xmm7, xmm5
    vbroadcastss ymm7, xmm7
    lea     rbp, [rel g_grp + TAIL_SCR]
    vmovss  [rbp + 320], xmm8
    mov     qword [rbp + 328], 0
    vxorps  ymm8, ymm8, ymm8
    xor     edx, edx
    xor     ecx, ecx
.qt_sub:
    vmovups ymm0, [r13 + rcx]
    vmovups ymm1, [r13 + rcx + 32]
    vmovups ymm2, [r13 + rcx + 64]
    vmovups ymm3, [r13 + rcx + 96]
    vmulps  ymm0, ymm0, ymm7
    vmulps  ymm1, ymm1, ymm7
    vmulps  ymm2, ymm2, ymm7
    vmulps  ymm3, ymm3, ymm7
    vcvtps2dq ymm0, ymm0
    vcvtps2dq ymm1, ymm1
    vcvtps2dq ymm2, ymm2
    vcvtps2dq ymm3, ymm3
    vpminsd ymm0, ymm0, [k_127]
    vpminsd ymm1, ymm1, [k_127]
    vpminsd ymm2, ymm2, [k_127]
    vpminsd ymm3, ymm3, [k_127]
    vpmaxsd ymm0, ymm0, [k_m127]
    vpmaxsd ymm1, ymm1, [k_m127]
    vpmaxsd ymm2, ymm2, [k_m127]
    vpmaxsd ymm3, ymm3, [k_m127]
    vpackssdw ymm0, ymm0, ymm1
    vpackssdw ymm2, ymm2, ymm3
    vpacksswb ymm0, ymm0, ymm2
    vpermd  ymm0, ymm11, ymm0
    vpshufb ymm4, ymm0, ymm10
    vextracti128 xmm5, ymm4, 1
    vpunpcklqdq xmm4, xmm4, xmm5
    vpshufb ymm5, ymm0, ymm9
    vextracti128 xmm6, ymm5, 1
    vpunpcklqdq xmm5, xmm5, xmm6
    mov     rax, rdx
    shl     rax, 4
    add     rax, rbp
    vmovdqu [rax], xmm4
    vmovdqu [rax + 128], xmm5
    vpmaddubsw ymm6, ymm13, ymm0
    vpmaddwd ymm6, ymm6, ymm12
    vpaddd  ymm8, ymm8, ymm6
    add     ecx, 128
    inc     edx
    cmp     edx, 2
    jb      .qt_sub
    vextracti128 xmm6, ymm8, 1
    vpaddd  xmm6, xmm6, xmm8
    vphaddd xmm6, xmm6, xmm6
    vphaddd xmm6, xmm6, xmm6
    vpslld  xmm7, xmm6, 4
    vpsubd  xmm6, xmm6, xmm7
    vmovd   eax, xmm6
    vpxor   ymm6, ymm6, ymm6
    vmovd   xmm6, eax
    vmovdqu [rbp + 256], ymm6
.q_done:
    ; ---- row geometry
    mov     rbp, rbx
    shr     rbp, 7                  ; Ufull
    mov     r8, rbp
    shl     r8, 6                   ; nibble row stride = Ufull*64
    mov     rax, rbp
    shl     rax, 1
    mov     r9, rax                 ; scale row stride = Ufull*2
    cmp     qword [g_tail], 0
    je      .no_tail_stride
    add     r8, 32
    add     r9, 2
.no_tail_stride:
    mov     rax, r15
    imul    rax, r8                 ; total nibble bytes = R*nib_stride
    add     rax, r14
    mov     rbx, rax                ; scale row cursor (and base)
    mov     r13, r14                ; nibble row cursor
    mov     r14, r12                ; out cursor
    lea     r12, [rel g_grp]        ; scratch base
    vmovdqu ymm15, [k_ones_w]       ; dw 2
    vmovdqu ymm14, [k_perm_a]
    vmovdqu ymm11, [k_perm_b]
    vmovdqu ymm12, [k_mask0f]
.row_loop:
    vxorps  ymm13, ymm13, ymm13
    vxorps  ymm9, ymm9, ymm9
    mov     rsi, r13                ; nibble cursor
    mov     rdi, rbx                ; scale cursor
    mov     r11, r12                ; scratch cursor
    mov     rcx, rbp                ; full units remaining
    cmp     rcx, 2
    jb      .one_unit
.unit_pair:
    prefetcht0 [rsi + 6144]
    prefetcht0 [rsi + 6208]
    prefetcht0 [rdi + 256]
    vcvtph2ps xmm4, qword [rdi]
    vmulps  xmm4, xmm4, [r11 + 320]
    ; ---- unit A (blocks 0..3)
    vpermps ymm6, ymm14, ymm4
    vmovdqu ymm0, [rsi]
    vpand   ymm1, ymm0, ymm12
    vpsrlw  ymm2, ymm0, 4
    vpand   ymm2, ymm2, ymm12
    vpmaddubsw ymm3, ymm1, [r11]
    vpmaddubsw ymm5, ymm2, [r11 + 128]
    vpaddw  ymm3, ymm3, ymm5
    vpmaddwd ymm3, ymm3, ymm15
    vpaddd  ymm3, ymm3, [r11 + 256]
    vmovdqu ymm0, [rsi + 32]
    vpand   ymm1, ymm0, ymm12
    vpsrlw  ymm2, ymm0, 4
    vpand   ymm2, ymm2, ymm12
    vpmaddubsw ymm5, ymm1, [r11 + 32]
    vpmaddubsw ymm7, ymm2, [r11 + 160]
    vpaddw  ymm5, ymm5, ymm7
    vpmaddwd ymm5, ymm5, ymm15
    vpaddd  ymm3, ymm3, ymm5
    vcvtdq2ps ymm3, ymm3
    vfmadd231ps ymm13, ymm3, ymm6
    ; ---- unit B (blocks 4..7)
    vpermps ymm6, ymm11, ymm4
    vmovdqu ymm0, [rsi + 64]
    vpand   ymm1, ymm0, ymm12
    vpsrlw  ymm2, ymm0, 4
    vpand   ymm2, ymm2, ymm12
    vpmaddubsw ymm3, ymm1, [r11 + 64]
    vpmaddubsw ymm5, ymm2, [r11 + 192]
    vpaddw  ymm3, ymm3, ymm5
    vpmaddwd ymm3, ymm3, ymm15
    vpaddd  ymm3, ymm3, [r11 + 288]
    vmovdqu ymm0, [rsi + 96]
    vpand   ymm1, ymm0, ymm12
    vpsrlw  ymm2, ymm0, 4
    vpand   ymm2, ymm2, ymm12
    vpmaddubsw ymm5, ymm1, [r11 + 96]
    vpmaddubsw ymm7, ymm2, [r11 + 224]
    vpaddw  ymm5, ymm5, ymm7
    vpmaddwd ymm5, ymm5, ymm15
    vpaddd  ymm3, ymm3, ymm5
    vcvtdq2ps ymm3, ymm3
    vfmadd231ps ymm9, ymm3, ymm6
    add     rsi, 128
    add     rdi, 4
    add     r11, 384
    sub     rcx, 2
    cmp     rcx, 2
    jae     .unit_pair
.one_unit:
    test    rcx, rcx
    jz      .units_done
    ; single 128-weight unit (unit A slot)
    vcvtph2ps xmm4, qword [rdi]
    vmulps  xmm4, xmm4, [r11 + 320]
    vpermps ymm6, ymm14, ymm4
    vmovdqu ymm0, [rsi]
    vpand   ymm1, ymm0, ymm12
    vpsrlw  ymm2, ymm0, 4
    vpand   ymm2, ymm2, ymm12
    vpmaddubsw ymm3, ymm1, [r11]
    vpmaddubsw ymm5, ymm2, [r11 + 128]
    vpaddw  ymm3, ymm3, ymm5
    vpmaddwd ymm3, ymm3, ymm15
    vpaddd  ymm3, ymm3, [r11 + 256]
    vmovdqu ymm0, [rsi + 32]
    vpand   ymm1, ymm0, ymm12
    vpsrlw  ymm2, ymm0, 4
    vpand   ymm2, ymm2, ymm12
    vpmaddubsw ymm5, ymm1, [r11 + 32]
    vpmaddubsw ymm7, ymm2, [r11 + 160]
    vpaddw  ymm5, ymm5, ymm7
    vpmaddwd ymm5, ymm5, ymm15
    vpaddd  ymm3, ymm3, ymm5
    vcvtdq2ps ymm3, ymm3
    vfmadd231ps ymm13, ymm3, ymm6
    add     rsi, 64
    add     rdi, 2
.units_done:
    cmp     qword [g_tail], 0
    je      .groups_done
    ; ---- 64-weight tail unit
    vcvtph2ps xmm4, qword [rdi]
    vmulps  xmm4, xmm4, [r12 + TAIL_SCR + 320]
    vpermps ymm6, ymm14, ymm4
    vmovdqu ymm0, [rsi]
    vpand   ymm1, ymm0, ymm12
    vpsrlw  ymm2, ymm0, 4
    vpand   ymm2, ymm2, ymm12
    vpmaddubsw ymm3, ymm1, [r12 + TAIL_SCR]
    vpmaddubsw ymm5, ymm2, [r12 + TAIL_SCR + 128]
    vpaddw  ymm3, ymm3, ymm5
    vpmaddwd ymm3, ymm3, ymm15
    vpaddd  ymm3, ymm3, [r12 + TAIL_SCR + 256]
    vcvtdq2ps ymm3, ymm3
    vfmadd231ps ymm13, ymm3, ymm6
.groups_done:
    vaddps  ymm13, ymm13, ymm9
    vextractf128 xmm0, ymm13, 1
    vaddps  xmm0, xmm0, xmm13
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    vmovss  [r14], xmm0
    add     r14, 4
    add     r13, r8
    add     rbx, r9
    dec     r15
    jnz     .row_loop
    vzeroupper
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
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
    mov     r9, rcx
    and     r9, -8
.v8:
    cmp     r8, r9
    jae     .tail
    vmovups ymm2, [rsi + r8*4]        ; g
    vmovups ymm3, [rdx + r8*4]        ; u
    vxorps  ymm0, ymm0, ymm0
    vsubps  ymm0, ymm0, ymm2          ; -g
    EXP8
    vaddps  ymm0, ymm0, [c_one8]      ; 1 + exp(-g)
    vmulps  ymm2, ymm2, ymm3          ; g*u
    vdivps  ymm0, ymm2, ymm0
    vmovups [rdi + r8*4], ymm0
    add     r8, 8
    jmp     .v8
.tail:
    cmp     r8, rcx
    jae     .done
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
    jmp     .tail
.done:
    vzeroupper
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
    ; rdi=out, rsi=x, rdx=n
    mov     rcx, rdx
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
    ; copy x -> out
    xor     r8, r8
    mov     r9, rcx
    and     r9, -8
.cp8:
    cmp     r8, r9
    jae     .cp1
    vmovups ymm0, [rsi + r8*4]
    vmovups [rdi + r8*4], ymm0
    add     r8, 8
    jmp     .cp8
.cp1:
    cmp     r8, rcx
    jae     .cpdone
    vmovss  xmm0, [rsi + r8*4]
    vmovss  [rdi + r8*4], xmm0
    inc     r8
    jmp     .cp1
.cpdone:
    vmovaps xmm0, xmm6
    mov     rsi, rdx                  ; helper n = original n
    call    uvs_exp_sub               ; xmm0 = sum, out = exp
    vmovss  xmm6, [c_one]
    vdivss  xmm6, xmm6, xmm0
    vbroadcastss ymm2, xmm6
    xor     r8, r8
    mov     r9, rdx
    and     r9, -8
.dv8:
    cmp     r8, r9
    jae     .dv1
    vmovups ymm0, [rdi + r8*4]
    vmulps  ymm0, ymm0, ymm2
    vmovups [rdi + r8*4], ymm0
    add     r8, 8
    jmp     .dv8
.dv1:
    cmp     r8, rdx
    jae     .dvdone
    vmovss  xmm0, [rdi + r8*4]
    vmulss  xmm0, xmm0, xmm6
    vmovss  [rdi + r8*4], xmm0
    inc     r8
    jmp     .dv1
.dvdone:
    vzeroupper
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
