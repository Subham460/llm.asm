; decoder.asm - M3 production decoder engine for unlimited-svg-asm.
;
; Pure x86-64 NASM, freestanding: _start entry, raw Linux syscalls only,
; no libc, no dynamic linker, no file-backed mmap.  The UVS1 weights file is
; read sequentially into a brk() arena; attention, RoPE, KV cache and the full
; layer/MoE orchestration live here, matvec/norm/act kernels in kernels.asm.
;
; usage: ./bin/decoder model.uvs prompt.bin out_logits.bin
;        ./bin/decoder model.uvs prompt.bin out_tokens.bin MAX_NEW   (greedy decode)
;
; Internal helpers preserve rbx, r12-r15.

default rel

extern uvs_gemv_f32
extern uvs_gemv_q8_0
extern uvs_gemv_q4_0
extern uvs_rmsnorm
extern uvs_silu_mul
extern uvs_add
extern uvs_embed_row
extern uvs_softmax
extern uvs_topk
extern uvs_argmax
extern uvs_expf

global _start

%define MAX_LAYERS 64
%define MAX_EXPERTS 256
%define E_DTYPE 72
%define E_NDIM 76
%define E_DIMS 80
%define E_OFF 96

section .rodata
align 4
dc_one:     dd 1.0
dc_ten:     dd 10.0
dc_tenth:   dd 0.1
dc_neg2:    dd -2.0
dc_eps20:   dd 1.0e-20
dc_negbig:  dd -1.0e30

s_embed:    db "model.embed_tokens.weight", 0
s_lmhead:   db "lm_head.weight", 0
s_norm:     db "model.norm.weight", 0
s_in_ln:    db "model.layers.%d.input_layernorm.weight", 0
s_post_ln:  db "model.layers.%d.post_attention_layernorm.weight", 0
s_q:        db "model.layers.%d.self_attn.q_proj.weight", 0
s_k:        db "model.layers.%d.self_attn.k_proj.weight", 0
s_v:        db "model.layers.%d.self_attn.v_proj.weight", 0
s_o:        db "model.layers.%d.self_attn.o_proj.weight", 0
s_router:   db "model.layers.%d.mlp.gate.weight", 0
s_dgate:    db "model.layers.%d.mlp.gate_proj.weight", 0
s_dup:      db "model.layers.%d.mlp.up_proj.weight", 0
s_ddown:    db "model.layers.%d.mlp.down_proj.weight", 0
s_sh_gate:  db "model.layers.%d.mlp.shared_experts.gate_proj.weight", 0
s_sh_up:    db "model.layers.%d.mlp.shared_experts.up_proj.weight", 0
s_sh_down:  db "model.layers.%d.mlp.shared_experts.down_proj.weight", 0
s_ex_gate:  db "model.layers.%d.mlp.experts.%d.gate_proj.weight", 0
s_ex_up:    db "model.layers.%d.mlp.experts.%d.up_proj.weight", 0
s_ex_down:  db "model.layers.%d.mlp.experts.%d.down_proj.weight", 0

s_k_hidden: db "hidden", 0
s_k_nlayers: db "n_layers", 0
s_k_nheads: db "n_heads", 0
s_k_vocab:  db "vocab", 0
s_k_nexp:   db "n_experts", 0
s_k_topk:   db "top_k", 0
s_k_eps:    db "eps", 0
s_k_theta:  db "rope_theta", 0
s_k_rscale: db "routed_scaling", 0
s_k_normtopk: db "norm_topk_prob", 0

m_oom:      db "decoder: out of memory", 10, 0
m_open:     db "decoder: cannot load file", 10, 0
m_magic:    db "decoder: not a UVS1 v1 file", 10, 0
m_cfg:      db "decoder: bad cfg", 10, 0
m_missing:  db "decoder: missing tensor", 10, 0
m_dtype:    db "decoder: unsupported weight dtype", 10, 0
m_prompt:   db "decoder: bad prompt", 10, 0
m_out:      db "decoder: cannot write output", 10, 0
m_usage:    db "usage: decoder model.uvs prompt.bin out_logits.bin [max_new_tokens]", 10, 0

section .bss
align 8
model_buf:  resq 1
prompt_buf: resq 1
cfg_buf:    resq 1
cfg_size:   resq 1
prompt_size: resq 1
heap_cur:   resq 1
arg_model:  resq 1
arg_prompt: resq 1
arg_out:    resq 1
arg_gen:    resq 1
pathbuf:    resb 1024
namebuf:    resb 160

hidden:     resd 1
n_layers:   resd 1
n_heads:    resd 1
vocab:      resd 1
n_experts:  resd 1
top_k:      resd 1
norm_topk:  resd 1
hd:         resd 1
half:       resd 1
L:          resd 1
kv_cap:     resd 1
max_new:    resd 1
cur_pos:    resd 1
gen_count:  resd 1
gen_tok:    resd 1
gen_fd:     resd 1
max_inter:  resd 1

f_eps:      resd 1
f_theta:    resd 1
f_rscale:   resd 1
f_scale:    resd 1
f_hd:       resd 1
f_ln_theta: resd 1

t_embed:    resq 1
t_lmhead:   resq 1
t_norm:     resq 1
t_in_ln:    resq MAX_LAYERS
t_post_ln:  resq MAX_LAYERS
t_q:        resq MAX_LAYERS
t_k:        resq MAX_LAYERS
t_v:        resq MAX_LAYERS
t_o:        resq MAX_LAYERS
t_router:   resq MAX_LAYERS
t_dgate:    resq MAX_LAYERS
t_dup:      resq MAX_LAYERS
t_ddown:    resq MAX_LAYERS
t_sh_gate:  resq MAX_LAYERS
t_sh_up:    resq MAX_LAYERS
t_sh_down:  resq MAX_LAYERS
t_ex_gate:  resq MAX_LAYERS*MAX_EXPERTS
t_ex_up:    resq MAX_LAYERS*MAX_EXPERTS
t_ex_down:  resq MAX_LAYERS*MAX_EXPERTS
is_moe:     resd MAX_LAYERS

xbuf:       resq 1
hbuf:       resq 1
qbuf:       resq 1
kbuf:       resq 1
vbuf:       resq 1
attnv:      resq 1
ybuf:       resq 1
tmpbuf:     resq 1
xnbuf:      resq 1
gbbuf:      resq 1
ubbuf:      resq 1
abbuf:      resq 1
rlog:       resq 1
rprob:      resq 1
ridx:       resq 1
rwt:        resq 1
scores:     resq 1
cosbuf:     resq 1
sinbuf:     resq 1
inv_freq:   resq 1
logits:     resq 1
kv_k:       resq 1
kv_v:       resq 1

section .text

; ---------------------------------------------------------------- syscalls
; die(rdi = NUL-terminated message) -> write(2) + exit(1)
die:
    mov     rsi, rdi
    xor     edx, edx
.len:
    cmp     byte [rsi + rdx], 0
    je      .w
    inc     rdx
    jmp     .len
.w:
    mov     eax, 1
    mov     edi, 2
    syscall
    mov     eax, 60
    mov     edi, 1
    syscall

; heap_alloc(rdi = bytes) -> rax = 16-byte aligned pointer (brk arena)
heap_alloc:
    mov     rsi, rdi
    add     rsi, 31
    and     rsi, -16
    mov     rax, [heap_cur]
    test    rax, rax
    jnz     .have
    push    rsi
    xor     edi, edi
    mov     eax, 12
    syscall
    pop     rsi
    mov     [heap_cur], rax
.have:
    mov     rdi, [heap_cur]
    lea     rdx, [rdi + rsi]
    push    rdi
    push    rdx
    mov     rdi, rdx
    mov     eax, 12
    syscall
    pop     rdx
    pop     rdi
    cmp     rax, rdx
    jne     .oom
    mov     [heap_cur], rdx
    mov     rax, rdi
    ret
.oom:
    lea     rdi, [m_oom]
    call    die

; alloc_slot(rdi = &slot, rsi = bytes)
alloc_slot:
    push    rdi
    mov     rdi, rsi
    call    heap_alloc
    pop     rdi
    mov     [rdi], rax
    ret

; load_file(rdi = path) -> rax = buffer (or 0), rdx = size
load_file:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi
    mov     eax, 2                  ; open(path, O_RDONLY)
    mov     rdi, rbx
    xor     esi, esi
    xor     edx, edx
    syscall
    test    rax, rax
    js      .fail
    mov     r12d, eax               ; fd
    sub     rsp, 160
    mov     eax, 5                  ; fstat
    mov     edi, r12d
    mov     rsi, rsp
    syscall
    test    rax, rax
    js      .fail_stack
    mov     r13, [rsp + 48]         ; st_size
    add     rsp, 160
    test    r13, r13
    jz      .fail_close
    mov     rdi, r13
    add     rdi, 16                 ; slack so callers can NUL-terminate
    call    heap_alloc
    mov     r14, rax
    xor     r15, r15
.read:
    cmp     r15, r13
    jae     .done
    mov     eax, 0                  ; read(fd, buf+total, size-total)
    mov     edi, r12d
    lea     rsi, [r14 + r15]
    mov     rdx, r13
    sub     rdx, r15
    syscall
    test    rax, rax
    jle     .fail_close
    add     r15, rax
    jmp     .read
.done:
    mov     eax, 3
    mov     edi, r12d
    syscall
    mov     rax, r14
    mov     rdx, r13
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.fail_stack:
    add     rsp, 160
.fail_close:
    mov     eax, 3
    mov     edi, r12d
    syscall
.fail:
    xor     eax, eax
    xor     edx, edx
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; find_tensor(rdi = name) -> rax = pointer to 128-byte table entry (or 0)
find_tensor:
    mov     r8, [model_buf]
    add     r8, 64
    mov     r9d, [r8 - 56]          ; header n_tensors
    mov     r10, rdi
.next:
    test    r9d, r9d
    jz      .none
    xor     ecx, ecx
.cmp:
    mov     al, [r8 + rcx]
    mov     dl, [r10 + rcx]
    cmp     al, dl
    jne     .nope
    test    al, al
    jz      .found
    inc     ecx
    cmp     ecx, 72
    jb      .cmp
.found:
    mov     rax, r8
    ret
.nope:
    add     r8, 128
    dec     r9d
    jmp     .next
.none:
    xor     eax, eax
    ret

; streq(rdi, rsi) -> eax = 1 if equal
streq:
.loop:
    mov     al, [rdi]
    mov     dl, [rsi]
    cmp     al, dl
    jne     .no
    test    al, al
    jz      .yes
    inc     rdi
    inc     rsi
    jmp     .loop
.no:
    xor     eax, eax
    ret
.yes:
    mov     eax, 1
    ret

; fmt1(rdi = dst, rsi = template, edx = num): replace one %d
fmt1:
    push    rbx
    push    r12
    mov     rbx, rdi
    mov     r12, rsi
    mov     r9d, edx
.loop:
    mov     al, [r12]
    test    al, al
    jz      .done
    inc     r12
    cmp     al, '%'
    je      .num
    mov     [rbx], al
    inc     rbx
    jmp     .loop
.num:
    inc     r12                     ; skip 'd'
    sub     rsp, 16
    lea     r10, [rsp + 16]
    mov     eax, r9d
    mov     ecx, 10
.div:
    xor     edx, edx
    div     ecx
    add     dl, '0'
    dec     r10
    mov     [r10], dl
    test    eax, eax
    jnz     .div
    lea     r11, [rsp + 16]
.cpy:
    cmp     r10, r11
    jae     .copied
    mov     al, [r10]
    mov     [rbx], al
    inc     r10
    inc     rbx
    jmp     .cpy
.copied:
    add     rsp, 16
    jmp     .loop
.done:
    mov     byte [rbx], 0
    pop     r12
    pop     rbx
    ret

; fmt2(rdi = dst, rsi = template, edx = num1, ecx = num2): two %d
fmt2:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi
    mov     r12, rsi
    mov     r14d, edx
    mov     r15d, ecx
    xor     r13d, r13d
.loop:
    mov     al, [r12]
    test    al, al
    jz      .done
    inc     r12
    cmp     al, '%'
    je      .num
    mov     [rbx], al
    inc     rbx
    jmp     .loop
.num:
    inc     r12                     ; skip 'd'
    mov     eax, r14d
    test    r13d, r13d
    jz      .picked
    mov     eax, r15d
.picked:
    inc     r13d
    sub     rsp, 16
    lea     r10, [rsp + 16]
    mov     ecx, 10
.div:
    xor     edx, edx
    div     ecx
    add     dl, '0'
    dec     r10
    mov     [r10], dl
    test    eax, eax
    jnz     .div
    lea     r11, [rsp + 16]
.cpy:
    cmp     r10, r11
    jae     .copied
    mov     al, [r10]
    mov     [rbx], al
    inc     r10
    inc     rbx
    jmp     .cpy
.copied:
    add     rsp, 16
    jmp     .loop
.done:
    mov     byte [rbx], 0
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; parse_u32(rdi = string) -> eax
parse_u32:
    xor     eax, eax
.skip:
    movzx   edx, byte [rdi]
    cmp     dl, ' '
    je      .sp
    cmp     dl, 9
    je      .sp
    jmp     .digits
.sp:
    inc     rdi
    jmp     .skip
.digits:
    movzx   edx, byte [rdi]
    sub     edx, '0'
    cmp     edx, 9
    ja      .done
    imul    eax, eax, 10
    add     eax, edx
    inc     rdi
    jmp     .digits
.done:
    ret

; parse_f32(rdi = string) -> xmm0 (handles sign, fraction, e exponent)
parse_f32:
    vxorps  xmm0, xmm0, xmm0
    mov     r8d, 1                  ; sign
.skip:
    movzx   eax, byte [rdi]
    cmp     al, ' '
    je      .adv
    cmp     al, 9
    je      .adv
    jmp     .sign
.adv:
    inc     rdi
    jmp     .skip
.sign:
    cmp     al, '-'
    jne     .plus
    mov     r8d, -1
    inc     rdi
    jmp     .int
.plus:
    cmp     al, '+'
    jne     .int
    inc     rdi
.int:
    movzx   eax, byte [rdi]
    sub     eax, '0'
    cmp     eax, 9
    ja      .dot
    vmulss  xmm0, xmm0, [dc_ten]
    cvtsi2ss xmm1, eax
    vaddss  xmm0, xmm0, xmm1
    inc     rdi
    jmp     .int
.dot:
    movzx   eax, byte [rdi]
    cmp     al, '.'
    jne     .exp
    inc     rdi
    vmovss  xmm2, [dc_tenth]
.frac:
    movzx   eax, byte [rdi]
    sub     eax, '0'
    cmp     eax, 9
    ja      .exp
    cvtsi2ss xmm1, eax
    vmulss  xmm1, xmm1, xmm2
    vaddss  xmm0, xmm0, xmm1
    vmulss  xmm2, xmm2, [dc_tenth]
    inc     rdi
    jmp     .frac
.exp:
    movzx   eax, byte [rdi]
    or      al, 0x20
    cmp     al, 'e'
    jne     .finish
    inc     rdi
    mov     r9d, 1
    movzx   eax, byte [rdi]
    cmp     al, '-'
    jne     .eplus
    mov     r9d, -1
    inc     rdi
    jmp     .edig
.eplus:
    cmp     al, '+'
    jne     .edig
    inc     rdi
.edig:
    xor     r10d, r10d
.edigloop:
    movzx   eax, byte [rdi]
    sub     eax, '0'
    cmp     eax, 9
    ja      .edone
    imul    r10d, r10d, 10
    add     r10d, eax
    inc     rdi
    jmp     .edigloop
.edone:
    vmovss  xmm2, [dc_ten]
    xor     r11d, r11d
.mul10:
    cmp     r11d, r10d
    jae     .finish
    test    r9d, r9d
    js      .div10
    vmulss  xmm0, xmm0, xmm2
    jmp     .next10
.div10:
    vdivss  xmm0, xmm0, xmm2
.next10:
    inc     r11d
    jmp     .mul10
.finish:
    cmp     r8d, 0
    jg      .ret
    vxorps  xmm1, xmm1, xmm1
    vsubss  xmm0, xmm1, xmm0
.ret:
    ret

%macro CFG_INTKEY 2
    lea     rdi, [r14]
    lea     rsi, [%1]
    call    streq
    test    eax, eax
    jz      %%next
    mov     rdi, r15
    call    parse_u32
    mov     [%2], eax
    jmp     .advance
%%next:
%endmacro

%macro CFG_FLTKEY 2
    lea     rdi, [r14]
    lea     rsi, [%1]
    call    streq
    test    eax, eax
    jz      %%next
    mov     rdi, r15
    call    parse_f32
    vmovss  [%2], xmm0
    jmp     .advance
%%next:
%endmacro

; parse_cfg(): parse cfg_buf key=value lines into globals
parse_cfg:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     dword [f_eps], 0x358637bd       ; 1e-6
    mov     dword [f_theta], 0x461c4000     ; 10000.0
    mov     dword [f_rscale], 0x3f800000    ; 1.0
    mov     dword [norm_topk], 0
    mov     dword [hidden], 0
    mov     dword [n_layers], 0
    mov     dword [n_heads], 0
    mov     dword [vocab], 0
    mov     dword [n_experts], 0
    mov     dword [top_k], 0
    mov     r12, [cfg_buf]
    mov     r13, [cfg_size]
    add     r13, r12
.next_line:
    cmp     r12, r13
    jae     .done
    mov     r14, r12                ; line start
    mov     r15, r12
.find_nl:
    mov     al, [r15]
    test    al, al
    jz      .nl_found
    cmp     al, 10
    je      .nl_found
    cmp     al, 13
    je      .nl_found
    inc     r15
    jmp     .find_nl
.nl_found:
    mov     rbx, r15
    inc     rbx                     ; next line
    mov     byte [r15], 0
    cmp     r14, r15
    je      .advance
    mov     rdi, r14
.find_eq:
    mov     al, [rdi]
    test    al, al
    jz      .advance
    cmp     al, '='
    je      .got_eq
    inc     rdi
    jmp     .find_eq
.got_eq:
    mov     byte [rdi], 0
    lea     r15, [rdi + 1]          ; value
    CFG_INTKEY s_k_hidden, hidden
    CFG_INTKEY s_k_nlayers, n_layers
    CFG_INTKEY s_k_nheads, n_heads
    CFG_INTKEY s_k_vocab, vocab
    CFG_INTKEY s_k_nexp, n_experts
    CFG_INTKEY s_k_topk, top_k
    CFG_FLTKEY s_k_eps, f_eps
    CFG_FLTKEY s_k_theta, f_theta
    CFG_FLTKEY s_k_rscale, f_rscale
    CFG_INTKEY s_k_normtopk, norm_topk
.advance:
    mov     r12, rbx
    jmp     .next_line
.done:
    ; require core dims
    cmp     dword [hidden], 0
    je      .bad
    cmp     dword [n_layers], 0
    je      .bad
    cmp     dword [n_heads], 0
    je      .bad
    cmp     dword [vocab], 0
    je      .bad
    cmp     dword [n_experts], 0
    je      .bad
    cmp     dword [top_k], 0
    je      .bad
    cmp     dword [n_layers], MAX_LAYERS
    ja      .bad
    cmp     dword [n_experts], MAX_EXPERTS
    ja      .bad
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.bad:
    lea     rdi, [m_cfg]
    call    die

; ---------------------------------------------------------------- resolve
%macro RESOLVE1 2
    lea     rdi, [namebuf]
    lea     rsi, [%1]
    mov     edx, ebx
    call    fmt1
    lea     rdi, [namebuf]
    call    find_tensor
    test    rax, rax
    jz      .missing
    mov     [%2 + rbx*8], rax
%endmacro

resolve:
    push    rbx
    push    r12
    push    r13
    lea     rdi, [s_embed]
    call    find_tensor
    test    rax, rax
    jz      .missing
    mov     [t_embed], rax
    lea     rdi, [s_lmhead]
    call    find_tensor
    test    rax, rax
    jz      .missing
    mov     [t_lmhead], rax
    lea     rdi, [s_norm]
    call    find_tensor
    test    rax, rax
    jz      .missing
    mov     [t_norm], rax
    xor     ebx, ebx
.layer_loop:
    cmp     ebx, [n_layers]
    jae     .done
    RESOLVE1 s_in_ln, t_in_ln
    RESOLVE1 s_post_ln, t_post_ln
    RESOLVE1 s_q, t_q
    RESOLVE1 s_k, t_k
    RESOLVE1 s_v, t_v
    RESOLVE1 s_o, t_o
    ; router exists iff the layer is MoE
    lea     rdi, [namebuf]
    lea     rsi, [s_router]
    mov     edx, ebx
    call    fmt1
    lea     rdi, [namebuf]
    call    find_tensor
    test    rax, rax
    jz      .dense
    mov     dword [is_moe + rbx*4], 1
    mov     [t_router + rbx*8], rax
    RESOLVE1 s_sh_gate, t_sh_gate
    RESOLVE1 s_sh_up, t_sh_up
    RESOLVE1 s_sh_down, t_sh_down
    mov     rax, [t_sh_gate + rbx*8]
    mov     eax, [rax + E_DIMS]
    cmp     eax, [max_inter]
    jbe     .no_inter1
    mov     [max_inter], eax
.no_inter1:
    xor     r12d, r12d
.exp_loop:
    cmp     r12d, [n_experts]
    jae     .layer_next
    mov     r13, rbx
    imul    r13, r13, MAX_EXPERTS
    add     r13, r12
    lea     rdi, [namebuf]
    lea     rsi, [s_ex_gate]
    mov     edx, ebx
    mov     ecx, r12d
    call    fmt2
    lea     rdi, [namebuf]
    call    find_tensor
    test    rax, rax
    jz      .missing
    mov     [t_ex_gate + r13*8], rax
    lea     rdi, [namebuf]
    lea     rsi, [s_ex_up]
    mov     edx, ebx
    mov     ecx, r12d
    call    fmt2
    lea     rdi, [namebuf]
    call    find_tensor
    test    rax, rax
    jz      .missing
    mov     [t_ex_up + r13*8], rax
    lea     rdi, [namebuf]
    lea     rsi, [s_ex_down]
    mov     edx, ebx
    mov     ecx, r12d
    call    fmt2
    lea     rdi, [namebuf]
    call    find_tensor
    test    rax, rax
    jz      .missing
    mov     [t_ex_down + r13*8], rax
    test    r12d, r12d
    jnz     .exp_next
    mov     eax, [rax + E_DIMS]
    cmp     eax, [max_inter]
    jbe     .exp_next
    mov     [max_inter], eax
.exp_next:
    inc     r12d
    jmp     .exp_loop
.dense:
    mov     dword [is_moe + rbx*4], 0
    RESOLVE1 s_dgate, t_dgate
    RESOLVE1 s_dup, t_dup
    RESOLVE1 s_ddown, t_ddown
    mov     rax, [t_dgate + rbx*8]
    mov     eax, [rax + E_DIMS]
    cmp     eax, [max_inter]
    jbe     .layer_next
    mov     [max_inter], eax
.layer_next:
    inc     ebx
    jmp     .layer_loop
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret
.missing:
    lea     rdi, [m_missing]
    call    die

; ---------------------------------------------------------------- matvec
; matvec(rdi = Ent*, rsi = x, rdx = y)
matvec:
    push    rbx
    push    r12
    mov     rbx, rdi
    mov     r12, rsi
    mov     r9, rdx
    mov     eax, [rbx + E_DTYPE]
    cmp     eax, 0
    je      .f32
    cmp     eax, 3
    je      .q8
    cmp     eax, 4
    je      .q4
    lea     rdi, [m_dtype]
    call    die
.f32:
    mov     rdi, r9
    mov     rsi, r12
    mov     rdx, [rbx + E_OFF]
    add     rdx, [model_buf]
    mov     ecx, [rbx + E_DIMS]
    mov     r8d, [rbx + E_DIMS + 4]
    call    uvs_gemv_f32
    jmp     .ret
.q8:
    mov     rdi, r9
    mov     rsi, r12
    mov     rdx, [rbx + E_OFF]
    add     rdx, [model_buf]
    mov     ecx, [rbx + E_DIMS]
    mov     r8d, [rbx + E_DIMS + 4]
    call    uvs_gemv_q8_0
    jmp     .ret
.q4:
    mov     rdi, r9
    mov     rsi, r12
    mov     rdx, [rbx + E_OFF]
    add     rdx, [model_buf]
    mov     ecx, [rbx + E_DIMS]
    mov     r8d, [rbx + E_DIMS + 4]
    call    uvs_gemv_q4_0
.ret:
    pop     r12
    pop     rbx
    ret

; mlp3(rdi=gate, rsi=up, rdx=down, rcx=x, r8=out)
mlp3:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     r15, rcx
    mov     rbx, r8
    mov     rdi, r12
    mov     rsi, r15
    mov     rdx, [gbbuf]
    call    matvec
    mov     rdi, r13
    mov     rsi, r15
    mov     rdx, [ubbuf]
    call    matvec
    mov     rdi, [abbuf]
    mov     rsi, [gbbuf]
    mov     rdx, [ubbuf]
    mov     ecx, [r12 + E_DIMS]
    call    uvs_silu_mul
    mov     rdi, r14
    mov     rsi, [abbuf]
    mov     rdx, rbx
    call    matvec
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ---------------------------------------------------------------- trig (x87, no libc)
; uvs_sincosf: xmm0 = angle -> xmm0 = sin, xmm1 = cos
uvs_sincosf:
    sub     rsp, 16
    vmovss  [rsp], xmm0
    fld     dword [rsp]
    fsin
    fstp    dword [rsp + 4]
    fld     dword [rsp]
    fcos
    fstp    dword [rsp + 8]
    vmovss  xmm0, [rsp + 4]
    vmovss  xmm1, [rsp + 8]
    add     rsp, 16
    ret

; uvs_logf: xmm0 = x -> xmm0 = ln(x) (x > 0)
uvs_logf:
    sub     rsp, 8
    vmovss  [rsp], xmm0
    fldln2
    fld     dword [rsp]
    fyl2x
    fstp    dword [rsp]
    vmovss  xmm0, [rsp]
    add     rsp, 8
    ret

; compute_rope_tables(edi = position)
compute_rope_tables:
    push    rbx
    push    r12
    push    r13
    mov     ebx, edi
    xor     r12d, r12d
.loop:
    cmp     r12d, [half]
    jae     .done
    cvtsi2ss xmm0, ebx
    mov     rax, [inv_freq]
    vmulss  xmm0, xmm0, [rax + r12*4]
    call    uvs_sincosf
    mov     rax, [sinbuf]
    vmovss  [rax + r12*4], xmm0
    mov     rax, [cosbuf]
    vmovss  [rax + r12*4], xmm1
    inc     r12d
    jmp     .loop
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; rope_apply(rdi = vector of n_heads x hd)
rope_apply:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     rsi, [cosbuf]
    mov     rdi, [sinbuf]
    xor     r12d, r12d
.head:
    cmp     r12d, [n_heads]
    jae     .done
    mov     eax, [hd]
    imul    rax, r12
    shl     rax, 2
    lea     r13, [rbx + rax]
    xor     ecx, ecx
.i:
    cmp     ecx, [half]
    jae     .next_head
    mov     eax, [half]
    lea     edx, [ecx + eax]
    vmovss  xmm0, [r13 + rcx*4]
    vmovss  xmm1, [r13 + rdx*4]
    vmovss  xmm2, [rsi + rcx*4]
    vmovss  xmm3, [rdi + rcx*4]
    vmulss  xmm4, xmm0, xmm2
    vmulss  xmm5, xmm1, xmm3
    vsubss  xmm4, xmm4, xmm5
    vmulss  xmm1, xmm1, xmm2
    vmulss  xmm0, xmm0, xmm3
    vaddss  xmm1, xmm1, xmm0
    vmovss  [r13 + rcx*4], xmm4
    vmovss  [r13 + rdx*4], xmm1
    inc     ecx
    jmp     .i
.next_head:
    inc     r12d
    jmp     .head
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ---------------------------------------------------------------- vector helpers
; copy_bytes(rdi=dst, rsi=src, rdx=bytes); DF must be 0
copy_bytes:
    mov     rcx, rdx
    rep     movsb
    ret

; zero_f32(rdi = vec, ecx = n)
zero_f32:
    vxorps  ymm0, ymm0, ymm0
    xor     eax, eax
    mov     edx, ecx
    and     edx, -8
.v:
    cmp     eax, edx
    jae     .t
    vmovups [rdi + rax*4], ymm0
    add     eax, 8
    jmp     .v
.t:
    cmp     eax, ecx
    jae     .d
    vmovss  [rdi + rax*4], xmm0
    inc     eax
    jmp     .t
.d:
    vzeroupper
    ret

; dot_f32(rdi=a, rsi=b, ecx=n) -> xmm0
dot_f32:
    vxorps  ymm0, ymm0, ymm0
    xor     eax, eax
    mov     edx, ecx
    and     edx, -8
.vec:
    cmp     eax, edx
    jae     .hsum
    vmovups ymm1, [rdi + rax*4]
    vfmadd231ps ymm0, ymm1, [rsi + rax*4]
    add     eax, 8
    jmp     .vec
.hsum:
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
.tail:
    cmp     eax, ecx
    jae     .done
    vmovss  xmm1, [rdi + rax*4]
    vmulss  xmm1, xmm1, [rsi + rax*4]
    vaddss  xmm0, xmm0, xmm1
    inc     eax
    jmp     .tail
.done:
    vzeroupper
    ret

; axpy_f32(rdi = acc, rsi = v, xmm0 = alpha, ecx = n): acc += alpha*v
axpy_f32:
    vbroadcastss ymm2, xmm0
    xor     eax, eax
    mov     edx, ecx
    and     edx, -8
.vec:
    cmp     eax, edx
    jae     .tail
    vmovups ymm1, [rdi + rax*4]
    vfmadd231ps ymm1, ymm2, [rsi + rax*4]
    vmovups [rdi + rax*4], ymm1
    add     eax, 8
    jmp     .vec
.tail:
    cmp     eax, ecx
    jae     .done
    vmovss  xmm1, [rdi + rax*4]
    vmovss  xmm3, [rsi + rax*4]
    vfmadd231ss xmm1, xmm3, xmm0
    vmovss  [rdi + rax*4], xmm1
    inc     eax
    jmp     .tail
.done:
    vzeroupper
    ret

; scale_f32(rdi = vec, xmm0 = s, ecx = n)
scale_f32:
    vbroadcastss ymm2, xmm0
    xor     eax, eax
    mov     edx, ecx
    and     edx, -8
.v:
    cmp     eax, edx
    jae     .t
    vmovups ymm1, [rdi + rax*4]
    vmulps  ymm1, ymm1, ymm2
    vmovups [rdi + rax*4], ymm1
    add     eax, 8
    jmp     .v
.t:
    cmp     eax, ecx
    jae     .d
    vmovss  xmm1, [rdi + rax*4]
    vmulss  xmm1, xmm1, xmm0
    vmovss  [rdi + rax*4], xmm1
    inc     eax
    jmp     .t
.d:
    vzeroupper
    ret

; ---------------------------------------------------------------- attention
; attention(rdi = l, esi = p, rdx = q, rcx = attnv_out)
; causal MHA over KV cache entries 0..p for layer l (RoPE already applied)
attention:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 64
    mov     dword [rsp + 0], edi    ; l
    mov     dword [rsp + 8], esi    ; p
    mov     [rsp + 16], rdx         ; q
    mov     [rsp + 24], rcx         ; out
    xor     r13d, r13d              ; hh
.head_loop:
    cmp     r13d, [n_heads]
    jae     .done
    mov     eax, [hd]
    imul    rax, r13
    shl     rax, 2
    mov     r14, [rsp + 16]
    add     r14, rax                ; qh
    vmovss  xmm0, [dc_negbig]
    vmovss  [rsp + 48], xmm0        ; best
    xor     r12d, r12d              ; t
.score_loop:
    cmp     r12d, [rsp + 8]
    ja      .scores_done
    mov     eax, [rsp + 0]
    mov     ecx, [kv_cap]
    imul    rax, rcx
    mov     ecx, r12d
    add     rax, rcx
    mov     ecx, [hidden]
    imul    rax, rcx
    mov     ecx, [hd]
    mov     edx, r13d
    imul    rdx, rcx
    add     rax, rdx
    shl     rax, 2
    mov     rbx, [kv_k]
    add     rbx, rax                ; kt
    mov     rdi, r14
    mov     rsi, rbx
    mov     ecx, [hd]
    call    dot_f32
    vmulss  xmm0, xmm0, [f_scale]
    mov     rax, [scores]
    vmovss  [rax + r12*4], xmm0
    vmovss  xmm1, [rsp + 48]
    vmaxss  xmm1, xmm1, xmm0
    vmovss  [rsp + 48], xmm1
    inc     r12d
    jmp     .score_loop
.scores_done:
    vxorps  xmm0, xmm0, xmm0
    vmovss  [rsp + 52], xmm0        ; sum
    xor     r12d, r12d
.exp_loop:
    cmp     r12d, [rsp + 8]
    ja      .exp_done
    mov     rax, [scores]
    vmovss  xmm0, [rax + r12*4]
    vsubss  xmm0, xmm0, [rsp + 48]
    call    uvs_expf
    mov     rax, [scores]
    vmovss  [rax + r12*4], xmm0
    vmovss  xmm1, [rsp + 52]
    vaddss  xmm1, xmm1, xmm0
    vmovss  [rsp + 52], xmm1
    inc     r12d
    jmp     .exp_loop
.exp_done:
    mov     eax, [hd]
    imul    rax, r13
    shl     rax, 2
    mov     rbx, [rsp + 24]
    add     rbx, rax                ; attn_h
    mov     rdi, rbx
    mov     ecx, [hd]
    call    zero_f32
    xor     r12d, r12d
.acc_loop:
    cmp     r12d, [rsp + 8]
    ja      .acc_done
    mov     eax, [rsp + 0]
    mov     ecx, [kv_cap]
    imul    rax, rcx
    mov     ecx, r12d
    add     rax, rcx
    mov     ecx, [hidden]
    imul    rax, rcx
    mov     ecx, [hd]
    mov     edx, r13d
    imul    rdx, rcx
    add     rax, rdx
    shl     rax, 2
    mov     rsi, [kv_v]
    add     rsi, rax                ; v_t
    mov     rax, [scores]
    vmovss  xmm0, [rax + r12*4]
    mov     rdi, rbx
    mov     ecx, [hd]
    call    axpy_f32
    inc     r12d
    jmp     .acc_loop
.acc_done:
    vmovss  xmm0, [dc_one]
    vdivss  xmm0, xmm0, [rsp + 52]
    mov     rdi, rbx
    mov     ecx, [hd]
    call    scale_f32
    inc     r13d
    jmp     .head_loop
.done:
    add     rsp, 64
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ---------------------------------------------------------------- layer step
; layer_step(rdi = x[H], esi = l, edx = p)
layer_step:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                ; x
    mov     r13d, esi               ; l
    mov     r14d, edx               ; p
    ; ---- attention block
    mov     rax, [t_in_ln + r13*8]
    mov     rdx, [rax + E_OFF]
    add     rdx, [model_buf]
    mov     rdi, [hbuf]
    mov     rsi, r12
    mov     ecx, [hidden]
    vmovss  xmm0, [f_eps]
    call    uvs_rmsnorm
    mov     rdi, [t_q + r13*8]
    mov     rsi, [hbuf]
    mov     rdx, [qbuf]
    call    matvec
    mov     rdi, [t_k + r13*8]
    mov     rsi, [hbuf]
    mov     rdx, [kbuf]
    call    matvec
    mov     rdi, [t_v + r13*8]
    mov     rsi, [hbuf]
    mov     rdx, [vbuf]
    call    matvec
    mov     rdi, [qbuf]
    call    rope_apply
    mov     rdi, [kbuf]
    call    rope_apply
    ; kv cache offset = (l*kv_cap + p) * H * 4 bytes
    mov     eax, r13d
    mov     ecx, [kv_cap]
    imul    rax, rcx
    mov     ecx, r14d
    add     rax, rcx
    mov     ecx, [hidden]
    imul    rax, rcx
    shl     rax, 2
    mov     rbx, rax
    mov     rdi, [kv_k]
    add     rdi, rbx
    mov     rsi, [kbuf]
    mov     edx, [hidden]
    shl     rdx, 2
    call    copy_bytes
    mov     rdi, [kv_v]
    add     rdi, rbx
    mov     rsi, [vbuf]
    mov     edx, [hidden]
    shl     rdx, 2
    call    copy_bytes
    mov     edi, r13d
    mov     esi, r14d
    mov     rdx, [qbuf]
    mov     rcx, [attnv]
    call    attention
    mov     rdi, [t_o + r13*8]
    mov     rsi, [attnv]
    mov     rdx, [tmpbuf]
    call    matvec
    mov     rdi, r12
    mov     rsi, r12
    mov     rdx, [tmpbuf]
    mov     ecx, [hidden]
    call    uvs_add
    ; ---- MLP / MoE block
    mov     rax, [t_post_ln + r13*8]
    mov     rdx, [rax + E_OFF]
    add     rdx, [model_buf]
    mov     rdi, [hbuf]
    mov     rsi, r12
    mov     ecx, [hidden]
    vmovss  xmm0, [f_eps]
    call    uvs_rmsnorm
    cmp     dword [is_moe + r13*4], 0
    jne     .moe
    mov     rdi, [t_dgate + r13*8]
    mov     rsi, [t_dup + r13*8]
    mov     rdx, [t_ddown + r13*8]
    mov     rcx, [hbuf]
    mov     r8, [ybuf]
    call    mlp3
    jmp     .mlp_done
.moe:
    mov     rdi, [t_router + r13*8]
    mov     rsi, [hbuf]
    mov     rdx, [rlog]
    call    matvec
    mov     rdi, [rprob]
    mov     rsi, [rlog]
    mov     edx, [n_experts]
    call    uvs_softmax
    mov     rdi, [ridx]
    mov     rsi, [rwt]
    mov     rdx, [rprob]
    mov     ecx, [n_experts]
    mov     r8d, [top_k]
    call    uvs_topk
    mov     rsi, [rwt]
    mov     ecx, [top_k]
    cmp     dword [norm_topk], 0
    je      .scale_plain
    vxorps  xmm0, xmm0, xmm0
    xor     eax, eax
.sum_w:
    cmp     eax, ecx
    jae     .sum_done
    vaddss  xmm0, xmm0, [rsi + rax*4]
    inc     eax
    jmp     .sum_w
.sum_done:
    vaddss  xmm0, xmm0, [dc_eps20]
    vmovss  xmm1, [f_rscale]
    vdivss  xmm1, xmm1, xmm0
    xor     eax, eax
.norm_w:
    cmp     eax, ecx
    jae     .mlp_zero
    vmovss  xmm2, [rsi + rax*4]
    vmulss  xmm2, xmm2, xmm1
    vmovss  [rsi + rax*4], xmm2
    inc     eax
    jmp     .norm_w
.scale_plain:
    vmovss  xmm1, [f_rscale]
    xor     eax, eax
.scale_loop:
    cmp     eax, ecx
    jae     .mlp_zero
    vmovss  xmm2, [rsi + rax*4]
    vmulss  xmm2, xmm2, xmm1
    vmovss  [rsi + rax*4], xmm2
    inc     eax
    jmp     .scale_loop
.mlp_zero:
    mov     rdi, [ybuf]
    mov     ecx, [hidden]
    call    zero_f32
    xor     r15d, r15d              ; expert slot t
.exp_loop:
    cmp     r15d, [top_k]
    jae     .shared
    mov     rax, [ridx]
    mov     eax, [rax + r15*4]      ; expert id e
    mov     rbx, r13
    imul    rbx, rbx, MAX_EXPERTS
    add     rbx, rax
    mov     rdi, [t_ex_gate + rbx*8]
    mov     rsi, [t_ex_up + rbx*8]
    mov     rdx, [t_ex_down + rbx*8]
    mov     rcx, [hbuf]
    mov     r8, [tmpbuf]
    call    mlp3
    mov     rax, [rwt]
    vmovss  xmm0, [rax + r15*4]
    mov     rdi, [ybuf]
    mov     rsi, [tmpbuf]
    mov     ecx, [hidden]
    call    axpy_f32
    inc     r15d
    jmp     .exp_loop
.shared:
    mov     rdi, [t_sh_gate + r13*8]
    mov     rsi, [t_sh_up + r13*8]
    mov     rdx, [t_sh_down + r13*8]
    mov     rcx, [hbuf]
    mov     r8, [tmpbuf]
    call    mlp3
    mov     rdi, [ybuf]
    mov     rsi, [ybuf]
    mov     rdx, [tmpbuf]
    mov     ecx, [hidden]
    call    uvs_add
.mlp_done:
    mov     rdi, r12
    mov     rsi, r12
    mov     rdx, [ybuf]
    mov     ecx, [hidden]
    call    uvs_add
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

%macro ALLOC_SLOT 2
    lea     rdi, [%1]
    mov     rsi, %2
    call    alloc_slot
%endmacro

; ---------------------------------------------------------------- entry
_start:
    mov     rbp, rsp
    mov     r10d, [rbp]
    cmp     r10d, 4
    jb      .usage
    cmp     r10d, 5
    ja      .usage
    mov     rax, [rbp + 16]
    mov     [arg_model], rax
    mov     rax, [rbp + 24]
    mov     [arg_prompt], rax
    mov     rax, [rbp + 32]
    mov     [arg_out], rax
    mov     dword [max_new], 0
    cmp     r10d, 5
    jne     .args_done
    mov     rdi, [rbp + 40]
    call    parse_u32
    mov     [max_new], eax
.args_done:
    cld
    and     rsp, -16

    ; ---- sequential load of weights
    mov     rdi, [arg_model]
    call    load_file
    test    rax, rax
    jz      .model_fail
    mov     [model_buf], rax
    cmp     dword [rax], 0x31535655 ; "UVS1"
    jne     .bad_magic
    cmp     dword [rax + 4], 1
    jne     .bad_magic

    ; ---- load companion <model>.cfg
    lea     rdi, [pathbuf]
    mov     rsi, [arg_model]
.cp:
    mov     al, [rsi]
    test    al, al
    jz      .cp_done
    mov     [rdi], al
    inc     rdi
    inc     rsi
    jmp     .cp
.cp_done:
    mov     byte [rdi], '.'
    mov     byte [rdi + 1], 'c'
    mov     byte [rdi + 2], 'f'
    mov     byte [rdi + 3], 'g'
    mov     byte [rdi + 4], 0
    lea     rdi, [pathbuf]
    call    load_file
    test    rax, rax
    jz      .cfg_fail
    mov     [cfg_buf], rax
    mov     [cfg_size], rdx
    mov     byte [rax + rdx], 0
    call    parse_cfg

    ; ---- derived dims
    mov     eax, [hidden]
    xor     edx, edx
    div     dword [n_heads]         ; eax = hd
    mov     [hd], eax
    shr     eax, 1
    mov     [half], eax
    mov     eax, [hd]
    cvtsi2ss xmm0, eax
    vmovss  [f_hd], xmm0
    vsqrtss xmm1, xmm0, xmm0
    vmovss  xmm2, [dc_one]
    vdivss  xmm2, xmm2, xmm1
    vmovss  [f_scale], xmm2

    ; ---- resolve tensor table
    call    resolve

    ; ---- load prompt (sequential)
    mov     rdi, [arg_prompt]
    call    load_file
    test    rax, rax
    jz      .prompt_fail
    mov     [prompt_buf], rax
    mov     [prompt_size], rdx
    mov     eax, [rax]
    mov     [L], eax
    test    eax, eax
    jz      .prompt_fail

    ; ---- scratch + KV cache
    mov     eax, [hidden]
    shl     rax, 2
    mov     r13, rax
    ALLOC_SLOT xbuf, r13
    ALLOC_SLOT hbuf, r13
    ALLOC_SLOT qbuf, r13
    ALLOC_SLOT kbuf, r13
    ALLOC_SLOT vbuf, r13
    ALLOC_SLOT attnv, r13
    ALLOC_SLOT ybuf, r13
    ALLOC_SLOT tmpbuf, r13
    ALLOC_SLOT xnbuf, r13

    mov     eax, [max_inter]
    shl     rax, 2
    mov     r13, rax
    ALLOC_SLOT gbbuf, r13
    ALLOC_SLOT ubbuf, r13
    ALLOC_SLOT abbuf, r13

    mov     eax, [n_experts]
    shl     rax, 2
    mov     r13, rax
    ALLOC_SLOT rlog, r13
    ALLOC_SLOT rprob, r13

    mov     eax, [top_k]
    shl     rax, 2
    mov     r13, rax
    ALLOC_SLOT ridx, r13
    ALLOC_SLOT rwt, r13

    mov     eax, [L]
    add     eax, [max_new]
    mov     [kv_cap], eax
    shl     rax, 2
    mov     r13, rax
    ALLOC_SLOT scores, r13

    mov     eax, [half]
    shl     rax, 2
    mov     r13, rax
    ALLOC_SLOT cosbuf, r13
    ALLOC_SLOT sinbuf, r13
    ALLOC_SLOT inv_freq, r13

    mov     eax, [vocab]
    shl     rax, 2
    mov     r13, rax
    ALLOC_SLOT logits, r13

    mov     eax, [n_layers]
    mov     ecx, [kv_cap]
    imul    rax, rcx
    mov     ecx, [hidden]
    imul    rax, rcx
    shl     rax, 2
    mov     r13, rax
    ALLOC_SLOT kv_k, r13
    ALLOC_SLOT kv_v, r13

    ; ---- RoPE inverse frequencies: inv_freq[i] = theta^(-2i/hd)
    vmovss  xmm0, [f_theta]
    call    uvs_logf
    vmovss  [f_ln_theta], xmm0
    xor     r12d, r12d
.irope:
    cmp     r12d, [half]
    jae     .irope_done
    cvtsi2ss xmm0, r12d
    vmulss  xmm0, xmm0, [dc_neg2]
    vdivss  xmm0, xmm0, [f_hd]
    vmulss  xmm0, xmm0, [f_ln_theta]
    call    uvs_expf
    mov     rax, [inv_freq]
    vmovss  [rax + r12*4], xmm0
    inc     r12d
    jmp     .irope
.irope_done:

    ; ---- streaming prefill: one position at a time
    mov     r14, [prompt_buf]
    add     r14, 4                  ; cursor after n_pos
    xor     r15d, r15d              ; p
.pos_loop:
    cmp     r15d, [L]
    jae     .after_positions
    mov     eax, [r14]              ; kind
    cmp     eax, 0
    jne     .is_vec
    mov     eax, [r14 + 4]          ; token id
    add     r14, 8
    mov     rdx, rax
    mov     r10, [t_embed]
    mov     rdi, [xbuf]
    mov     rsi, r10
    mov     rax, [rsi + E_OFF]
    add     rax, [model_buf]
    mov     rsi, rax
    mov     ecx, [hidden]
    mov     r8d, [r10 + E_DTYPE]
    call    uvs_embed_row
    jmp     .got_pos
.is_vec:
    mov     rdi, [xbuf]
    lea     rsi, [r14 + 4]
    mov     edx, [hidden]
    shl     rdx, 2
    call    copy_bytes
    mov     eax, [hidden]
    shl     rax, 2
    lea     r14, [r14 + rax + 4]
.got_pos:
    mov     edi, r15d
    call    compute_rope_tables
    xor     ebx, ebx                ; l
.layer_loop:
    cmp     ebx, [n_layers]
    jae     .next_pos
    mov     rdi, [xbuf]
    mov     esi, ebx
    mov     edx, r15d
    call    layer_step
    inc     ebx
    jmp     .layer_loop
.next_pos:
    inc     r15d
    jmp     .pos_loop
.after_positions:
    cmp     dword [max_new], 0
    jne     .gen_begin

    ; ---- final norm + lm_head on last hidden state (one-shot logits mode)
    mov     rax, [t_norm]
    mov     rdx, [rax + E_OFF]
    add     rdx, [model_buf]
    mov     rdi, [xnbuf]
    mov     rsi, [xbuf]
    mov     ecx, [hidden]
    vmovss  xmm0, [f_eps]
    call    uvs_rmsnorm
    mov     rdi, [t_lmhead]
    mov     rsi, [xnbuf]
    mov     rdx, [logits]
    call    matvec

    ; ---- write f32[vocab] logits
    mov     eax, 2                  ; open(out, O_WRONLY|O_CREAT|O_TRUNC, 0644)
    mov     rdi, [arg_out]
    mov     esi, 577
    mov     edx, 420
    syscall
    test    rax, rax
    js      .out_fail
    mov     r12d, eax
    mov     r13d, [vocab]
    shl     r13, 2
    xor     r14, r14
.wloop:
    cmp     r14, r13
    jae     .wdone
    mov     eax, 1
    mov     edi, r12d
    mov     rsi, [logits]
    add     rsi, r14
    mov     rdx, r13
    sub     rdx, r14
    syscall
    test    rax, rax
    jle     .out_fail
    add     r14, rax
    jmp     .wloop
.wdone:
    mov     eax, 3
    mov     edi, r12d
    syscall
    mov     eax, 60
    xor     edi, edi
    syscall

    ; ---- greedy decode mode: write u32 token ids to arg_out
.gen_begin:
    mov     eax, 2
    mov     rdi, [arg_out]
    mov     esi, 577
    mov     edx, 420
    syscall
    test    rax, rax
    js      .out_fail
    mov     [gen_fd], eax
    mov     dword [gen_count], 0
    mov     eax, [L]
    mov     [cur_pos], eax
.gen_loop:
    mov     rax, [t_norm]
    mov     rdx, [rax + E_OFF]
    add     rdx, [model_buf]
    mov     rdi, [xnbuf]
    mov     rsi, [xbuf]
    mov     ecx, [hidden]
    vmovss  xmm0, [f_eps]
    call    uvs_rmsnorm
    mov     rdi, [t_lmhead]
    mov     rsi, [xnbuf]
    mov     rdx, [logits]
    call    matvec
    mov     rdi, [logits]
    mov     esi, [vocab]
    call    uvs_argmax
    mov     [gen_tok], eax
    mov     eax, 1
    mov     edi, [gen_fd]
    lea     rsi, [gen_tok]
    mov     edx, 4
    syscall
    cmp     rax, 4
    jne     .out_fail
    inc     dword [gen_count]
    mov     eax, [gen_tok]
    cmp     eax, 1                  ; EOS
    je      .gen_done
    mov     ecx, [gen_count]
    cmp     ecx, [max_new]
    jae     .gen_done
    ; embed next token into xbuf
    mov     rdx, rax
    mov     r10, [t_embed]
    mov     rdi, [xbuf]
    mov     rsi, r10
    mov     rax, [rsi + E_OFF]
    add     rax, [model_buf]
    mov     rsi, rax
    mov     ecx, [hidden]
    mov     r8d, [r10 + E_DTYPE]
    call    uvs_embed_row
    mov     edi, [cur_pos]
    call    compute_rope_tables
    xor     ebx, ebx
.gen_layer_loop:
    cmp     ebx, [n_layers]
    jae     .gen_next
    mov     rdi, [xbuf]
    mov     esi, ebx
    mov     edx, [cur_pos]
    call    layer_step
    inc     ebx
    jmp     .gen_layer_loop
.gen_next:
    inc     dword [cur_pos]
    jmp     .gen_loop
.gen_done:
    mov     eax, 3
    mov     edi, [gen_fd]
    syscall
    mov     eax, 60
    xor     edi, edi
    syscall

.usage:
    lea     rdi, [m_usage]
    call    die
.model_fail:
    lea     rdi, [m_open]
    call    die
.bad_magic:
    lea     rdi, [m_magic]
    call    die
.cfg_fail:
    lea     rdi, [m_cfg]
    call    die
.prompt_fail:
    lea     rdi, [m_prompt]
    call    die
.out_fail:
    lea     rdi, [m_out]
    call    die

section .note.GNU-stack noalloc noexec nowrite progbits
