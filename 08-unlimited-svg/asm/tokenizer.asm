; tokenizer.asm - M4 freestanding DeepSeek byte-level BPE tokenizer.
;
; Pure x86-64 NASM, raw Linux syscalls only (no libc, no dynamic linker).
; Reads the packed UVT1 file produced by tools/make_tok.py.
;
; usage:
;   bin/tokenizer TOK.uvt encode IN OUT
;   bin/tokenizer TOK.uvt decode IN OUT [--skip-special]
;
; Internal helpers preserve rbx, r12-r15.

default rel

global _start

; UVT1 header offsets
%define H_VERSION       4
%define H_NTOKENS       8
%define H_NADDED        12
%define H_NMERGES       16
%define H_NBUCKETS      20
%define H_HSHIFT        24
%define H_OTOKOFF       28
%define H_OTOKBLOB      32
%define H_OADDED        36
%define H_OADDEDIDX     40
%define H_OMERGES       44
%define H_OHASH         48
%define H_OTFLAGS       52
%define H_OBYTEIDS      56
%define H_OCLS          60
%define H_OADDEDBLOB    64
%define H_TOTAL         68

; cls bits
%define C_L      1
%define C_M      2
%define C_P      4
%define C_S      8
%define C_N      16
%define C_SPACE  32

; merge hash entry size (u64 key, u32 rank, u32 merged)
%define HENT     16

section .rodata
align 8
h_mul:      dq 0x9E3779B97F4A7C15

m_usage:    db "usage: tokenizer tok.uvt encode|decode in out [--skip-special]", 10, 0
m_open:     db "tokenizer: cannot load file", 10, 0
m_magic:    db "tokenizer: not a UVT1 file", 10, 0
m_cmd:      db "tokenizer: unknown command", 10, 0
m_out:      db "tokenizer: cannot write output", 10, 0
m_oom:      db "tokenizer: out of memory", 10, 0
m_badid:    db "tokenizer: bad token id", 10, 0
m_args:     db "tokenizer: bad arguments", 10, 0
s_encode:   db "encode", 0
s_decode:   db "decode", 0
s_skip:     db "--skip-special", 0

section .bss
align 8
heap_cur:   resq 1
arg_tok:    resq 1
arg_cmd:    resq 1
arg_in:     resq 1
arg_out:    resq 1
arg_flag:   resq 1
tok_buf:    resq 1
in_buf:     resq 1
out_buf:    resq 1
out_cur:    resq 1

n_tokens:   resd 1
n_added:    resd 1
n_merges:   resd 1
n_buckets:  resd 1
hash_shift: resd 1
skip_spec:  resd 1

p_tok_off:  resq 1
p_tok_blob: resq 1
p_added:    resq 1
p_added_idx: resq 1
p_merges:   resq 1
p_hash:     resq 1
p_tflags:   resq 1
p_byte_ids: resq 1
p_cls:      resq 1
p_added_blob: resq 1

tmp_id:     resd 1
sym_buf:    resq 1
in_size:    resq 1
raw_buf:    resq 1
raw_end:    resq 1
best_merged: resd 1

section .text

; ---------------------------------------------------------------- errors/heap
; die(rdi = NUL-terminated message)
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

; load_file(rdi = path) -> rax = buf (0 on fail), rdx = size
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
    mov     r12d, eax
    sub     rsp, 160
    mov     eax, 5                  ; fstat
    mov     edi, r12d
    mov     rsi, rsp
    syscall
    test    rax, rax
    js      .fail_stack
    mov     r13, [rsp + 48]         ; st_size
    add     rsp, 160
    mov     rdi, r13
    add     rdi, 16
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

; write_file(rdi = path, rsi = buf, rdx = len) -> eax = 1 ok / 0 fail
write_file:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     eax, 2                  ; open(path, O_WRONLY|O_CREAT|O_TRUNC, 0644)
    mov     rdi, r12
    mov     esi, 577
    mov     edx, 420
    syscall
    test    rax, rax
    js      .fail
    mov     r12d, eax
    xor     r15, r15
.wloop:
    cmp     r15, r14
    jae     .wdone
    mov     eax, 1                  ; write(fd, buf+off, len-off)
    mov     edi, r12d
    lea     rsi, [r13 + r15]
    mov     rdx, r14
    sub     rdx, r15
    syscall
    test    rax, rax
    jle     .fail_close
    add     r15, rax
    jmp     .wloop
.wdone:
    mov     eax, 3
    mov     edi, r12d
    syscall
    mov     eax, 1
    jmp     .ret
.fail_close:
    mov     eax, 3
    mov     edi, r12d
    syscall
.fail:
    xor     eax, eax
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; streq(rdi, rsi) -> eax = 1 if equal
streq:
    mov     al, [rdi]
    mov     dl, [rsi]
    cmp     al, dl
    jne     .no
    test    al, al
    jz      .yes
    inc     rdi
    inc     rsi
    jmp     streq
.no:
    xor     eax, eax
    ret
.yes:
    mov     eax, 1
    ret

; ---------------------------------------------------------------- UTF-8 / class
; getcp(rdi = ptr, rsi = end) -> eax = codepoint, edx = byte length
; Invalid/incomplete bytes are returned as cp=byte, len=1.
getcp:
    movzx   eax, byte [rdi]
    cmp     eax, 0x80
    jb      .one
    cmp     eax, 0xC2
    jb      .one
    cmp     eax, 0xE0
    jb      .two
    cmp     eax, 0xF0
    jb      .three
    cmp     eax, 0xF5
    jb      .four
    jmp     .one
.two:
    lea     rcx, [rdi + 1]
    cmp     rcx, rsi
    jae     .one
    movzx   ecx, byte [rdi + 1]
    mov     r8d, ecx
    and     r8d, 0xC0
    cmp     r8d, 0x80
    jne     .one
    and     eax, 0x1F
    shl     eax, 6
    and     ecx, 0x3F
    or      eax, ecx
    cmp     eax, 0x80
    jb      .one
    mov     edx, 2
    ret
.three:
    lea     rcx, [rdi + 2]
    cmp     rcx, rsi
    jae     .one
    movzx   ecx, byte [rdi + 1]
    mov     r8d, ecx
    and     r8d, 0xC0
    cmp     r8d, 0x80
    jne     .one
    movzx   r9d, byte [rdi + 2]
    mov     r8d, r9d
    and     r8d, 0xC0
    cmp     r8d, 0x80
    jne     .one
    and     eax, 0x0F
    shl     eax, 12
    and     ecx, 0x3F
    shl     ecx, 6
    or      eax, ecx
    and     r9d, 0x3F
    or      eax, r9d
    cmp     eax, 0x800
    jb      .one
    cmp     eax, 0xD800
    jb      .three_ok
    cmp     eax, 0xDFFF
    jbe     .one
.three_ok:
    mov     edx, 3
    ret
.four:
    lea     rcx, [rdi + 3]
    cmp     rcx, rsi
    jae     .one
    movzx   ecx, byte [rdi + 1]
    mov     r8d, ecx
    and     r8d, 0xC0
    cmp     r8d, 0x80
    jne     .one
    movzx   r9d, byte [rdi + 2]
    mov     r8d, r9d
    and     r8d, 0xC0
    cmp     r8d, 0x80
    jne     .one
    movzx   r10d, byte [rdi + 3]
    mov     r8d, r10d
    and     r8d, 0xC0
    cmp     r8d, 0x80
    jne     .one
    and     eax, 0x07
    shl     eax, 18
    and     ecx, 0x3F
    shl     ecx, 12
    or      eax, ecx
    and     r9d, 0x3F
    shl     r9d, 6
    or      eax, r9d
    and     r10d, 0x3F
    or      eax, r10d
    cmp     eax, 0x10000
    jb      .one
    cmp     eax, 0x10FFFF
    ja      .one
    mov     edx, 4
    ret
.one:
    movzx   eax, byte [rdi]
    mov     edx, 1
    ret

; cls_get(rax = cp) -> al = class byte
cls_get:
    mov     rdx, [p_cls]
    movzx   eax, byte [rdx + rax]
    ret

; is_ws(rax = cp) -> ZF=0 if whitespace, eax preserved; uses cls_get
; helper returns eax=1/0
is_ws:
    call    cls_get
    and     eax, C_SPACE
    ret

; is_digit(rax = cp) -> eax = 1 if cls & C_N
is_digit:
    call    cls_get
    and     eax, C_N
    ret

; is_cjk(rax = cp) -> eax = 1 if in the pretokenizer CJK ranges
is_cjk:
    cmp     eax, 0x4E00
    jb      .no
    cmp     eax, 0x9FA5
    jbe     .yes
    cmp     eax, 0x3040
    jb      .no
    cmp     eax, 0x30FF
    jbe     .yes
.no:
    xor     eax, eax
    ret
.yes:
    mov     eax, 1
    ret

; ---------------------------------------------------------------- hash
; hash_index(rdi = key) -> rax = bucket index (uses hash_shift)
hash_index:
    mov     rax, rdi
    mov     rcx, [h_mul]
    mul     rcx                     ; rdx:rax = key * mul; low 64 bits in rax
    mov     ecx, [hash_shift]
    shr     rax, cl
    ret

; ---------------------------------------------------------------- added tokens
; added_match(rdi = pos, rsi = end) -> rax = id+1 (0 = none), edx = byte length
added_match:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                ; pos
    mov     r13, rsi                ; end
    cmp     r12, r13
    jae     .none
    movzx   eax, byte [r12]
    mov     r14, [p_added_idx]
    mov     r15d, [r14 + rax*4]     ; start index
    mov     ebx, [r14 + rax*4 + 4]  ; end index
    cmp     r15d, ebx
    jae     .none
    mov     rdx, [p_added]
.aloop:
    cmp     r15d, ebx
    jae     .none
    ; entry = rdx + r15d*16
    mov     rcx, r15
    shl     rcx, 4
    add     rcx, rdx
    mov     eax, [rcx + 8]          ; len
    mov     r8, r13
    sub     r8, r12
    cmp     rax, r8
    ja      .anext
    ; compare input[pos..pos+len) with added_blob[off..]
    mov     r9, [p_added_blob]
    mov     r10d, [rcx + 4]         ; off
    lea     r9, [r9 + r10]
    xor     r11d, r11d
.acmp:
    cmp     r11, rax
    jae     .afound
    mov     r8b, [r12 + r11]
    cmp     r8b, [r9 + r11]
    jne     .anext
    inc     r11
    jmp     .acmp
.afound:
    mov     eax, [rcx]              ; id
    inc     eax                     ; 1-based success
    mov     edx, [rcx + 8]          ; length
    jmp     .ret
.anext:
    inc     r15d
    jmp     .aloop
.none:
    xor     eax, eax
    xor     edx, edx
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ---------------------------------------------------------------- BPE
; bpe_piece(rdi = start, rsi = end); appends ids at [out_cur]
bpe_piece:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     r13, rsi
    sub     r13, r12                ; byte length n
    test    r13, r13
    jz      .ret
    ; sym_buf = out_cur? no: passed in r14? allocate from brk for each piece is bad.
    ; Use a dedicated scratch pointer stored in global? We allocate once in encode,
    ; and pass as rdx via convention? Instead use stack allocation of n*4? n can be
    ; large; use global sym_buf via fixed .bss symbol.
    mov     r14, [sym_buf]
    xor     ecx, ecx
.fill:
    cmp     rcx, r13
    jae     .filled
    movzx   eax, byte [r12 + rcx]
    mov     rdx, [p_byte_ids]
    mov     eax, [rdx + rax*4]
    mov     [r14 + rcx*4], eax
    inc     rcx
    jmp     .fill
.filled:
    ; r13 = number of symbols, r14 = sym array
    ; merge loop
.merge_loop:
    cmp     r13, 1
    jbe     .emit
    mov     r15d, 0xFFFFFFFF        ; best rank
    mov     ebx, 0                  ; best index
    xor     r8d, r8d                ; i
.scan:
    mov     rax, r13
    dec     rax
    cmp     r8, rax
    jae     .scan_done
    mov     eax, [r14 + r8*4]
    shl     rax, 32
    mov     ecx, [r14 + r8*4 + 4]
    or      rax, rcx                ; key
    mov     rdi, rax
    call    hash_index              ; rax = idx (clobbers rax, rcx, rdx)
    mov     r9, [p_hash]
    mov     r11d, [n_buckets]
    dec     r11d                    ; mask
.probe:
    mov     r10, rax
    shl     r10, 4
    add     r10, r9                 ; entry
    mov     edx, [r10 + 8]          ; rank
    cmp     edx, 0xFFFFFFFF
    je      .miss
    cmp     [r10], rdi
    je      .hit
    inc     rax
    and     rax, r11
    jmp     .probe
.miss:
    jmp     .next_i
.hit:
    cmp     edx, r15d
    jae     .next_i
    mov     r15d, edx
    mov     ebx, r8d
    mov     ecx, [r10 + 12]         ; best merged id
    mov     [best_merged], ecx
.next_i:
    inc     r8
    jmp     .scan
.scan_done:
    cmp     r15d, 0xFFFFFFFF
    je      .emit
    ; merge symbols[best_i], symbols[best_i+1]
    mov     eax, [best_merged]
    mov     [r14 + rbx*4], eax
    lea     rcx, [rbx + 2]
.shift:
    cmp     rcx, r13
    jae     .shifted
    mov     eax, [r14 + rcx*4]
    mov     [r14 + rcx*4 - 4], eax
    inc     rcx
    jmp     .shift
.shifted:
    dec     r13
    jmp     .merge_loop
.emit:
    mov     rdi, [out_cur]
    xor     ecx, ecx
.eloop:
    cmp     rcx, r13
    jae     .edone
    mov     eax, [r14 + rcx*4]
    mov     [rdi + rcx*4], eax
    inc     rcx
    jmp     .eloop
.edone:
    lea     rdi, [rdi + r13*4]
    mov     [out_cur], rdi
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ---------------------------------------------------------------- P3 regex
; p3_match(rdi = cur, rsi = end) -> rax = match_end (0 if no match)
p3_match:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     r13, rsi

    ; ---- alt1: [punct][A-Za-z]+
    movzx   eax, byte [r12]
    cmp     eax, 0x21
    jb      .try_a2
    cmp     eax, 0x7E
    ja      .try_a2
    cmp     eax, '0'
    jb      .a1_punct
    cmp     eax, '9'
    jbe     .try_a2
    cmp     eax, 'A'
    jb      .a1_punct
    cmp     eax, 'Z'
    jbe     .try_a2
    cmp     eax, 'a'
    jb      .a1_punct
    cmp     eax, 'z'
    jbe     .try_a2
.a1_punct:
    lea     r14, [r12 + 1]
    mov     r15, r14
.a1_loop:
    cmp     r15, r13
    jae     .a1_end
    movzx   eax, byte [r15]
    cmp     eax, 'A'
    jb      .a1_end
    cmp     eax, 'Z'
    jbe     .a1_adv
    cmp     eax, 'a'
    jb      .a1_end
    cmp     eax, 'z'
    ja      .a1_end
.a1_adv:
    inc     r15
    jmp     .a1_loop
.a1_end:
    cmp     r15, r14
    je      .try_a2
    mov     rax, r15
    jmp     .ret

    ; ---- alt2: [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
.try_a2:
    mov     rdi, r12
    mov     rsi, r13
    call    getcp
    mov     r14d, eax               ; cp1
    mov     r15d, edx               ; len1
    ; cls1 = cls_get(cp1)
    call    cls_get
    mov     ebx, eax                ; cls1
    ; optional-part allowed?
    cmp     r14d, 10
    je      .a2_direct
    cmp     r14d, 13
    je      .a2_direct
    test    ebx, (C_L | C_P | C_S)
    jnz     .a2_direct
    ; try optional at pos+len1
    lea     rdi, [r12 + r15]
    cmp     rdi, r13
    jae     .a2_direct
    mov     rsi, r13
    call    getcp
    mov     ecx, eax                ; cp2
    call    cls_get
    test    eax, (C_L | C_M)
    jz      .a2_direct
    ; matched optional + L/M run starting at r14 = r12+len1
    lea     r14, [r12 + r15]
    jmp     .a2_run
.a2_direct:
    test    ebx, (C_L | C_M)
    jz      .try_a3
    mov     r14, r12
.a2_run:
    ; consume run of L/M from r14
    mov     r15, r14
.a2_loop:
    cmp     r15, r13
    jae     .a2_done
    mov     rdi, r15
    mov     rsi, r13
    call    getcp
    mov     ecx, edx
    call    cls_get
    test    eax, (C_L | C_M)
    jz      .a2_done
    add     r15, rcx
    jmp     .a2_loop
.a2_done:
    cmp     r15, r14
    je      .try_a3
    mov     rax, r15
    jmp     .ret

    ; ---- alt3:  ?[P/S]+[CRLF]*
.try_a3:
    mov     r14, r12
    movzx   eax, byte [r12]
    cmp     al, ' '
    jne     .a3_at
    lea     r14, [r12 + 1]
    cmp     r14, r13
    jae     .try_a4
.a3_at:
    mov     rdi, r14
    mov     rsi, r13
    call    getcp
    call    cls_get
    test    eax, (C_P | C_S)
    jz      .try_a4
    mov     r15, r14
.a3_psloop:
    cmp     r15, r13
    jae     .a3_cr
    mov     rdi, r15
    mov     rsi, r13
    call    getcp
    ; save len in ecx
    mov     ecx, edx
    call    cls_get
    test    eax, (C_P | C_S)
    jz      .a3_cr
    add     r15, rcx
    jmp     .a3_psloop
.a3_cr:
    ; trailing [\r\n]*
.a3_crloop:
    cmp     r15, r13
    jae     .a3_done
    movzx   eax, byte [r15]
    cmp     al, 13
    je      .a3_cradv
    cmp     al, 10
    jne     .a3_done
.a3_cradv:
    inc     r15
    jmp     .a3_crloop
.a3_done:
    cmp     r15, r14
    je      .try_a4
    mov     rax, r15
    jmp     .ret

    ; ---- alt4: \s*[\r\n]+
.try_a4:
    mov     r14, r12                ; scan p
    mov     r15, r12                ; last CR/LF end
.a4_loop:
    cmp     r14, r13
    jae     .a4_done
    mov     rdi, r14
    mov     rsi, r13
    call    getcp
    mov     ebx, eax                ; cp
    mov     ecx, edx                ; len
    call    cls_get
    test    eax, C_SPACE
    jz      .a4_done
    add     r14, rcx
    cmp     ebx, 13
    je      .a4_mark
    cmp     ebx, 10
    jne     .a4_loop
.a4_mark:
    mov     r15, r14
    jmp     .a4_loop
.a4_done:
    cmp     r15, r12
    je      .try_a5
    mov     rax, r15
    jmp     .ret

    ; ---- alt5: \s+(?!\S)
.try_a5:
    mov     r14, r12
    mov     rbx, r12                ; start of last whitespace codepoint
.a5_loop:
    cmp     r14, r13
    jae     .a5_end
    mov     rdi, r14
    mov     rsi, r13
    call    getcp
    mov     ecx, edx
    call    cls_get
    test    eax, C_SPACE
    jz      .a5_end
    mov     rbx, r14                ; start of the last whitespace codepoint
    add     r14, rcx
    jmp     .a5_loop
.a5_end:
    cmp     r14, r12
    je      .try_a6
    cmp     r14, r13
    jae     .a5_full
    ; followed by non-whitespace: drop the last whole whitespace codepoint
    cmp     rbx, r12
    jbe     .try_a6
    mov     rax, rbx
    jmp     .ret
.a5_full:
    mov     rax, r14
    jmp     .ret

    ; ---- alt6: \s+
.try_a6:
    mov     r14, r12
.a6_loop:
    cmp     r14, r13
    jae     .a6_done
    mov     rdi, r14
    mov     rsi, r13
    call    getcp
    mov     ecx, edx
    call    cls_get
    test    eax, C_SPACE
    jz      .a6_done
    add     r14, rcx
    jmp     .a6_loop
.a6_done:
    cmp     r14, r12
    je      .nomatch
    mov     rax, r14
    jmp     .ret
.nomatch:
    xor     eax, eax
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ---------------------------------------------------------------- P3 split
; p3_process(rdi = start, rsi = end): Split(Isolated) for the complex regex
p3_process:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                ; pos
    mov     r13, rsi                ; end
    mov     r14, rdi                ; gap start
.loop:
    cmp     r12, r13
    jae     .tail
    mov     rdi, r12
    mov     rsi, r13
    call    p3_match
    test    rax, rax
    jz      .advance
    mov     r15, rax                ; match end
    ; gap before match
    cmp     r14, r12
    jae     .no_gap
    mov     rdi, r14
    mov     rsi, r12
    call    bpe_piece
.no_gap:
    mov     rdi, r12
    mov     rsi, r15
    call    bpe_piece
    mov     r12, r15
    mov     r14, r15
    jmp     .loop
.advance:
    mov     rdi, r12
    mov     rsi, r13
    call    getcp
    add     r12, rdx
    jmp     .loop
.tail:
    cmp     r14, r13
    jae     .done
    mov     rdi, r14
    mov     rsi, r13
    call    bpe_piece
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ---------------------------------------------------------------- segment
; encode_segment(rdi = start, rsi = end)
encode_segment:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                ; seg_cur
    mov     r13, rsi                ; end
    mov     r14, rdi                ; p3_start
.sloop:
    cmp     r12, r13
    jae     .flush
    mov     rdi, r12
    mov     rsi, r13
    call    getcp
    mov     ebx, eax                ; cp
    mov     r15, rdx                ; len
    ; digit?
    call    is_digit
    test    eax, eax
    jnz     .digit
    mov     eax, ebx
    call    is_cjk
    test    eax, eax
    jnz     .cjk
    add     r12, r15
    jmp     .sloop
.digit:
    ; flush p3 piece before digit run
    cmp     r14, r12
    jae     .dig_take
    mov     rdi, r14
    mov     rsi, r12
    call    p3_process
.dig_take:
    ; take up to 3 digit chars (including current char at r12)
    mov     rbx, r12                ; digit start
    xor     r15d, r15d              ; count
.dig_loop:
    cmp     r15d, 3
    jae     .dig_done
    cmp     r12, r13
    jae     .dig_done
    mov     rdi, r12
    mov     rsi, r13
    call    getcp
    mov     ecx, edx                ; len
    call    is_digit
    test    eax, eax
    jz      .dig_done
    add     r12, rcx
    inc     r15d
    jmp     .dig_loop
.dig_done:
    mov     rdi, rbx
    mov     rsi, r12
    call    bpe_piece
    mov     r14, r12
    jmp     .sloop
.cjk:
    cmp     r14, r12
    jae     .cjk_take
    mov     rdi, r14
    mov     rsi, r12
    call    p3_process
.cjk_take:
    mov     r15, r12                ; cjk run start
.cjk_loop:
    cmp     r12, r13
    jae     .cjk_done
    mov     rdi, r12
    mov     rsi, r13
    call    getcp
    mov     ecx, edx
    call    is_cjk
    test    eax, eax
    jz      .cjk_done
    add     r12, rcx
    jmp     .cjk_loop
.cjk_done:
    mov     rdi, r15
    mov     rsi, r12
    call    bpe_piece
    mov     r14, r12
    jmp     .sloop
.flush:
    cmp     r14, r13
    jae     .done
    mov     rdi, r14
    mov     rsi, r13
    call    p3_process
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ---------------------------------------------------------------- encode driver
; encode_run(rdi = in_start, rsi = len, rdx = out_ptr) -> rax = out_end
encode_run:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                ; pos
    lea     r13, [rdi + rsi]        ; end
    mov     r14, rdi                ; segment start
    mov     [out_cur], rdx
.loop:
    cmp     r12, r13
    jae     .tail
    mov     rdi, r12
    mov     rsi, r13
    call    added_match
    test    rax, rax
    jz      .nomatch
    ; rax = id+1, rdx = len
    mov     ebx, eax
    mov     r15, rdx
    ; encode preceding normal text
    cmp     r14, r12
    jae     .emit_added
    mov     rdi, r14
    mov     rsi, r12
    call    encode_segment
.emit_added:
    mov     rdi, [out_cur]
    lea     eax, [rbx - 1]
    mov     [rdi], eax
    add     rdi, 4
    mov     [out_cur], rdi
    add     r12, r15
    mov     r14, r12
    jmp     .loop
.nomatch:
    ; advance one byte while searching for an added token
    inc     r12
    jmp     .loop
.tail:
    cmp     r14, r13
    jae     .done
    mov     rdi, r14
    mov     rsi, r13
    call    encode_segment
.done:
    mov     rax, [out_cur]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ---------------------------------------------------------------- decode
; decode_run(rdi = ids_buf, rsi = n_ids, rdx = out_buf) -> rax = out_end
; uses skip_spec global
decode_run:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                ; ids cursor
    mov     r13, rsi                ; remaining count
    mov     r14, rdx                ; out cursor
.dloop:
    test    r13, r13
    jz      .done
    mov     eax, [r12]
    add     r12, 4
    dec     r13
    cmp     eax, [n_tokens]
    jae     .bad
    ; special skip?
    cmp     dword [skip_spec], 0
    je      .copy
    mov     rcx, [p_tflags]
    test    byte [rcx + rax], 1
    jnz     .dloop
.copy:
    ; token bytes: off = tok_off[id], len = tok_off[id+1]-off
    mov     rcx, [p_tok_off]
    mov     edx, [rcx + rax*4]      ; off
    mov     ebx, [rcx + rax*4 + 4]  ; end off
    sub     ebx, edx
    mov     rsi, [p_tok_blob]
    add     rsi, rdx
    mov     rdi, r14
    mov     ecx, ebx
    rep movsb
    add     r14, rbx
    jmp     .dloop
.done:
    mov     rax, r14
    jmp     .ret
.bad:
    lea     rdi, [m_badid]
    call    die
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ---------------------------------------------------------------- UTF-8 lossy
; utf8_lossy(rdi = src, rsi = src_end, rdx = dst) -> rax = dst_end
; Matches Python bytes.decode("utf-8", "replace") / Rust from_utf8_lossy:
; invalid maximal subparts become one U+FFFD (EF BF BD).
utf8_lossy:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                ; src cursor
    mov     r13, rsi                ; src end
    mov     r14, rdx                ; dst cursor
.loop:
    cmp     r12, r13
    jae     .done
    movzx   eax, byte [r12]
    cmp     eax, 0x80
    jae     .multi
    mov     [r14], al
    inc     r12
    inc     r14
    jmp     .loop

.multi:
    ; decide required length (r15d) and first-continuation range (r8d lo, r9d hi)
    mov     r15d, 1
    mov     r8d, 0x80
    mov     r9d, 0xBF
    cmp     eax, 0xC2
    jb      .invalid
    cmp     eax, 0xDF
    jbe     .need2
    cmp     eax, 0xE0
    je      .e0
    cmp     eax, 0xEC
    jbe     .need3
    cmp     eax, 0xED
    je      .ed
    cmp     eax, 0xEF
    jbe     .need3
    cmp     eax, 0xF0
    je      .f0
    cmp     eax, 0xF3
    jbe     .need4
    cmp     eax, 0xF4
    je      .f4
    jmp     .invalid
.need2:
    mov     r15d, 2
    jmp     .validate
.need3:
    mov     r15d, 3
    jmp     .validate
.e0:
    mov     r15d, 3
    mov     r8d, 0xA0
    jmp     .validate
.ed:
    mov     r15d, 3
    mov     r9d, 0x9F
    jmp     .validate
.need4:
    mov     r15d, 4
    jmp     .validate
.f0:
    mov     r15d, 4
    mov     r8d, 0x90
    jmp     .validate
.f4:
    mov     r15d, 4
    mov     r9d, 0x8F
.validate:
    ; r11d = accepted length starting at 1 (the lead byte)
    mov     r11d, 1
    mov     ecx, 1                  ; continuation index
.vloop:
    cmp     ecx, r15d
    jae     .valid
    lea     rdx, [r12 + rcx]
    cmp     rdx, r13
    jae     .invalid_accepted        ; truncated: accept valid prefix only
    movzx   edx, byte [r12 + rcx]
    cmp     ecx, 1
    jne     .cont_generic
    cmp     edx, r8d
    jb      .invalid_accepted
    cmp     edx, r9d
    ja      .invalid_accepted
    jmp     .cont_ok
.cont_generic:
    cmp     edx, 0x80
    jb      .invalid_accepted
    cmp     edx, 0xBF
    ja      .invalid_accepted
.cont_ok:
    inc     r11d
    inc     ecx
    jmp     .vloop
.valid:
    ; copy r15d bytes
    xor     ecx, ecx
.vcopy:
    cmp     ecx, r15d
    jae     .vdone
    mov     al, [r12 + rcx]
    mov     [r14 + rcx], al
    inc     ecx
    jmp     .vcopy
.vdone:
    add     r12, r15
    add     r14, r15
    jmp     .loop
.invalid:
    mov     r11d, 1
.invalid_accepted:
    ; emit U+FFFD
    mov     byte [r14], 0xEF
    mov     byte [r14 + 1], 0xBF
    mov     byte [r14 + 2], 0xBD
    add     r14, 3
    add     r12, r11
    jmp     .loop
.done:
    mov     rax, r14
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ---------------------------------------------------------------- entry
_start:
    mov     rbp, rsp
    mov     r10d, [rbp]             ; argc
    cmp     r10d, 5
    jb      .usage
    cmp     r10d, 6
    ja      .usage
    mov     rax, [rbp + 16]
    mov     [arg_tok], rax
    mov     rax, [rbp + 24]
    mov     [arg_cmd], rax
    mov     rax, [rbp + 32]
    mov     [arg_in], rax
    mov     rax, [rbp + 40]
    mov     [arg_out], rax
    mov     qword [arg_flag], 0
    cmp     r10d, 6
    jne     .args_ok
    mov     rax, [rbp + 48]
    mov     [arg_flag], rax
.args_ok:
    cld
    and     rsp, -16

    ; ---- load UVT1
    mov     rdi, [arg_tok]
    call    load_file
    test    rax, rax
    jz      .open_fail
    mov     [tok_buf], rax
    cmp     rdx, 80
    jb      .magic_fail
    cmp     dword [rax], 0x31545655 ; "UVT1"
    jne     .magic_fail
    cmp     dword [rax + H_VERSION], 1
    jne     .magic_fail
    ; scalars
    mov     ecx, [rax + H_NTOKENS]
    mov     [n_tokens], ecx
    mov     ecx, [rax + H_NADDED]
    mov     [n_added], ecx
    mov     ecx, [rax + H_NMERGES]
    mov     [n_merges], ecx
    mov     ecx, [rax + H_NBUCKETS]
    mov     [n_buckets], ecx
    mov     ecx, [rax + H_HSHIFT]
    mov     [hash_shift], ecx
    ; pointers
    mov     rdx, rax
    mov     ecx, [rax + H_OTOKOFF]
    lea     rcx, [rdx + rcx]
    mov     [p_tok_off], rcx
    mov     ecx, [rax + H_OTOKBLOB]
    lea     rcx, [rdx + rcx]
    mov     [p_tok_blob], rcx
    mov     ecx, [rax + H_OADDED]
    lea     rcx, [rdx + rcx]
    mov     [p_added], rcx
    mov     ecx, [rax + H_OADDEDIDX]
    lea     rcx, [rdx + rcx]
    mov     [p_added_idx], rcx
    mov     ecx, [rax + H_OMERGES]
    lea     rcx, [rdx + rcx]
    mov     [p_merges], rcx
    mov     ecx, [rax + H_OHASH]
    lea     rcx, [rdx + rcx]
    mov     [p_hash], rcx
    mov     ecx, [rax + H_OTFLAGS]
    lea     rcx, [rdx + rcx]
    mov     [p_tflags], rcx
    mov     ecx, [rax + H_OBYTEIDS]
    lea     rcx, [rdx + rcx]
    mov     [p_byte_ids], rcx
    mov     ecx, [rax + H_OCLS]
    lea     rcx, [rdx + rcx]
    mov     [p_cls], rcx
    mov     ecx, [rax + H_OADDEDBLOB]
    lea     rcx, [rdx + rcx]
    mov     [p_added_blob], rcx

    ; ---- command
    mov     rdi, [arg_cmd]
    lea     rsi, [s_encode]
    call    streq
    test    eax, eax
    jnz     .do_encode
    mov     rdi, [arg_cmd]
    lea     rsi, [s_decode]
    call    streq
    test    eax, eax
    jnz     .do_decode
    lea     rdi, [m_cmd]
    call    die

.do_encode:
    cmp     qword [arg_flag], 0
    jne     .bad_args
    ; load input file
    mov     rdi, [arg_in]
    call    load_file
    test    rax, rax
    jz      .open_fail
    mov     [in_buf], rax
    mov     [in_size], rdx
    ; allocate output buffer (len+1)*4 and sym_buf (len+1)*4
    mov     rcx, rdx
    add     rcx, 1
    shl     rcx, 2
    push    rcx                     ; save alloc size
    mov     rdi, rcx
    call    heap_alloc
    mov     [out_buf], rax
    pop     rdi
    call    heap_alloc
    mov     [sym_buf], rax
    ; run encoder
    mov     rdi, [in_buf]
    mov     rsi, [in_size]
    mov     rdx, [out_buf]
    call    encode_run
    ; write out
    mov     rdx, rax
    sub     rdx, [out_buf]
    mov     rsi, [out_buf]
    mov     rdi, [arg_out]
    call    write_file
    test    eax, eax
    jz      .out_fail
    xor     edi, edi
    mov     eax, 60
    syscall

.do_decode:
    xor     eax, eax
    mov     dword [skip_spec], 0
    cmp     qword [arg_flag], 0
    je      .skip_ok
    mov     rdi, [arg_flag]
    lea     rsi, [s_skip]
    call    streq
    test    eax, eax
    jz      .bad_args
    mov     dword [skip_spec], 1
.skip_ok:
    mov     rdi, [arg_in]
    call    load_file
    test    rax, rax
    jz      .open_fail
    mov     [in_buf], rax
    mov     [in_size], rdx
    ; size must be multiple of 4
    test    rdx, 3
    jnz     .bad_args
    mov     rbx, rdx
    shr     rbx, 2                  ; n ids
    ; first pass: compute total output bytes
    mov     r12, rax                ; ids cursor
    mov     r13, rbx
    xor     r14, r14                ; total bytes
.sumloop:
    test    r13, r13
    jz      .sumdone
    mov     eax, [r12]
    add     r12, 4
    dec     r13
    cmp     eax, [n_tokens]
    jae     .bad_id
    cmp     dword [skip_spec], 0
    je      .sum_add
    mov     rcx, [p_tflags]
    test    byte [rcx + rax], 1
    jnz     .sumloop
.sum_add:
    mov     rcx, [p_tok_off]
    mov     edx, [rcx + rax*4 + 4]
    sub     edx, [rcx + rax*4]
    add     r14, rdx
    jmp     .sumloop
.sumdone:
    ; raw buffer for concatenated token bytes
    mov     rdi, r14
    add     rdi, 16
    call    heap_alloc
    mov     [raw_buf], rax
    ; assemble raw byte stream
    mov     rdi, [in_buf]
    mov     rsi, rbx
    mov     rdx, rax
    call    decode_run
    mov     [raw_end], rax
    ; allocate lossy UTF-8 output buffer (<= 3 bytes per input byte)
    mov     rdi, [raw_end]
    sub     rdi, [raw_buf]
    mov     rcx, rdi
    shl     rdi, 1
    add     rdi, rcx
    add     rdi, 16
    call    heap_alloc
    mov     [out_buf], rax
    ; transcode raw bytes -> valid UTF-8 with U+FFFD replacement
    mov     rdi, [raw_buf]
    mov     rsi, [raw_end]
    mov     rdx, rax
    call    utf8_lossy
    mov     rdx, rax
    sub     rdx, [out_buf]
    mov     rsi, [out_buf]
    mov     rdi, [arg_out]
    call    write_file
    test    eax, eax
    jz      .out_fail
    xor     edi, edi
    mov     eax, 60
    syscall

.usage:
    lea     rdi, [m_usage]
    call    die
.open_fail:
    lea     rdi, [m_open]
    call    die
.magic_fail:
    lea     rdi, [m_magic]
    call    die
.out_fail:
    lea     rdi, [m_out]
    call    die
.bad_args:
    lea     rdi, [m_args]
    call    die
.bad_id:
    lea     rdi, [m_badid]
    call    die
