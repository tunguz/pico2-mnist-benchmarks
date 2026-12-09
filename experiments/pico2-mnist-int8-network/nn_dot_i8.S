/* Int8 dot product with int32 bias. Both buffers are 4-byte aligned and
 * count is a positive multiple of 16. The model bounds the int32 sum.
 */
.syntax unified
.cpu cortex-m33
.thumb
.text
.p2align 2

.macro mac_four
    ldr     r4, [r0], #4
    ldr     r5, [r1], #4
    sxtb16  r6, r4
    sxtb16  r7, r5
    smlad   r3, r6, r7, r3
    sxtb16  r4, r4, ror #8
    sxtb16  r5, r5, ror #8
    smlad   r3, r4, r5, r3
.endm

.global nn_dot_i8
.type nn_dot_i8, %function
.thumb_func
nn_dot_i8:
    .cfi_startproc
    push    {r4-r7}
    .cfi_def_cfa_offset 16
    .cfi_offset r4, -16
    .cfi_offset r5, -12
    .cfi_offset r6, -8
    .cfi_offset r7, -4
.Ldot_block:
    .rept 4
        mac_four
    .endr
    subs    r2, r2, #16
    bne     .Ldot_block
    mov     r0, r3
    pop     {r4-r7}
    bx      lr
    .cfi_endproc
.size nn_dot_i8, .-nn_dot_i8

.section .note.GNU-stack,"",%progbits
