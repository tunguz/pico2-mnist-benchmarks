/* Exact minimum-checked squared distance for two aligned 784-byte rows.
 * r0 = training row, r1 = query, r2 = current fifth-best squared distance.
 * If the running sum reaches r2, return that partial sum. Otherwise return
 * the full distance. Equal distances keep the earlier training row.
 */
.syntax unified
.cpu cortex-m33
.thumb
.text
.p2align 2

.macro squared_four
    ldr     r4, [r0], #4
    ldr     r5, [r1], #4
    uxtb16  r12, r4
    uxtb16  r9, r5
    ssub16  r12, r12, r9
    smlad   r3, r12, r12, r3
    uxtb16  r4, r4, ror #8
    uxtb16  r5, r5, ror #8
    ssub16  r4, r4, r5
    smlad   r3, r4, r4, r3
.endm

.global knn5_mnist_distance_thumb2
.type knn5_mnist_distance_thumb2, %function
.thumb_func
knn5_mnist_distance_thumb2:
    .cfi_startproc
    push    {r4-r9, lr}
    .cfi_def_cfa_offset 28
    .cfi_offset r4, -28
    .cfi_offset r5, -24
    .cfi_offset r6, -20
    .cfi_offset r7, -16
    .cfi_offset r8, -12
    .cfi_offset r9, -8
    .cfi_offset lr, -4
    mov     r8, r0
    mov     lr, r1
    movs    r3, #0
    movs    r6, #3
    /* Read the middle 256 bytes first to tighten the lower bound early. */
    add.w   r0, r0, #256
    add.w   r1, r1, #256
.Lband:
    movs    r7, #8
.Lblock:
    .rept 8
        squared_four
    .endr
    cmp     r3, r2
    bhs     .Lreturn
    subs    r7, r7, #1
    bne     .Lblock

    subs    r6, r6, #1
    beq     .Ltail
    cmp     r6, #2
    bne     .Lbottom
    mov     r0, r8
    mov     r1, lr
    b       .Lband
.Lbottom:
    add.w   r0, r8, #512
    add.w   r1, lr, #512
    b       .Lband
.Ltail:
    .rept 4
        squared_four
    .endr
.Lreturn:
    mov     r0, r3
    pop     {r4-r9, pc}
    .cfi_endproc
.size knn5_mnist_distance_thumb2, .-knn5_mnist_distance_thumb2
.section .note.GNU-stack,"",%progbits
