/* Four dense neurons, with input and weight pairs already sign-expanded
 * into halfwords. The weight records are interleaved across output lanes.
 * r0=input pairs, r1=packed weights, r2=depth, r3=initial and final sums.
 */
.syntax unified
.cpu cortex-m33
.thumb
.section .time_critical.nn_dense4, "ax", %progbits
.p2align 2

.macro mac_neuron accumulator
    ldrd    r10, r11, [r1], #8
    smlad   \accumulator, r4, r10, \accumulator
    smlad   \accumulator, r5, r11, \accumulator
.endm

.macro mac_group
    ldrd    r4, r5, [r0], #8
    mac_neuron r6
    mac_neuron r7
    mac_neuron r8
    mac_neuron r9
.endm

.global nn_dense4
.type nn_dense4, %function
.thumb_func
nn_dense4:
    .cfi_startproc
    push    {r4-r11}
    .cfi_def_cfa_offset 32
    .cfi_offset r4, -32
    .cfi_offset r5, -28
    .cfi_offset r6, -24
    .cfi_offset r7, -20
    .cfi_offset r8, -16
    .cfi_offset r9, -12
    .cfi_offset r10, -8
    .cfi_offset r11, -4
    ldmia   r3, {r6-r9}
.Ldense:
    .rept 4
        mac_group
    .endr
    subs    r2, r2, #16
    bne     .Ldense
    stmia   r3, {r6-r9}
    pop     {r4-r11}
    bx      lr
    .cfi_endproc
.size nn_dense4, .-nn_dense4

.section .note.GNU-stack,"",%progbits
