#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>

#include "hardware/clocks.h"
#include "pico/multicore.h"
#include "pico/sem.h"
#include "pico/stdlib.h"
#include "batch.h"

_Alignas(4) static uint8_t queries[batch_images * image_bytes];
static batch_output outputs[2];
static uint32_t crc[256];

static semaphore_t work_ready;
static semaphore_t work_done;
static unsigned count;
static batch_output *active_output;

static void second_core(void)
{
    while (true) {
        sem_acquire_blocking(&work_ready);
        classify_chunk(queries, active_output, count, 1, 2);
        sem_release(&work_done);
    }
}

static uint64_t time_batch(unsigned cores)
{
    active_output = &outputs[cores - 1];
    uint64_t start = time_us_64();
    if (cores == 2) {
        sem_release(&work_ready);
    }
    classify_chunk(queries, active_output, count, 0, cores);
    if (cores == 2) {
        sem_acquire_blocking(&work_done);
    }
    return (time_us_64() - start) * 1000;
}

static bool receive_chunk(size_t length)
{
    absolute_time_t deadline = make_timeout_time_ms(20000);
    size_t received = 0;
    while (received < length) {
        int got = stdio_get_until((char *)queries + received, (int)(length - received), deadline);
        if (got <= 0) {
            return false;
        }
        received += (size_t)got;
    }
    return true;
}

static void send_output(const batch_output *output)
{
    stdio_put_string((const char *)output->labels, (int)count, false, false);
    stdio_put_string((const char *)output->scores, (int)(count * sizeof(output->scores[0])),
                     false, false);
}

static void benchmark(void)
{
#ifdef MNIST_INT8_FAST
    puts("ENV,kernel,Thumb-2 four-neuron SMLAD with SRAM weights and kernel");
#endif
    printf("START,%" PRIu32 ",%u,%u,%u\n", clock_get_hz(clk_sys), test_images, batch_images, repeats);
    stdio_flush();

    for (unsigned trial = 0; trial < repeats; ++trial) {
        for (unsigned first = 0; first < test_images; first += batch_images) {
            count = chunk_size(first);
            size_t bytes = count * image_bytes;
            if (!receive_chunk(bytes)) {
                puts("ERROR,USB input timed out");
                stdio_flush();
                return;
            }
            uint32_t checksum = chunk_crc(crc, queries, bytes);
            if (first == 0) {
                time_batch(1);
                time_batch(2);
            }
            unsigned initial_cores = 1 + (trial + first / batch_images) % 2;
            uint64_t timing[2];
            timing[initial_cores - 1] = time_batch(initial_cores);
            timing[2 - initial_cores] = time_batch(3 - initial_cores);
            printf("CHUNK,%u,%u,%u,%08" PRIx32 ",%" PRIu64 ",%" PRIu64 "\n",
                   trial, first, count, checksum, timing[0], timing[1]);
            send_output(&outputs[0]);
            send_output(&outputs[1]);
            stdio_flush();
        }
    }
    puts("DONE");
    stdio_flush();
}

int main(void)
{
#ifdef MNIST_INT8_FAST
    mnist_nn_prepare();
#endif
    stdio_init_all();
    crc_table(crc);
    sem_init(&work_ready, 0, 1);
    sem_init(&work_done, 0, 1);
    multicore_launch_core1(second_core);
    while (true) {
        if (getchar_timeout_us(10000) == 'b') {
            benchmark();
        }
    }
}
