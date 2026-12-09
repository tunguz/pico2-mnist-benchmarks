#define _GNU_SOURCE
#include <inttypes.h>
#include <pthread.h>
#include <sched.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "batch.h"

enum { first_cpu = 2, second_cpu = 3, initial_warmups = 128 };

_Alignas(16) static uint8_t queries[test_images * image_bytes];
static batch_output outputs[2];
static uint32_t crc[256];

static pthread_barrier_t work_ready;
static pthread_barrier_t work_done;
static const uint8_t *active_pixels;
static batch_output *active_output;
static unsigned active_count;
static bool stopped;

static void check(bool condition, const char *message)
{
    if (!condition) {
        fprintf(stderr, "%s\n", message);
        exit(EXIT_FAILURE);
    }
}

static void pin_cpu(int cpu)
{
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(cpu, &mask);
    check(sched_setaffinity(0, sizeof(mask), &mask) == 0 && sched_getcpu() == cpu,
          "Could not pin inference to the requested CPU");
}

static uint64_t time_ns(void)
{
    struct timespec time;
    check(clock_gettime(CLOCK_MONOTONIC_RAW, &time) == 0, "Clock read failed");
    return (uint64_t)time.tv_sec * 1000000000u + (uint64_t)time.tv_nsec;
}

static void *worker(void *unused)
{
    (void)unused;
    pin_cpu(second_cpu);
    while (true) {
        pthread_barrier_wait(&work_ready);
        if (stopped) {
            return NULL;
        }
        classify_chunk(active_pixels, active_output, active_count, 1, 2);
        pthread_barrier_wait(&work_done);
    }
}

static uint64_t time_batch(const uint8_t *pixels, unsigned count, unsigned cores)
{
    active_pixels = pixels;
    active_count = count;
    active_output = &outputs[cores - 1];
    uint64_t start = time_ns();
    if (cores == 2) {
        pthread_barrier_wait(&work_ready);
    }
    classify_chunk(pixels, active_output, count, 0, cores);
    if (cores == 2) {
        pthread_barrier_wait(&work_done);
    }
    return time_ns() - start;
}

static void send_output(const batch_output *output, unsigned count)
{
    check(fwrite(output->labels, 1, count, stdout) == count &&
          fwrite(output->scores, sizeof(output->scores[0]), count, stdout) == count,
          "Could not write all predictions and class scores");
}

int main(int argc, char **argv)
{
    check(argc == 2, "Usage: full-benchmark IMAGES_U8");
    FILE *input = fopen(argv[1], "rb");
    check(input != NULL, "Could not open the test images");
    check(fread(queries, 1, sizeof(queries), input) == sizeof(queries) &&
          fgetc(input) == EOF && !ferror(input), "Expected exactly 10,000 uncompressed 784-byte images");
    check(fclose(input) == 0, "Could not close the test images");
    crc_table(crc);

    pin_cpu(first_cpu);
    check(pthread_barrier_init(&work_ready, NULL, 2) == 0, "Start barrier initialization failed");
    check(pthread_barrier_init(&work_done, NULL, 2) == 0, "End barrier initialization failed");
    pthread_t thread;
    check(pthread_create(&thread, NULL, worker, NULL) == 0, "Worker creation failed");

    for (unsigned cores = 1; cores <= 2; ++cores) {
        for (unsigned i = 0; i < initial_warmups; ++i) {
            time_batch(queries, batch_images, cores);
        }
    }
#if defined(__ARM_FEATURE_DOTPROD)
    puts("ENV,kernel,NEON SDOT");
#else
    puts("ENV,kernel,NEON widening multiply");
#endif
    printf("ENV,cpu_order,%u %u\n", first_cpu, second_cpu);
    printf("ENV,initial_warmup_batches_per_core_mode,%u\n", initial_warmups);
    printf("START,0,%u,%u,%u\n", test_images, batch_images, repeats);
    for (unsigned trial = 0; trial < repeats; ++trial) {
        for (unsigned first = 0; first < test_images; first += batch_images) {
            unsigned count = chunk_size(first);
            const uint8_t *pixels = queries + first * image_bytes;
            uint32_t checksum = chunk_crc(crc, pixels, count * image_bytes);
            if (first == 0) {
                time_batch(pixels, count, 1);
                time_batch(pixels, count, 2);
            }
            unsigned initial_cores = 1 + (trial + first / batch_images) % 2;
            uint64_t timing[2];
            timing[initial_cores - 1] = time_batch(pixels, count, initial_cores);
            timing[2 - initial_cores] = time_batch(pixels, count, 3 - initial_cores);
            printf("CHUNK,%u,%u,%u,%08" PRIx32 ",%" PRIu64 ",%" PRIu64 "\n",
                   trial, first, count, checksum, timing[0], timing[1]);
            send_output(&outputs[0], count);
            send_output(&outputs[1], count);
        }
    }
    puts("DONE");
    check(fflush(stdout) == 0, "Could not flush benchmark output");
    stopped = true;
    pthread_barrier_wait(&work_ready);
    check(pthread_join(thread, NULL) == 0, "Worker join failed");
    pthread_barrier_destroy(&work_ready);
    pthread_barrier_destroy(&work_done);
    return 0;
}
