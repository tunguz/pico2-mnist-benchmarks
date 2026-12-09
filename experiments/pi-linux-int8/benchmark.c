#define _GNU_SOURCE
#include <inttypes.h>
#include <pthread.h>
#include <sched.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "mnist_int8.h"

#ifdef MNIST_INT8_FAST
void mnist_nn_prepare(void);
#endif

enum {
    images = 128, pixels = 784, warmups = 128, repeats = 21, first_cpu = 2, second_cpu = 3,
};

typedef struct {
    pthread_barrier_t start;
    pthread_barrier_t done;
    uint8_t output[images];
    int32_t logits[images][MNIST_NN_CLASSES];
} inference;

_Alignas(16) static uint8_t queries[images][pixels];

static void require(bool ok, const char *message)
{
    if (!ok) {
        fprintf(stderr, "%s\n", message);
        exit(EXIT_FAILURE);
    }
}

static void pin_cpu(int cpu)
{
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(cpu, &mask);
    require(sched_setaffinity(0, sizeof(mask), &mask) == 0 && sched_getcpu() == cpu,
            "Could not pin inference to the requested CPU");
}

static uint64_t now_ns(void)
{
    struct timespec time;
    require(clock_gettime(CLOCK_MONOTONIC_RAW, &time) == 0, "Clock read failed");
    return (uint64_t)time.tv_sec * 1000000000u + (uint64_t)time.tv_nsec;
}

static void predict(uint8_t *output, unsigned start, unsigned step)
{
    for (unsigned i = start; i < images; i += step) {
        output[i] = mnist_nn_predict(queries[i]);
    }
}

static void score(int32_t logits[][MNIST_NN_CLASSES], unsigned start, unsigned step)
{
    for (unsigned i = start; i < images; i += step) {
        mnist_nn_logits(queries[i], logits[i]);
    }
}

static void *worker(void *context)
{
    inference *run = context;
    pin_cpu(second_cpu);
    for (unsigned i = 0; i < warmups + repeats; ++i) {
        pthread_barrier_wait(&run->start);
        predict(run->output, 1, 2);
        pthread_barrier_wait(&run->done);
    }
    pthread_barrier_wait(&run->start);
    score(run->logits, 1, 2);
    pthread_barrier_wait(&run->done);
    return NULL;
}

static void benchmark(unsigned cores, const uint8_t *expected)
{
    inference run;
    pthread_t thread;
    uint64_t wall_ns[repeats];
    if (cores == 2) {
        require(pthread_barrier_init(&run.start, NULL, 2) == 0, "Start barrier initialization failed");
        require(pthread_barrier_init(&run.done, NULL, 2) == 0, "End barrier initialization failed");
        require(pthread_create(&thread, NULL, worker, &run) == 0, "Worker creation failed");
    }

    for (unsigned i = 0; i < warmups + repeats; ++i) {
        uint64_t start = now_ns();
        if (cores == 2) {
            pthread_barrier_wait(&run.start);
        }
        predict(run.output, 0, cores);
        if (cores == 2) {
            pthread_barrier_wait(&run.done);
        }
        uint64_t elapsed = now_ns() - start;
        if (i >= warmups) {
            wall_ns[i - warmups] = elapsed;
        }
        require(memcmp(run.output, expected, sizeof(run.output)) == 0, "Prediction changed between runs");
    }

    if (cores == 2) {
        pthread_barrier_wait(&run.start);
    }
    score(run.logits, 0, cores);
    if (cores == 2) {
        pthread_barrier_wait(&run.done);
        require(pthread_join(thread, NULL) == 0, "Worker join failed");
        pthread_barrier_destroy(&run.start);
        pthread_barrier_destroy(&run.done);
    }

    for (unsigned i = 0; i < repeats; ++i) {
        printf("TIMING,%u,%u,%" PRIu64 "\n", cores, i, wall_ns[i]);
    }
    for (unsigned i = 0; i < images; ++i) {
        printf("OUTPUT,%u,%u,%u", cores, i, (unsigned)run.output[i]);
        for (unsigned j = 0; j < MNIST_NN_CLASSES; ++j) {
            printf(",%" PRId32, run.logits[i][j]);
        }
        putchar('\n');
    }
}

int main(int argc, char **argv)
{
    require(argc == 2, "Usage: benchmark QUERIES_U8");
    FILE *input = fopen(argv[1], "rb");
    require(input != NULL, "Could not open test images");
    require(fread(queries, 1, sizeof(queries), input) == sizeof(queries) &&
            fgetc(input) == EOF && !ferror(input), "Expected exactly 128 uncompressed 784-byte images");
    require(fclose(input) == 0, "Could not close test images");

#ifdef MNIST_INT8_FAST
    mnist_nn_prepare();
#endif
    pin_cpu(first_cpu);
    uint8_t expected[images];
    predict(expected, 0, 1);
#if defined(MNIST_INT8_FAST) && defined(__ARM_FEATURE_DOTPROD)
    puts("KERNEL,NEON four-neuron SDOT");
#elif defined(MNIST_INT8_FAST)
    puts("KERNEL,NEON four-neuron widening multiply");
#elif defined(__ARM_FEATURE_DOTPROD)
    puts("KERNEL,NEON SDOT");
#else
    puts("KERNEL,NEON widening multiply");
#endif
    printf("SETTINGS,%u,%u,%u,%u\n", images, warmups, first_cpu, second_cpu);
    benchmark(1, expected);
    benchmark(2, expected);
    return 0;
}
