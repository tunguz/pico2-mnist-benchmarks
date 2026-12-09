#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "hardware/clocks.h"
#include "pico/multicore.h"
#include "pico/sem.h"
#include "pico/stdlib.h"
#include "pico/stdio_usb.h"
#include "mnist_data.h"

#define REPEATS 3

int knn5_mnist_predict_thumb2(const uint8_t *, uint32_t, const uint8_t *,
                             const uint8_t *, uint32_t, uint8_t *);
uint32_t knn5_mnist_distance_thumb2(const uint8_t *, const uint8_t *, uint32_t);

_Alignas(4) static uint8_t ram_images[MNIST_RAM_ROWS * MNIST_PIXELS];
static uint8_t ram_labels[MNIST_RAM_ROWS];
_Alignas(4) static uint8_t query_pixels[MNIST_TEST_ROWS * MNIST_PIXELS];
static uint8_t predictions[MNIST_TEST_ROWS];
static uint32_t elapsed_us[MNIST_TEST_ROWS];
static uint8_t owner[MNIST_TEST_ROWS];

typedef struct {
    const char *name;
    const uint8_t *images;
    const uint8_t *labels;
    uint32_t rows;
} training_set;

typedef struct {
    const training_set *training;
    unsigned cores;
    unsigned query_count;
} inference_batch;

static inference_batch batch;
static semaphore_t worker_start;
static semaphore_t worker_done;
static bool worker_ok;

static bool check_distance(void)
{
    uint32_t random = 42;
    for (unsigned sample = 0; sample < 40; ++sample) {
        uint32_t exact = 0;
        for (unsigned pixel = 0; pixel < MNIST_PIXELS; ++pixel) {
            random = 1664525u * random + 1013904223u;
            uint8_t train = sample < 6 ? 255 : (uint8_t)(random >> 24);
            random = 1664525u * random + 1013904223u;
            uint8_t query = sample < 6 ? train : (uint8_t)(random >> 24);
            if (sample == 1 || (sample >= 2 && sample < 6 &&
                               pixel == (unsigned[]){0, 255, 512, 783}[sample - 2])) {
                query = 0;
            }
            ram_images[pixel] = train;
            query_pixels[pixel] = query;
            int difference = (int)train - (int)query;
            exact += (uint32_t)(difference * difference);
        }
        const uint32_t cutoffs[] = {0, exact / 2, exact, exact + 1, UINT32_MAX};
        for (unsigned i = 0; i < sizeof(cutoffs) / sizeof(cutoffs[0]); ++i) {
            uint32_t cutoff = cutoffs[i];
            uint32_t value = knn5_mnist_distance_thumb2(ram_images, query_pixels, cutoff);
            if (value > exact || (exact < cutoff ? value != exact : value < cutoff)) {
                return false;
            }
        }
    }
    return true;
}

static bool predict_queries(unsigned first)
{
    const training_set *training = batch.training;
    unsigned core = get_core_num();
    for (unsigned i = first; i < batch.query_count; i += batch.cores) {
        const uint8_t *query = query_pixels + i * MNIST_PIXELS;
        uint32_t start = time_us_32();
        int status = knn5_mnist_predict_thumb2(training->images, training->rows,
                                              training->labels, query, 1, predictions + i);
        elapsed_us[i] = time_us_32() - start;
        owner[i] = (uint8_t)core;
        if (status != 0) {
            return false;
        }
    }
    return true;
}

static void worker(void)
{
    while (true) {
        sem_acquire_blocking(&worker_start);
        worker_ok = predict_queries(1);
        sem_release(&worker_done);
    }
}

static bool run_batch(const training_set *training, unsigned cores,
                      unsigned count, uint64_t *wall_us)
{
    batch = (inference_batch){training, cores, count};
    uint64_t start = time_us_64();
    if (cores == 2) {
        sem_release(&worker_start);
    }
    bool valid = predict_queries(0);
    if (cores == 2) {
        sem_acquire_blocking(&worker_done);
        valid = valid && worker_ok;
    }
    *wall_us = time_us_64() - start;
    return valid;
}

static bool measure(const training_set *training, unsigned cores, unsigned repeat)
{
    uint64_t wall_us;
    if (!run_batch(training, cores, cores, &wall_us) ||
        !run_batch(training, cores, MNIST_TEST_ROWS, &wall_us)) {
        return false;
    }

    unsigned correct = 0;
    for (unsigned i = 0; i < MNIST_TEST_ROWS; ++i) {
        correct += predictions[i] == mnist_test_labels[i];
        printf("QUERY,core%u_%s,%u,%u,%u,%u,%" PRIu32 "\n", cores, training->name, repeat,
               i, owner[i], predictions[i], elapsed_us[i]);
    }
    printf("CASE,core%u_%s,%u,%" PRIu32 ",%u,%" PRIu64 "\n",
           cores, training->name, repeat, training->rows, correct, wall_us);
    stdio_flush();
    return true;
}

static void benchmark(void)
{
    if (!check_distance()) {
        puts("ERROR,Thumb-2 distance check failed");
        stdio_flush();
        return;
    }
    memcpy(ram_images, mnist_train, sizeof(ram_images));
    memcpy(ram_labels, mnist_train_labels, sizeof(ram_labels));
    memcpy(query_pixels, mnist_test, sizeof(query_pixels));

    printf("START,%" PRIu32 ",%u,%u\n", clock_get_hz(clk_sys), REPEATS, MNIST_TEST_ROWS);
    stdio_flush();
    const training_set cases[] = {
        {"flash500", mnist_train, mnist_train_labels, MNIST_RAM_ROWS},
        {"ram500", ram_images, ram_labels, MNIST_RAM_ROWS},
        {"flash4000", mnist_train, mnist_train_labels, MNIST_FLASH_ROWS},
    };
    for (unsigned repeat = 1; repeat <= REPEATS; ++repeat) {
        for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
            for (unsigned j = 0; j < 2; ++j) {
                unsigned cores = 1 + (j + repeat - 1) % 2;
                if (!measure(&cases[i], cores, repeat)) {
                    puts("ERROR,invalid kNN input");
                    stdio_flush();
                    return;
                }
            }
        }
    }
    puts("DONE");
    stdio_flush();
}

int main(void)
{
    stdio_init_all();
    sem_init(&worker_start, 0, 1);
    sem_init(&worker_done, 0, 1);
    multicore_launch_core1(worker);
    while (true) {
        if (getchar_timeout_us(10000) == 'b') {
            benchmark();
        }
    }
}
