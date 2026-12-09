#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "hardware/clocks.h"
#include "pico/multicore.h"
#include "pico/sem.h"
#include "pico/stdlib.h"
#include "pico/stdio_usb.h"
#include "mnist_data.h"
#include "mnist_int8.h"

#define REPEATS 7

int knn5_mnist_predict_thumb2(const uint8_t *, uint32_t, const uint8_t *,
                             const uint8_t *, uint32_t, uint8_t *);

typedef int (*predict_fn)(const uint8_t *, uint32_t, const uint8_t *, const uint8_t *, uint8_t *);

typedef struct {
    const char *name;
    predict_fn predict;
    const uint8_t *images;
    const uint8_t *labels;
    uint32_t rows;
    unsigned cores;
} benchmark_case;

_Alignas(4) static uint8_t ram_images[MNIST_RAM_ROWS * MNIST_PIXELS];
static uint8_t ram_labels[MNIST_RAM_ROWS];
_Alignas(4) static uint8_t query_pixels[MNIST_TEST_ROWS * MNIST_PIXELS];
static uint8_t predictions[MNIST_TEST_ROWS];
static uint32_t elapsed_us[MNIST_TEST_ROWS];
static uint8_t owner[MNIST_TEST_ROWS];
static int32_t verified_logits[MNIST_TEST_ROWS][MNIST_NN_CLASSES];

static const benchmark_case *active_case;
static unsigned query_count;
static semaphore_t worker_start;
static semaphore_t worker_done;
static bool worker_ok;

static int predict_knn(const uint8_t *images, uint32_t rows, const uint8_t *labels,
                       const uint8_t *query, uint8_t *prediction)
{
    return knn5_mnist_predict_thumb2(images, rows, labels, query, 1, prediction);
}

static int predict_network(const uint8_t *images, uint32_t rows, const uint8_t *labels,
                           const uint8_t *query, uint8_t *prediction)
{
    (void)images;
    (void)rows;
    (void)labels;
    *prediction = mnist_nn_predict(query);
    return 0;
}

static int record_network_logits(const uint8_t *images, uint32_t rows, const uint8_t *labels,
                                 const uint8_t *query, uint8_t *prediction)
{
    (void)images;
    (void)rows;
    (void)labels;
    size_t index = (size_t)(prediction - predictions);
    mnist_nn_logits(query, verified_logits[index]);
    return 0;
}

static bool predict_queries(unsigned first)
{
    const benchmark_case *test = active_case;
    unsigned core = get_core_num();
    for (unsigned i = first; i < query_count; i += test->cores) {
        const uint8_t *query = query_pixels + i * MNIST_PIXELS;
        uint32_t start = time_us_32();
        int status = test->predict(test->images, test->rows, test->labels, query, predictions + i);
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

static bool run_batch(const benchmark_case *test, unsigned count, uint64_t *wall_us)
{
    active_case = test;
    query_count = count;
    uint64_t start = time_us_64();
    if (test->cores == 2) {
        sem_release(&worker_start);
    }
    bool valid = predict_queries(0);
    if (test->cores == 2) {
        sem_acquire_blocking(&worker_done);
        valid = valid && worker_ok;
    }
    *wall_us = time_us_64() - start;
    return valid;
}

static bool measure(const benchmark_case *test, unsigned repeat)
{
    uint64_t wall_us;
    if (!run_batch(test, test->cores, &wall_us) ||
        !run_batch(test, MNIST_TEST_ROWS, &wall_us)) {
        return false;
    }

    unsigned correct = 0;
    for (unsigned i = 0; i < MNIST_TEST_ROWS; ++i) {
        correct += predictions[i] == mnist_test_labels[i];
        printf("QUERY,%s,%u,%u,%u,%u,%" PRIu32 "\n", test->name, repeat,
               i, owner[i], predictions[i], elapsed_us[i]);
    }
    printf("CASE,%s,%u,%" PRIu32 ",%u,%" PRIu64 "\n",
           test->name, repeat, test->rows, correct, wall_us);
    stdio_flush();
    return true;
}

static void benchmark(void)
{
    memcpy(ram_images, mnist_train, sizeof(ram_images));
    memcpy(ram_labels, mnist_train_labels, sizeof(ram_labels));
    memcpy(query_pixels, mnist_test, sizeof(query_pixels));

    const benchmark_case cases[] = {
        {"nn_core1", predict_network, NULL, NULL, 60000, 1},
        {"nn_core2", predict_network, NULL, NULL, 60000, 2},
        {"knn_core2_ram500", predict_knn, ram_images, ram_labels, MNIST_RAM_ROWS, 2},
    };
    const unsigned tests = sizeof(cases) / sizeof(cases[0]);
    printf("START,%" PRIu32 ",%u,%u\n", clock_get_hz(clk_sys), REPEATS, MNIST_TEST_ROWS);
    stdio_flush();
    for (unsigned repeat = 1; repeat <= REPEATS; ++repeat) {
        for (unsigned i = 0; i < tests; ++i) {
            if (!measure(&cases[(i + repeat - 1) % tests], repeat)) {
                puts("ERROR,invalid classifier input");
                stdio_flush();
                return;
            }
        }
    }
    // Record unmodified integer scores from both cores in a separate pass.
    const benchmark_case verification = {"logits", record_network_logits, NULL, NULL, 60000, 2};
    uint64_t ignored;
    if (!run_batch(&verification, MNIST_TEST_ROWS, &ignored)) {
        puts("ERROR,network score verification failed");
        stdio_flush();
        return;
    }
    for (unsigned i = 0; i < MNIST_TEST_ROWS; ++i) {
        printf("LOGITS,%u,%u", i, owner[i]);
        for (unsigned digit = 0; digit < MNIST_NN_CLASSES; ++digit) {
            printf(",%" PRId32, verified_logits[i][digit]);
        }
        putchar('\n');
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
