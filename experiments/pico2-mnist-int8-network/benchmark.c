#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "hardware/clocks.h"
#include "pico/stdlib.h"
#include "pico/stdio_usb.h"
#include "mnist_data.h"
#include "mnist_int8.h"

#define REPEATS 3

int knn5_mnist_predict_thumb2(const uint8_t *, uint32_t, const uint8_t *,
                             const uint8_t *, uint32_t, uint8_t *);

typedef int (*predict_fn)(const uint8_t *, uint32_t, const uint8_t *, const uint8_t *, uint8_t *);

typedef struct {
    const char *name;
    predict_fn predict;
    const uint8_t *images;
    const uint8_t *labels;
    uint32_t rows;
} benchmark_case;

_Alignas(4) static uint8_t ram_images[MNIST_RAM_ROWS * MNIST_PIXELS];
static uint8_t ram_labels[MNIST_RAM_ROWS];
_Alignas(4) static uint8_t query_pixels[MNIST_TEST_ROWS * MNIST_PIXELS];
static uint8_t predictions[MNIST_TEST_ROWS];
static uint32_t elapsed_us[MNIST_TEST_ROWS];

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

static bool measure(const benchmark_case *test, unsigned repeat)
{
    uint8_t warmup;
    if (test->predict(test->images, test->rows, test->labels, query_pixels, &warmup) != 0) {
        return false;
    }

    uint64_t batch_start = time_us_64();
    for (unsigned i = 0; i < MNIST_TEST_ROWS; ++i) {
        const uint8_t *query = query_pixels + i * MNIST_PIXELS;
        uint32_t start = time_us_32();
        int status = test->predict(test->images, test->rows, test->labels, query, predictions + i);
        elapsed_us[i] = time_us_32() - start;
        if (status != 0) {
            return false;
        }
    }
    uint64_t wall_us = time_us_64() - batch_start;

    unsigned correct = 0;
    for (unsigned i = 0; i < MNIST_TEST_ROWS; ++i) {
        correct += predictions[i] == mnist_test_labels[i];
        printf("QUERY,%s,%u,%u,%u,%" PRIu32 "\n", test->name, repeat, i, predictions[i], elapsed_us[i]);
    }
    printf("CASE,%s,%u,%" PRIu32 ",%u,%" PRIu64 "\n", test->name, repeat, test->rows, correct, wall_us);
    stdio_flush();
    return true;
}

static void benchmark(void)
{
    memcpy(ram_images, mnist_train, sizeof(ram_images));
    memcpy(ram_labels, mnist_train_labels, sizeof(ram_labels));
    memcpy(query_pixels, mnist_test, sizeof(query_pixels));

    const benchmark_case cases[] = {
        {"nn_int8", predict_network, NULL, NULL, 60000},
        {"thumb2_flash500", predict_knn, mnist_train, mnist_train_labels, MNIST_RAM_ROWS},
        {"thumb2_ram500", predict_knn, ram_images, ram_labels, MNIST_RAM_ROWS},
        {"thumb2_flash4000", predict_knn, mnist_train, mnist_train_labels, MNIST_FLASH_ROWS},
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
    // Verify each class score outside the timed cases, including non-winning scores.
    for (unsigned i = 0; i < MNIST_TEST_ROWS; ++i) {
        int32_t logits[MNIST_NN_CLASSES];
        mnist_nn_logits(query_pixels + i * MNIST_PIXELS, logits);
        printf("LOGITS,%u", i);
        for (unsigned digit = 0; digit < MNIST_NN_CLASSES; ++digit) {
            printf(",%" PRId32, logits[digit]);
        }
        putchar('\n');
    }
    puts("DONE");
    stdio_flush();
}

int main(void)
{
    stdio_init_all();
    while (true) {
        if (getchar_timeout_us(10000) == 'b') {
            benchmark();
        }
    }
}
