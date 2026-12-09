#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "hardware/clocks.h"
#include "pico/stdlib.h"
#include "pico/stdio_usb.h"
#include "mnist_data.h"

#define REPEATS 3

int knn5_mnist_predict_c(const uint8_t *train, uint32_t n_train,
                        const uint8_t *labels, const uint8_t *queries,
                        uint32_t n_queries, uint8_t *predictions);

static uint8_t ram_images[MNIST_RAM_ROWS * MNIST_PIXELS];
static uint8_t ram_labels[MNIST_RAM_ROWS];
static uint8_t query_pixels[MNIST_TEST_ROWS * MNIST_PIXELS];
static uint8_t predictions[MNIST_TEST_ROWS];
static uint32_t elapsed_us[MNIST_TEST_ROWS];

static bool measure(const char *name, unsigned repeat, const uint8_t *images,
                    const uint8_t *labels, uint32_t rows)
{
    uint8_t warmup;
    if (knn5_mnist_predict_c(images, rows, labels, query_pixels, 1, &warmup)) {
        return false;
    }

    unsigned correct = 0;
    uint64_t total_us = 0;
    for (unsigned i = 0; i < MNIST_TEST_ROWS; ++i) {
        const uint8_t *query = query_pixels + i * MNIST_PIXELS;
        uint32_t start = time_us_32();
        int status = knn5_mnist_predict_c(images, rows, labels, query, 1, predictions + i);
        elapsed_us[i] = time_us_32() - start;
        if (status != 0) {
            return false;
        }
        total_us += elapsed_us[i];
        correct += predictions[i] == mnist_test_labels[i];
    }

    for (unsigned i = 0; i < MNIST_TEST_ROWS; ++i) {
        printf("QUERY,%s,%u,%u,%u,%" PRIu32 "\n", name, repeat, i, predictions[i], elapsed_us[i]);
    }
    printf("CASE,%s,%u,%" PRIu32 ",%u,%" PRIu64 "\n", name, repeat, rows, correct, total_us);
    stdio_flush();
    return true;
}

static void benchmark(void)
{
    memcpy(ram_images, mnist_train, sizeof(ram_images));
    memcpy(ram_labels, mnist_train_labels, sizeof(ram_labels));
    memcpy(query_pixels, mnist_test, sizeof(query_pixels));

    printf("START,%" PRIu32 ",%u,%u\n", clock_get_hz(clk_sys), REPEATS, MNIST_TEST_ROWS);
    stdio_flush();
    for (unsigned i = 1; i <= REPEATS; ++i) {
        if (!measure("flash500", i, mnist_train, mnist_train_labels, MNIST_RAM_ROWS) ||
            !measure("ram500", i, ram_images, ram_labels, MNIST_RAM_ROWS) ||
            !measure("flash4000", i, mnist_train, mnist_train_labels, MNIST_FLASH_ROWS)) {
            puts("ERROR,invalid kNN input");
            stdio_flush();
            return;
        }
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
