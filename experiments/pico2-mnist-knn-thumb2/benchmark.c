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

typedef int (*predict_fn)(const uint8_t *, uint32_t, const uint8_t *,
                          const uint8_t *, uint32_t, uint8_t *);

int knn5_mnist_predict_thumb2(const uint8_t *, uint32_t, const uint8_t *,
                             const uint8_t *, uint32_t, uint8_t *);
uint32_t knn5_mnist_distance_thumb2(const uint8_t *, const uint8_t *, uint32_t);

_Alignas(4) static uint8_t ram_images[MNIST_RAM_ROWS * MNIST_PIXELS];
static uint8_t ram_labels[MNIST_RAM_ROWS];
_Alignas(4) static uint8_t query_pixels[MNIST_TEST_ROWS * MNIST_PIXELS];
static uint8_t predictions[MNIST_TEST_ROWS];
static uint32_t elapsed_us[MNIST_TEST_ROWS];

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

static bool measure(const char *name, unsigned repeat, predict_fn predict,
                    const uint8_t *images, const uint8_t *labels, uint32_t rows)
{
    uint8_t warmup;
    if (predict(images, rows, labels, query_pixels, 1, &warmup)) {
        return false;
    }

    unsigned correct = 0;
    uint64_t total_us = 0;
    for (unsigned i = 0; i < MNIST_TEST_ROWS; ++i) {
        const uint8_t *query = query_pixels + i * MNIST_PIXELS;
        uint32_t start = time_us_32();
        int status = predict(images, rows, labels, query, 1, predictions + i);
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
    const struct {
        const char *names[2];
        const uint8_t *images;
        const uint8_t *labels;
        uint32_t rows;
    } cases[] = {
        {{"c_flash500", "thumb2_flash500"}, mnist_train, mnist_train_labels, MNIST_RAM_ROWS},
        {{"c_ram500", "thumb2_ram500"}, ram_images, ram_labels, MNIST_RAM_ROWS},
        {{"c_flash4000", "thumb2_flash4000"}, mnist_train, mnist_train_labels, MNIST_FLASH_ROWS},
    };
    const predict_fn predictors[] = {knn5_mnist_predict_c, knn5_mnist_predict_thumb2};
    for (unsigned repeat = 1; repeat <= REPEATS; ++repeat) {
        for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
            for (unsigned j = 0; j < 2; ++j) {
                unsigned version = (j + repeat - 1) % 2;
                if (!measure(cases[i].names[version], repeat, predictors[version],
                             cases[i].images, cases[i].labels, cases[i].rows)) {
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
    while (true) {
        if (getchar_timeout_us(10000) == 'b') {
            benchmark();
        }
    }
}
