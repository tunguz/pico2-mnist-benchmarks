cmake_minimum_required(VERSION 3.20)
set(PICO_BOARD pico2 CACHE STRING "Pico board")
include("$ENV{PICO_SDK_PATH}/external/pico_sdk_import.cmake")
project(pico2_mnist_int8_multicore C CXX ASM)
pico_sdk_init()

find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(MNIST_NPZ "" CACHE FILEPATH "Path to the Keras MNIST NPZ archive")
if(NOT EXISTS "${MNIST_NPZ}")
    message(FATAL_ERROR "Set MNIST_NPZ to the Keras MNIST archive")
endif()

set(DATA_DIR "${CMAKE_CURRENT_BINARY_DIR}/mnist")
add_custom_command(
    OUTPUT "${DATA_DIR}/mnist_data.S" "${DATA_DIR}/mnist_data.h" "${DATA_DIR}/reference.json"
           "${DATA_DIR}/train.bin" "${DATA_DIR}/train_labels.bin" "${DATA_DIR}/test.bin" "${DATA_DIR}/test_labels.bin"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/prepare_data.py" "${MNIST_NPZ}" "${DATA_DIR}"
    DEPENDS "${MNIST_NPZ}" "${CMAKE_CURRENT_SOURCE_DIR}/prepare_data.py"
    VERBATIM
)
add_executable(pico2_mnist_knn benchmark.c mnist_int8.c nn_dot_i8.S "${DATA_DIR}/mnist_data.S" "${DATA_DIR}/mnist_data.h")
target_include_directories(pico2_mnist_knn PRIVATE "${DATA_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/model")
target_compile_options(pico2_mnist_knn PRIVATE -O3)
target_compile_definitions(pico2_mnist_knn PRIVATE PICO_STACK_SIZE=0x1000)
add_library(knn5_thumb2 OBJECT knn5_mnist_reference.c knn5_distance_thumb2.S)
target_compile_definitions(knn5_thumb2 PRIVATE KNN5_THUMB2)
target_compile_options(knn5_thumb2 PRIVATE -O3)
target_link_libraries(pico2_mnist_knn pico_stdlib hardware_clocks pico_multicore knn5_thumb2)
pico_enable_stdio_uart(pico2_mnist_knn 0)
pico_enable_stdio_usb(pico2_mnist_knn 1)
pico_add_extra_outputs(pico2_mnist_knn)
