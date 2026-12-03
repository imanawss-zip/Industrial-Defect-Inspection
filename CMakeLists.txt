cmake_minimum_required(VERSION 3.20)
project(IndustrialDefectInspection VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
if(MSVC)
    add_compile_options(/Zc:__cplusplus /permissive- /W3 /utf-8)
else()
    add_compile_options(-Wall -Wextra)
endif()

option(IDI_BUILD_GUI "Build the Qt6 desktop application" ON)
enable_testing()

# --------------------------------------------------------------------------------------------
# 1. Mathematical sandbox + neural-network fundamentals (no third-party dependencies)
# --------------------------------------------------------------------------------------------
add_library(fundamentals
    src/fundamentals/fundamentals.cpp
    src/fundamentals/advanced.cpp
    src/fundamentals/linalg.cpp
    src/fundamentals/network.cpp
    src/fundamentals/learning_rules.cpp)
target_include_directories(fundamentals PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src/fundamentals")

add_executable(test_env tests/test_env.cpp)
add_executable(test_fundamentals tests/test_fundamentals.cpp)
target_link_libraries(test_fundamentals PRIVATE fundamentals)
add_executable(test_advanced tests/test_advanced.cpp)
target_link_libraries(test_advanced PRIVATE fundamentals)
add_executable(test_fundamentals_ext tests/test_fundamentals_ext.cpp)
target_link_libraries(test_fundamentals_ext PRIVATE fundamentals)
add_executable(tensor_math src/fundamentals/tensor_math.cpp)
add_executable(main src/main.cpp)

add_test(NAME env_tests COMMAND test_env)
add_test(NAME fundamentals_tests COMMAND test_fundamentals WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
add_test(NAME advanced_tests COMMAND test_advanced WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
add_test(NAME fundamentals_ext_tests COMMAND test_fundamentals_ext)

# --------------------------------------------------------------------------------------------
# 2. Inspection core: OpenCV + ONNX Runtime
# --------------------------------------------------------------------------------------------
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs dnn)

if(WIN32)
    set(_ort_default "C:/onnxruntime/onnxruntime-win-x64-1.23.2")
else()
    set(_ort_default "$ENV{HOME}/onnxruntime-sdk/onnxruntime-linux-x64-1.23.2")
endif()
set(ONNXRUNTIME_ROOT "${_ort_default}" CACHE PATH "Extracted ONNX Runtime C/C++ SDK (contains include/ and lib/)")
find_path(ORT_INCLUDE_DIR onnxruntime_cxx_api.h PATHS "${ONNXRUNTIME_ROOT}/include" NO_DEFAULT_PATH)
find_library(ORT_LIBRARY NAMES onnxruntime PATHS "${ONNXRUNTIME_ROOT}/lib" NO_DEFAULT_PATH)
if(NOT ORT_INCLUDE_DIR OR NOT ORT_LIBRARY)
    message(FATAL_ERROR "ONNX Runtime SDK not found. Set -DONNXRUNTIME_ROOT=<path to onnxruntime-...-1.23.2>")
endif()
message(STATUS "ONNX Runtime: ${ORT_LIBRARY}")

add_library(inspection_core
    src/inference/onnx_model.cpp
    src/inference/models.cpp
    src/inference/pipeline.cpp
    src/utilities/metrics.cpp
    src/utilities/config.cpp
    src/reporting/report.cpp)
target_include_directories(inspection_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include" ${OpenCV_INCLUDE_DIRS} "${ORT_INCLUDE_DIR}")
target_link_libraries(inspection_core PUBLIC ${OpenCV_LIBS} "${ORT_LIBRARY}")
if(WIN32)
    target_compile_definitions(inspection_core PUBLIC NOMINMAX)
endif()
set(CMAKE_BUILD_RPATH "${ONNXRUNTIME_ROOT}/lib")
set(CMAKE_INSTALL_RPATH "$ORIGIN/../lib")

add_executable(idi_inspect src/apps/idi_inspect.cpp)
target_link_libraries(idi_inspect PRIVATE inspection_core)
add_executable(idi_evaluate src/apps/idi_evaluate.cpp)
target_link_libraries(idi_evaluate PRIVATE inspection_core)
add_executable(fundamentals_demo src/apps/fundamentals_demo.cpp)
target_link_libraries(fundamentals_demo PRIVATE fundamentals ${OpenCV_LIBS})
target_include_directories(fundamentals_demo PRIVATE ${OpenCV_INCLUDE_DIRS})

# Legacy single-file detector kept for reference (superseded by inspection_core / idi_inspect).
add_executable(yolo_detector src/inference/yolo_detector.cpp)
target_include_directories(yolo_detector PRIVATE "${ORT_INCLUDE_DIR}" ${OpenCV_INCLUDE_DIRS})
target_link_libraries(yolo_detector PRIVATE "${ORT_LIBRARY}" ${OpenCV_LIBS})

add_executable(test_metrics tests/test_metrics.cpp)
target_link_libraries(test_metrics PRIVATE inspection_core)
add_executable(test_reporting tests/test_reporting.cpp)
target_link_libraries(test_reporting PRIVATE inspection_core)
add_executable(test_pipeline tests/test_pipeline.cpp)
target_link_libraries(test_pipeline PRIVATE inspection_core)
target_compile_definitions(test_pipeline PRIVATE IDI_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
add_test(NAME metrics_tests COMMAND test_metrics)
add_test(NAME reporting_tests COMMAND test_reporting)
add_test(NAME pipeline_integration_tests COMMAND test_pipeline)

# --------------------------------------------------------------------------------------------
# 3. Qt6 desktop application
# --------------------------------------------------------------------------------------------
if(IDI_BUILD_GUI)
    find_package(Qt6 REQUIRED COMPONENTS Widgets Concurrent Gui)
    set(CMAKE_AUTOMOC ON)
    add_library(inspection_gui STATIC src/gui/main_window.cpp src/gui/main_window.hpp src/gui/widgets.cpp src/gui/widgets.hpp)
    set_target_properties(inspection_gui PROPERTIES AUTOMOC ON)
    target_include_directories(inspection_gui PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src/gui")
    target_link_libraries(inspection_gui PUBLIC inspection_core Qt6::Widgets Qt6::Concurrent Qt6::Gui)

    add_executable(idi_gui WIN32 src/gui/main.cpp)
    target_link_libraries(idi_gui PRIVATE inspection_gui)

    add_executable(test_gui tests/test_gui.cpp)
    target_link_libraries(test_gui PRIVATE inspection_gui)
    target_compile_definitions(test_gui PRIVATE IDI_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME gui_acceptance_test COMMAND test_gui)
    set_tests_properties(gui_acceptance_test PROPERTIES ENVIRONMENT "QT_QPA_PLATFORM=offscreen")
endif()
