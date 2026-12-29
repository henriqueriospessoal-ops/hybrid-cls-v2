# SPDX-License-Identifier: MIT
# find system zlib for O(L) empirical entropy estimation (matches Python router.py zlib level-1)
find_package(ZLIB REQUIRED)

set(CLS_V2_ENABLE_HIP_REDUCE OFF)
if(GGML_HIP)
    file(READ "${CMAKE_SOURCE_DIR}/include/llama.h" _CLS_V2_LLAMA_H)
    string(FIND "${_CLS_V2_LLAMA_H}" "llama_set_logits_dev_cb" _CLS_V2_CB_POS)
    if(_CLS_V2_CB_POS GREATER -1)
        set(CLS_V2_ENABLE_HIP_REDUCE ON)
    else()
        message(STATUS "cls-v2: llama_set_logits_dev_cb not found in include/llama.h; building with CPU logits reduction fallback (apply patches/0001-gpu-logits-reduce.patch for HIP on-device reduction)")
    endif()
endif()

if(CLS_V2_ENABLE_HIP_REDUCE)
    if(AMDGPU_TARGETS AND NOT GPU_TARGETS)
        set(GPU_TARGETS ${AMDGPU_TARGETS})
    endif()
    if(GPU_TARGETS AND NOT CMAKE_HIP_ARCHITECTURES)
        set(CMAKE_HIP_ARCHITECTURES ${GPU_TARGETS})
    endif()
    enable_language(HIP)
    find_package(hip REQUIRED)
    set_source_files_properties(cls_v2_gpu_reduce.hip PROPERTIES LANGUAGE HIP)
    add_library(cls_v2_gpu_reduce STATIC cls_v2_gpu_reduce.hip)
    target_include_directories(cls_v2_gpu_reduce PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(cls_v2_gpu_reduce PRIVATE ggml)
    target_compile_features(cls_v2_gpu_reduce PUBLIC cxx_std_17)
    if(GPU_TARGETS)
        set_target_properties(cls_v2_gpu_reduce PROPERTIES HIP_ARCHITECTURES "${GPU_TARGETS}")
    endif()
endif()

set(CLS_V2_CORE cls_v2_core)
add_library(${CLS_V2_CORE} STATIC
    cls_v2_spill.cpp
    cls_v2_salience.cpp
    cls_v2_noise_compactor.cpp
    cls_v2_engine.cpp
)
target_include_directories(${CLS_V2_CORE} PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(${CLS_V2_CORE} PUBLIC
    llama
    llama-common
    ZLIB::ZLIB
    ${CMAKE_THREAD_LIBS_INIT}
)
if(CLS_V2_ENABLE_HIP_REDUCE)
    target_link_libraries(${CLS_V2_CORE} PUBLIC cls_v2_gpu_reduce hip::amdhip64)
    target_compile_definitions(${CLS_V2_CORE} PUBLIC CLS_V2_HAS_HIP=1)
endif()
target_compile_features(${CLS_V2_CORE} PUBLIC cxx_std_17)

set(CLS_V2_TEST llama-cls-v2-test)
add_executable(${CLS_V2_TEST} cls_v2_test.cpp)
target_link_libraries(${CLS_V2_TEST} PRIVATE ${CLS_V2_CORE})
target_compile_features(${CLS_V2_TEST} PRIVATE cxx_std_17)

set(CLS_V2_BENCH llama-cls-v2-bench)
add_executable(${CLS_V2_BENCH} cls_v2_bench.cpp)
target_link_libraries(${CLS_V2_BENCH} PRIVATE ${CLS_V2_CORE})
target_compile_features(${CLS_V2_BENCH} PRIVATE cxx_std_17)

set(CLS_V2_HYBRID_SIM llama-cls-v2-hybrid-sim)
add_executable(${CLS_V2_HYBRID_SIM} cls_v2_hybrid_sim.cpp)
target_link_libraries(${CLS_V2_HYBRID_SIM} PRIVATE ${CLS_V2_CORE})
target_compile_features(${CLS_V2_HYBRID_SIM} PRIVATE cxx_std_17)

set(CLS_V2_CARTRIDGE_STUDY llama-cls-v2-cartridge-study)
add_executable(${CLS_V2_CARTRIDGE_STUDY} cls_v2_cartridge_study.cpp)
target_link_libraries(${CLS_V2_CARTRIDGE_STUDY} PRIVATE ${CLS_V2_CORE})
target_compile_features(${CLS_V2_CARTRIDGE_STUDY} PRIVATE cxx_std_17)

set(CLS_V2_NOISE_BENCH llama-cls-v2-noise-bench)
add_executable(${CLS_V2_NOISE_BENCH} cls_v2_noise_bench.cpp)
target_link_libraries(${CLS_V2_NOISE_BENCH} PRIVATE ${CLS_V2_CORE})
target_compile_features(${CLS_V2_NOISE_BENCH} PRIVATE cxx_std_17)

if(TARGET mtmd)
    set(CLS_V2_VISION_STUDY llama-cls-v2-vision-study)
    add_executable(${CLS_V2_VISION_STUDY} cls_v2_vision_study.cpp)
    target_link_libraries(${CLS_V2_VISION_STUDY} PRIVATE ${CLS_V2_CORE} mtmd)
    target_compile_features(${CLS_V2_VISION_STUDY} PRIVATE cxx_std_17)
endif()

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${CLS_V2_BENCH} RUNTIME)
endif()
