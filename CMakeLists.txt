cmake_minimum_required(VERSION 3.18)
project(WeatherClimateCUDA LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CUDA_STANDARD 14)

add_executable(weather_sim src/weather_sim.cu)

set_target_properties(weather_sim PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)
