NVCC = nvcc
NVCC_FLAGS = -O3 -std=c++14
TARGET = weather_sim
SRC = src/weather_sim.cu

all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(NVCC_FLAGS) $(SRC) -o $(TARGET)

run: $(TARGET)
	./$(TARGET) --benchmark

clean:
	rm -f $(TARGET) $(TARGET).exe results.csv

.PHONY: all run clean
