# Makefile — benchmarks de Tensor Cores na RTX 4060 (sm_89, Ada Lovelace).
# Flags exigidas pela spec: -O3 -arch=sm_89 -lineinfo

CUDA_HOME ?= $(shell dirname $(shell dirname $(shell which nvcc 2>/dev/null) 2>/dev/null) 2>/dev/null)
NVCC      ?= $(CUDA_HOME)/bin/nvcc
ARCH      ?= sm_89

NVCCFLAGS = -O3 -arch=$(ARCH) -lineinfo -std=c++17 -Xcompiler -O3
LDLIBS    = -lcublas -lcublasLt

BIN = bin
BINS = $(BIN)/device_info $(BIN)/b0_bandwidth $(BIN)/b1_gemm_ladder \
       $(BIN)/b2_accum $(BIN)/b3_shapes $(BIN)/b4_numerics

HEADERS = common/check.h common/timer.h common/matrix_utils.h \
          common/gemm_data.h common/cublas_variants.h \
          src/kernels/sgemm_naive.cuh src/kernels/sgemm_tiled.cuh \
          src/kernels/wmma_naive.cuh src/kernels/wmma_tiled.cuh

all: $(BINS)

$(BIN):
	mkdir -p $(BIN)

$(BIN)/%: src/%.cu $(HEADERS) | $(BIN)
	$(NVCC) $(NVCCFLAGS) $< -o $@ $(LDLIBS)

# SASS do kernel WMMA, para o slide do Membro 2 (instruções HMMA).
sass: $(BIN)/b1_gemm_ladder
	cuobjdump -sass $(BIN)/b1_gemm_ladder > results/b1_sass.txt
	@grep -c HMMA results/b1_sass.txt | xargs echo "instrucoes HMMA no binario:"

clean:
	rm -rf $(BIN)

.PHONY: all clean sass
