"""Picos teoricos da RTX 4060 Laptop (Ada Lovelace, sm_89, 24 SMs).

Fatores em FLOPs por clock por SM, Tensor Cores DENSOS (sem esparsidade 2:4),
linha GeForce -- onde a acumulacao em FP32 roda a METADE da taxa da
acumulacao em FP16.

Fonte: NVIDIA, "Ada GPU Architecture" whitepaper (secao sobre os Tensor Cores
de 4a geracao e a tabela de pico do AD104/AD107) combinado com o CUDA C++
Programming Guide, tabela "Arithmetic Instructions / Throughput of Native
Arithmetic Instructions" para compute capability 8.9 (resultados por clock por
SM; multiplicar por 2 para contar FMA como 2 FLOPs).

pico = fator x n_sms x clock_sm
"""

FACTORS = {
    "fp32_cuda":   256.0,   # FP32 FMA nos CUDA cores
    "tf32":        256.0,   # TF32 Tensor Core, acc FP32
    "fp16_acc32":  512.0,   # FP16/BF16 Tensor, acc FP32
    "bf16_acc32":  512.0,
    "fp16_acc16": 1024.0,   # FP16 Tensor, acc FP16
    "fp8_acc32":  1024.0,   # FP8 E4M3 Tensor, acc FP32
    "int8_acc32i": 2048.0,  # INT8 Tensor, acc INT32 (OPS, nao FLOPS)
}

# Cores fixas por formato (iguais as do guia de apresentacao).
COLORS = {
    "fp32": "#7f7f7f",   # cinza
    "tf32": "#9ecae1",   # azul-claro
    "fp16": "#1f77b4",   # azul
    "bf16": "#2ca02c",   # verde
    "int8": "#ff7f0e",   # laranja
    "fp8":  "#9467bd",   # roxo
    "fp64": "#444444",
}

def peak_tflops(key: str, n_sms: int, clock_ghz: float) -> float:
    """TFLOPS (ou TOPS para int8) de pico."""
    return FACTORS[key] * n_sms * clock_ghz * 1e9 / 1e12

def peak_key(dtype_in: str, dtype_acc: str) -> str:
    if dtype_in == "fp32":
        return "fp32_cuda"
    if dtype_in == "tf32":
        return "tf32"
    if dtype_in == "fp16":
        return "fp16_acc16" if dtype_acc == "fp16" else "fp16_acc32"
    if dtype_in == "bf16":
        return "bf16_acc32"
    if dtype_in == "int8":
        return "int8_acc32i"
    if dtype_in == "fp8":
        return "fp8_acc32"
    return "fp32_cuda"

def bytes_per_gemm(n: int, dtype_in: str) -> float:
    """Trafego minimo (ideal) de um GEMM NxNxN: ler A e B, escrever C."""
    bin_ = {"fp32": 4, "tf32": 4, "fp16": 2, "bf16": 2, "int8": 1, "fp8": 1}.get(dtype_in, 4)
    bout = 1 if dtype_in == "int8" else 4
    bout = 4 if dtype_in != "int8" else 4  # C sempre lido/escrito em 4 B (fp32/int32)
    return 2.0 * n * n * bin_ + 1.0 * n * n * bout

def arithmetic_intensity(n: int, dtype_in: str) -> float:
    """FLOPs por byte, no modelo de trafego minimo."""
    return (2.0 * n ** 3) / bytes_per_gemm(n, dtype_in)
