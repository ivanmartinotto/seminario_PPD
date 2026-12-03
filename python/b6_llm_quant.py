#!/usr/bin/env python3
"""B6 (opcional) — quantizacao de um LLM: VRAM, latencia, tokens/s e perplexidade.

Compara o MESMO modelo em FP16, INT8 (bitsandbytes LLM.int8) e 4 bits NF4,
e faz a demonstracao do "gancho": um modelo de ~7B que NAO cabe em FP16 nos
8 GB da RTX 4060, mas cabe em 4 bits.

Requer (em venv):  torch (CUDA), transformers, accelerate, bitsandbytes, datasets
Uso:
  python python/b6_llm_quant.py --model Qwen/Qwen2.5-1.5B-Instruct
  python python/b6_llm_quant.py --model Qwen/Qwen2.5-7B-Instruct --big-demo

ATENCAO: baixa vários GB de pesos. Confirme antes de rodar.
"""
import argparse
import csv
import gc
import json
import os
import time

OUT_CSV = "results/b6_llm.csv"
FIELDS = ["model", "format", "load_ok", "vram_peak_gib", "weights_gib",
          "prefill_ms_512", "decode_tok_s_256", "perplexity_wikitext2",
          "error"]


def free_cuda():
    import torch
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def load_model(model_id, fmt, trust_remote_code=False):
    import torch
    from transformers import AutoModelForCausalLM
    kw = dict(dtype=torch.float16, device_map={"": 0},
              trust_remote_code=trust_remote_code)
    if fmt == "fp16":
        pass
    elif fmt == "int8":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif fmt == "nf4":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True)
    else:
        raise ValueError(fmt)
    return AutoModelForCausalLM.from_pretrained(model_id, **kw)


def measure_prefill(model, tok, n_tokens=512, reps=5):
    """Latencia do prefill com um prompt de n_tokens (sem gerar)."""
    import torch
    ids = torch.randint(0, tok.vocab_size, (1, n_tokens), device="cuda")
    with torch.inference_mode():
        for _ in range(2):
            model(ids)
        torch.cuda.synchronize()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            model(ids)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    return ts[len(ts) // 2]


def measure_decode(model, tok, new_tokens=256):
    """tokens/s no decode greedy (o regime limitado por banda)."""
    import torch
    prompt = "Explique em poucas frases o que sao Tensor Cores em uma GPU."
    enc = tok(prompt, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        model.generate(**enc, max_new_tokens=8, do_sample=False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model.generate(**enc, max_new_tokens=new_tokens, do_sample=False)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    gen = out.shape[1] - enc["input_ids"].shape[1]
    return gen / dt


def measure_ppl(model, tok, max_tokens=50_000, window=2048):
    """Perplexidade em um subconjunto fixo do WikiText-2 (raw, split test)."""
    import torch
    from datasets import load_dataset
    # datasets >= 5 exige o id com namespace; o antigo "wikitext" canonico
    # migrou para "Salesforce/wikitext".
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(ds["text"])
    ids = tok(text, return_tensors="pt").input_ids[:, :max_tokens].to("cuda")
    nll, count = 0.0, 0
    with torch.inference_mode():
        for i in range(0, ids.shape[1] - 1, window):
            chunk = ids[:, i:i + window + 1]
            if chunk.shape[1] < 2:
                break
            inp, tgt = chunk[:, :-1], chunk[:, 1:]
            logits = model(inp).logits.float()
            loss = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)), tgt.reshape(-1),
                reduction="sum")
            nll += loss.item()
            count += tgt.numel()
    import math
    return math.exp(nll / count) if count else float("nan")


def run_one(model_id, fmt, do_ppl, trust):
    import torch
    row = {k: "" for k in FIELDS}
    row.update(model=model_id, format=fmt, load_ok=0)
    free_cuda()
    try:
        t0 = time.perf_counter()
        model = load_model(model_id, fmt, trust)
        model.eval()
        torch.cuda.synchronize()
        row["weights_gib"] = f"{torch.cuda.memory_allocated()/2**30:.3f}"
        print(f"  [{fmt}] carregado em {time.perf_counter()-t0:.1f} s, "
              f"pesos = {row['weights_gib']} GiB")
        tok_id = model_id
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tok_id, trust_remote_code=trust)

        row["prefill_ms_512"] = f"{measure_prefill(model, tok):.2f}"
        row["decode_tok_s_256"] = f"{measure_decode(model, tok):.2f}"
        if do_ppl:
            row["perplexity_wikitext2"] = f"{measure_ppl(model, tok):.4f}"
        row["vram_peak_gib"] = f"{torch.cuda.max_memory_allocated()/2**30:.3f}"
        row["load_ok"] = 1
        print(f"  [{fmt}] VRAM de pico = {row['vram_peak_gib']} GiB, "
              f"prefill = {row['prefill_ms_512']} ms, "
              f"decode = {row['decode_tok_s_256']} tok/s")
        del model
    except Exception as e:  # OOM é um RESULTADO, nao um bug
        row["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        print(f"  [{fmt}] FALHOU -> {row['error']}")
    free_cuda()
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--formats", default="fp16,int8,nf4")
    ap.add_argument("--no-ppl", action="store_true")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--big-demo", action="store_true",
                    help="modelo ~7B: espera-se OOM em FP16 e sucesso em NF4")
    a = ap.parse_args()

    os.makedirs("results", exist_ok=True)
    new = not os.path.exists(OUT_CSV)
    with open(OUT_CSV, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        fmts = a.formats.split(",")
        if a.big_demo:
            fmts = ["fp16", "nf4"]
        for fmt in fmts:
            print(f"\n=== {a.model} / {fmt} ===")
            row = run_one(a.model, fmt, not a.no_ppl, a.trust_remote_code)
            w.writerow(row)
            fh.flush()
    print(f"\nB6 concluido -> {OUT_CSV}")


if __name__ == "__main__":
    main()
