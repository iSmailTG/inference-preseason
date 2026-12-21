# inference-preseason

Learning LLM inference by building a small piece of it, then reading how vLLM does the same thing.

I am preparing to contribute to [vLLM](https://github.com/vllm-project/vllm), with TPU as a later focus. This repo is the preparation phase, which I call *preseason*. I rebuild one Qwen3-0.6B decoder layer, check it against the real model, and read vLLM's version of each piece. The code is small on purpose: every line here is one I can explain. I am not opening pull requests yet.

## How it works: swap one piece at a time

Day 1 builds the **whole** decoder layer, with Hugging Face's own pieces inside it. Each later day replaces one borrowed piece with my own code and re-runs the same check, on the real Qwen3-0.6B weights and real activations. The layer exists from the first hour, so every piece has a known slot.

| Day | I write | Still borrowed from Hugging Face | Status |
|---|---|---|---|
| 1 | The layer: two residual lines, four named children, real weights, the check | Everything inside the four children | in progress |
| 2 | RMSNorm and SwiGLU | Attention | |
| 3 | Attention: projections, QK-norm, GQA, mask | RoPE | |
| 4 | RoPE and explicit positions | Nothing | |
| 5 | The vLLM way: fused add-norm, merged projections, weight-name mapping | | |
| 6 | The whole layer from a blank page, layers 0, 13 and 27, a cost count | | |

This plan is a draft. It changes after each week, based on how the week went.

## Files

| Path | What it is | Day |
|---|---|---|
| `miniengine/block.py` | `MyDecoderLayer`: two residual connections around attention and the MLP | 1 |
| `check_real.py` | The one check: records a real layer's input and output from Qwen3-0.6B, then compares my layer, loaded from the checkpoint file | 1 |
| `tests/test_block.py` | Three small tests: the parameter names, the "writes zero" identity, and parity with Hugging Face on random weights | 1 |
| `notes/` | Daily notes: answers, vLLM reading notes, real timings | 1 |
| `archive/` | My earlier attempt at this plan, kept for comparison. It is not part of the current structure | |

## Running it

It runs in Colab; a CPU is enough.

```bash
pip install -U transformers pytest     # Colab usually has both
python -m pytest -q tests              # three tests, no download
```

`check_real.py` is a small library. It reads Qwen3-0.6B from the Hugging Face hub (about 1.5 GB). Use it from a notebook:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from check_real import check_layer

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B").float().eval()
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
input_ids = tokenizer("The capital of Morocco is", return_tensors="pt").input_ids

max_abs, rel_l2 = check_layer(model, 0, input_ids)     # layer 0; try 13 and 27 too
print(max_abs, rel_l2)                                 # about 0 when my layer matches the real one
```

## Rules for this repo

- Every file here is typed by me, and I can say what it does in one sentence.
- `archive/` stays closed while I write new code. I open it afterwards, to compare. A file moves into the new structure only after I can explain it in my own words.
- Tests are small, and I read them before I run them.

## References

- [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) and the Hugging Face `transformers` implementation of Qwen3
- [vLLM](https://github.com/vllm-project/vllm). The commit and date of each reading are written in `notes/`.
