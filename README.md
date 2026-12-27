# inference-preseason

Learning LLM inference by building a small piece of it, then reading how vLLM does the same thing.

I am preparing to contribute to [vLLM](https://github.com/vllm-project/vllm), with TPU as a later focus. This repo is the preparation phase, which I call *preseason*. I rebuild one Qwen3-0.6B decoder layer, check it against the real model, and read vLLM's version of each piece. The code is small on purpose: every line here is one I can explain.

## How it works: swap one piece at a time

Day 1 builds the **whole** decoder layer, with Hugging Face's own pieces inside it. Each later day replaces one borrowed piece with my own code and re-runs the same check, on the real Qwen3-0.6B weights and real activations. The layer exists from the first hour, so every piece has a known slot.

