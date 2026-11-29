# GGUF 1.0.32

Adds an optional row-invariant mode to MMVQ, llama.cpp's kernel for GGUF linears with up to 8 activation rows, such as the verification passes of speculative decoding. The mode is off by default: the wheels then run upstream's kernels, as in 1.0.31.

```python
import llamacpp_gguf_cuda
llamacpp_gguf_cuda.set_mmvq_row_invariant(True)  # before capturing CUDA graphs: graphs keep the kernels of their setting
```

When the mode is on, MMVQ products of 2 to 8 rows split each row's dot products as a one-row product does on NVIDIA GPUs. Every row's result is then bit-identical to computing that row alone, so greedy decoding with speculative drafts gives the same tokens as decoding without them. Upstream gives 5 to 8 rows fewer warps per row, which is faster but sums in another order. On GeForce Blackwell, the mode costs 3 to 10 % on 5-row Q4_K products and up to 22 % on 7-row Q6_K products. Products of 2 to 4 rows already had the one-row split, except K-quants on Turing. Batches beyond the MMVQ row limit of a format run MMQ in every mode and are not row-invariant. `has_mmvq_row_invariance()` reports whether a build has the switch.

The four CUDA wheels target PyTorch 2.7.1 with CUDA 12.8 and PyTorch 2.10 with CUDA 13. Their native `_C` extension is rebuilt from this source; every other native library is byte-identical to 1.0.31. The two ROCm 10 wheels keep their 1.0.31 native extensions, so the switch is not available there; only their Python package changes.

The CUDA wheels were tested on SM120. Both Windows wheels passed `tests/test_mmvq_row_invariant.py`: with the mode on, every row matched its one-row product for Q4_K, Q5_K, Q6_K and Q8_0 at every MMVQ row count, and outputs were finite in both modes. All four CUDA wheels passed the release check on a 7-row Q6_K product: invariant with the mode on and upstream's results with it off. In the default mode, the affected Q4_K and Q6_K products ran at 1.0.31's speed. The HIP wheels were not executed on AMD hardware for this release. The validation record lists each wheel and its digests.
