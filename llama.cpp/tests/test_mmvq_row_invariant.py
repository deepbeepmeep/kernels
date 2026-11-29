# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE-WanGP.txt)
"""MMVQ row invariance (set_mmvq_row_invariant, off by default): with the switch on, every row of a 2-8 row MMVQ product equals that row
computed alone, bit for bit, for each format; with it off, the products keep upstream's kernels and stay finite. MMVQ is forced
(LLAMACPP_GGUF_SHORT_BATCH=native); row counts past the device's MMVQ limit for a format run MMQ and are not checked.
Usage: python test_mmvq_row_invariant.py"""
import os
import sys

os.environ["LLAMACPP_GGUF_SHORT_BATCH"] = "native"
import torch  # noqa: E402

import llamacpp_gguf_cuda as native  # noqa: E402

if not torch.cuda.is_available() or torch.version.hip is not None or not native.has_mmvq_row_invariance():
    print("SKIPPED: needs an NVIDIA GPU and a build with the MMVQ row-invariance switch")
    sys.exit(0)

# (format, block bytes, offset of the FP16 block scale): random blocks with a finite scale
FORMATS = {"Q4_K": (144, 0), "Q5_K": (176, 0), "Q6_K": (210, 208), "Q8_0": (34, 0)}
SHAPES = [(5120, 17408), (17408, 5120), (6144, 5120)]  # (out, in)


def weight(qtype, out, inp, generator):
    size, offset = FORMATS[qtype]
    block = 32 if qtype == "Q8_0" else 256
    raw = torch.randint(0, 256, (out * inp // block, size), dtype=torch.uint8, generator=generator)
    raw[:, offset:offset + 2] = torch.full((raw.shape[0],), 2e-3, dtype=torch.float16).view(torch.uint8).view(-1, 2)
    if qtype in ("Q4_K", "Q5_K"):
        raw[:, 2:4] = torch.full((raw.shape[0],), 1e-3, dtype=torch.float16).view(torch.uint8).view(-1, 2)
    return raw.reshape(-1).cuda()


def main():
    assert not native.mmvq_row_invariant(), "the switch must be off by default"
    generator, failures = torch.Generator().manual_seed(0), []
    for qtype in FORMATS:
        for out, inp in SHAPES:
            raw = weight(qtype, out, inp, generator)
            x = (torch.randn(8, inp, generator=generator) * 0.5).cuda().to(torch.bfloat16)
            for enabled in (False, True):
                native.set_mmvq_row_invariant(enabled)
                alone = torch.cat([native.linear(raw, qtype, [out, inp], x[r:r + 1], None, torch.bfloat16) for r in range(8)])
                for rows in range(2, 9):
                    batched = native.linear(raw, qtype, [out, inp], x[:rows], None, torch.bfloat16)
                    if not torch.isfinite(batched).all():
                        failures.append(f"{qtype} {inp}->{out} {rows} rows switch {enabled}: non-finite")
                    elif enabled and not torch.equal(batched, alone[:rows]) and rows <= mmvq_rows(qtype):
                        failures.append(f"{qtype} {inp}->{out} {rows} rows: not row-invariant")
    native.set_mmvq_row_invariant(False)
    print("\n".join(failures) or "PASSED")
    sys.exit(1 if failures else 0)


def mmvq_rows(qtype):
    """Rows that llama.cpp serves with MMVQ for this format on NVIDIA (ggml_cuda_should_use_mmvq, the formats tested): larger batches run MMQ."""
    capability = torch.cuda.get_device_capability()
    if capability == (8, 9):  # tuned on Ada
        return 7 if qtype in ("Q4_K", "Q5_K") else 8
    if capability == (12, 0):  # tuned on GeForce Blackwell
        return 5 if qtype in ("Q4_K", "Q5_K") else 7 if qtype == "Q6_K" else 8
    return 8


if __name__ == "__main__":
    main()
