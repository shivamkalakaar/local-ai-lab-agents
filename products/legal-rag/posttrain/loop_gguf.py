"""Build a looped Gemma 4 GGUF: a window of layers runs more than once with shared weights (S10, after Inkling 2 Mini).

    python -m posttrain.loop_gguf --src gemma-4-31B-it-Q8_0.gguf --out looped.gguf --start 24 --end 36 --passes 2 \\
        --mode naive|damped

The output is an ordinary, deeper Gemma 4 file that unmodified llama.cpp serves: layers [start, end) appear `passes`
times in a row (weights copied, so memory grows; each pass keeps its own KV cache, as in Inkling), and the per-layer
metadata lists (KV head count, sliding-window pattern) are extended to match. The window should cover whole six-layer
blocks (five sliding-window layers and one global layer) so the attention pattern repeats intact.

Modes. Each Gemma 4 layer computes h' = s * (h + A(h) + F(...)), where A and F end in RMS norms with weights
post_attention_norm and post_ffw_norm, and s is the layer's `layer_output_scale` (a scalar on the whole state).
  naive   every pass uses the original tensors (s is applied once per pass);
  damped  every pass is a sub-step of size 1/passes: both post-norm weights are multiplied by 1/passes and s becomes
          s ** (1/passes), so the window as a whole is first-order equal to one original pass (forward-Euler
          sub-steps, as in Training-Free Looped Transformers, arXiv 2605.23872).
passes = 1 reproduces the source file's tensors and metadata exactly (a test checks this).
"""
import argparse
import re

import numpy as np

LIST_KEYS = ("attention.head_count_kv", "attention.sliding_window_pattern")
DAMPED_NORMS = ("post_attention_norm.weight", "post_ffw_norm.weight")


def layer_plan(n_layers, start, end, passes):
    """[(new index, source index, pass number)] for the looped depth."""
    if not 0 <= start < end <= n_layers or passes < 1:
        raise ValueError("Invalid window or pass count")
    plan, new = [], 0
    for i in range(start):
        plan.append((new, i, 0)); new += 1
    for p in range(passes):
        for i in range(start, end):
            plan.append((new, i, p)); new += 1
    for i in range(end, n_layers):
        plan.append((new, i, 0)); new += 1
    return plan


def looped_data(suffix, data, passes, mode, in_window):
    if mode == "naive" or not in_window or passes == 1:
        return data
    if suffix in DAMPED_NORMS:
        return (np.asarray(data, dtype=np.float32) / passes).astype(np.float32)
    if suffix == "layer_output_scale.weight":
        s = np.asarray(data, dtype=np.float32)
        if np.any(s <= 0):
            raise ValueError("A damped loop needs positive layer output scales")
        return (s ** (1.0 / passes)).astype(np.float32)
    return data


def build(src, out, start, end, passes, mode):
    import gguf
    reader = gguf.GGUFReader(src)
    arch = reader.fields["general.architecture"].contents()
    if arch != "gemma4":
        raise ValueError(f"Expected a gemma4 file, found {arch}")
    n_layers = reader.fields[f"{arch}.block_count"].contents()
    plan = layer_plan(n_layers, start, end, passes)
    writer = gguf.GGUFWriter(out, arch=arch, endianess=reader.endianess)
    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        vtype = field.types[0]
        sub = field.types[-1] if vtype == gguf.GGUFValueType.ARRAY else None
        value = field.contents()
        if field.name == f"{arch}.block_count":
            value = len(plan)
        elif field.name in (f"{arch}.{k}" for k in LIST_KEYS):
            value = [value[i] for _, i, _ in plan]
        writer.add_key_value(field.name, value, vtype, sub_type=sub)
    if passes > 1:
        writer.add_key_value("general.looped", f"layers {start}-{end - 1} x{passes} ({mode})", gguf.GGUFValueType.STRING)

    by_layer = {}
    for t in reader.tensors:
        m = re.fullmatch(r"blk\.(\d+)\.(.+)", t.name)
        if m:
            by_layer.setdefault(int(m[1]), []).append((m[2], t))
    items = []  # (name, data, tensor type) in file order: non-layer tensors first, as in the source
    first_layer = min(i for i, t in enumerate(reader.tensors) if t.name.startswith("blk."))
    head = reader.tensors[:first_layer]
    tail = [t for t in reader.tensors[first_layer:] if not t.name.startswith("blk.")]
    for t in head:
        items.append((t.name, t.data, t.tensor_type))
    for new, i, _ in plan:
        for suffix, t in by_layer[i]:
            data = looped_data(suffix, t.data, passes, mode, start <= i < end)
            items.append((f"blk.{new}.{suffix}", data, t.tensor_type))
    for t in tail:
        items.append((t.name, t.data, t.tensor_type))
    for name, data, ttype in items:
        writer.add_tensor_info(name, data.shape, data.dtype, data.nbytes, ttype)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for _, data, _ in items:
        writer.write_tensor_data(data, tensor_endianess=reader.endianess)
    writer.close()
    return len(plan)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--end", type=int, required=True)
    p.add_argument("--passes", type=int, default=2)
    p.add_argument("--mode", choices=["naive", "damped"], default="naive")
    args = p.parse_args()
    n = build(args.src, args.out, args.start, args.end, args.passes, args.mode)
    print(f"wrote {args.out}: {n} layer passes")


if __name__ == "__main__":
    main()
