import numpy as np
import pytest

gguf = pytest.importorskip("gguf")
from posttrain.loop_gguf import build, layer_plan  # noqa: E402

N = 12


def make(path):
    w = gguf.GGUFWriter(str(path), arch="gemma4")
    w.add_block_count(N)
    w.add_key_value("gemma4.attention.head_count_kv", [16] * 5 + [4] + [16] * 5 + [4], gguf.GGUFValueType.ARRAY,
                    sub_type=gguf.GGUFValueType.UINT32)
    w.add_key_value("gemma4.attention.sliding_window_pattern", ([True] * 5 + [False]) * 2, gguf.GGUFValueType.ARRAY,
                    sub_type=gguf.GGUFValueType.BOOL)
    w.add_key_value("tokenizer.ggml.tokens", ["<pad>", "a", "b"], gguf.GGUFValueType.ARRAY,
                    sub_type=gguf.GGUFValueType.STRING)
    rng = np.random.default_rng(0)
    w.add_tensor("token_embd.weight", rng.standard_normal((4, 32)).astype(np.float32))
    for i in range(N):
        q = gguf.quants.quantize(rng.standard_normal((2, 64)).astype(np.float32), gguf.GGMLQuantizationType.Q8_0)
        w.add_tensor(f"blk.{i}.attn_q.weight", q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        w.add_tensor(f"blk.{i}.post_attention_norm.weight", np.full(8, 2.0 + i, np.float32))
        w.add_tensor(f"blk.{i}.post_ffw_norm.weight", np.full(8, 3.0 + i, np.float32))
        w.add_tensor(f"blk.{i}.layer_output_scale.weight", np.array([0.81], np.float32))
    w.add_tensor("output_norm.weight", np.ones(8, np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


def tensors(path):
    r = gguf.GGUFReader(str(path))
    return r, {t.name: np.array(t.data) for t in r.tensors}


def test_plan_repeats_the_window():
    plan = layer_plan(12, 6, 12, 2)
    assert [i for _, i, _ in plan] == list(range(12)) + list(range(6, 12))


def test_one_pass_is_identity(tmp_path):
    make(tmp_path / "a.gguf")
    build(str(tmp_path / "a.gguf"), str(tmp_path / "b.gguf"), 6, 12, 1, "damped")
    ra, ta = tensors(tmp_path / "a.gguf")
    rb, tb = tensors(tmp_path / "b.gguf")
    assert ta.keys() == tb.keys() and all(np.array_equal(ta[k], tb[k]) for k in ta)
    fa = {k: f.contents() for k, f in ra.fields.items() if not k.startswith("GGUF.")}
    fb = {k: f.contents() for k, f in rb.fields.items() if not k.startswith("GGUF.")}
    assert fa == fb


def test_naive_and_damped_loops(tmp_path):
    make(tmp_path / "a.gguf")
    _, ta = tensors(tmp_path / "a.gguf")
    build(str(tmp_path / "a.gguf"), str(tmp_path / "n.gguf"), 6, 12, 2, "naive")
    rn, tn = tensors(tmp_path / "n.gguf")
    assert rn.fields["gemma4.block_count"].contents() == 18
    assert rn.fields["gemma4.attention.sliding_window_pattern"].contents() == ([True] * 5 + [False]) * 3
    assert rn.fields["gemma4.attention.head_count_kv"].contents()[-1] == 4
    assert np.array_equal(tn["blk.12.attn_q.weight"], ta["blk.6.attn_q.weight"])
    assert np.array_equal(tn["blk.17.post_ffw_norm.weight"], ta["blk.11.post_ffw_norm.weight"])
    build(str(tmp_path / "a.gguf"), str(tmp_path / "d.gguf"), 6, 12, 2, "damped")
    _, td = tensors(tmp_path / "d.gguf")
    assert np.allclose(td["blk.6.post_attention_norm.weight"], ta["blk.6.post_attention_norm.weight"] / 2)
    assert np.allclose(td["blk.12.post_ffw_norm.weight"], ta["blk.6.post_ffw_norm.weight"] / 2)
    assert np.allclose(td["blk.13.layer_output_scale.weight"], 0.9)
    assert np.array_equal(td["blk.3.post_ffw_norm.weight"], ta["blk.3.post_ffw_norm.weight"])  # outside the window
    assert np.array_equal(td["blk.12.attn_q.weight"], ta["blk.6.attn_q.weight"])
