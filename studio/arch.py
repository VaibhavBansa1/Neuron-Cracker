"""One entry per architecture we can RUN. Any other GGUF can still be inspected and bit-flipped.

To add an architecture: add an entry here, extend Engine._block if its layer differs,
then run check_engine.py before trusting it.
"""
ARCHS = {
    # rope: "half" pairs dim i with i+d/2, "pairs" pairs 2i with 2i+1 (how that GGUF stores Q and K)
    # act: the activation function the model was trained with
    "llama": dict(rope="pairs", qk_norm=False, act="silu"),
    "qwen2": dict(rope="half", qk_norm=False, act="silu"),
    "qwen3": dict(rope="half", qk_norm=True, act="silu"),
    # Gemma 3: scaled embeddings, extra norms after attention and MLP, and a short attention window
    # on 5 of every 6 layers (those layers use rope base 10000 and no rope scaling)
    "gemma3": dict(rope="half", qk_norm=True, act="gelu", scale_embed=True, post_norms=True, local_every=6, local_base=10000.0),
    # Gemma 4 (E2B, E4B): also a second word table that feeds every layer, late layers that reuse the keys and
    # values of earlier ones, normalised values, no attention scaling, and a soft limit on the output scores
    "gemma4": dict(rope="half", qk_norm=True, act="gelu", scale_embed=True, post_norms=True, v_norm=True, attn_scale=1.0),
}


def why_not_runnable(arch, meta, names):
    if arch not in ARCHS:
        return f"No run module for architecture '{arch}' yet. Runnable: {', '.join(ARCHS)}."
    if meta.get(f"{arch}.expert_count"):
        return "This is a Mixture of Experts model. Inspect only for now."
    if meta.get("split.count", 0) and meta["split.count"] > 1:
        return "This is one part of a split GGUF. Inspect only."
    if meta.get(f"{arch}.rope.scaling.type") not in (None, "none", "linear"):
        return "This model uses a rope scaling type that is not supported yet."
    if arch == "gemma3" and meta.get("gemma3.block_count") == 62:
        return "Gemma 3 27B scales attention differently and is not supported yet."
    if "blk.0.ffn_gate.weight" not in names:
        return "This model has no gated MLP; that layer type is not supported yet."
    return None
