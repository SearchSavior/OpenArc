"""d1's attention on OpenVINO's PagedAttention, exact and without a dense mask.

d1's full-attention layers read a row `[state][q1]..[qN]` under "set" attention: a state token sees every token of
its row, a question token sees the state and its own question, both ways. PagedAttention (the op OpenVINO GenAI
serves LLMs with) reads causally, with two features this layout is built from: a sequence may start after cached
blocks another sequence of the same call wrote (prefix sharing), and `token_type_ids` make a contiguous run of a
sequence's tokens see each other both ways (Gemma3's pictures). A row becomes:

- a **state view**: the whole row, from a fresh block, one bidirectional group; its state tokens' outputs are kept.
  Every token is written to the cache here, so the state's full blocks are shared by the views below.
- a **view per question**: after the state's full blocks (no copy), the state's tail (the tokens past its last full
  block, written again into the view's own block) then the question, the question one group; the question's
  outputs are kept. It sees the whole state and itself, and no other question.

Sliding-window layers are causal within the window over the row in its own order: one plain sequence a row.

Every block a call reads is written in that call, so all layers share one scratch cache. Queries, keys and values
are gathered into a layout's token order (`gather`) and its outputs back into the row's (`scatter`); position
encodings are applied before, so the order PagedAttention reads tokens in changes nothing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import openvino as ov

# the inputs a layout feeds a PagedAttention op, after its q, k, v and the cache
CONTROL = ("past_lens", "subsequence_begins", "block_indices", "block_indices_begins", "max_context_len")


@dataclass
class Layout:
    """The PagedAttention sequences of a pass, over the indices of its packed tokens."""

    block_size: int
    gather: list[int] = field(default_factory=list)  # each PA token's flat index
    token_type_ids: list[int] = field(default_factory=list)  # 1 in a bidirectional group
    past_lens: list[int] = field(default_factory=list)
    subsequence_begins: list[int] = field(default_factory=lambda: [0])
    block_indices: list[int] = field(default_factory=list)
    block_indices_begins: list[int] = field(default_factory=lambda: [0])
    blocks: int = 0
    kept: dict[int, int] = field(default_factory=dict)  # flat index -> the PA token its output is read from

    def sequence(self, tokens: Sequence[int], past_blocks: Sequence[int] = (), group_from: int | None = None,
                 keep: Sequence[int] = ()) -> list[int]:
        """`tokens` (flat indices) as one sequence after `past_blocks` (full blocks of another sequence); tokens from
        `group_from` on are one bidirectional group; the outputs of `keep` are read from here. Returns its blocks."""
        start = len(self.gather)
        self.gather += tokens
        self.token_type_ids += [int(group_from is not None and i >= group_from) for i in range(len(tokens))]
        past = len(past_blocks) * self.block_size
        own = -(-(past + len(tokens)) // self.block_size) - len(past_blocks)
        blocks = list(past_blocks) + list(range(self.blocks, self.blocks + own))
        self.blocks += own
        self.block_indices += blocks
        self.block_indices_begins.append(len(self.block_indices))
        self.past_lens.append(past)
        self.subsequence_begins.append(len(self.gather))
        kept = set(keep)
        self.kept.update({t: start + i for i, t in enumerate(tokens) if t in kept})
        return blocks

    @property
    def max_context_len(self) -> int:
        lengths = np.diff(self.subsequence_begins)
        return int(max(p + n for p, n in zip(self.past_lens, lengths))) if len(lengths) else 0

    def inputs(self, tokens: int) -> dict[str, np.ndarray]:
        """The layout as graph inputs over a pass of `tokens` tokens: gather and scatter (int64), the control inputs
        (int32), token types."""
        scatter = np.zeros(tokens, dtype=np.int64)
        for flat, at in self.kept.items():
            scatter[flat] = at
        return {"gather": np.array(self.gather, np.int64), "scatter": scatter,
                "past_lens": np.array(self.past_lens, np.int32),
                "subsequence_begins": np.array(self.subsequence_begins, np.int32),
                "block_indices": np.array(self.block_indices, np.int32),
                "block_indices_begins": np.array(self.block_indices_begins, np.int32),
                "max_context_len": np.array(self.max_context_len, np.int32),
                "token_type_ids": np.array(self.token_type_ids, np.int32)}


def question_runs(question_ids: Sequence[int], state_length: int) -> list[tuple[int, int]]:
    """Each question's [start, end) in its row: the runs of equal question ids after the state."""
    runs, start = [], state_length
    for i in range(state_length + 1, len(question_ids) + 1):
        if i == len(question_ids) or question_ids[i] != question_ids[start]:
            runs.append((start, i))
            start = i
    return runs


def layouts(rows: Sequence[tuple[int, int, int, Sequence[int]]], block_size: int) -> dict[str, Layout]:
    """The `set` (full-attention) and `window` (sliding-attention) layouts of a pass's rows, each row
    (offset, length, state length, question_ids): its tokens are `offset` to `offset + length` of the pass."""
    full, window = Layout(block_size), Layout(block_size)
    for offset, length, state, question_ids in rows:
        row = list(range(offset, offset + length))
        window.sequence(row, keep=row)
        runs = question_runs(question_ids, state)
        if len(runs) == 1:  # a lone question reads its whole row both ways: the state view alone
            full.sequence(row, group_from=0, keep=row)
            continue
        state_blocks = full.sequence(row, group_from=0, keep=row[:state])
        shared = state // block_size
        tail = row[shared * block_size:state]
        for start, end in runs:
            own = row[start:end]
            full.sequence(tail + own, state_blocks[:shared], group_from=len(tail), keep=own)
    return {"set": full, "window": window}


def visible(layout: Layout, sliding_window: int = 0) -> set[tuple[int, int]]:
    """The (query, key) token pairs PagedAttention attends under `layout`, for the kept outputs: what the CPU
    kernel reads, causally, groups extended both ways, a sliding window counting back from the causal end. A
    reference for tests."""
    owner = {}  # (block, slot) -> the token written there
    seqs = list(zip(layout.subsequence_begins, layout.subsequence_begins[1:], layout.past_lens,
                    layout.block_indices_begins))
    for begin, end, past, blocks_at in seqs:
        for i in range(begin, end):
            slot = past + i - begin
            owner[layout.block_indices[blocks_at + slot // layout.block_size], slot % layout.block_size] = layout.gather[i]
    kept_at = {at: flat for flat, at in layout.kept.items()}
    pairs = set()
    for begin, end, past, blocks_at in seqs:
        def key(slot):
            return owner[layout.block_indices[blocks_at + slot // layout.block_size], slot % layout.block_size]

        types = layout.token_type_ids[begin:end]
        for i in range(begin, end):
            if i not in kept_at:
                continue
            local = i - begin
            last = local
            if types[local]:
                while last + 1 < end - begin and types[last + 1]:
                    last += 1
            first = max(0, past + local + 1 - sliding_window) if sliding_window else 0
            pairs.update((layout.gather[i], key(slot)) for slot in range(first, past + last + 1))
    return pairs


class D1PagedAttention(ov.Op):
    """PagedAttentionExtension's stand-in in a saved IR, which cannot hold the op itself (OpenVINO GenAI adds it on
    load, too): the same inputs, the same output. `use_paged_attention` swaps each for the real op before compiling;
    reading the IR needs this class registered (`openvino.OpExtension(D1PagedAttention)`)."""

    class_type_info = ov.DiscreteTypeInfo("D1PagedAttention", "extension")

    def __init__(self, inputs=None):
        super().__init__(self, inputs)

    def validate_and_infer_types(self):
        if self.get_input_size():  # unset while the IR reader builds it
            self.set_output_type(0, self.get_input_element_type(0), self.get_input_partial_shape(0))

    def visit_attributes(self, visitor):
        return True


def paged_attention(query, key, value, key_cache, value_cache, controls: dict, token_type_ids, *, head_dim: int,
                    sliding_window: int = 0) -> ov.Output:
    """A PagedAttention stand-in (`D1PagedAttention`) over packed tokens, with the inputs OpenVINO GenAI's
    SDPAToPagedAttention gives the op when no optional feature is on: `controls` holds the `CONTROL` outputs,
    `token_type_ids` an output or None. query [N, heads * head_dim], key and value [N, kv_heads * head_dim] ->
    [N, heads * head_dim]."""
    import openvino.opset13 as ops

    def const(value, dtype, shape=()):
        return ops.constant(np.array(value, dtype=dtype).reshape(shape)).output(0)

    none_i32 = const([], np.int32, (0,))
    args = [query, key, value, key_cache, value_cache, controls["past_lens"], controls["subsequence_begins"],
            controls["block_indices"], controls["block_indices_begins"],
            const(head_dim**-0.5, np.float32), const(sliding_window, np.int32), const([], np.float32, (0,)),
            controls["max_context_len"],
            none_i32,  # score aggregation window
            none_i32, none_i32, const([], np.float32, (0,)),  # cache rotation
            const([], np.float32, (0,)), const(0, np.int32), const(0, np.int32),  # xattention
            const([], np.float32, (0, 0, 0, 0)),  # sinks
            const(0, np.int32), none_i32, none_i32, none_i32,  # adaptive R-KV
            token_type_ids if token_type_ids is not None else none_i32,
            const([], np.uint8, (0,)), none_i32]  # query-to-query bias
    return D1PagedAttention(args).output(0)


def use_paged_attention(model: ov.Model, kv_heads: int, head_dim: int) -> int:
    """Each `D1PagedAttention` of `model` replaced by PagedAttentionExtension, in place; returns how many."""
    from openvino._pyopenvino.op import _PagedAttentionExtension

    import openvino.opset13 as ops

    count, detached = 0, None
    for node in model.get_ordered_ops():
        if node.get_type_name() != "D1PagedAttention":
            continue
        op = _PagedAttentionExtension(list(node.input_values()))
        for name, value in (("num_k_heads", kv_heads), ("k_head_size", head_dim), ("num_v_heads", kv_heads),
                            ("v_head_size", head_dim)):
            op.get_rt_info()[name] = value
        op.set_friendly_name(node.get_friendly_name())
        node.output(0).replace(op.output(0))
        # Python keeps the stand-in alive: cut it from its inputs, or tools that walk consumers (NNCF) still see it
        detached = detached or ops.constant(np.zeros(0, np.int32)).output(0)
        for port in node.inputs():
            port.replace_source_output(detached)
        count += 1
    return count


def read_model(core: ov.Core, path, kv_heads: int, head_dim: int) -> ov.Model:
    """A language model IR with its attention on PagedAttentionExtension."""
    core.add_extension(ov.OpExtension(D1PagedAttention))
    model = core.read_model(str(path))
    if not use_paged_attention(model, kv_heads, head_dim):
        raise ValueError(f"{path} has no D1PagedAttention: it was exported before d1 ran on PagedAttention, export "
                         "it again with src.engine.openvino.d1.export")
    return model
