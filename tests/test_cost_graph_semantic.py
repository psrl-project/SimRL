"""The semantic graph captures data edges, state edges and view aliasing.

The GDN sublayer is the anchor from the design: the recurrent core reads the convolution
output, the `ba` branch and the previous recurrent state; the gate reads `z`; the output
projection reads the gate. A view of the QKV projection output must still create the
dependency on that projection, and one decode step's recurrent state read must chain onto
the previous step's write. These are exactly the edges the equal-length shape formulas
could not express.
"""

from __future__ import annotations

from srl.cost.graph.semantic import ModelGraph, OperandRef, OpNode, StateRef, TensorRef


def _gdn_sublayer(layer: int, x: TensorRef, *, prev_conv: StateRef, prev_recurrent: StateRef):
    """Return the semantic ops of one GDN sublayer, one rank's view."""
    qkvz_out = TensorRef(f"l{layer}.qkvz")
    ba_out = TensorRef(f"l{layer}.ba")
    conv_out = TensorRef(f"l{layer}.conv")
    core_out = TensorRef(f"l{layer}.core")
    normed = TensorRef(f"l{layer}.normed")
    layer_out = TensorRef(f"l{layer}.out")
    conv_state = StateRef(layer, "conv")
    recurrent_state = StateRef(layer, "recurrent")
    # qkv and z are views of the qkvz output, so they alias its storage.
    qkv = TensorRef(f"l{layer}.qkv", storage=qkvz_out.storage)
    z = TensorRef(f"l{layer}.z", storage=qkvz_out.storage)

    return (
        OpNode(
            f"l{layer}.qkvz_proj",
            "matmul",
            inputs=(x,),
            operands=(OperandRef(layer, "qkvz.weight"),),
            outputs=(qkvz_out,),
        ),
        OpNode(
            f"l{layer}.ba_proj", "matmul", inputs=(x,), operands=(OperandRef(layer, "ba.weight"),), outputs=(ba_out,)
        ),
        OpNode(
            f"l{layer}.conv",
            "causal_conv",
            inputs=(qkv,),
            state_reads=(prev_conv,),
            state_writes=(conv_state,),
            outputs=(conv_out,),
        ),
        OpNode(
            f"l{layer}.recurrent",
            "recurrent",
            inputs=(conv_out, ba_out),
            state_reads=(prev_recurrent,),
            state_writes=(recurrent_state,),
            outputs=(core_out,),
        ),
        OpNode(f"l{layer}.gated_norm", "rms_norm", inputs=(core_out, z), outputs=(normed,)),
        OpNode(
            f"l{layer}.out_proj",
            "matmul",
            inputs=(normed,),
            operands=(OperandRef(layer, "out.weight"),),
            outputs=(layer_out,),
        ),
    )


def _one_step() -> ModelGraph:
    """Two layers of one decode step, each chaining onto the previous step's state."""
    x = TensorRef("x")
    # Step t writes the states; step t+1 reads them. The reads in one sublayer are the
    # previous step's writes, so they are external and produce no in-graph edge.
    layer0 = _gdn_sublayer(0, x, prev_conv=StateRef(0, "conv"), prev_recurrent=StateRef(0, "recurrent"))
    # Layer 1 reads layer 0's output tensor, not its own previous step's state (this is one
    # step, so layer 1's own states have no prior write).
    layer1 = _gdn_sublayer(
        1, TensorRef("l0.out"), prev_conv=StateRef(1, "conv"), prev_recurrent=StateRef(1, "recurrent")
    )
    return ModelGraph((*layer0, *layer1))


def test_the_recurrent_core_depends_on_conv_output_and_ba():
    graph = _one_step()
    deps = graph.data_dependencies()
    assert deps["l0.recurrent"] == ("l0.conv", "l0.ba_proj")


def test_the_gate_depends_on_the_core_and_z():
    graph = _one_step()
    deps = graph.data_dependencies()
    assert deps["l0.gated_norm"] == ("l0.recurrent", "l0.qkvz_proj")


def test_the_conv_depends_on_the_qkv_projection():
    graph = _one_step()
    assert "l0.qkvz_proj" in graph.data_dependencies()["l0.conv"]


def test_a_view_of_the_qkv_output_resolves_to_the_projection():
    # z is a view of qkvz_out, so the gate's z input depends on qkvz_proj, not on a
    # nonexistent z producer.
    graph = _one_step()
    assert "l0.qkvz_proj" in graph.data_dependencies()["l0.gated_norm"]


def test_the_output_projection_depends_on_the_gate():
    graph = _one_step()
    assert graph.data_dependencies()["l0.out_proj"] == ("l0.gated_norm",)


def test_layer_one_reads_layer_zero_output():
    graph = _one_step()
    assert "l0.out_proj" in graph.data_dependencies()["l1.qkvz_proj"]


def test_operands_carry_per_layer_identity():
    graph = _one_step()
    by_name = graph.by_name()
    assert by_name["l0.qkvz_proj"].operands == (OperandRef(0, "qkvz.weight"),)
    assert by_name["l1.qkvz_proj"].operands == (OperandRef(1, "qkvz.weight"),)


def test_the_graph_has_a_topological_order():
    graph = _one_step()
    names = [op.name for op in graph.topological_order()]
    assert names.index("l0.qkvz_proj") < names.index("l0.conv") < names.index("l0.recurrent")
    assert names.index("l0.recurrent") < names.index("l0.gated_norm") < names.index("l0.out_proj")


def test_a_state_read_depends_on_the_last_write():
    """A later op reading a state depends on the op that wrote it earlier in the graph."""
    # A chunked-prefill shape: one op writes the KV state, a later op reads it back.
    write = OpNode(
        "write_kv",
        "kv_write",
        state_writes=(StateRef(0, "kv"),),
        outputs=(TensorRef("keys"),),
    )
    read = OpNode(
        "read_kv",
        "attention",
        inputs=(TensorRef("keys"),),
        state_reads=(StateRef(0, "kv"),),
        outputs=(TensorRef("out"),),
    )
    graph = ModelGraph((write, read))
    assert graph.state_dependencies()["read_kv"] == ("write_kv",)


def test_a_state_read_without_a_prior_write_has_no_edge():
    """A single decode step reads the previous step's state, which is external."""
    op = OpNode("recurrent", "recurrent", state_reads=(StateRef(0, "recurrent"),), outputs=(TensorRef("out"),))
    graph = ModelGraph((op,))
    assert graph.state_dependencies()["recurrent"] == ()


def test_a_duplicate_op_name_is_rejected():
    op = OpNode("a", "matmul", outputs=(TensorRef("t"),))
    try:
        ModelGraph((op, op))
    except ValueError as error:
        assert "unique" in str(error)
    else:
        raise AssertionError("duplicate op names must be rejected")
