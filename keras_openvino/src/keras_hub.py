import inspect

import openvino as ov
import openvino.opset16 as ov_opset

from keras.src import tree
from keras_openvino.src.ops.core import convert_to_numpy
from keras_openvino.src.utils import get_device
from keras_openvino.src.utils import get_inference_precision
from keras_openvino.src.utils import get_weights_key


def _input_signature(inputs):
    # The batch dimension is traced as dynamic, so it is left out.
    signature = []
    for x in tree.flatten(inputs):
        shape = getattr(x, "shape", None)
        if shape is not None:
            shape = tuple(shape)
            if shape:
                shape = (None,) + shape[1:]
        signature.append((shape, str(getattr(x, "dtype", None))))
    return tuple(signature)


def _compile(model, inputs, fn, device):
    struct_params = model._parameterize_data(inputs)
    struct_outputs = fn(struct_params)
    parameters = [p.output.get_node() for p in tree.flatten(struct_params)]
    results = [
        ov_opset.result(r.output)
        for r in tree.flatten(struct_outputs)
        if r is not None
    ]
    ov_model = ov.Model(results=results, parameters=parameters)
    ov_model.validate_nodes_and_infer_types()
    compiled = ov.Core().compile_model(
        ov_model,
        device,
        {"INFERENCE_PRECISION_HINT": get_inference_precision(model)},
    )
    return compiled, struct_outputs


def _run(model, inputs, compiled, struct_outputs):
    raw = iter(compiled(tree.flatten(inputs)).to_tuple())
    flat_outputs = [
        None if x is None else next(raw) for x in tree.flatten(struct_outputs)
    ]
    packed = tree.pack_sequence_as(struct_outputs, flat_outputs)
    return model._unpack_singleton(packed)


def make_generate_function(model, generate_step, static_argnames=()):
    """Compile a KerasHub `generate_step` into an OpenVINO model.

    Arguments named in `static_argnames`, and arguments that are `None`, are
    baked into the graph as constants. Every other argument is traced as a
    model input. The compiled model is reused while the input shapes, the
    constants and the weights stay the same.
    """
    if model.run_eagerly:
        return generate_step
    signature = inspect.signature(generate_step)
    cache = {}

    def generate_function(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        static = {}
        dynamic = {}
        for name, value in bound.arguments.items():
            if name in static_argnames or value is None:
                if isinstance(value, list):
                    value = tuple(value)
                static[name] = value
            else:
                dynamic[name] = value
        inputs = tree.map_structure(convert_to_numpy, dynamic)

        def fn(params):
            bound.arguments.update(static)
            bound.arguments.update(params)
            return generate_step(*bound.args, **bound.kwargs)

        device = get_device()
        key = (
            device,
            tuple(inputs),
            _input_signature(inputs),
            tuple(static.items()),
            get_weights_key(model),
        )
        if cache.get("key") != key:
            cache["compiled"], cache["outputs"] = _compile(
                model, inputs, fn, device
            )
            cache["key"] = key
        return _run(model, inputs, cache["compiled"], cache["outputs"])

    return generate_function
