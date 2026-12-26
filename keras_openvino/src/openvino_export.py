import openvino as ov
import openvino.opset16 as ov_opset

from keras.src import tree
from keras.src.export.export_utils import convert_spec_to_tensor
from keras_openvino.src.ops.core import OpenVINOKerasTensor
from keras_openvino.src.utils import OPENVINO_DTYPES


def flatten(structure):
    # `tree.flatten` sorts dict keys, the exported inputs keep their order.
    if isinstance(structure, dict):
        structure = list(structure.values())
    if isinstance(structure, (list, tuple)):
        return [leaf for s in structure for leaf in flatten(s)]
    return [structure]


def get_model_for_openvino_export(model, input_signature):
    def parameterize_inputs(inputs, prefix=""):
        if isinstance(inputs, (list, tuple)):
            return [
                parameterize_inputs(e, f"{prefix}{i}")
                for i, e in enumerate(inputs)
            ]
        elif isinstance(inputs, dict):
            return {k: parameterize_inputs(v, k) for k, v in inputs.items()}
        elif isinstance(inputs, OpenVINOKerasTensor):
            ov_type = OPENVINO_DTYPES[str(inputs.dtype)]
            ov_shape = list(inputs.shape)
            param = ov_opset.parameter(shape=ov_shape, dtype=ov_type)
            param.set_friendly_name(prefix)
            return OpenVINOKerasTensor(param.output(0))
        else:
            raise TypeError(f"Unknown input type: {type(inputs)}")

    sample_inputs = tree.map_structure(
        lambda x: convert_spec_to_tensor(x, replace_none_number=1),
        input_signature,
    )
    params = parameterize_inputs(sample_inputs)
    outputs = model(*params)
    parameters = [p.output.get_node() for p in flatten(params)]
    results = [ov_opset.result(r.output) for r in tree.flatten(outputs)]
    ov_model = ov.Model(results=results, parameters=parameters)
    flat_specs = flatten(input_signature)
    for ov_input, spec in zip(ov_model.inputs, flat_specs):
        # Respect the dynamic axes from the original input signature.
        dynamic_shape_dims = [-1 if dim is None else dim for dim in spec.shape]
        dynamic_shape = ov.PartialShape(dynamic_shape_dims)
        ov_input.get_node().set_partial_shape(dynamic_shape)

    return ov_model
