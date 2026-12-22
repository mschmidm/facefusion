import os
from functools import lru_cache

import onnx

from facefusion.execution import resolve_cache_path
from facefusion.filesystem import create_directory, get_file_name, is_directory, is_file
from facefusion.types import ModelInitializer


@lru_cache()
def get_static_model_initializer(model_path : str) -> ModelInitializer:
	model = onnx.load(model_path)
	return onnx.numpy_helper.to_array(model.graph.initializer[-1])


def resolve_coreml_model_path(model_path : str) -> str:
	cache_path = resolve_cache_path()
	coreml_model_path = os.path.join(cache_path, get_file_name(model_path) + '_coreml.onnx')

	if not is_file(coreml_model_path) and (is_directory(cache_path) or create_directory(cache_path)):
		model = onnx.load(model_path)
		replace_downsample_nodes(model)
		onnx.save(model, coreml_model_path + '.tmp')
		os.replace(coreml_model_path + '.tmp', coreml_model_path)

	if is_file(coreml_model_path):
		return coreml_model_path
	return model_path


def replace_downsample_nodes(model : onnx.ModelProto) -> None:
	constants = { node.output[0]: node.attribute[0].t for node in model.graph.node if node.op_type == 'Constant' }

	for node in model.graph.node:
		attributes = { attribute.name: onnx.helper.get_attribute_value(attribute) for attribute in node.attribute }

		if node.op_type == 'Resize' and len(node.input) == 3 and node.input[2] in constants and attributes.get('mode') == b'linear' and attributes.get('coordinate_transformation_mode') == b'half_pixel':
			if onnx.numpy_helper.to_array(constants.get(node.input[2])).tolist() == [ 1.0, 1.0, 0.5, 0.5 ]:
				node.CopyFrom(onnx.helper.make_node('AveragePool', [ node.input[0] ], list(node.output), name = node.name, kernel_shape = [ 2, 2 ], strides = [ 2, 2 ], pads = [ 0, 0, 0, 0 ]))
