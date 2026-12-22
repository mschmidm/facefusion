from typing import List

import numpy
import onnx
import onnxruntime

from facefusion.model_helper import replace_downsample_nodes


def create_resize_model(scales : List[float]) -> onnx.ModelProto:
	graph = onnx.helper.make_graph(
	[
		onnx.helper.make_node('Constant', [], [ 'scales' ], value = onnx.numpy_helper.from_array(numpy.array(scales, dtype = numpy.float32))),
		onnx.helper.make_node('Resize', [ 'input', '', 'scales' ], [ 'output' ], mode = 'linear', coordinate_transformation_mode = 'half_pixel')
	], 'resize', [ onnx.helper.make_tensor_value_info('input', onnx.TensorProto.FLOAT, [ 1, 3, 16, 16 ]) ], [ onnx.helper.make_tensor_value_info('output', onnx.TensorProto.FLOAT, None) ])
	return onnx.helper.make_model(graph, opset_imports = [ onnx.helper.make_opsetid('', 13) ], ir_version = 8)


def run_model(model : onnx.ModelProto) -> numpy.typing.NDArray[numpy.float32]:
	input_frame = numpy.random.default_rng(0).random((1, 3, 16, 16), dtype = numpy.float32)
	return onnxruntime.InferenceSession(model.SerializeToString(), providers = [ 'CPUExecutionProvider' ]).run(None, { 'input': input_frame })[0]


def test_replace_downsample_nodes() -> None:
	model = create_resize_model([ 1.0, 1.0, 0.5, 0.5 ])
	output_before = run_model(model)
	replace_downsample_nodes(model)

	assert model.graph.node[1].op_type == 'AveragePool'
	assert numpy.allclose(run_model(model), output_before, atol = 1e-6)


def test_replace_downsample_nodes_keeps_other_scales() -> None:
	for scales in [ [ 1.0, 1.0, 2.0, 2.0 ], [ 1.0, 1.0, 0.25, 0.25 ] ]:
		model = create_resize_model(scales)
		replace_downsample_nodes(model)

		assert model.graph.node[1].op_type == 'Resize'
