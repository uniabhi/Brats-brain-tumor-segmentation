"""Load a trusted ONNX export for the shared CPU inference pipeline."""

import re

import torch

from config import EXPERIMENTS, IMAGE_SIZE, NUM_CLASSES


class OnnxModel(torch.nn.Module):
    """Expose CPU ONNX logits through the tensor interface used for inference."""

    def __init__(self, path, model_id, *, threads=1, expected_checkpoint_sha256=None):
        super().__init__()
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(path), sess_options=options, providers=['CPUExecutionProvider']
        )
        metadata = self.session.get_modelmeta().custom_metadata_map
        self.checkpoint_sha256 = metadata.get('checkpoint_sha256', '')
        if metadata.get('model_id') != model_id:
            raise ValueError('ONNX model ID does not match the selected model')
        if not re.fullmatch(r'[0-9a-fA-F]{64}', self.checkpoint_sha256):
            raise ValueError('ONNX model is missing a valid checkpoint SHA-256')
        if expected_checkpoint_sha256 is not None and self.checkpoint_sha256 != expected_checkpoint_sha256:
            raise ValueError('ONNX/checkpoint provenance mismatch')

        channels = EXPERIMENTS[model_id]['in_channels']

        def signature(nodes):
            return [(node.name, node.type, node.shape) for node in nodes]

        image_shape = [1, channels, IMAGE_SIZE, IMAGE_SIZE]
        logits_shape = [1, NUM_CLASSES, IMAGE_SIZE, IMAGE_SIZE]
        if (
            signature(self.session.get_inputs()) != [('image', 'tensor(float)', image_shape)]
            or signature(self.session.get_outputs()) != [('logits', 'tensor(float)', logits_shape)]
        ):
            raise ValueError('ONNX graph input or output does not match the FP32 slice contract')

    def run(self, array):
        return self.session.run(['logits'], {'image': array})[0]

    def forward(self, tensor):
        return torch.from_numpy(self.run(tensor.numpy()))
