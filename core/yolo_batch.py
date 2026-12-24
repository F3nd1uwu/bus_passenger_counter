"""Shape and input checks for the archive YOLO TensorRT session."""
from numbers import Integral


def archive_yolo_batch(value):
    if str(value) not in ('1', '4'):
        raise ValueError('ARCHIVE_YOLO_BATCH must be 1 or 4')
    return int(value)


def validate_archive_batch(size, profile, backend, inference, decoder, stride, yolo_fp16, reid_fp16):
    if size == 4 and (profile, backend, inference, decoder, str(stride), str(yolo_fp16), str(reid_fp16)) != (
            'test2', 'onnx', 'cuda', 'nvdec', '1', '1', '1'):
        raise ValueError('ARCHIVE_YOLO_BATCH=4 requires archive test2, ONNX TensorRT FP16 for YOLO and OSNet, NVDEC and FRAME_STRIDE=1')


def model_profile(inputs, spatial, stride):
    if len(inputs) != 1 or inputs[0].type != 'tensor(float)':
        raise ValueError('YOLO batch 4 requires a single float32 image input')
    image = inputs[0]
    stride = int(stride)
    if (len(image.shape) != 4 or isinstance(image.shape[0], Integral) or image.shape[1] != 3
            or any(isinstance(dim, Integral) and dim != limit for dim, limit in zip(image.shape[2:], spatial))):
        raise ValueError(f'Unsupported YOLO input for batch 4: {image.name} {image.shape}')
    # Keep Ultralytics rectangular letterbox. The opt height matches the existing 4:3 warm frame.
    h, w = map(int, spatial)
    low = tuple(dim if isinstance(dim, Integral) else stride for dim in image.shape[2:])
    opt_h = h if isinstance(image.shape[2], Integral) else max(stride, (3 * h + 4 * stride - 1) // (4 * stride) * stride)
    profiles = {'min': (1, 3, *low), 'opt': (4, 3, opt_h, w), 'max': (4, 3, h, w)}
    return {f'trt_profile_{name}_shapes': image.name + ':' + 'x'.join(map(str, shape))
            for name, shape in profiles.items()}


class BatchSession:
    def __init__(self, session, shapes):
        self.session = session
        self.shapes = shapes
        name, low = shapes['trt_profile_min_shapes'].rsplit(':', 1)
        self.name = name
        self.low = tuple(map(int, low.split('x')))
        self.high = tuple(map(int, shapes['trt_profile_max_shapes'].rsplit(':', 1)[1].split('x')))

    def expect(self, size, before_run=None):
        self.expected = size
        self.calls = 0
        self.before_run = before_run

    def get_inputs(self):
        return self.session.get_inputs()

    def end_profiling(self):
        return self.session.end_profiling()

    def run(self, outputs, inputs):
        shape = inputs[self.name].shape
        if (self.calls or len(shape) != 4 or shape[0] != self.expected
                or not all(low <= dim <= high for low, dim, high in zip(self.low, shape, self.high))):
            raise RuntimeError(f'YOLO expected one TensorRT input for {self.expected} frames, got {shape}')
        callback, self.before_run = self.before_run, None
        if callback is not None:
            callback()
        self.calls += 1
        return self.session.run(outputs, inputs)


def verified_shapes(nodes):
    return sorted({tuple(shape) for node in nodes for tensor in node.get('input_type_shape', ())
                   for shape in tensor.values() if len(shape) == 4 and shape[1] == 3})
