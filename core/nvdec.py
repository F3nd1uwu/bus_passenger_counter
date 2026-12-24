"""FFmpeg/NVDEC capture for archive frame indices and presentation times."""
import logging

import cv2


log = logging.getLogger(__name__)
ROTATIONS = {
    90: cv2.ROTATE_90_COUNTERCLOCKWISE,
    -90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    -180: cv2.ROTATE_180,
}


class NvdecError(Exception):
    """Hardware decoding failed. The archive worker can retry without losing state."""


class NvdecCapture:
    def __init__(self, source):
        self.source = str(source)
        self.container = None
        self.cancel_read = None
        self._open()

    def _open(self):
        try:
            import av
            from av.codec.hwaccel import HWAccel
            from av.video.reformatter import VideoReformatter
        except ImportError as exc:
            raise NvdecError("NVDEC requires PyAV from the GPU worker image") from exc

        self.ffmpeg_error = av.FFmpegError
        try:
            self.container = av.open(
                self.source,
                # PyAV otherwise uses the primary context for device-owned frames.
                # ONNX Runtime can already have opened it with different flags.
                hwaccel=HWAccel(
                    "cuda", allow_software_fallback=False, is_hw_owned=True,
                    options={"primary_ctx": "0"},
                ),
            )
            video_streams = self.container.streams.video
            if not video_streams:
                raise NvdecError("Input has no video stream")
            stream = video_streams[0]
            if stream.codec_context is None or not stream.codec_context.is_hwaccel:
                raise NvdecError("FFmpeg could not enable NVDEC on the primary video stream")
            self.time_base = stream.time_base
            if not self.time_base:
                raise NvdecError("Primary video stream is missing its FFmpeg time base")
            self.start_seconds = (stream.start_time or 0) * self.time_base
            self.fps = float(stream.average_rate or stream.guessed_rate or 0)
            self.total_frames = stream.frames
            if not self.total_frames and stream.duration is not None:
                self.total_frames = round(float(stream.duration * self.time_base) * self.fps)
            self.frames = self.container.decode(stream)
            self.reformatter = VideoReformatter()
            self.frame = None
            self.pts_ms = 0.0
            self.next_index = 0
            log.info("FFmpeg NVDEC requested for codec %s", stream.codec_context.name)
        except (self.ffmpeg_error, RuntimeError, ValueError, NvdecError) as exc:
            self.release()
            if isinstance(exc, NvdecError):
                raise
            raise NvdecError("Cannot initialize FFmpeg NVDEC for this recording") from exc

    def get(self, prop):
        return {
            cv2.CAP_PROP_FPS: self.fps,
            cv2.CAP_PROP_FRAME_COUNT: self.total_frames,
            cv2.CAP_PROP_POS_MSEC: self.pts_ms,
        }[prop]

    def set(self, prop, index):
        if prop != cv2.CAP_PROP_POS_FRAMES:
            return False
        # Replay in display order to keep the exact ordinal even for VFR and
        # B-frames. Skipped frames are never downloaded to host memory.
        if index < self.next_index:
            self.release()
            self._open()
        while self.next_index < index:
            if not self.grab():
                return False
        return True

    def grab(self):
        if self.cancel_read is not None and self.cancel_read():
            raise InterruptedError('NVDEC read cancelled')
        self.frame = None
        try:
            frame = next(self.frames, None)
        except self.ffmpeg_error as exc:
            raise NvdecError(f"FFmpeg NVDEC failed at frame {self.next_index}") from exc
        if frame is None:
            return False
        if frame.format.name != "cuda":
            raise NvdecError(f"FFmpeg did not return an NVDEC frame at index {self.next_index}")
        if self.next_index == 0:
            log.info("FFmpeg NVDEC decoded the first frame on CUDA")
        time_base = frame.time_base or self.time_base
        self.pts_ms = (float(frame.pts * time_base - self.start_seconds) * 1000.0
                       if frame.pts is not None else float("nan"))
        self.next_index += 1
        self.frame = frame
        return True

    def retrieve(self):
        if self.frame is None:
            return False, None
        try:
            image = self.reformatter.reformat(self.frame, format="bgr24", threads=1).to_ndarray()
        except (self.ffmpeg_error, ValueError) as exc:
            raise NvdecError(f"Cannot download NVDEC frame {self.next_index - 1}") from exc
        rotation = ROTATIONS.get(self.frame.rotation)
        return True, cv2.rotate(image, rotation) if rotation is not None else image

    def read(self):
        return self.retrieve() if self.grab() else (False, None)

    def release(self):
        self.frame = None
        self.frames = None
        if self.container is not None:
            self.container.close()
            self.container = None
