"""Single Ultralytics adapter shared by production and preview."""
from ultralytics import YOLO
import numpy as np
from types import SimpleNamespace
import logging
from time import perf_counter_ns

from core.reid import ReIDEncoder
from core.types import Detection
from core.vest_classifier import VestClassifier
from core.person_detections import distinct_person_indices

log = logging.getLogger(__name__)


class PersonDetector:
    def __init__(self, cfg, detection_only=False, *, onnx_profile_prefix=None, reid_options=None, yolo_cache=None):
        # ONNX already owns a bounded thread pool; avoid a second OpenCV pool
        # for the small crop/resize operations in each worker.
        import cv2
        cv2.setNumThreads(1)
        self.cfg = cfg
        self.onnx_profile_prefix = onnx_profile_prefix
        self.yolo_cache = yolo_cache
        self.archive_profile = None
        self.frame_profile = None
        path = cfg.path(cfg.MODEL_PATH)
        if not path.is_file():
            raise ValueError("MODEL_PATH must point to a local full-person detection model")
        self.model = YOLO(str(path))
        names = self.model.names
        label = names.get(cfg.PERSON_CLASS_ID, "").lower()
        if self.model.task not in {"detect", "pose"} or label not in {"person", "pedestrian"}:
            raise ValueError("PERSON_CLASS_ID must identify person/pedestrian; helmet/head models are unsuitable")
        if not cfg.path(cfg.TRACKER_PATH).is_file():
            raise ValueError("Tracker configuration does not exist")
        self.reid = self.vest = None
        if not detection_only:
            if not cfg.REID_MODEL_PATH:
                raise ValueError("Counting requires REID_MODEL_PATH; run python -m tools.prepare_reid")
            options = {"onnx_backend": cfg.ONNX_INFERENCE_BACKEND}
            if reid_options:
                options.update(reid_options)
            self.reid = ReIDEncoder(cfg.path(cfg.REID_MODEL_PATH), cfg.DEVICE, cfg.CPU_THREADS, **options)
            if cfg.STAFF_MODE == "model":
                if not cfg.VEST_MODEL_PATH:
                    raise ValueError("STAFF_MODE=model requires VEST_MODEL_PATH")
                self.vest = VestClassifier(cfg.path(cfg.VEST_MODEL_PATH), cfg.DEVICE, cfg.CPU_THREADS,
                                           onnx_backend="cuda" if cfg.ONNX_INFERENCE_BACKEND == "cuda" else None)
        self.ages = {}
        self.features = {}
        self.child_observer = None
        self.child_observations = []
        if not detection_only and cfg.CHILD_MODE == "model":
            from core.child_filter import ChildClassifier, ChildObserver
            self.child_observer = ChildObserver(ChildClassifier(cfg.path(cfg.CHILD_MODEL_PATH)))
        self._configured_backend = None
        if cfg.DEVICE == "cpu" and path.suffix.lower() == ".onnx":
            self.model.add_callback("on_predict_start", self._configure_onnx)
        self.appearance_tracker = None
        if cfg.TRACKING_MODE == "appearance":
            from ultralytics.utils import YAML
            from core.appearance_tracker import AppearanceTracker
            args = YAML.load(str(cfg.path(cfg.TRACKER_PATH)))
            if args.get("tracker_type") != "botsort" or args.get("model") != "auto":
                raise ValueError("Appearance mode requires botsort with model=auto; OSNet features are reused")
            args["with_reid"] = self.reid is not None
            self.appearance_tracker = AppearanceTracker(SimpleNamespace(**args), cfg.TRACKER_IDENTITY_MIN_SIMILARITY,
                                                        cfg.TRACKER_DRIFT_THRESHOLD)
            self.appearance_tracker.set_detection_threshold(cfg.CONFIDENCE)

    def _configure_onnx(self, predictor):
        backend = predictor.model.backend
        if backend is self._configured_backend:
            return
        if getattr(backend, "use_io_binding", False):
            raise RuntimeError("ONNX session adapter expects host arrays")
        threads = self.cfg.DETECTOR_CPU_THREADS or self.cfg.CPU_THREADS
        if self.cfg.CPU_DETECTOR_BACKEND == 'openvino':
            from core.openvino_session import OpenVINOSession
            backend.session = OpenVINOSession(self.cfg.path(self.cfg.MODEL_PATH), threads)
            log.info('Person detector: OpenVINO FP32, %s threads; ReID and vest remain ONNX CPU', threads)
        else:
            from core.onnx_runtime import onnx_session
            inference = "tensorrt_fp16" if self.cfg.YOLO_TENSORRT_FP16 else self.cfg.ONNX_INFERENCE_BACKEND
            options = {}
            if self.yolo_cache and self.cfg.YOLO_TENSORRT_FP16:
                options["tensorrt_options"] = dict(trt_engine_cache_enable="True", trt_engine_cache_path=str(self.yolo_cache))
            backend.session = onnx_session(self.cfg.path(self.cfg.MODEL_PATH), threads,
                                           inference, profile_prefix=self.onnx_profile_prefix, **options)
        self._configured_backend = backend

    def finish_onnx_profile(self):
        from core.onnx_runtime import profiled_nodes
        return profiled_nodes(self._configured_backend.session)

    def tensorrt_audit(self):
        from core.onnx_runtime import TENSORRT_PROVIDER
        nodes = self.finish_onnx_profile()
        count = sum(node.get("provider") == TENSORRT_PROVIDER and
                    node.get("op_name", "").startswith("TRTKernel_") for node in nodes)
        if not count:
            raise RuntimeError("Archive YOLO did not execute a TensorRT subgraph")
        return dict(provider=TENSORRT_PROVIDER, verified_compute_nodes=count)

    def reset(self):
        predictor = self.model.predictor
        for tracker in getattr(predictor, "trackers", []):
            tracker.reset()
        self.ages.clear()
        self.features.clear()
        self.child_observations = []
        if self.child_observer is not None:
            self.child_observer.reset()
        if self.appearance_tracker is not None:
            self.appearance_tracker.reset()

    def finish_children(self):
        return self.child_observer.finish() if self.child_observer is not None else []

    def close(self):
        if self.child_observer is not None:
            self.child_observer.close()

    def detect(self, frame):
        detections = self._detect_people(frame)
        self.child_observations = (self.child_observer.update(frame, detections, self.cfg.CONFIDENCE)
                                   if self.child_observer is not None else [])
        return detections

    def _detect_people(self, frame):
        if self.appearance_tracker is not None:
            return self._detect_appearance(frame)
        results = self.model.track(frame, persist=True, tracker=str(self.cfg.path(self.cfg.TRACKER_PATH)),
                                   classes=[self.cfg.PERSON_CLASS_ID], conf=self.cfg.CONFIDENCE,
                                   imgsz=self.cfg.IMAGE_SIZE, device=self.cfg.DEVICE, verbose=False)
        detections = []
        boxes = results[0].boxes if results else None
        if boxes is not None and boxes.id is not None:
            keypoints = results[0].keypoints
            head_xy = keypoints.xy.cpu().numpy()[:, :5] if keypoints is not None else None
            head_conf = keypoints.conf.cpu().numpy()[:, :5] if keypoints is not None and keypoints.conf is not None else None
            for index, (tid, bbox, confidence) in enumerate(zip(boxes.id.cpu().tolist(), boxes.xyxy.cpu().tolist(),
                                              boxes.conf.cpu().tolist())):
                tid = int(tid)
                age = self.ages.get(tid, 0)
                probability = embedding = None
                if age < self.cfg.VEST_CONFIRM_FRAMES or age % self.cfg.FEATURE_INTERVAL_FRAMES == 0:
                    if self.reid is not None:
                        embedding = self.reid.encode(frame, bbox)
                        probability = self.vest.predict(frame, bbox) if self.vest is not None else None
                        if embedding is not None:
                            self.features[tid] = embedding
                self.ages[tid] = age + 1
                anchor = None
                required = self.model.task == "pose" and self.cfg.POSE_ANCHOR == "head"
                if required and head_xy is not None and head_conf is not None:
                    points, confidences = head_xy[index], head_conf[index]
                    valid = ((confidences >= self.cfg.POSE_ANCHOR_CONFIDENCE) & np.isfinite(points).all(axis=1)
                             & (points[:, 0] > 0) & (points[:, 1] > 0))
                    if valid.any():
                        anchor = tuple(np.median(points[valid], axis=0).tolist())
                detections.append(Detection(tid, tuple(bbox), confidence, self.features.get(tid), probability,
                                            anchor, required))
        active = {d.track_id for d in detections}
        self.ages = {tid: age for tid, age in self.ages.items() if tid in active}
        self.features = {tid: feature for tid, feature in self.features.items() if tid in active}
        return detections

    def _detect_appearance(self, frame):
        profile = self.archive_profile
        if profile:
            started = perf_counter_ns()
        result = self.model.predict(frame, classes=[self.cfg.PERSON_CLASS_ID], conf=self.appearance_tracker.detection_floor,
                                    imgsz=self.cfg.IMAGE_SIZE, device=self.cfg.DEVICE, verbose=False)[0]
        if profile:
            stages = {'yolo': (1, perf_counter_ns() - started)}
            for name in ('preprocess', 'inference', 'postprocess'):
                value = result.speed.get(name)
                if isinstance(value, (int, float)) and np.isfinite(value) and value >= 0:
                    profile.add('yolo_' + name, round(value * 1_000_000))
        boxes = result.boxes.cpu().numpy()
        if self.reid is None:
            all_embeddings = [None] * len(boxes)
        elif profile:
            started = perf_counter_ns()
            all_embeddings = self.reid.encode_many(frame, boxes.xyxy)
            stages['reid'] = (1, perf_counter_ns() - started)
        else:
            all_embeddings = self.reid.encode_many(frame, boxes.xyxy)
        embeddings = []
        indices = []
        for index, bbox in enumerate(boxes.xyxy):
            embedding = all_embeddings[index]
            if self.reid is None or embedding is not None:
                indices.append(index)
                embeddings.append(embedding)
        selected = boxes[np.asarray(indices, dtype=int)]
        if self.reid is not None:
            keep = distinct_person_indices(selected.data, embeddings)
            indices = [indices[i] for i in keep]
            embeddings = [embeddings[i] for i in keep]
            selected = boxes[np.asarray(indices, dtype=int)]
        features = np.asarray(embeddings, dtype=np.float32) if self.reid is not None and embeddings else None
        if profile:
            started = perf_counter_ns()
        tracks = self.appearance_tracker.update(selected, img=frame, feats=features)
        if profile:
            stages['tracker'] = (1, perf_counter_ns() - started)
            vest_calls = vest_ns = 0
        detections = []
        for row in tracks:
            tid, index = int(row[4]), int(row[-1])
            original_index = indices[index]
            bbox = tuple(boxes.xyxy[original_index].tolist())
            age = self.ages.get(tid, 0)
            probability = None
            if (self.vest is not None and float(boxes.conf[original_index]) >= self.cfg.CONFIDENCE
                    and (age < self.cfg.VEST_CONFIRM_FRAMES or age % self.cfg.FEATURE_INTERVAL_FRAMES == 0)):
                if profile:
                    started = perf_counter_ns()
                probability = self.vest.predict(frame, bbox)
                if profile:
                    vest_calls += 1
                    vest_ns += perf_counter_ns() - started
            self.ages[tid] = age + 1
            anchor, required = None, self.model.task == "pose" and self.cfg.POSE_ANCHOR == "head"
            if required and result.keypoints is not None:
                points = result.keypoints.xy[original_index, :5].cpu().numpy()
                confidences = result.keypoints.conf[original_index, :5].cpu().numpy()
                valid = ((confidences >= self.cfg.POSE_ANCHOR_CONFIDENCE) & np.isfinite(points).all(axis=1)
                         & (points[:, 0] > 0) & (points[:, 1] > 0))
                if valid.any():
                    anchor = tuple(np.median(points[valid], axis=0).tolist())
            detections.append(Detection(tid, bbox, float(boxes.conf[original_index]),
                                        embeddings[index], probability, anchor, required,
                                        self.appearance_tracker.identity_separations.get(tid, ())))
        active = {d.track_id for d in detections}
        self.ages = {tid: age for tid, age in self.ages.items() if tid in active}
        if profile:
            stages['vest'] = (vest_calls, vest_ns)
            for name, (calls, ns) in stages.items():
                profile.add(name, ns, calls)
            profile.counts['detections'] += len(boxes)
            self.frame_profile = len(boxes), stages
        return detections
