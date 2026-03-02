from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any
import csv
import json
import threading
import time

import numpy as np
import yaml


class InventoryState(str, Enum):
    IDLE = "IDLE"
    TASK_RUNNING = "TASK_RUNNING"
    WAITING_NEXT_TASK = "WAITING_NEXT_TASK"
    ORDER_CLOSED = "ORDER_CLOSED"


@dataclass
class TaskContext:
    order_id: str
    hu_id: str
    sku: str
    quantity: int
    description: str = ""


@dataclass
class KeyframePacket:
    camera_name: str
    event_type: str
    frame_index: int
    image: np.ndarray
    depth_map: np.ndarray | None
    detections: list[Any]
    area_bbox_cxcywh: np.ndarray | None
    forced: bool
    timestamp: float


def _counter_repo_root() -> Path:
    return Path(__file__).resolve().parents[2] / "cencosud-counter-vision"


def _ensure_counter_repo_on_path() -> None:
    import sys

    repo = _counter_repo_root()
    if not repo.exists():
        raise FileNotFoundError(
            f"Missing cencosud-counter-vision repository at {repo}"
        )
    path_str = str(repo)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)


_IMPORTED: dict[str, Any] | None = None


def _import_counter_runtime_modules() -> dict[str, Any]:
    global _IMPORTED
    if _IMPORTED is not None:
        return _IMPORTED

    _ensure_counter_repo_on_path()

    from config.settings import MAIN, resolve_path as resolve_photo_path
    from core.detector_yolo import YOLODetector
    from core.photo_pipeline.detection_ops import (
        area_classes_for_picking,
        filter_area_detections,
        to_detections,
    )
    from core.photographer import KeyframeWriter, Photographer, PhotographerConfig
    from core.photographer.types import (
        DetectionData,
        KeyframeSaveRequest,
        bbox_xyxy_to_cxcywh,
    )

    from core.counter.containment import ContainmentConfig
    from core.counter.costs import CostConfig
    from core.counter.counting import CountingConfig, FrameChangeCounter
    from core.counter.depth_topdown import DepthTopdownConfig
    from core.counter.embedder import create_embedder
    from core.counter.feature_extractor import FeatureExtractor
    from core.counter.filters import (
        filter_detections_by_class,
        filter_detections_by_depth_work_area,
        filter_detections_by_work_area,
    )
    from core.counter.tracker import CounterTracker, TrackerConfig
    from core.counter.types import DetectionRaw, FrameData
    from core.counter.workarea_mask import WorkAreaMaskConfig

    _IMPORTED = {
        "MAIN": MAIN,
        "resolve_photo_path": resolve_photo_path,
        "YOLODetector": YOLODetector,
        "area_classes_for_picking": area_classes_for_picking,
        "filter_area_detections": filter_area_detections,
        "to_detections": to_detections,
        "Photographer": Photographer,
        "PhotographerConfig": PhotographerConfig,
        "KeyframeWriter": KeyframeWriter,
        "DetectionData": DetectionData,
        "KeyframeSaveRequest": KeyframeSaveRequest,
        "bbox_xyxy_to_cxcywh": bbox_xyxy_to_cxcywh,
        "create_embedder": create_embedder,
        "FeatureExtractor": FeatureExtractor,
        "CounterTracker": CounterTracker,
        "TrackerConfig": TrackerConfig,
        "CostConfig": CostConfig,
        "FrameChangeCounter": FrameChangeCounter,
        "CountingConfig": CountingConfig,
        "DetectionRaw": DetectionRaw,
        "FrameData": FrameData,
        "filter_detections_by_class": filter_detections_by_class,
        "filter_detections_by_depth_work_area": filter_detections_by_depth_work_area,
        "filter_detections_by_work_area": filter_detections_by_work_area,
        "ContainmentConfig": ContainmentConfig,
        "WorkAreaMaskConfig": WorkAreaMaskConfig,
        "DepthTopdownConfig": DepthTopdownConfig,
    }
    return _IMPORTED


def validate_signal_payload(payload: Any) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(payload, dict):
        return None, "payload_must_be_object"

    event_type = str(payload.get("event_type", "")).strip().upper()
    if event_type not in {"ITEM_START", "ITEM_END", "ORDER_END"}:
        return None, "unsupported_event_type"

    order_id = str(payload.get("order_id", "")).strip()
    if not order_id:
        return None, "missing_order_id"

    out: dict[str, Any] = {
        "event_type": event_type,
        "order_id": order_id,
        "hu_id": str(payload.get("hu_id", "")).strip(),
        "sku": str(payload.get("sku", "")).strip(),
        "description": str(payload.get("description", "")).strip(),
        "quantity": int(payload.get("quantity", 0) or 0),
    }

    if event_type == "ITEM_START":
        if not out["hu_id"]:
            return None, "missing_hu_id"
        if not out["sku"]:
            return None, "missing_sku"
        if out["quantity"] <= 0:
            return None, "invalid_quantity"

    if event_type == "ITEM_END" and not out["hu_id"]:
        return None, "missing_hu_id"

    return out, None


class InventoryStateMachine:
    def __init__(self) -> None:
        self.state = InventoryState.IDLE
        self.context: TaskContext | None = None

    def handle_event(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        event = event_type.upper()
        if event == "ITEM_START":
            order_id = payload["order_id"]
            defensive_close = (
                self.context is not None
                and self.context.order_id != order_id
                and self.state in {InventoryState.TASK_RUNNING, InventoryState.WAITING_NEXT_TASK}
            )
            self.context = TaskContext(
                order_id=order_id,
                hu_id=payload.get("hu_id", ""),
                sku=payload.get("sku", ""),
                quantity=int(payload.get("quantity", 0) or 0),
                description=payload.get("description", ""),
            )
            self.state = InventoryState.TASK_RUNNING
            return {
                "ignored": False,
                "force_start": True,
                "force_end": False,
                "finalize_order": False,
                "defensive_close": defensive_close,
            }

        if event == "ITEM_END":
            if self.state != InventoryState.TASK_RUNNING:
                return {
                    "ignored": True,
                    "reason": "item_end_without_task",
                    "force_start": False,
                    "force_end": False,
                    "finalize_order": False,
                    "defensive_close": False,
                }
            self.state = InventoryState.WAITING_NEXT_TASK
            return {
                "ignored": False,
                "force_start": False,
                "force_end": True,
                "finalize_order": False,
                "defensive_close": False,
            }

        if event == "ORDER_END":
            if self.state == InventoryState.IDLE:
                return {
                    "ignored": True,
                    "reason": "order_end_without_order",
                    "force_start": False,
                    "force_end": False,
                    "finalize_order": False,
                    "defensive_close": False,
                }
            self.state = InventoryState.ORDER_CLOSED
            return {
                "ignored": False,
                "force_start": False,
                "force_end": False,
                "finalize_order": True,
                "defensive_close": False,
            }

        return {
            "ignored": True,
            "reason": "unsupported_event",
            "force_start": False,
            "force_end": False,
            "finalize_order": False,
            "defensive_close": False,
        }

    def reset_to_idle(self) -> None:
        self.context = None
        self.state = InventoryState.IDLE

    def to_dict(self) -> dict[str, Any]:
        data = {
            "state": self.state.value,
            "order_id": self.context.order_id if self.context else "",
            "hu_id": self.context.hu_id if self.context else "",
            "sku": self.context.sku if self.context else "",
            "quantity": self.context.quantity if self.context else 0,
        }
        return data


class DetectorRuntime:
    def __init__(
        self,
        detector_mode: str,
        camera_names: list[str],
        model_path: str | None = None,
        conf_threshold: float | None = None,
        picking_type: str | None = None,
    ) -> None:
        modules = _import_counter_runtime_modules()
        main = modules["MAIN"]
        resolve_photo_path = modules["resolve_photo_path"]

        self.detector_mode = detector_mode
        self.camera_names = list(camera_names)
        self._detector_lock = threading.Lock()

        self.picking_type = (picking_type or main.picking_type or "pallet").strip().lower()
        try:
            self.area_classes = modules["area_classes_for_picking"](self.picking_type)
        except Exception:
            self.area_classes = ("area_de_trabajo_pallet",)

        self.class_min_conf = {
            class_name: float(main.person_min_conf)
            for class_name in tuple(main.keyframe.person_classes)
        }

        if model_path and model_path.strip():
            model_resolved = Path(model_path).expanduser().resolve()
        else:
            model_resolved = resolve_photo_path(main.model)

        conf_value = float(conf_threshold) if conf_threshold is not None else float(main.detector_conf)
        detector_cls = modules["YOLODetector"]

        if self.detector_mode == "per_camera":
            self._detectors = {
                camera: detector_cls(str(model_resolved), conf=conf_value)
                for camera in self.camera_names
            }
            self._shared_detector = None
        else:
            self._shared_detector = detector_cls(str(model_resolved), conf=conf_value)
            self._detectors = {}

        self._to_detections = modules["to_detections"]
        self._filter_area_detections = modules["filter_area_detections"]

    def detect(self, camera_name: str, image: np.ndarray) -> list[Any]:
        if self._shared_detector is not None:
            with self._detector_lock:
                results, _ = self._shared_detector.detect(image)
        else:
            detector = self._detectors[camera_name]
            results, _ = detector.detect(image)

        detections: list[Any] = []
        if results and len(results) > 0 and len(results[0]) > 0:
            detections = self._to_detections(results[0], class_min_conf=self.class_min_conf)
        return self._filter_area_detections(detections, self.area_classes)


class PhotographerRuntime:
    def __init__(
        self,
        camera_name: str,
        outdir: Path,
        debug_save_kfs: bool,
        picking_type: str | None = None,
    ) -> None:
        modules = _import_counter_runtime_modules()
        main = modules["MAIN"]
        resolve_photo_path = modules["resolve_photo_path"]

        picking = (picking_type or main.picking_type or "pallet").strip().lower()
        try:
            area_classes = modules["area_classes_for_picking"](picking)
        except Exception:
            area_classes = ("area_de_trabajo_pallet",)

        product_kf_model = None
        if main.keyframe.product_kf_model:
            product_kf_model = resolve_photo_path(main.keyframe.product_kf_model)

        cfg = modules["PhotographerConfig"].from_keyframe_settings(
            outdir=outdir,
            keyframe=main.keyframe,
            area_classes=area_classes,
            depth_dir=None,
            product_kf_model=product_kf_model,
        )

        self.camera_name = camera_name
        self.photographer = modules["Photographer"](cfg)
        self.writer = modules["KeyframeWriter"](cfg) if debug_save_kfs else None
        self._save_request_cls = modules["KeyframeSaveRequest"]
        self._bbox_xyxy_to_cxcywh = modules["bbox_xyxy_to_cxcywh"]

    def _request_to_packet(self, request: Any, forced: bool) -> KeyframePacket:
        area_bbox_cxcywh = None
        if request.metrics.area_bbox is not None:
            area_bbox_cxcywh = np.asarray(
                self._bbox_xyxy_to_cxcywh(request.metrics.area_bbox),
                dtype=np.float32,
            )

        image = request.original_image if request.original_image is not None else request.image
        depth_map = request.original_depth

        return KeyframePacket(
            camera_name=self.camera_name,
            event_type=request.event_type,
            frame_index=int(request.frame_index),
            image=image,
            depth_map=depth_map,
            detections=list(request.detections),
            area_bbox_cxcywh=area_bbox_cxcywh,
            forced=forced,
            timestamp=time.time(),
        )

    def process_regular_frame(
        self,
        frame_index: int,
        image: np.ndarray,
        depth_map: np.ndarray,
        detections: list[Any],
    ) -> list[KeyframePacket]:
        _, _, save_requests, _ = self.photographer.update(
            frame_index=frame_index,
            image=image,
            detections=detections,
            depth_image=depth_map,
            include_signals=True,
        )
        if not save_requests:
            return []

        if self.writer is not None:
            self.writer.save_many(save_requests)

        return [self._request_to_packet(request=req, forced=False) for req in save_requests]

    def process_forced_frame(
        self,
        forced_event_type: str,
        frame_index: int,
        image: np.ndarray,
        depth_map: np.ndarray,
        detections: list[Any],
    ) -> list[KeyframePacket]:
        metrics, _, save_requests, _ = self.photographer.update(
            frame_index=frame_index,
            image=image,
            detections=detections,
            depth_image=depth_map,
            include_signals=True,
        )

        forced_request = self._save_request_cls(
            event_type=forced_event_type,
            frame_index=frame_index,
            image=image,
            metrics=metrics,
            detections=list(detections),
            filename_tag=forced_event_type.lower(),
            folder_tag=forced_event_type,
            original_image=image.copy(),
            original_depth=depth_map.copy() if depth_map is not None else None,
            kf_test_skip=True,
        )

        all_requests = list(save_requests)
        all_requests.append(forced_request)

        if self.writer is not None:
            self.writer.save_many(all_requests)

        packets: list[KeyframePacket] = []
        for req in all_requests:
            packets.append(self._request_to_packet(request=req, forced=(req is forced_request)))
        return packets


class CounterRuntime:
    def __init__(
        self,
        camera_name: str,
        counter_config_path: Path,
        debug_output_dir: Path,
        save_artifacts: bool,
        device: str = "auto",
    ) -> None:
        modules = _import_counter_runtime_modules()

        self.camera_name = camera_name
        self.save_artifacts = save_artifacts
        self._prev_depth_map: np.ndarray | None = None
        self._running_units = 0.0

        if not counter_config_path.exists():
            raise FileNotFoundError(f"Counter config file not found: {counter_config_path}")

        with open(counter_config_path, "r", encoding="utf-8") as cfg_file:
            cfg = yaml.safe_load(cfg_file)

        cfg_dir = counter_config_path.parent

        embedder_cfg = cfg.get("embedder", {})
        embedder_type = str(embedder_cfg.get("type", "hist"))
        model_dir = str((cfg_dir / embedder_cfg.get("model_dir", "../models/dino")).resolve())
        batch_size = int(embedder_cfg.get("batch_size", 32))

        create_embedder = modules["create_embedder"]
        try:
            embedder = create_embedder(
                embedder_type,
                model_dir=model_dir,
                device=device,
                batch_size=batch_size,
            )
        except Exception:
            embedder = create_embedder(
                "hist",
                model_dir=model_dir,
                device=device,
                batch_size=batch_size,
            )

        features_cfg = cfg.get("features", {})
        workarea_cfg_raw = cfg.get("workarea", {})
        intrinsics_raw = workarea_cfg_raw.get("intrinsics", {}) or {}
        depth_topdown_raw = cfg.get("depth_topdown", {})

        depth_topdown_cfg = modules["DepthTopdownConfig"](
            depth_scale=float(depth_topdown_raw.get("depth_scale", 0.001)),
            max_depth_m=float(depth_topdown_raw.get("max_depth_m", 3.0)),
            resolution_cm=float(depth_topdown_raw.get("resolution_cm", 1.0)),
            histogram_bins=int(depth_topdown_raw.get("histogram_bins", 300)),
            histogram_top_n=int(depth_topdown_raw.get("histogram_top_n", 10)),
            inset_ratio=float(depth_topdown_raw.get("inset_ratio", 0.5)),
            center_crop_ratio=float(depth_topdown_raw.get("center_crop_ratio", 0.5)),
        )

        intrinsics = {
            "fx": float(intrinsics_raw.get("fx", 1125.636)),
            "fy": float(intrinsics_raw.get("fy", 1125.133)),
            "cx": float(intrinsics_raw.get("cx", 952.45)),
            "cy": float(intrinsics_raw.get("cy", 550.62)),
        }

        self.extractor = modules["FeatureExtractor"](
            embedder=embedder,
            depth_patch_radius=int(features_cfg.get("depth_patch_radius", 2)),
            depth_scale=float(features_cfg.get("depth_scale", 0.001)),
            intrinsics=intrinsics,
            depth_topdown_cfg=depth_topdown_cfg,
        )

        self.workarea_enabled = bool(workarea_cfg_raw.get("enabled", True))
        self.workarea_cfg = modules["WorkAreaMaskConfig"](
            enabled=bool(workarea_cfg_raw.get("enabled", True)),
            max_depth_mm=float(workarea_cfg_raw.get("max_depth_mm", 2800.0)),
            bbox_mask_threshold=float(workarea_cfg_raw.get("bbox_mask_threshold", 0.4)),
            area_bbox_mask_threshold=float(workarea_cfg_raw.get("area_bbox_mask_threshold", 0.2)),
            depth_scale_to_mm=float(workarea_cfg_raw.get("depth_scale_to_mm", 1.0)),
            downsample_scale=int(workarea_cfg_raw.get("downsample_scale", 4)),
            grid_resolution_mm=float(workarea_cfg_raw.get("grid_resolution_mm", 50.0)),
            center_tolerance_px=int(workarea_cfg_raw.get("center_tolerance_px", 2)),
            fx=float(intrinsics_raw.get("fx", 1125.636)),
            fy=float(intrinsics_raw.get("fy", 1125.133)),
            cx=float(intrinsics_raw.get("cx", 952.45)),
            cy=float(intrinsics_raw.get("cy", 550.62)),
        )

        containment_raw = cfg.get("containment", {})
        self.containment_cfg = modules["ContainmentConfig"](
            enabled=bool(containment_raw.get("enabled", True)),
            ioa_threshold=float(containment_raw.get("ioa_threshold", 0.7)),
            rules={},
        )

        tracking_raw = cfg.get("tracking", {})
        tracker_cfg = modules["TrackerConfig"](
            max_misses=int(tracking_raw.get("max_misses", 3)),
            match_threshold=float(tracking_raw.get("match_threshold", 1.5)),
            reset_on_no_products=bool(tracking_raw.get("reset_on_no_products", False)),
            second_pass_greedy=bool(tracking_raw.get("second_pass_greedy", True)),
            greedy_match_threshold=float(tracking_raw.get("greedy_match_threshold", -1.0)),
        )

        cost_raw = cfg.get("cost", {})
        cost_cfg = modules["CostConfig"](
            use_bayes=bool(cost_raw.get("use_bayes", True)),
            correct_distributions_path=str((cfg_dir / cost_raw.get("correct_distributions_path", "correct_distributions.json")).resolve()),
            incorrect_distributions_path=str((cfg_dir / cost_raw.get("incorrect_distributions_path", "incorrect_distributions.json")).resolve()),
            prob_correct_prior=float(cost_raw.get("prob_correct_prior", 0.018)),
            hard_class_mismatch=bool(cost_raw.get("hard_class_mismatch", False)),
            class_mismatch_penalty=float(cost_raw.get("class_mismatch_penalty", 0.0)),
            large_cost=float(cost_raw.get("large_cost", 1e8)),
            eps=float(cost_raw.get("eps", 1e-10)),
            w_cosine=float(cost_raw.get("w_cosine", 0.55)),
            w_center=float(cost_raw.get("w_center", 0.2)),
            w_height_depth=float(cost_raw.get("w_height_depth", 0.2)),
            w_aspect=float(cost_raw.get("w_aspect", 0.05)),
            center_same_norm=float(cost_raw.get("center_same_norm", 0.08)),
            max_center_dist_norm=float(cost_raw.get("max_center_dist_norm", 0.55)),
            max_aspect_ratio_rel_diff=float(cost_raw.get("max_aspect_ratio_rel_diff", 0.25)),
            max_height_depth_rel_diff=float(cost_raw.get("max_height_depth_rel_diff", 0.35)),
            max_cosine_distance=float(cost_raw.get("max_cosine_distance", 0.35)),
            max_move_cosine_distance=float(cost_raw.get("max_move_cosine_distance", 0.25)),
        )

        counting_raw = cfg.get("counting", {})
        counting_cfg = modules["CountingConfig"](
            enabled=bool(counting_raw.get("enabled", True)),
            ignore_bootstrap_new_on_first_frame=bool(counting_raw.get("ignore_bootstrap_new_on_first_frame", True)),
            use_depth_for_units=bool(counting_raw.get("use_depth_for_units", True)),
            default_height_m=float(counting_raw.get("default_height_m", 0.2)),
            tall_height_threshold_m=float(counting_raw.get("tall_height_threshold_m", 0.14)),
            round_up_threshold_tall=float(counting_raw.get("round_up_threshold_tall", 0.5)),
            round_up_threshold_short=float(counting_raw.get("round_up_threshold_short", 0.6)),
            min_depth_delta_m=float(counting_raw.get("min_depth_delta_m", 0.01)),
            require_positive_depth_delta=bool(counting_raw.get("require_positive_depth_delta", True)),
            min_units_per_detection=int(counting_raw.get("min_units_per_detection", 1)),
            max_units_per_detection=int(counting_raw.get("max_units_per_detection", 6)),
        )

        self.tracker = modules["CounterTracker"](tracker_cfg, cost_cfg)
        self.counter = modules["FrameChangeCounter"](counting_cfg)

        self.allowed_class_names = list(cfg.get("classes", {}).get("allowed_names", []))

        self._detection_raw_cls = modules["DetectionRaw"]
        self._frame_data_cls = modules["FrameData"]
        self._bbox_xyxy_to_cxcywh = modules["bbox_xyxy_to_cxcywh"]
        self._filter_detections_by_class = modules["filter_detections_by_class"]
        self._filter_detections_by_depth_work_area = modules["filter_detections_by_depth_work_area"]
        self._filter_detections_by_work_area = modules["filter_detections_by_work_area"]

        self._csv_file = None
        self._csv_writer = None
        if self.save_artifacts:
            output_dir = debug_output_dir / camera_name / "counter"
            output_dir.mkdir(parents=True, exist_ok=True)
            csv_path = output_dir / f"counter_{int(time.time())}.csv"
            self._csv_file = open(csv_path, "w", newline="", encoding="utf-8")
            self._csv_writer = csv.writer(self._csv_file)
            self._csv_writer.writerow(
                [
                    "camera",
                    "frame_index",
                    "event_type",
                    "forced",
                    "num_filtered",
                    "net_units",
                    "running_units",
                    "change_state",
                ]
            )

    def reset(self) -> None:
        self.tracker.reset()
        self.counter.reset()
        self._prev_depth_map = None
        self._running_units = 0.0

    def close(self) -> None:
        if self._csv_file is not None:
            self._csv_file.close()
            self._csv_file = None
            self._csv_writer = None

    def get_running_units(self) -> float:
        return float(self._running_units)

    def process_packet(self, packet: KeyframePacket) -> dict[str, Any]:
        raw_dets = []
        for det in packet.detections:
            cxcywh = np.asarray(self._bbox_xyxy_to_cxcywh(det.bbox), dtype=np.float32)
            raw_dets.append(
                self._detection_raw_cls(
                    class_id=int(det.class_id),
                    class_name=str(det.class_name),
                    bbox_cxcywh=cxcywh,
                    confidence=float(det.confidence),
                )
            )

        frame_data = self._frame_data_cls(
            frame_index=int(packet.frame_index),
            image_name=f"{packet.event_type}_{packet.frame_index:06d}.jpg",
            image=packet.image,
            depth_map=packet.depth_map,
            area_bbox_cxcywh=packet.area_bbox_cxcywh,
            detections=raw_dets,
        )

        filtered = self._filter_detections_by_class(raw_dets, self.allowed_class_names)
        filtered = self._filter_detections_by_work_area(filtered, packet.area_bbox_cxcywh)

        if self.workarea_enabled and len(filtered) > 0:
            filtered, _ = self._filter_detections_by_depth_work_area(
                filtered,
                packet.area_bbox_cxcywh,
                packet.depth_map,
                workarea_cfg=self.workarea_cfg,
                containment_cfg=self.containment_cfg,
            )

        prepared = self.extractor.prepare(
            frame_data,
            filtered,
            prev_depth_map=self._prev_depth_map,
        )

        h, w = packet.image.shape[:2]
        result = self.tracker.step(
            frame_index=int(packet.frame_index),
            detections=prepared,
            image_shape=(h, w),
        )
        result = self.counter.apply(result, prepared)

        self._prev_depth_map = packet.depth_map
        self._running_units = float(result.running_units)

        payload = {
            "camera": packet.camera_name,
            "frame_index": int(packet.frame_index),
            "event_type": packet.event_type,
            "forced": bool(packet.forced),
            "running_units": float(result.running_units),
            "net_units": float(result.net_units),
            "added_units": float(result.added_units),
            "removed_units": float(result.removed_units),
            "change_state": str(result.change_state),
            "change_detail": str(result.change_detail),
            "active_tracks": int(result.num_active_tracks),
            "num_filtered": len(filtered),
            "ts": time.time(),
        }

        if self._csv_writer is not None:
            self._csv_writer.writerow(
                [
                    packet.camera_name,
                    int(packet.frame_index),
                    packet.event_type,
                    int(packet.forced),
                    len(filtered),
                    float(result.net_units),
                    float(result.running_units),
                    str(result.change_state),
                ]
            )
            self._csv_file.flush()

        return payload


def dumps_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=True)
