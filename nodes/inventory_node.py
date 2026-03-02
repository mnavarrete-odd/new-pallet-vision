#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from pallet_vision_v2.msg import PickerEvent

from lib.camera_runtime import CameraRuntime
from lib.event_bus import EventBus
from lib.pipeline_runtime import (
    CounterRuntime,
    DetectorRuntime,
    InventoryState,
    InventoryStateMachine,
    PhotographerRuntime,
    dumps_json,
)


def _counter_repo_root() -> Path:
    return Path(__file__).resolve().parents[2] / "cencosud-counter-vision"


def _default_counter_config_path() -> Path:
    return _counter_repo_root() / "config" / "counter_default.yaml"


class InventoryNode(Node):
    def __init__(self) -> None:
        super().__init__("inventory_node")

        self._declare_parameters()
        self._load_parameters()

        self.state_machine = InventoryStateMachine()
        self.event_bus = EventBus(maxsize=4096)

        self._last_processed_seq: dict[str, int] = {camera: -1 for camera in self.camera_names}
        self._last_count_payload: dict[str, dict] = {
            camera: {
                "camera": camera,
                "running_units": 0.0,
                "net_units": 0.0,
                "added_units": 0.0,
                "removed_units": 0.0,
                "change_state": "no_change",
                "change_detail": "none",
                "active_tracks": 0,
                "frame_index": -1,
                "ts": time.time(),
            }
            for camera in self.camera_names
        }

        self._setup_publishers()
        self._setup_runtimes()
        self._setup_subscriptions()
        self._setup_timers()

        self._publish_state_debug()
        self.get_logger().info(
            f"Inventory node started. Cameras={self.camera_names}, mode={self.detector_mode}"
        )

    def _declare_parameters(self) -> None:
        self.declare_parameter("camera_names", "primary_camera,secondary_camera")
        self.declare_parameter("detector_mode", "shared")
        self.declare_parameter("detection_fps", 10.0)
        self.declare_parameter("sync_queue_size", 100)
        self.declare_parameter("sync_max_delay", 0.3)
        self.declare_parameter("heartbeat_interval_sec", 1.0)
        self.declare_parameter("debug_save_kfs", False)
        self.declare_parameter("debug_save_counter_artifacts", False)
        self.declare_parameter("debug_output_dir", "/tmp/pallet_vision_v2")
        self.declare_parameter("counter_config_path", "")
        self.declare_parameter("detector_model_path", "")
        self.declare_parameter("detector_confidence", -1.0)
        self.declare_parameter("picking_type", "")
        self.declare_parameter("counter_device", "auto")

    def _load_parameters(self) -> None:
        camera_names_raw = self.get_parameter("camera_names").get_parameter_value().string_value
        self.camera_names = [x.strip() for x in camera_names_raw.split(",") if x.strip()]
        if not self.camera_names:
            self.camera_names = ["primary_camera", "secondary_camera"]

        self.detector_mode = self.get_parameter("detector_mode").get_parameter_value().string_value
        if self.detector_mode not in {"shared", "per_camera"}:
            self.detector_mode = "shared"

        self.detection_fps = self.get_parameter("detection_fps").get_parameter_value().double_value
        self.sync_queue_size = self.get_parameter("sync_queue_size").get_parameter_value().integer_value
        self.sync_max_delay = self.get_parameter("sync_max_delay").get_parameter_value().double_value
        self.heartbeat_interval_sec = self.get_parameter("heartbeat_interval_sec").get_parameter_value().double_value

        self.debug_save_kfs = self.get_parameter("debug_save_kfs").get_parameter_value().bool_value
        self.debug_save_counter_artifacts = (
            self.get_parameter("debug_save_counter_artifacts").get_parameter_value().bool_value
        )

        self.debug_output_dir = Path(
            self.get_parameter("debug_output_dir").get_parameter_value().string_value
        ).expanduser()
        self.debug_output_dir.mkdir(parents=True, exist_ok=True)

        counter_config_raw = self.get_parameter("counter_config_path").get_parameter_value().string_value
        if counter_config_raw.strip():
            self.counter_config_path = Path(counter_config_raw).expanduser().resolve()
        else:
            self.counter_config_path = _default_counter_config_path()

        self.detector_model_path = self.get_parameter("detector_model_path").get_parameter_value().string_value
        detector_confidence_raw = self.get_parameter("detector_confidence").get_parameter_value().double_value
        self.detector_confidence = detector_confidence_raw if detector_confidence_raw > 0.0 else None

        picking_type_raw = self.get_parameter("picking_type").get_parameter_value().string_value
        self.picking_type = picking_type_raw.strip().lower() if picking_type_raw.strip() else None

        self.counter_device = self.get_parameter("counter_device").get_parameter_value().string_value

    def _setup_publishers(self) -> None:
        self.count_primary_pub = self.create_publisher(String, "/inventory/count/primary", 10)
        self.count_secondary_pub = self.create_publisher(String, "/inventory/count/secondary", 10)
        self.count_by_camera_pub: dict[str, Any] = {}
        for camera in self.camera_names:
            topic = f"/inventory/count/{camera}"
            self.count_by_camera_pub[camera] = self.create_publisher(String, topic, 10)

        self.order_final_pub = self.create_publisher(String, "/inventory/order/final", 10)
        self.debug_keyframe_pub = self.create_publisher(String, "/inventory/debug/keyframe_event", 10)
        self.debug_count_status_pub = self.create_publisher(String, "/inventory/debug/count_status", 10)
        self.debug_heartbeat_pub = self.create_publisher(String, "/inventory/debug/count_heartbeat", 10)
        self.debug_state_pub = self.create_publisher(String, "/inventory/debug/state", 10)

    def _setup_runtimes(self) -> None:
        self.cameras = {
            camera: CameraRuntime(
                node=self,
                camera_name=camera,
                sync_queue_size=self.sync_queue_size,
                sync_max_delay=self.sync_max_delay,
            )
            for camera in self.camera_names
        }

        self.detector = DetectorRuntime(
            detector_mode=self.detector_mode,
            camera_names=self.camera_names,
            model_path=self.detector_model_path,
            conf_threshold=self.detector_confidence,
            picking_type=self.picking_type,
        )

        self.photographers = {
            camera: PhotographerRuntime(
                camera_name=camera,
                outdir=self.debug_output_dir / "keyframes" / camera,
                debug_save_kfs=self.debug_save_kfs,
                picking_type=self.picking_type,
            )
            for camera in self.camera_names
        }

        self.counters = {
            camera: CounterRuntime(
                camera_name=camera,
                counter_config_path=self.counter_config_path,
                debug_output_dir=self.debug_output_dir,
                save_artifacts=self.debug_save_counter_artifacts,
                device=self.counter_device,
            )
            for camera in self.camera_names
        }

    def _setup_subscriptions(self) -> None:
        self.event_sub = self.create_subscription(
            PickerEvent,
            "/picker/events",
            self._on_picker_event,
            10,
        )

    def _setup_timers(self) -> None:
        self.event_timer = self.create_timer(0.05, self._process_event_bus)

        process_period = 0.05
        if self.detection_fps > 0:
            process_period = max(1.0 / self.detection_fps, 0.01)
        self.process_timer = self.create_timer(process_period, self._process_camera_frames)

        self.heartbeat_timer = self.create_timer(
            max(self.heartbeat_interval_sec, 0.1),
            self._publish_count_heartbeat,
        )

    def _on_picker_event(self, msg: PickerEvent) -> None:
        payload = {
            "event_type": msg.event_type,
            "order_id": msg.order_id,
            "hu_id": msg.hu_id,
            "sku": msg.sku,
            "description": msg.description,
            "quantity": int(msg.quantity),
        }
        if not self.event_bus.push(payload):
            self.get_logger().error("Event bus full. Dropping picker event.")

    def _process_event_bus(self) -> None:
        events = self.event_bus.drain()
        if not events:
            return

        for event in events:
            event_type = str(event.get("event_type", "")).upper()
            action = self.state_machine.handle_event(event_type, event)
            if action.get("ignored", False):
                self.get_logger().warn(
                    f"Ignoring event {event_type}: {action.get('reason', 'n/a')}"
                )
                self._publish_state_debug()
                continue

            if action.get("defensive_close", False):
                self.get_logger().warn("Order switch detected. Applying defensive close.")
                self._publish_order_final(defensive_close=True)
                self._reset_order_runtime()

            if action.get("force_start", False):
                self._force_boundary_keyframes("KF-FORCED-START")

            if action.get("force_end", False):
                self._force_boundary_keyframes("KF-FORCED-END")

            if action.get("finalize_order", False):
                self._publish_order_final(defensive_close=False)
                self._reset_order_runtime()
                self.state_machine.reset_to_idle()

            self._publish_state_debug()

    def _process_camera_frames(self) -> None:
        if self.state_machine.state != InventoryState.TASK_RUNNING:
            return

        for camera_name, camera_runtime in self.cameras.items():
            frame = camera_runtime.get_latest_frame()
            if frame is None:
                continue

            if frame.seq == self._last_processed_seq[camera_name]:
                continue

            detections = self.detector.detect(camera_name, frame.rgb_cv)
            packets = self.photographers[camera_name].process_regular_frame(
                frame_index=frame.seq,
                image=frame.rgb_cv,
                depth_map=frame.depth_np,
                detections=detections,
            )

            for packet in packets:
                self._process_keyframe_packet(camera_name, packet)

            self._last_processed_seq[camera_name] = frame.seq

    def _force_boundary_keyframes(self, forced_event_type: str) -> None:
        for camera_name, camera_runtime in self.cameras.items():
            frame = camera_runtime.get_latest_frame()
            if frame is None:
                self.get_logger().warn(
                    f"[{camera_name}] No synchronized frame available for forced {forced_event_type}."
                )
                continue

            detections = self.detector.detect(camera_name, frame.rgb_cv)
            packets = self.photographers[camera_name].process_forced_frame(
                forced_event_type=forced_event_type,
                frame_index=frame.seq,
                image=frame.rgb_cv,
                depth_map=frame.depth_np,
                detections=detections,
            )

            for packet in packets:
                self._process_keyframe_packet(camera_name, packet)

            self._last_processed_seq[camera_name] = frame.seq

    def _process_keyframe_packet(self, camera_name: str, packet) -> None:
        result = self.counters[camera_name].process_packet(packet)
        self._last_count_payload[camera_name] = result

        context = self.state_machine.context
        keyframe_payload = {
            "ts": time.time(),
            "camera": camera_name,
            "frame_index": int(packet.frame_index),
            "event_type": str(packet.event_type),
            "forced": bool(packet.forced),
            "order_id": context.order_id if context else "",
            "hu_id": context.hu_id if context else "",
            "sku": context.sku if context else "",
        }
        self._publish_string(self.debug_keyframe_pub, keyframe_payload)
        self._publish_string(self.debug_count_status_pub, result)

        functional_payload = {
            "ts": time.time(),
            "camera": camera_name,
            "frame_index": int(result.get("frame_index", -1)),
            "running_units": float(result.get("running_units", 0.0)),
            "net_units": float(result.get("net_units", 0.0)),
            "change_state": str(result.get("change_state", "no_change")),
        }
        self._publish_count_topics(camera_name, functional_payload)

    def _publish_count_topics(self, camera_name: str, payload: dict) -> None:
        self._publish_string(self.count_by_camera_pub[camera_name], payload)
        lowered = camera_name.lower()
        if "primary" in lowered:
            self._publish_string(self.count_primary_pub, payload)
        elif "secondary" in lowered:
            self._publish_string(self.count_secondary_pub, payload)

    def _publish_count_heartbeat(self) -> None:
        for camera_name in self.camera_names:
            running_units = self.counters[camera_name].get_running_units()
            payload = {
                "ts": time.time(),
                "camera": camera_name,
                "running_units": float(running_units),
                "state": self.state_machine.state.value,
            }
            self._publish_string(self.debug_heartbeat_pub, payload)
            self._publish_count_topics(camera_name, payload)

    def _publish_order_final(self, defensive_close: bool) -> None:
        context = self.state_machine.context
        counts = {
            camera: float(self.counters[camera].get_running_units())
            for camera in self.camera_names
        }

        payload = {
            "ts": time.time(),
            "state": self.state_machine.state.value,
            "order_id": context.order_id if context else "",
            "defensive_close": bool(defensive_close),
            "counts": counts,
            "primary": float(counts.get("primary_camera", 0.0)),
            "secondary": float(counts.get("secondary_camera", 0.0)),
        }
        self._publish_string(self.order_final_pub, payload)

    def _reset_order_runtime(self) -> None:
        for counter in self.counters.values():
            counter.reset()

        self.photographers = {
            camera: PhotographerRuntime(
                camera_name=camera,
                outdir=self.debug_output_dir / "keyframes" / camera,
                debug_save_kfs=self.debug_save_kfs,
                picking_type=self.picking_type,
            )
            for camera in self.camera_names
        }

        for camera in self.camera_names:
            self._last_processed_seq[camera] = -1
            self._last_count_payload[camera] = {
                "camera": camera,
                "running_units": 0.0,
                "net_units": 0.0,
                "added_units": 0.0,
                "removed_units": 0.0,
                "change_state": "no_change",
                "change_detail": "none",
                "active_tracks": 0,
                "frame_index": -1,
                "ts": time.time(),
            }

    def _publish_state_debug(self) -> None:
        payload = {
            "ts": time.time(),
            **self.state_machine.to_dict(),
            "event_queue_size": self.event_bus.size(),
        }
        self._publish_string(self.debug_state_pub, payload)

    @staticmethod
    def _publish_string(pub, payload: dict) -> None:
        msg = String()
        msg.data = dumps_json(payload)
        pub.publish(msg)

    def destroy_node(self) -> bool:
        for counter in self.counters.values():
            counter.close()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = InventoryNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
