from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np
from cv_bridge import CvBridge
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


@dataclass
class SynchronizedFrame:
    camera_name: str
    seq: int
    rgb_msg: Image
    depth_msg: Image
    rgb_cv: np.ndarray
    depth_np: np.ndarray


class CameraRuntime:
    """Per-camera RGB-D synchronizer and latest-frame cache."""

    def __init__(
        self,
        node: Node,
        camera_name: str,
        sync_queue_size: int,
        sync_max_delay: float,
    ) -> None:
        self.node = node
        self.camera_name = camera_name
        self.bridge = CvBridge()
        self._lock = threading.Lock()
        self._seq = 0
        self._latest: SynchronizedFrame | None = None

        qos = qos_profile_sensor_data
        self.rgb_sub = Subscriber(
            node,
            Image,
            f"/{camera_name}/color/image_raw",
            qos_profile=qos,
        )
        self.depth_sub = Subscriber(
            node,
            Image,
            f"/{camera_name}/depth/image_raw",
            qos_profile=qos,
        )

        self.sync = ApproximateTimeSynchronizer(
            [self.rgb_sub, self.depth_sub],
            sync_queue_size,
            sync_max_delay,
        )
        self.sync.registerCallback(self._on_sync)

    def _on_sync(self, rgb_msg: Image, depth_msg: Image) -> None:
        try:
            rgb_cv = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding="bgr8")
            depth_np = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding="passthrough")
        except Exception as exc:
            self.node.get_logger().error(
                f"[{self.camera_name}] Failed to convert synchronized frame: {exc}"
            )
            return

        with self._lock:
            self._seq += 1
            self._latest = SynchronizedFrame(
                camera_name=self.camera_name,
                seq=self._seq,
                rgb_msg=rgb_msg,
                depth_msg=depth_msg,
                rgb_cv=rgb_cv,
                depth_np=depth_np,
            )

    def get_latest_frame(self) -> SynchronizedFrame | None:
        with self._lock:
            if self._latest is None:
                return None
            latest = self._latest
            return SynchronizedFrame(
                camera_name=latest.camera_name,
                seq=latest.seq,
                rgb_msg=latest.rgb_msg,
                depth_msg=latest.depth_msg,
                rgb_cv=latest.rgb_cv.copy(),
                depth_np=latest.depth_np.copy(),
            )
