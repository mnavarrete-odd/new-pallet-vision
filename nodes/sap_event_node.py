#!/usr/bin/env python3
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
import yaml

from pallet_vision_v2.msg import PickerEvent

from lib.event_bus import EventBus
from lib.pipeline_runtime import validate_signal_payload


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class SapEventNode(Node):
    def __init__(self) -> None:
        super().__init__("sap_event_node")

        self.event_pub = self.create_publisher(PickerEvent, "/picker/events", 10)
        self.event_bus = EventBus(maxsize=2048)

        cfg = self._load_config()
        default_host = str(cfg.get("server", {}).get("host", "127.0.0.1"))
        default_port = int(cfg.get("server", {}).get("port", 8080))
        self.api_endpoint = str(cfg.get("api", {}).get("endpoint", "/api/signal"))

        self.declare_parameter("host", default_host)
        self.declare_parameter("port", default_port)
        self.declare_parameter("endpoint", self.api_endpoint)

        host = self.get_parameter("host").get_parameter_value().string_value
        port = self.get_parameter("port").get_parameter_value().integer_value
        self.api_endpoint = self.get_parameter("endpoint").get_parameter_value().string_value

        self._publish_timer = self.create_timer(0.02, self._flush_event_bus)

        self._server = HTTPServer((host, port), self._build_handler())
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

        self.get_logger().info(
            f"SAP API listening on http://{host}:{port}{self.api_endpoint}"
        )

    def _load_config(self) -> dict:
        try:
            pkg_share = get_package_share_directory("pallet_vision_v2")
            cfg_path = Path(pkg_share) / "config" / "sap_event_config.yaml"
        except Exception:
            cfg_path = PROJECT_ROOT / "config" / "sap_event_config.yaml"

        if not cfg_path.exists():
            return {
                "server": {"host": "127.0.0.1", "port": 8080},
                "api": {"endpoint": "/api/signal"},
            }

        with open(cfg_path, "r", encoding="utf-8") as cfg_file:
            return yaml.safe_load(cfg_file) or {}

    def _build_handler(self):
        node = self

        class Handler(BaseHTTPRequestHandler):
            def _send(self, status: int, payload: dict) -> None:
                raw = json.dumps(payload, ensure_ascii=True).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self) -> None:  # noqa: N802
                if self.path != node.api_endpoint:
                    self._send(404, {"ok": False, "error": "not_found"})
                    return

                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(length) if length > 0 else b"{}"
                    payload = json.loads(raw.decode("utf-8"))
                except Exception as exc:
                    self._send(
                        400,
                        {"ok": False, "error": "invalid_json", "detail": str(exc)},
                    )
                    return

                cleaned, err = validate_signal_payload(payload)
                if err is not None:
                    self._send(
                        400,
                        {
                            "ok": False,
                            "error": "validation_error",
                            "detail": err,
                        },
                    )
                    return

                if not node.event_bus.push(cleaned):
                    self._send(
                        503,
                        {
                            "ok": False,
                            "error": "event_queue_full",
                            "detail": "try_again",
                        },
                    )
                    return

                self._send(200, {"ok": True})

            def log_message(self, fmt, *args):  # noqa: A003
                _ = fmt
                _ = args
                return

        return Handler

    def _flush_event_bus(self) -> None:
        for event in self.event_bus.drain():
            msg = PickerEvent()
            msg.event_type = str(event.get("event_type", ""))
            msg.order_id = str(event.get("order_id", ""))
            msg.hu_id = str(event.get("hu_id", ""))
            msg.sku = str(event.get("sku", ""))
            msg.description = str(event.get("description", ""))
            msg.quantity = int(event.get("quantity", 0) or 0)
            msg.timestamp = self.get_clock().now().to_msg()
            self.event_pub.publish(msg)

    def destroy_node(self) -> bool:
        try:
            self._server.shutdown()
            self._server.server_close()
        except Exception:
            pass
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = SapEventNode()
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
