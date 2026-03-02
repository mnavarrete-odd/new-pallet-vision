#!/usr/bin/env python3

from launch import LaunchDescription
from launch_ros.actions import Node
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    inventory_cfg = PathJoinSubstitution(
        [FindPackageShare("pallet_vision_v2"), "config", "inventory_node_config.yaml"]
    )

    inventory_node = Node(
        package="pallet_vision_v2",
        executable="inventory_node",
        name="inventory_node",
        output="screen",
        emulate_tty=True,
        parameters=[inventory_cfg],
    )

    sap_event_node = Node(
        package="pallet_vision_v2",
        executable="sap_event_node",
        name="sap_event_node",
        output="screen",
        emulate_tty=True,
    )

    return LaunchDescription([
        inventory_node,
        sap_event_node,
    ])
