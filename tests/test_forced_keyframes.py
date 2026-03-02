from lib.pipeline_runtime import InventoryStateMachine


def test_item_start_requests_forced_start_keyframe():
    sm = InventoryStateMachine()
    action = sm.handle_event(
        "ITEM_START",
        {
            "order_id": "ORDER-1",
            "hu_id": "HU-1",
            "sku": "SKU-1",
            "quantity": 2,
        },
    )
    assert action["force_start"] is True
    assert action["force_end"] is False


def test_item_end_requests_forced_end_keyframe():
    sm = InventoryStateMachine()
    sm.handle_event(
        "ITEM_START",
        {
            "order_id": "ORDER-1",
            "hu_id": "HU-1",
            "sku": "SKU-1",
            "quantity": 2,
        },
    )
    action = sm.handle_event(
        "ITEM_END",
        {
            "order_id": "ORDER-1",
            "hu_id": "HU-1",
        },
    )
    assert action["force_start"] is False
    assert action["force_end"] is True
