from lib.pipeline_runtime import InventoryState, InventoryStateMachine


def test_state_transitions_nominal_flow():
    sm = InventoryStateMachine()
    assert sm.state == InventoryState.IDLE

    start_action = sm.handle_event(
        "ITEM_START",
        {
            "order_id": "ORDER-1",
            "hu_id": "HU-1",
            "sku": "SKU-1",
            "quantity": 1,
            "description": "desc",
        },
    )
    assert start_action["force_start"] is True
    assert sm.state == InventoryState.TASK_RUNNING

    end_action = sm.handle_event(
        "ITEM_END",
        {
            "order_id": "ORDER-1",
            "hu_id": "HU-1",
        },
    )
    assert end_action["force_end"] is True
    assert sm.state == InventoryState.WAITING_NEXT_TASK

    close_action = sm.handle_event(
        "ORDER_END",
        {
            "order_id": "ORDER-1",
        },
    )
    assert close_action["finalize_order"] is True
    assert sm.state == InventoryState.ORDER_CLOSED

    sm.reset_to_idle()
    assert sm.state == InventoryState.IDLE


def test_item_end_without_task_is_ignored():
    sm = InventoryStateMachine()
    action = sm.handle_event(
        "ITEM_END",
        {
            "order_id": "ORDER-1",
            "hu_id": "HU-1",
        },
    )
    assert action["ignored"] is True
    assert action["reason"] == "item_end_without_task"
