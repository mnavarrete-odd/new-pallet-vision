from lib.pipeline_runtime import validate_signal_payload


def test_validate_item_start_ok():
    payload, err = validate_signal_payload(
        {
            "event_type": "ITEM_START",
            "order_id": "ORDER-1",
            "hu_id": "HU-1",
            "sku": "SKU-1",
            "quantity": 2,
            "description": "test",
        }
    )
    assert err is None
    assert payload is not None
    assert payload["event_type"] == "ITEM_START"
    assert payload["quantity"] == 2


def test_validate_item_end_missing_hu_fails():
    payload, err = validate_signal_payload(
        {
            "event_type": "ITEM_END",
            "order_id": "ORDER-1",
        }
    )
    assert payload is None
    assert err == "missing_hu_id"


def test_validate_order_end_ok():
    payload, err = validate_signal_payload(
        {
            "event_type": "ORDER_END",
            "order_id": "ORDER-1",
        }
    )
    assert err is None
    assert payload is not None
    assert payload["event_type"] == "ORDER_END"
