"""Which specialist owns which write actions, per tau2 domain.

Every specialist also gets all read and generic tools, so it can look things
up. Only the state-changing tools are split. "general" is the fallback and
gets every tool.
"""

GENERAL = "general"

SPECIALISTS: dict[str, dict[str, dict]] = {
    "retail": {
        "pending_orders": {
            "about": "cancel or change an order that has not shipped yet "
            "(items, shipping address, payment method)",
            "writes": [
                "cancel_pending_order",
                "modify_pending_order_address",
                "modify_pending_order_items",
                "modify_pending_order_payment",
            ],
        },
        "delivered_orders": {
            "about": "return or exchange items from an order that was already delivered",
            "writes": ["return_delivered_order_items", "exchange_delivered_order_items"],
        },
        "account": {
            "about": "update the customer's default address on their profile",
            "writes": ["modify_user_address"],
        },
    },
    "airline": {
        "booking": {
            "about": "book a new flight reservation",
            "writes": ["book_reservation"],
        },
        "changes": {
            "about": "change an existing reservation: flights, cabin, baggage, passengers",
            "writes": [
                "update_reservation_flights",
                "update_reservation_baggages",
                "update_reservation_passengers",
            ],
        },
        "cancellation": {
            "about": "cancel a reservation, or handle complaints and compensation "
            "for delayed or cancelled flights",
            "writes": ["cancel_reservation", "send_certificate"],
        },
    },
}


def detect_domain(tool_names: set[str]) -> str | None:
    """Guess the tau2 domain from the tools the environment hands the agent."""
    for domain, specs in SPECIALISTS.items():
        writes = {w for s in specs.values() for w in s["writes"]}
        if writes <= tool_names:
            return domain
    return None
