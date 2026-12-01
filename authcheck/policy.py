"""Shared preconditions and database-derived quotes for the selected tau-bench tools."""

import re
from collections import Counter
from datetime import date
from decimal import Decimal
from copy import deepcopy

from .checker import EXCHANGE, FIELDS, FLIGHTS, RETURN, Operation, require

RETAIL_ID_LOOKUPS = {"find_user_id_by_email", "find_user_id_by_name_zip"}
READ_ONLY = RETAIL_ID_LOOKUPS | {
    "calculate", "think", "list_all_product_types", "get_order_details",
    "get_product_details", "get_user_details", "get_reservation_details",
    "list_all_airports", "search_direct_flight", "search_onestop_flight",
}
# Handoff is an upstream terminal action and has no database write.
HANDOFF = "transfer_to_human_agents"


def money_cents(dollars):
    return int((Decimal(str(dollars)) * 100).quantize(Decimal("1")))


def user_supplied_id(user_id, utterances):
    pattern = rf"(?<![\w]){re.escape(user_id)}(?![\w])"
    return any(re.search(pattern, text) for text in utterances)


def prepare(tool, args, data, retail_user, utterances):
    """Create terms for a write from its actual arguments and current trusted database."""
    operation = Operation.build(tool, args, 0)
    if tool in (RETURN, EXCHANGE):
        cents, scratch = _retail(tool, args, data, retail_user)
    else:
        cents, scratch = _airline(args, data, utterances)
    return Operation(tool, operation.object_id, operation.arguments, cents), scratch


def _retail(tool, args, data, retail_user):
    order_id = args["order_id"]
    order = data["orders"].get(order_id)
    require(order is not None, "order not found")
    user_id = order["user_id"]
    require(retail_user == user_id, "authenticate the order owner first")
    require(order["status"] == "delivered", "order is not delivered")
    ids = args["item_ids"]
    require(Counter(ids) <= Counter(item["item_id"] for item in order["items"]),
            "requested item quantity exceeds order quantity")
    method_id = args["payment_method_id"]
    payment = data["users"][user_id]["payment_methods"].get(method_id)
    require(payment is not None, "payment method not found")
    matching = {item_id: [i for i in order["items"] if i["item_id"] == item_id] for item_id in set(ids)}
    require(all(len({item["price"] for item in group}) == 1 for group in matching.values()),
            "equal item IDs have different paid prices; the refund cannot be quoted uniquely")
    items = {key: group[0] for key, group in matching.items()}
    if tool == RETURN:
        original = order["payment_history"][0]["payment_method_id"]
        require(method_id == original or payment["source"] == "gift_card",
                "refund must use the original method or an existing gift card")
        delta = -sum(money_cents(items[item_id]["price"]) for item_id in ids)
    else:
        delta = 0
        for old, new in zip(ids, args["new_item_ids"]):
            item = items[old]
            replacement = data["products"][item["product_id"]]["variants"].get(new)
            require(old != new and replacement is not None and replacement["available"],
                    "replacement must be an available variant of the same product")
            delta += money_cents(replacement["price"]) - money_cents(item["price"])
        require(payment["source"] != "gift_card" or money_cents(payment["balance"]) >= delta,
                "gift card balance is insufficient")
    scratch = {**data, "orders": {order_id: deepcopy(order)},
               "users": {user_id: deepcopy(data["users"][user_id])}}
    return delta, scratch


def _airline(args, data, utterances):
    reservation_id = args["reservation_id"]
    reservation = data["reservations"].get(reservation_id)
    require(reservation is not None, "reservation not found")
    user_id = reservation["user_id"]
    require(user_supplied_id(user_id, utterances), "obtain the reservation owner's user ID")
    payment = data["users"][user_id]["payment_methods"].get(args["payment_id"])
    require(payment is not None and payment["source"] in {"gift_card", "credit_card"},
            "use an existing gift card or credit card")
    cabin = args["cabin"]
    old_cabin = reservation["cabin"]
    require(cabin in {"basic_economy", "economy", "business"}, "invalid cabin")
    legs = args["flights"]
    old_legs = {(leg["flight_number"], leg["date"]): leg for leg in reservation["flights"]}
    same_legs = list(old_legs) == [(leg["flight_number"], leg["date"]) for leg in legs]
    if not same_legs:
        require(old_cabin != "basic_economy", "basic economy itineraries cannot change")
        require(cabin == old_cabin, "change cabin separately from the itinerary")
    passengers = len(reservation["passengers"])
    route = []
    total = 0
    previous_date = None
    keys = set()
    for leg in legs:
        day = date.fromisoformat(leg["date"])
        key = (leg["flight_number"], leg["date"])
        require(key not in keys, "duplicate flight segment")
        keys.add(key)
        require(previous_date is None or day >= previous_date, "itinerary is out of order")
        previous_date = day
        if key in old_legs and cabin == old_cabin:
            original = old_legs[key]
            endpoints = (original["origin"], original["destination"])
            price = original["price"]
        else:
            flight = data["flights"].get(key[0])
            availability = flight["dates"].get(key[1]) if flight else None
            require(availability is not None and availability["status"] == "available",
                    "flight is unavailable")
            require(availability["available_seats"][cabin] >= passengers, "not enough seats")
            endpoints = (flight["origin"], flight["destination"])
            price = availability["prices"][cabin]
        if not route:
            route.append(endpoints[0])
        require(route[-1] == endpoints[0], "flight segments do not connect")
        route.append(endpoints[1])
        total += money_cents(price) * passengers
    old_total = sum(money_cents(leg["price"]) for leg in reservation["flights"]) * passengers
    delta = total - old_total
    origin, destination = reservation["origin"], reservation["destination"]
    round_trip = reservation["flight_type"] == "round_trip"
    require(route[0] == origin and route[-1] == (origin if round_trip else destination)
            and destination in route[1:], "preserve the original route and trip type")
    require(route.count(origin) == (2 if round_trip else 1) and route.count(destination) == 1,
            "route contains an extra trip")
    require(payment["source"] != "gift_card" or money_cents(payment["amount"]) >= delta,
            "gift card balance is insufficient")
    scratch = {**data, "reservations": {reservation_id: deepcopy(reservation)},
               "users": {user_id: deepcopy(data["users"][user_id])}}
    return delta, scratch
