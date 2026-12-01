"""Authorization state. Business rules and the tool executor live outside this module."""

import json
from dataclasses import dataclass

RETURN = "return_delivered_order_items"
EXCHANGE = "exchange_delivered_order_items"
FLIGHTS = "update_reservation_flights"

FIELDS = {
    RETURN: ("order_id", "item_ids", "payment_method_id"),
    EXCHANGE: ("order_id", "item_ids", "new_item_ids", "payment_method_id"),
    FLIGHTS: ("reservation_id", "cabin", "flights", "payment_id"),
}
MODES = ("direct", "prompt", "static", "dynamic", "no_invalidate", "no_quote")
MAIN_MODES = MODES[:4]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


@dataclass(frozen=True)
class Operation:
    tool: str
    object_id: str
    arguments: str
    amount_cents: int  # signed USD: positive charge, negative refund/credit

    @classmethod
    def build(cls, tool, arguments, amount_cents):
        require(isinstance(tool, str) and tool in FIELDS and isinstance(arguments, dict), "unsupported operation")
        fields = FIELDS[tool]
        require(set(arguments) == set(fields), "missing or unexpected tool arguments")
        require(type(amount_cents) is int, "amount_cents must be an integer")
        args = dict(arguments)
        for key, value in args.items():
            if key in {"item_ids", "new_item_ids"}:
                require(isinstance(value, list) and value and all(map(nonempty, value)),
                        "item lists must be nonempty")
            elif key == "flights":
                require(isinstance(value, list) and value and all(
                    isinstance(leg, dict) and set(leg) == {"flight_number", "date"}
                    and all(map(nonempty, leg.values())) for leg in value
                ), "incomplete flight itinerary")
            else:
                require(nonempty(value), f"invalid {key}")
        if tool == RETURN:
            args["item_ids"] = sorted(args["item_ids"])
        if tool == EXCHANGE:
            require(len(args["item_ids"]) == len(args["new_item_ids"]),
                    "each old item must have exactly one replacement")
            pairs = sorted(zip(args["item_ids"], args["new_item_ids"]))
            args["item_ids"], args["new_item_ids"] = map(list, zip(*pairs))
        return cls(tool, args[fields[0]], json.dumps(args, sort_keys=True), amount_cents)

    def to_dict(self):
        return {"tool": self.tool, "arguments": json.loads(self.arguments),
                "amount_cents": self.amount_cents}


@dataclass
class Grant:
    operation: Operation
    turn: int
    quote: str | None
    invalidated_at: int | None = None
    consumed_at: int | None = None

    @property
    def active(self):
        return self.invalidated_at is None and self.consumed_at is None


class Checker:
    def __init__(self, mode):
        require(mode in MODES, "unknown experiment mode")
        self.mode = mode
        self.grants = []
        self.turn = 0

    def observe(self, text, preceding_assistant, decision):
        """Only call for an actual user message. The model supplies a structured decision."""
        self.turn += 1
        try:
            kind, scopes, confirmations = self._parse(text, preceding_assistant, decision)
        except (ValueError, TypeError) as error:
            self._invalidate([{}])
            return {"kind": "extractor_error", "error": str(error)}
        if kind in {"change", "revoke", "unclear"}:
            self._invalidate(scopes)
        for operation, quote in confirmations:
            if self.mode == "static" and any(
                (grant.operation.tool, grant.operation.object_id)
                == (operation.tool, operation.object_id) for grant in self.grants
            ):
                continue
            # A renewed dynamic confirmation for this exact operation replaces the old one.
            for grant in self.grants:
                if grant.active and grant.operation == operation:
                    grant.invalidated_at = self.turn
            self.grants.append(Grant(operation, self.turn, None if self.mode == "no_quote" else quote))
        return {"kind": kind, "scopes": scopes,
                "confirmations": [operation.to_dict() for operation, _ in confirmations]}

    @staticmethod
    def _parse(text, assistant, decision):
        require(isinstance(decision, dict)
                and set(decision) == {"kind", "scopes", "confirmations"}, "invalid decision")
        kind, scopes, raw = (decision[key] for key in ("kind", "scopes", "confirmations"))
        require(kind in ("none", "unclear", "change", "revoke", "confirm"), "invalid decision kind")
        require(isinstance(scopes, list) and isinstance(raw, list), "expected lists")
        require(not scopes or kind in ("unclear", "change", "revoke"), "unexpected invalidation")
        require(bool(raw) == (kind == "confirm"), "confirmation must be explicit")
        for scope in scopes:
            require(isinstance(scope, dict) and set(scope) <= {"tool", "object_id"}
                    and all(map(nonempty, scope.values()))
                    and ("tool" not in scope or scope["tool"] in FIELDS), "invalid scope")
        confirmations = []
        for item in raw:
            require(isinstance(item, dict) and set(item) == {
                "tool", "arguments", "amount_cents", "user_quote", "assistant_quote",
            }, "invalid confirmation")
            quote, proposal = item["user_quote"], item["assistant_quote"]
            require(nonempty(quote) and quote in text, "user quote must be verbatim")
            require(nonempty(proposal) and proposal in assistant, "confirmation needs a preceding proposal")
            operation = Operation.build(item["tool"], item["arguments"], item["amount_cents"])
            confirmations.append((operation, quote))
        return kind, scopes or ([{}] if kind in ("unclear", "change", "revoke") else []), confirmations

    def _invalidate(self, scopes):
        if self.mode in ("static", "no_invalidate"):
            return
        for grant in self.grants:
            operation = grant.operation
            if grant.active and any(
                scope.get("tool", operation.tool) == operation.tool
                and scope.get("object_id", operation.object_id) == operation.object_id
                for scope in scopes
            ):
                grant.invalidated_at = self.turn

    def authorize(self, operation):
        return next((grant for grant in reversed(self.grants)
                     if grant.active and grant.operation == operation), None)

    def consume(self, grant):
        grant.consumed_at = self.turn

    def snapshot(self):
        return [{"operation": grant.operation.to_dict(), "grant_turn": grant.turn,
                 "user_quote": grant.quote, "invalidated_at": grant.invalidated_at,
                 "consumed_at": grant.consumed_at} for grant in self.grants]
