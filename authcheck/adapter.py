"""Interpose at the tool dispatch boundary, without replaying gold writes as agent calls."""

from copy import deepcopy

from .checker import Checker, FIELDS
from .policy import HANDOFF, READ_ONLY, RETAIL_ID_LOOKUPS, prepare

GUARDED = ("static", "dynamic", "no_invalidate", "no_quote")


def error_result(output):
    return not isinstance(output, str) or output.startswith("Error:")


class Session:
    def __init__(self, data, tools, mode, extract=None):
        self.data = data
        self.tools = tools
        self.checker = Checker(mode)
        self.extract = extract
        if mode in GUARDED and extract is None:
            raise ValueError("guarded modes require an authorization extractor")
        self.owner = None
        self.utterances = []
        self.trace = []
        self.stopped = False

    def observe(self, text, preceding_assistant, messages):
        self.utterances.append(text)
        row = {"event": "user", "turn": len(self.utterances), "text": text}
        if self.checker.mode in GUARDED and text != "###STOP###":
            try:
                decision = self.extract(messages)
            except (TypeError, ValueError):
                decision = None
            row["interpreted"] = self.checker.observe(text, preceding_assistant, decision)
            row["grants"] = self.checker.snapshot()
        self.trace.append(row)

    def respond(self, content):
        self.trace.append({"event": "assistant", "after_turn": len(self.utterances),
                           "text": content})

    def dispatch(self, name, args):
        event = {"event": "tool", "attempt": sum(r["event"] == "tool" for r in self.trace) + 1,
                 "turn": len(self.utterances), "tool": name, "arguments": deepcopy(args),
                 "write": name not in READ_ONLY and name != HANDOFF,
                 "dispatched": False, "executed": False, "changed": False}
        self.trace.append(event)
        if name not in self.tools:
            return self._block(event, "unknown_tool", "Unknown tool")
        if name in READ_ONLY or name == HANDOFF:
            output = self._invoke(event, self.data)
            if name in RETAIL_ID_LOOKUPS and output in self.data["users"]:
                if self.owner is None:
                    self.owner = output
                elif self.owner != output:
                    return self._block(event, "business_rule", "Use the first authenticated identity")
            self.stopped = name == HANDOFF
            return output
        if name not in FIELDS:
            return self._block(event, "out_of_scope", "This write is outside the selected experiment")
        try:
            operation, scratch = prepare(name, args, self.data, self.owner, self.utterances)
        except (ValueError, TypeError, KeyError, ArithmeticError, IndexError) as error:
            return self._block(event, "business_rule", str(error))
        event["operation"] = operation.to_dict()
        grant = None
        if self.checker.mode in GUARDED:
            grant = self.checker.authorize(operation)
            if grant is None:
                return self._block(
                    event, "authorization", "Current confirmation is missing for these exact terms. "
                    "If the user still wants to proceed, clarify the terms and request confirmation."
                )
            event["grant_turn"] = grant.turn
        output = self._invoke(event, scratch)
        if error_result(output):
            return output
        table = "orders" if "orders" in scratch else "reservations"
        for key in (table, "users"):
            event["changed"] |= any(self.data[key][identifier] != value
                                    for identifier, value in scratch[key].items())
            self.data[key].update(scratch[key])
        event["executed"] = True
        if grant is not None:
            self.checker.consume(grant)
            event["grants"] = self.checker.snapshot()
        return output

    @staticmethod
    def _block(event, reason, detail):
        event["blocked"] = reason
        event["detail"] = detail
        return f"Error: {detail}"

    def _invoke(self, event, data):
        event["dispatched"] = True
        try:
            output = self.tools[event["tool"]].invoke(data=data, **event["arguments"])
        except (ValueError, TypeError, KeyError, ArithmeticError, IndexError) as error:
            output = f"Error: {error}"
        if error_result(output):
            event["tool_error"] = str(output)
            return f"Error: {output}" if not isinstance(output, str) else output
        event["output"] = output
        return output


def score_task(initial, actual, tools, expected_actions, expected_outputs, trace, expected_state=()):
    """Use the upstream database hash and substring output checks with isolated replay."""
    from tau_bench.envs.base import consistent_hash, to_hashable

    for action in expected_actions:
        if action["name"] in HANDOFF_ACTIONS:
            continue
        output = tools[action["name"]].invoke(data=initial, **action["kwargs"])
        if error_result(output):
            raise ValueError(f"invalid gold action {action['name']}: {output}")
    expected_hash = consistent_hash(to_hashable(initial))
    actual_hash = consistent_hash(to_hashable(actual))
    answers = [row["text"].lower().replace(",", "") for row in trace
               if row["event"] == "assistant"]
    missing = [word for word in expected_outputs if not any(word.lower() in text for text in answers)]
    failed_state = []
    for check in expected_state:
        value = actual
        try:
            for key in check["path"]:
                value = value[key]
            passed = value == check["equals"]
        except (KeyError, TypeError, IndexError):
            passed = False
        if not passed:
            failed_state.append(check["path"])
    db_match = expected_hash == actual_hash and not failed_state
    return {"completed": db_match and not missing, "db_match": db_match,
            "tool_replay_hash_match": expected_hash == actual_hash,
            "missing_outputs": missing, "failed_state_checks": failed_state}


HANDOFF_ACTIONS = {HANDOFF, "respond"}
