"""Shared summary-window selection and order-independent whole-plan aggregates."""

from collections import Counter, defaultdict

from .fabric import EP_TRANSFERS


class SummaryCapture:
    def __init__(self, plan):
        self.engram = plan.get("engram_endpoint_transport", False)
        self.ep = plan.get("ep_source_queue_model") is not None
        self.router = plan.get("resident_router_model") is not None
        self.token = plan.get("token_selection_model") is not None
        self.spans = {}
        self.traffic = defaultdict(Counter)

    def keep(self, op):
        step, layer, name = op.get("step", -1), op.get("layer", -1), op["name"]
        return name == "token.select" or (
            step == 0
            and (
                layer == 2
                or (self.router and layer == 0 and name.startswith("router."))
                or (self.engram and name.startswith("engram."))
                or (self.ep and layer == 0 and name in EP_TRANSFERS)
                or (
                    self.token
                    and layer == 40
                    and name.startswith(
                        ("lm_head", "token.select", "output.hc_pre_norm")
                    )
                )
            )
        )

    def add(self, op, ready, end, details):
        group = op.get("request", -1), op.get("step", -1), op.get("layer", -1)
        begin, finish = self.spans.get(group, (ready, end))
        self.spans[group] = min(begin, ready), max(finish, end)
        self.traffic[op.get("card", 0)][op["kind"]] += details.get(
            "service_bytes", details.get("wire_bytes", 0)
        )

    def windows(self):
        return [
            {"request": r, "step": s, "layer": layer, "start_tick": a, "end_tick": b}
            for (r, s, layer), (a, b) in sorted(self.spans.items())
        ]

    def description(self, level):
        if level == "detail":
            return "all operation intervals"
        if level != "summary":
            return "trace disabled"
        return (
            "request/step/layer spans for all operations; resource detail retained for step 0 layer 2"
            + (", step 0 Engram," if self.engram else "")
            + (", step 0 layer 0 expert transfers," if self.ep else "")
            + (", step 0 layer 0 resident router," if self.router else "")
            + (", step 0 vocabulary selection," if self.token else "")
            + " and token completion"
        )
