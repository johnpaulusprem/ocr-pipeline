"""Region routing. All labels from config."""


class RegionRouter:
    def __init__(self, routing_config: dict):
        self._surya_labels = set(routing_config.get("surya_labels", []))
        self._lightonocr_labels = set(routing_config.get("lightonocr_labels", []))
        self._skip_labels = set(routing_config.get("skip_labels", []))
        self._default = routing_config.get("default_route", "surya")

    def route(self, label: str) -> str:
        if label in self._lightonocr_labels:
            return "lightonocr"
        if label in self._skip_labels:
            return "skip"
        if label in self._surya_labels:
            return "surya"
        return self._default
