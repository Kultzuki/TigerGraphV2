"""Requested results and validated evidence retained between v5 composition attempts."""
from dataclasses import dataclass, field
from typing import Any

from ..evidence_refs import check_item

SLOT_SHAPES = frozenset({"scalar", "list", "comparison", "trend", "verdict"})
SLOT_ROLES = frozenset({"requested", "context"})


@dataclass(frozen=True)
class ResultSlot:
    """One typed requested-result (or context/locator) slot tracked across v5 stages."""
    id: str
    label: str
    scope: dict[str, Any] = field(default_factory=dict)
    shape: str = "scalar"
    role: str = "requested"
    required_fields: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"id": self.id, "label": self.label, "shape": self.shape, "role": self.role}
        if self.scope:
            out["scope"] = dict(self.scope)
        if self.required_fields:
            out["required_fields"] = list(self.required_fields)
        return out


def missing_item(label):
    return {"item": label, "kind": "fact", "established": False, "value": None, "support": []}


def _event_fields(ledger, shown_refs):
    """Index fields from visible, single-document events in the claim ledger."""
    if ledger.policy is not None and ledger.policy.mode != "current":
        return {}
    fields: dict[tuple[str, str, str], dict[str, str]] = {}
    for record in ledger.observations:
        summary = record.raw.get("summary") or {}
        if record.tool == "hipporag_search":
            summary = (summary.get("linked_claim_ledger") or {}).get("summary") or {}
        elif record.tool != "get_claim_ledger":
            continue
        for event in summary.get("events") or ():
            ref = event.get("ref")
            entry = ledger.registry.items.get(ref) if ref in shown_refs else None
            # Multiple documents in an event summary can describe different values.
            if entry is None or len(entry.docs) != 1:
                continue
            doc = next(iter(entry.docs))
            for key in ("venue", "date_raw", "competitors", "nations", "winning_value"):
                if event.get(key) is not None:
                    value = str(event[key]).strip().casefold()
                    fields.setdefault((event["id"], key, value), {}).setdefault(doc, ref)
    return fields


def _with_event_support(item, registry, fields):
    """Corroborate an authoritative scalar only when the linked article states the same field."""
    value = item.get("value")
    if not fields or not item.get("established") or not isinstance(value, str):
        return item
    normalized = value.strip().casefold()
    support = list(item.get("support") or ())
    added = []
    for ref in support:
        entry = registry.items.get(ref) if isinstance(ref, str) else None
        if entry is None or not isinstance(entry.element, dict):
            continue
        claim = entry.element
        if (claim.get("disposition") != "authoritative"
                or str(claim.get("value_text", "")).strip().casefold() != normalized):
            continue
        for event in claim.get("event_ids") or ():
            added.extend(fields.get((event, claim.get("topic_key", ""), normalized), {}).values())
    return {**item, "support": list(dict.fromkeys([*support, *added]))} if added else item


@dataclass
class DraftBook:
    labels: dict[str, str] = field(default_factory=dict)
    slots: dict[str, ResultSlot] = field(default_factory=dict)
    facts: dict[str, tuple[dict, list[dict]]] = field(default_factory=dict)
    unresolved: dict[str, tuple[dict, list[dict]]] = field(default_factory=dict)
    policy: Any = None
    shown_refs: set[str] = field(default_factory=set)
    last_observation: int = 0

    def identify(self, label, *, scope: dict[str, Any] | None = None, shape: str = "scalar",
                 role: str = "requested", required_fields: tuple[str, ...] | list[str] = ()):
        clean = label.strip() if isinstance(label, str) else str(label)
        norm_shape = shape if shape in SLOT_SHAPES else "scalar"
        norm_role = role if role in SLOT_ROLES else "requested"
        norm_scope = dict(scope) if isinstance(scope, dict) else {}
        norm_fields = tuple(dict.fromkeys(str(f).strip().casefold() for f in (required_fields or ()) if str(f).strip()))
        for key, existing in self.labels.items():
            if existing.casefold() == clean.casefold():
                if key not in self.slots:
                    self.slots[key] = ResultSlot(key, existing, norm_scope, norm_shape, norm_role, norm_fields)
                else:
                    prev = self.slots[key]
                    merged_fields = tuple(dict.fromkeys([*prev.required_fields, *norm_fields]))
                    merged_role = "requested" if (norm_role == "requested" or prev.role == "requested") else "context"
                    self.slots[key] = ResultSlot(key, existing, norm_scope or prev.scope,
                                                 norm_shape if prev.shape == "scalar" else prev.shape,
                                                 merged_role, merged_fields)
                return key
        for key, slot in self.slots.items():
            if slot.label.casefold() == clean.casefold():
                if norm_role == "requested" and key not in self.labels:
                    self.labels[key] = slot.label
                    self.slots[key] = ResultSlot(key, slot.label, norm_scope or slot.scope,
                                                 norm_shape if slot.shape == "scalar" else slot.shape,
                                                 "requested",
                                                 tuple(dict.fromkeys([*slot.required_fields, *norm_fields])))
                return key
        next_idx = max(len(self.labels), len(self.slots)) + 1
        key = f"r{next_idx}"
        while key in self.labels or key in self.slots:
            next_idx += 1
            key = f"r{next_idx}"
        self.slots[key] = ResultSlot(key, clean, norm_scope, norm_shape, norm_role, norm_fields)
        if norm_role == "requested":
            self.labels[key] = clean
        return key

    def requested_slots(self) -> dict[str, ResultSlot]:
        out: dict[str, ResultSlot] = {}
        for key, label in self.labels.items():
            slot = self.slots.get(key)
            if slot is None:
                out[key] = ResultSlot(key, label)
            elif slot.role == "requested":
                out[key] = slot
        return out

    def context_slots(self) -> dict[str, ResultSlot]:
        return {k: s for k, s in self.slots.items() if s.role == "context"}

    def unresolved_slots(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for key, slot in self.requested_slots().items():
            if key not in self.facts:
                entry: dict[str, Any] = {"label": slot.label, "shape": slot.shape}
                if slot.scope:
                    entry["scope"] = dict(slot.scope)
                if slot.required_fields:
                    entry["required_fields"] = list(slot.required_fields)
                out[key] = entry
        return out

    def slot_requirements(self) -> dict[str, dict[str, Any]]:
        """Per-slot shape and required entry fields for validation."""
        out: dict[str, dict[str, Any]] = {}
        for key, slot in self.requested_slots().items():
            out[key] = {
                "shape": slot.shape,
                "required_fields": list(slot.required_fields),
                "label": slot.label,
                "scope": dict(slot.scope),
            }
        return out

    def slot_summary(self) -> list[dict[str, Any]]:
        ordered = list(self.requested_slots().values()) + list(self.context_slots().values())
        return [s.to_dict() for s in ordered]

    def refresh(self, ledger):
        # Evidence refs stay stable, but visibility and resolved versions can change.
        if self.policy != ledger.policy:
            self.facts.clear()
            self.unresolved = {key: (missing_item(self.labels[key]), []) for key in self.unresolved}
            self.shown_refs.clear()
            self.last_observation = 0
            self.policy = ledger.policy
            return
        for key, (item, qualifiers) in list(self.facts.items()):
            refs = item.get("support", [])
            if (any(ref not in ledger.registry.items for ref in refs)
                    or self._superseded(refs, ledger) or not check_item(0, item, ledger.registry, ledger.question).ok):
                del self.facts[key]
                continue
            kept_qualifiers = []
            for q in qualifiers:
                q_refs = q.get("support", [])
                if (all(ref in ledger.registry.items for ref in q_refs)
                        and not self._superseded(q_refs, ledger)
                        and check_item(0, q, ledger.registry, ledger.question).ok):
                    kept_qualifiers.append(q)
            self.facts[key] = (item, kept_qualifiers)
        self.policy = ledger.policy
        for key, (item, qualifiers) in list(self.unresolved.items()):
            support = [ref for ref in item.get("support", ())
                       if isinstance(ref, str) and ref in ledger.registry.items]
            self.unresolved[key] = ({**item, "support": support}, [
                q for q in qualifiers if not self._superseded(q.get("support", ()), ledger)
                and check_item(0, q, ledger.registry, ledger.question).ok
            ])

    @staticmethod
    def _superseded(refs, ledger):
        for ref in refs:
            entry = ledger.registry.items.get(ref)
            if not entry or not isinstance(entry.element, dict):
                continue
            row = entry.element
            if not row.get("topic_key") or not row.get("event_ids"):
                continue
            # Attributed draft values can still explain a dispute. Retire a formerly
            # establishing claim when a later dossier for this exact group revises it.
            if row.get("disposition") not in ("authoritative", "provisional", "reported_only"):
                continue
            group = (row["topic_key"], row.get("population_scope"), set(row["event_ids"]))
            n = int(ref.split(".")[0][1:])
            for newer in ledger.registry.items.values():
                v = newer.element
                if (not isinstance(v, dict) or "state" not in v or int(newer.ref.split(".")[0][1:]) <= n
                        or (v.get("topic_key"), v.get("population_scope"), set(v.get("event_ids") or ())) != group):
                    continue
                if row.get("doc_id") not in (v.get("supporting_doc_ids") or []):
                    return True
        return False

    def assemble(self, items, ledger):
        """Build a full submission from the patch. Preserve qualifier indices after reordering."""
        self.refresh(ledger)
        selected = {**self.unresolved, **self.facts}
        targets = {}
        replaced_qualifiers: set[str] = set()
        used_in_patch: set[str] = set()
        for i, item in enumerate(items):
            if item.get("kind") == "context":
                continue
            key = item.get("request_id")
            if isinstance(key, str) and key in self.slots and self.slots[key].role == "context":
                # A slot registered as context (entity/article resolution) never becomes a requested output.
                continue
            if not isinstance(key, str) or key not in self.labels or key in used_in_patch:
                label = item["item"]
                key = self.identify(label)
                if key in used_in_patch:
                    next_idx = max(len(self.labels), len(self.slots)) + 1
                    key = f"r{next_idx}"
                    self.labels[key] = label
                    self.slots[key] = ResultSlot(key, label)
            used_in_patch.add(key)
            targets[i] = key
            candidate = {**item, "request_id": key, "item": self.labels[key]}
            if not set(str(ref) for ref in candidate.get("support") or ()) <= self.shown_refs:
                candidate = {**missing_item(self.labels[key]), "request_id": key}
            if key not in selected or (candidate.get("established")
                                       and check_item(i, candidate, ledger.registry, ledger.question).ok):
                prev_qualifiers = list(selected[key][1]) if key in selected else []
                selected[key] = (candidate, prev_qualifiers)
        for item in items:
            target = item.get("qualifies")
            if item.get("kind") == "context" and type(target) is int and target in targets:
                key = targets[target]
                if set(str(ref) for ref in item.get("support") or ()) <= self.shown_refs:
                    if key not in replaced_qualifiers:
                        selected[key] = (selected[key][0], [])
                        replaced_qualifiers.add(key)
                    selected[key][1].append(dict(item))
        asked, qualifiers = [], []
        # If the plan declared multiple distinct requested slots and the patch omitted an extremum/trend
        # slot (e.g., peak/trough beside a series), keep it explicit as unresolved instead of silently dropping it.
        requested = self.requested_slots()
        if len(requested) > 1 and used_in_patch:
            for key, slot in requested.items():
                if key not in selected and slot.shape in {"comparison", "trend"}:
                    selected[key] = ({**missing_item(slot.label), "request_id": key}, [])
        for key, label in self.labels.items():
            if key not in selected:
                continue
            if key in self.slots and self.slots[key].role == "context":
                continue
            item, context = selected[key]
            qualifiers.extend({**q, "qualifies": len(asked)} for q in context)
            asked.append({**item, "request_id": key})
        fields = _event_fields(ledger, self.shown_refs)
        return [_with_event_support(item, ledger.registry, fields) for item in asked + qualifiers]

    def remember(self, submission):
        self.facts = {c.item["request_id"]: (dict(c.item), [dict(q.item) for q in c.qualifiers if q.ok])
                      for c in submission["checks"]
                      if c.ok and c.item.get("established") and isinstance(c.item.get("request_id"), str)}
        self.unresolved = {c.item["request_id"]: (dict(c.item), [dict(q.item) for q in c.qualifiers if q.ok])
                           for c in submission["checks"]
                           if c.ok and not c.item.get("established") and isinstance(c.item.get("request_id"), str)}
