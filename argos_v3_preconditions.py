"""Optional pre-dispatch checks on a trusted, current snapshot from the host."""

from dataclasses import dataclass

from argos_mcp_bridge import ArgosPrediction, validate_tool_arguments


@dataclass(frozen=True)
class Control:
    element_id: str
    scope: str | None = None
    enabled: bool | None = None
    editable: bool | None = None
    selected: bool | None = None
    options: tuple[str, ...] | None = None


def precondition_failure(proposal: ArgosPrediction, controls: tuple[Control, ...], *,
                         proposed_snapshot: str, current_snapshot: str,
                         required_scope: str | None = None, require_selected: bool = False) -> str | None:
    """Return a halt reason or None. The caller still owns dispatch and escalation."""
    if proposal.tool not in {'click', 'type_text', 'select_option'}:
        return None
    if validate_tool_arguments(proposal.tool, proposal.arguments):
        return 'invalid_arguments'
    if not current_snapshot or proposed_snapshot != current_snapshot:
        return 'snapshot_changed'
    matches = [item for item in controls if item.element_id == proposal.arguments['element_id']]
    if len(matches) != 1:
        return 'ambiguous_target' if matches else 'missing_target'
    control = matches[0]
    if required_scope is not None and control.scope != required_scope:
        return 'wrong_scope'
    if control.enabled is not True:
        return 'control_unavailable'
    if require_selected and control.selected is not True:
        return 'selection_unavailable'
    if proposal.tool == 'type_text' and control.editable is not True:
        return 'field_unavailable'
    if proposal.tool == 'select_option' and proposal.arguments['option'] not in (control.options or ()):
        return 'option_unavailable_in_target'
    return None
