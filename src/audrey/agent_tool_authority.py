"""Canonical authority shared by native saved-Agent tools."""

from __future__ import annotations

from audrey.agent_dispatch import AgentDispatchStoppedError
from audrey.app_state.agents import AgentTaskContextError, AgentTaskError
from audrey.model_catalog import _apply_policy, _apply_profile, _model_allows, configured_models
from audrey.processing_policy import ProcessingPolicyError, current_processing_policy
from audrey.user_data_visibility import remote_personal_reads_blocked


def require_agent_processing_scope(app, task, record):
    """Only a worker scope matching the canonical task privacy may handle its text."""
    from audrey.agent_executor import agent_settings

    settings = agent_settings(app)
    policy = current_processing_policy()
    private = bool(record.get("private_required"))
    if (private != bool(task.get("private_required")) or private != (policy is not None)
            or not settings.enabled):
        raise AgentDispatchStoppedError("Agents are unavailable in this processing mode.")
    if policy is not None:
        if (app.state.cfg.raw.get("private_processing") or {}).get("enabled") is not True:
            raise AgentDispatchStoppedError("Private Agents are unavailable.")
        try:
            policy.assert_ollama_endpoint(app.state.cfg.env.ollama_host)
            policy.assert_model_allowed(settings.model)
        except ProcessingPolicyError:
            raise AgentDispatchStoppedError("Private Agent model access is unavailable.") from None
    return policy


def require_agent_tool_authority(app, principal, task, *, stages, unavailable_message):
    """Revalidate identity, fixed inputs, lease, time, stage and local model grants."""
    store = app.state.application_store
    lease = {key: task[key] for key in ("lease_token", "fence")}
    lease["task_id"] = task["id"]
    with store._lock:
        try:
            store.agents.fence_execution(**lease)
            record = store.agents._lease(**lease)
            current = store._get_principal_sync(principal.user_id)
        except AgentTaskContextError as error:
            # These server-defined source-change messages explain recovery.
            raise AgentDispatchStoppedError(str(error)) from None
        except AgentTaskError:
            raise AgentDispatchStoppedError("Agent access, inputs or execution limits changed.") from None
        if (current is None or current.status != "active" or "bots" in current.groups
                or current.storage_namespace != principal.storage_namespace
                or record["user_id"] != principal.user_id or task.get("user_id") != principal.user_id
                or task.get("current_step") not in stages
                or store.agents._internal(record)["current_step"] != task["current_step"]
                or remote_personal_reads_blocked(principal.storage_namespace)):
            raise AgentDispatchStoppedError(unavailable_message)
        policy = require_agent_processing_scope(app, task, record)
        mode = "private" if policy is not None else "local"
        model = next((item for item in configured_models(app.state.cfg) if item.id == mode), None)
        if model is None:
            raise AgentDispatchStoppedError(f"{mode.capitalize()} model access is unavailable.")
        access = next((item for item in store._list_model_access_policies_sync() if item.model_id == mode), None)
        profile = next((item for item in store._list_model_publication_profiles_sync() if item.model_id == mode), None)
        model = _apply_profile(_apply_policy(model, access), profile)
        if not model.enabled or not _model_allows(model, current):
            raise AgentDispatchStoppedError(f"{mode.capitalize()} model access is unavailable.")
        return record
