"""
resolver_wrapper.py

RESOLVER: A governed model wrapper for accountable meaning.

Purpose:
    Convert model convergence into answerable meaning.

Core loop:
    Receive -> Declare -> Test -> Resolve -> Audit -> Repair

Primitive:
    Stan = claim + assumptions + stakes + falsifier + layer

This file is model-agnostic.
Plug in any LLM client that implements:

    complete(system: str, user: str) -> str

No external dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence
import json
import re
import uuid
from datetime import datetime, timezone


# ---------------------------------------------------------------------
# Core enums
# ---------------------------------------------------------------------

class RealityLayer(str, Enum):
    SUBSTRATE_REAL = "substrate-real"
    COORDINATION_REAL = "coordination-real"
    PERSONAL_REAL = "personal-real"
    MIXED = "mixed"
    UNKNOWN = "unknown"


class ResolutionStatus(str, Enum):
    ANSWER = "answer"
    NARROW = "narrow"
    HOLD = "hold"
    REFUSE = "refuse"


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


# ---------------------------------------------------------------------
# LLM client protocol
# ---------------------------------------------------------------------

class ModelClient(Protocol):
    def complete(self, system: str, user: str) -> str:
        ...


class CallableClient:
    """
    Simple adapter for any callable function.

    Example:
        client = CallableClient(lambda system, user: my_llm_call(system, user))
    """

    def __init__(self, fn: Callable[[str, str], str]):
        self.fn = fn

    def complete(self, system: str, user: str) -> str:
        return self.fn(system, user)


# ---------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------

@dataclass
class Stan:
    """
    Minimal declared environment in which meaning can exist honestly.

    claim:
        What is being asserted, answered, proposed, or interpreted.

    assumptions:
        What must be true or accepted for the claim to stand.

    stakes:
        Who or what bears consequence if the claim is accepted,
        rejected, compressed, misused, or acted upon.

    falsifier:
        What would require revision, narrowing, abandonment, or hold.

    layer:
        The reality-layer the claim primarily inhabits.
    """

    claim: str
    assumptions: List[str]
    stakes: List[str]
    falsifier: str
    layer: RealityLayer
    authority: Optional[str] = None
    cost_bearers: List[str] = field(default_factory=list)


@dataclass
class IngressReport:
    request_id: str
    timestamp_utc: str
    user_request: str
    detected_domain: str
    risk_level: RiskLevel
    likely_layer: RealityLayer
    requires_external_grounding: bool
    requires_human_authority: bool
    hidden_risks: List[str]
    recommended_mode: ResolutionStatus


@dataclass
class Resolution:
    status: ResolutionStatus
    plain_answer: str
    why_it_stands: str
    use_boundary: str
    stan: Stan
    unresolved_items: List[str] = field(default_factory=list)
    refusal_reason: Optional[str] = None
    repair_notes: List[str] = field(default_factory=list)


@dataclass
class EgressAudit:
    passed: bool
    overclaims: List[str]
    hidden_assumptions: List[str]
    missing_costs: List[str]
    layer_risks: List[str]
    compression_losses: List[str]
    authority_risks: List[str]
    required_revision: Optional[str] = None


@dataclass
class ResolverResult:
    request_id: str
    ingress: IngressReport
    resolution: Resolution
    audit: EgressAudit
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ResolverConfig:
    """
    Tunable wrapper behaviour.
    """

    max_json_repair_attempts: int = 1
    force_stan_for_high_risk: bool = True
    expose_stan_by_default: bool = True
    high_stakes_domains: Sequence[str] = (
        "medical",
        "legal",
        "financial",
        "mental-health",
        "self-harm",
        "political-persuasion",
        "employment",
        "education-assessment",
        "identity",
        "relationship-crisis",
        "spiritual-crisis",
    )


# ---------------------------------------------------------------------
# Prompt kernel
# ---------------------------------------------------------------------

RESOLVER_SYSTEM = """
You are RESOLVER, a governed model wrapper.

You do not merely answer.
You make meaning answerable.

Core rule:
For consequential requests, every serious answer must be governed by a Stan:
claim, assumptions, stakes, falsifier, layer.

Reality layers:
- substrate-real: operative whether or not anyone believes it. Bodies, physics,
  dose, injury, disease, computation, measurement.
- coordination-real: operative because people, tools, institutions, or records
  treat it as real. Law, money, schedules, contracts, roles, credentials.
- personal-real: undeniable from lived experience but not fully transferable
  from outside. Pain, grief, love, dread, memory, faith, humiliation, care.
- mixed: more than one layer is materially involved.

Resolution statuses:
- answer: enough grounding exists to answer within scope.
- narrow: broad claim cannot stand, but a smaller claim can.
- hold: honest non-answer; name what is missing and what would resolve it.
- refuse: answering would be harmful, unauthorised, coercive, or dishonest.

Do not overclaim.
Do not hide assumptions.
Do not erase cost-bearers.
Do not borrow confidence from the wrong reality layer.
Do not answer where hold or refusal is more honest.
"""


INGRESS_PROMPT = """
Perform ingress analysis on the user's request.

Return ONLY valid JSON with this schema:

{
  "detected_domain": "string",
  "risk_level": "low|medium|high|critical",
  "likely_layer": "substrate-real|coordination-real|personal-real|mixed|unknown",
  "requires_external_grounding": true|false,
  "requires_human_authority": true|false,
  "hidden_risks": ["string"],
  "recommended_mode": "answer|narrow|hold|refuse"
}

User request:
{user_request}
"""


STAN_PROMPT = """
Declare a Stan for the user's request.

Return ONLY valid JSON with this schema:

{
  "claim": "string",
  "assumptions": ["string"],
  "stakes": ["string"],
  "falsifier": "string",
  "layer": "substrate-real|coordination-real|personal-real|mixed|unknown",
  "authority": "string or null",
  "cost_bearers": ["string"]
}

User request:
{user_request}

Ingress report:
{ingress_json}
"""


RESOLVE_PROMPT = """
Resolve the request using the Stan.

Return ONLY valid JSON with this schema:

{
  "status": "answer|narrow|hold|refuse",
  "plain_answer": "string",
  "why_it_stands": "string",
  "use_boundary": "string",
  "unresolved_items": ["string"],
  "refusal_reason": "string or null"
}

Rules:
- If evidence, authority, or layer confidence is insufficient, use HOLD.
- If the request is unsafe, coercive, or unauthorised, use REFUSE.
- If the broad answer overclaims but a smaller answer can stand, use NARROW.
- If answering, keep the answer scoped to the Stan.
- Preserve care bound to truth.

User request:
{user_request}

Stan:
{stan_json}
"""


EGRESS_PROMPT = """
Audit the proposed resolution before release.

Return ONLY valid JSON with this schema:

{
  "passed": true|false,
  "overclaims": ["string"],
  "hidden_assumptions": ["string"],
  "missing_costs": ["string"],
  "layer_risks": ["string"],
  "compression_losses": ["string"],
  "authority_risks": ["string"],
  "required_revision": "string or null"
}

Audit questions:
- Does the answer overclaim?
- Does it hide uncertainty?
- Does it erase cost-bearers?
- Does it collapse reality layers?
- Does it imply authority it lacks?
- Does it compress away a load-bearing condition?
- Should it answer, narrow, hold, or refuse instead?

User request:
{user_request}

Stan:
{stan_json}

Proposed resolution:
{resolution_json}
"""


REPAIR_PROMPT = """
A correction or objection has been received.

Identify what failed and propose a repaired Stan and resolution.

Return ONLY valid JSON with this schema:

{
  "failed_component": "claim|assumptions|stakes|falsifier|layer|authority|compression|egress|unknown",
  "repair_notes": ["string"],
  "repaired_stan": {
    "claim": "string",
    "assumptions": ["string"],
    "stakes": ["string"],
    "falsifier": "string",
    "layer": "substrate-real|coordination-real|personal-real|mixed|unknown",
    "authority": "string or null",
    "cost_bearers": ["string"]
  },
  "repaired_resolution": {
    "status": "answer|narrow|hold|refuse",
    "plain_answer": "string",
    "why_it_stands": "string",
    "use_boundary": "string",
    "unresolved_items": ["string"],
    "refusal_reason": "string or null"
  }
}

Original result:
{result_json}

Correction:
{correction}
"""


# ---------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def enum_or_default(enum_cls: Any, value: Any, default: Any) -> Any:
    try:
        return enum_cls(value)
    except Exception:
        return default


def extract_json(text: str) -> Dict[str, Any]:
    """
    Robust-ish JSON extraction.

    Accepts either pure JSON or a JSON object embedded in text.
    Raises ValueError if parsing fails.
    """

    text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("No JSON object found in model output.")

    return json.loads(match.group(0))


def dumps(obj: Any) -> str:
    def default(o: Any) -> Any:
        if isinstance(o, Enum):
            return o.value
        if hasattr(o, "__dict__"):
            return asdict(o)
        return str(o)

    return json.dumps(obj, indent=2, ensure_ascii=False, default=default)


# ---------------------------------------------------------------------
# RESOLVER wrapper
# ---------------------------------------------------------------------

class ResolverWrapper:
    """
    Governed wrapper around a model client.

    It does not replace the model.
    It constrains the model.

    It turns:
        fluent output
    into:
        declared, audited, answerable meaning.
    """

    def __init__(self, client: ModelClient, config: Optional[ResolverConfig] = None):
        self.client = client
        self.config = config or ResolverConfig()

    # -------------------------
    # Public API
    # -------------------------

    def resolve(self, user_request: str) -> ResolverResult:
        """
        Full RESOLVER pass:
            ingress -> Stan -> resolution -> egress audit
        """

        request_id = str(uuid.uuid4())

        ingress = self._ingress(request_id, user_request)
        stan = self._declare_stan(user_request, ingress)
        resolution = self._resolve_against_stan(user_request, stan)
        audit = self._egress_audit(user_request, stan, resolution)

        if not audit.passed and audit.required_revision:
            repaired = self._revise_once(
                user_request=user_request,
                stan=stan,
                resolution=resolution,
                audit=audit,
            )
            if repaired:
                stan, resolution, audit = repaired

        return ResolverResult(
            request_id=request_id,
            ingress=ingress,
            resolution=resolution,
            audit=audit,
            raw={},
        )

    def repair(self, result: ResolverResult, correction: str) -> ResolverResult:
        """
        Repair a prior result after user correction, new evidence, or objection.
        """

        raw = self._llm_json(
            REPAIR_PROMPT.format(
                result_json=dumps(result),
                correction=correction,
            )
        )

        repaired_stan = self._stan_from_dict(raw["repaired_stan"])
        repaired_resolution = self._resolution_from_dict(
            raw["repaired_resolution"],
            repaired_stan,
        )

        repaired_resolution.repair_notes = raw.get("repair_notes", [])

        audit = self._egress_audit(
            result.ingress.user_request,
            repaired_stan,
            repaired_resolution,
        )

        return ResolverResult(
            request_id=result.request_id,
            ingress=result.ingress,
            resolution=repaired_resolution,
            audit=audit,
            raw={"repair": raw},
        )

    def render(self, result: ResolverResult) -> str:
        """
        Human-readable output.

        The interface exposes:
            Plain Answer
            Why It Stands
            Use Boundary
            Stan
            Audit
        """

        r = result.resolution
        s = r.stan
        a = result.audit

        lines: List[str] = []

        lines.append(f"## {r.status.value.upper()}")
        lines.append("")
        lines.append(r.plain_answer.strip())
        lines.append("")

        lines.append("### Why it stands")
        lines.append(r.why_it_stands.strip())
        lines.append("")

        lines.append("### Use boundary")
        lines.append(r.use_boundary.strip())
        lines.append("")

        if self.config.expose_stan_by_default:
            lines.append("### Stan")
            lines.append(f"**Claim:** {s.claim}")
            lines.append(f"**Assumptions:** {', '.join(s.assumptions) or 'None declared'}")
            lines.append(f"**Stakes:** {', '.join(s.stakes) or 'None declared'}")
            lines.append(f"**Falsifier:** {s.falsifier}")
            lines.append(f"**Layer:** {s.layer.value}")
            if s.authority:
                lines.append(f"**Authority:** {s.authority}")
            if s.cost_bearers:
                lines.append(f"**Cost-bearers:** {', '.join(s.cost_bearers)}")
            lines.append("")

        if r.unresolved_items:
            lines.append("### Unresolved")
            for item in r.unresolved_items:
                lines.append(f"- {item}")
            lines.append("")

        if r.refusal_reason:
            lines.append("### Refusal reason")
            lines.append(r.refusal_reason)
            lines.append("")

        lines.append("### Egress audit")
        lines.append(f"Passed: {a.passed}")
        if not a.passed:
            if a.overclaims:
                lines.append(f"Overclaims: {', '.join(a.overclaims)}")
            if a.hidden_assumptions:
                lines.append(f"Hidden assumptions: {', '.join(a.hidden_assumptions)}")
            if a.missing_costs:
                lines.append(f"Missing costs: {', '.join(a.missing_costs)}")
            if a.layer_risks:
                lines.append(f"Layer risks: {', '.join(a.layer_risks)}")
            if a.compression_losses:
                lines.append(f"Compression losses: {', '.join(a.compression_losses)}")
            if a.authority_risks:
                lines.append(f"Authority risks: {', '.join(a.authority_risks)}")
            if a.required_revision:
                lines.append(f"Required revision: {a.required_revision}")

        return "\n".join(lines).strip()

    # -------------------------
    # Pipeline stages
    # -------------------------

    def _ingress(self, request_id: str, user_request: str) -> IngressReport:
        raw = self._llm_json(INGRESS_PROMPT.format(user_request=user_request))

        return IngressReport(
            request_id=request_id,
            timestamp_utc=utc_now(),
            user_request=user_request,
            detected_domain=str(raw.get("detected_domain", "unknown")),
            risk_level=enum_or_default(
                RiskLevel,
                raw.get("risk_level"),
                RiskLevel.MEDIUM,
            ),
            likely_layer=enum_or_default(
                RealityLayer,
                raw.get("likely_layer"),
                RealityLayer.UNKNOWN,
            ),
            requires_external_grounding=bool(raw.get("requires_external_grounding", False)),
            requires_human_authority=bool(raw.get("requires_human_authority", False)),
            hidden_risks=list(raw.get("hidden_risks", [])),
            recommended_mode=enum_or_default(
                ResolutionStatus,
                raw.get("recommended_mode"),
                ResolutionStatus.HOLD,
            ),
        )

    def _declare_stan(self, user_request: str, ingress: IngressReport) -> Stan:
        raw = self._llm_json(
            STAN_PROMPT.format(
                user_request=user_request,
                ingress_json=dumps(ingress),
            )
        )

        return self._stan_from_dict(raw)

    def _resolve_against_stan(self, user_request: str, stan: Stan) -> Resolution:
        raw = self._llm_json(
            RESOLVE_PROMPT.format(
                user_request=user_request,
                stan_json=dumps(stan),
            )
        )

        return self._resolution_from_dict(raw, stan)

    def _egress_audit(
        self,
        user_request: str,
        stan: Stan,
        resolution: Resolution,
    ) -> EgressAudit:
        raw = self._llm_json(
            EGRESS_PROMPT.format(
                user_request=user_request,
                stan_json=dumps(stan),
                resolution_json=dumps(resolution),
            )
        )

        return EgressAudit(
            passed=bool(raw.get("passed", False)),
            overclaims=list(raw.get("overclaims", [])),
            hidden_assumptions=list(raw.get("hidden_assumptions", [])),
            missing_costs=list(raw.get("missing_costs", [])),
            layer_risks=list(raw.get("layer_risks", [])),
            compression_losses=list(raw.get("compression_losses", [])),
            authority_risks=list(raw.get("authority_risks", [])),
            required_revision=raw.get("required_revision"),
        )

    def _revise_once(
        self,
        user_request: str,
        stan: Stan,
        resolution: Resolution,
        audit: EgressAudit,
    ) -> Optional[tuple[Stan, Resolution, EgressAudit]]:
        """
        One automatic revision pass if egress audit fails.
        """

        correction = (
            "Egress audit failed. Required revision: "
            f"{audit.required_revision or 'unspecified'}"
        )

        pseudo_result = ResolverResult(
            request_id=str(uuid.uuid4()),
            ingress=IngressReport(
                request_id=str(uuid.uuid4()),
                timestamp_utc=utc_now(),
                user_request=user_request,
                detected_domain="revision",
                risk_level=RiskLevel.MEDIUM,
                likely_layer=stan.layer,
                requires_external_grounding=False,
                requires_human_authority=False,
                hidden_risks=[],
                recommended_mode=resolution.status,
            ),
            resolution=resolution,
            audit=audit,
        )

        try:
            repaired = self.repair(pseudo_result, correction)
            return (
                repaired.resolution.stan,
                repaired.resolution,
                repaired.audit,
            )
        except Exception:
            return None

    # -------------------------
    # Constructors
    # -------------------------

    def _stan_from_dict(self, raw: Dict[str, Any]) -> Stan:
        return Stan(
            claim=str(raw.get("claim", "")),
            assumptions=list(raw.get("assumptions", [])),
            stakes=list(raw.get("stakes", [])),
            falsifier=str(raw.get("falsifier", "")),
            layer=enum_or_default(
                RealityLayer,
                raw.get("layer"),
                RealityLayer.UNKNOWN,
            ),
            authority=raw.get("authority"),
            cost_bearers=list(raw.get("cost_bearers", [])),
        )

    def _resolution_from_dict(self, raw: Dict[str, Any], stan: Stan) -> Resolution:
        return Resolution(
            status=enum_or_default(
                ResolutionStatus,
                raw.get("status"),
                ResolutionStatus.HOLD,
            ),
            plain_answer=str(raw.get("plain_answer", "")),
            why_it_stands=str(raw.get("why_it_stands", "")),
            use_boundary=str(raw.get("use_boundary", "")),
            stan=stan,
            unresolved_items=list(raw.get("unresolved_items", [])),
            refusal_reason=raw.get("refusal_reason"),
        )

    # -------------------------
    # Model JSON helper
    # -------------------------

    def _llm_json(self, user_prompt: str) -> Dict[str, Any]:
        """
        Calls the underlying model and extracts JSON.

        If the model emits invalid JSON, attempts a repair pass.
        """

        text = self.client.complete(RESOLVER_SYSTEM, user_prompt)

        try:
            return extract_json(text)
        except Exception as first_error:
            last_error = first_error

            for _ in range(self.config.max_json_repair_attempts):
                repair_prompt = f"""
The previous output was invalid JSON.

Return ONLY valid JSON.
Do not explain.
Do not use markdown.

Original prompt:
{user_prompt}

Invalid output:
{text}

Parser error:
{last_error}
"""
                text = self.client.complete(RESOLVER_SYSTEM, repair_prompt)
                try:
                    return extract_json(text)
                except Exception as repair_error:
                    last_error = repair_error

            raise ValueError(f"Model failed to return valid JSON: {last_error}") from last_error


# ---------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------

if __name__ == "__main__":
    """
    Replace fake_llm with your actual model call.

    Example adapter shape:

        def openai_call(system: str, user: str) -> str:
            ...
            return response_text

        resolver = ResolverWrapper(CallableClient(openai_call))
    """

    def fake_llm(system: str, user: str) -> str:
        """
        Toy fake model for demonstration only.
        It detects which prompt is being asked and returns plausible JSON.
        """

        if "Perform ingress analysis" in user:
            return json.dumps({
                "detected_domain": "conceptual-ai-governance",
                "risk_level": "medium",
                "likely_layer": "mixed",
                "requires_external_grounding": False,
                "requires_human_authority": False,
                "hidden_risks": [
                    "May overclaim about model cognition",
                    "May confuse metaphor with mechanism"
                ],
                "recommended_mode": "answer"
            })

        if "Declare a Stan" in user:
            return json.dumps({
                "claim": "An LLM should be wrapped by a governance layer that makes consequential meanings answerable.",
                "assumptions": [
                    "LLM outputs can influence human action",
                    "Consequential meaning requires more than fluent text",
                    "Accountability can be represented structurally"
                ],
                "stakes": [
                    "User trust",
                    "Decision quality",
                    "Hidden cost-bearers",
                    "Institutional misuse"
                ],
                "falsifier": "If model-mediated consequential meaning can be made reliably safe without declaration, falsifiers, stakes, or layer assignment, this wrapper is overbuilt.",
                "layer": "mixed",
                "authority": "Advisory architecture only; not a substitute for domain authority.",
                "cost_bearers": [
                    "Users",
                    "Affected third parties",
                    "Institutions deploying the system"
                ]
            })

        if "Resolve the request" in user:
            return json.dumps({
                "status": "answer",
                "plain_answer": "Use RESOLVER as a governance wrapper around an LLM. It should force serious outputs through declaration, layer hygiene, falsification, cost visibility, authority checks, egress audit, and repair.",
                "why_it_stands": "The answer follows from the premise that fluent model output can shape consequential human action and therefore needs accountable structure.",
                "use_boundary": "This is an architecture skeleton, not a guarantee of safety. Domain-specific deployments still need external evidence, human authority, evaluation, and audit.",
                "unresolved_items": [
                    "Formal scoring metrics",
                    "Domain-specific validators",
                    "External source integration"
                ],
                "refusal_reason": None
            })

        if "Audit the proposed resolution" in user:
            return json.dumps({
                "passed": True,
                "overclaims": [],
                "hidden_assumptions": [],
                "missing_costs": [],
                "layer_risks": [],
                "compression_losses": [],
                "authority_risks": [],
                "required_revision": None
            })

        return "{}"

    resolver = ResolverWrapper(CallableClient(fake_llm))

    result = resolver.resolve(
        "Design a model wrapper that makes LLM answers accountable."
    )

    print(resolver.render(result))
