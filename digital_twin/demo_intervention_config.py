"""Server-owned, synthetic configuration for the isolated decision demo.

These conditions exist only to exercise the software feasibility and selection
path. They are not battery measurements, maintenance requirements, or evidence
of physical safety or intervention effectiveness.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any


DEMO_MODE = "illustrative_demo"
DEMO_WARNING = (
    "This result uses server-side synthetic software-demo conditions. Any selected "
    "candidate is selected only under those synthetic conditions; this is not "
    "validated battery-maintenance evidence, physical safety validation, or proof "
    "of maintenance effectiveness."
)

_DEMO_CANDIDATE_LABELS = {
    "Maintenance A": "Illustrative demo candidate A",
    "Maintenance B": "Illustrative demo candidate B",
}

_DEMO_DEFINITIONS: dict[str, dict[str, Any]] = {
    "Maintenance A": {
        "definition_id": "volttwin-illustrative-demo-candidate-a",
        "definition_version": "demo-v1",
        "documentation_ref": "server-side-demo-config:software-condition-a",
        "classification": "illustrative_demo_non_production",
        "rules": [
            {
                "rule_id": "demo-software-condition-a",
                "evidence_key": "demo_condition_a_enabled",
                "expected_value": True,
                "effect": "require",
                "accepted_sources": ["synthetic_demo_configuration"],
                "documentation_ref": "server-side-demo-config:software-condition-a",
                "explanation": (
                    "Synthetic software-demo condition only; not a battery "
                    "eligibility requirement."
                ),
            }
        ],
    },
    "Maintenance B": {
        "definition_id": "volttwin-illustrative-demo-candidate-b",
        "definition_version": "demo-v1",
        "documentation_ref": "server-side-demo-config:software-condition-b",
        "classification": "illustrative_demo_non_production",
        "rules": [
            {
                "rule_id": "demo-software-condition-b",
                "evidence_key": "demo_condition_b_enabled",
                "expected_value": True,
                "effect": "require",
                "accepted_sources": ["synthetic_demo_configuration"],
                "documentation_ref": "server-side-demo-config:software-condition-b",
                "explanation": (
                    "Synthetic software-demo condition only; not a battery "
                    "eligibility requirement."
                ),
            }
        ],
    },
}

_SYNTHETIC_EVIDENCE = {
    "demo_condition_a_enabled": {
        "value": True,
        "provenance": {
            "source": "synthetic_demo_configuration",
            "verification": "synthetic_not_observed",
            "classification": "illustrative_demo_non_production",
        },
    },
    "demo_condition_b_enabled": {
        "value": True,
        "provenance": {
            "source": "synthetic_demo_configuration",
            "verification": "synthetic_not_observed",
            "classification": "illustrative_demo_non_production",
        },
    },
}


def load_demo_feasibility_context() -> dict[str, Any]:
    """Return a fresh copy of the fixed, server-side demo feasibility context."""
    return {
        "definitions": deepcopy(_DEMO_DEFINITIONS),
        "evidence": deepcopy(_SYNTHETIC_EVIDENCE),
        "candidate_labels": dict(_DEMO_CANDIDATE_LABELS),
    }
