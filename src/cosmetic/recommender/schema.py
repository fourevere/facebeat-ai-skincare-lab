"""Input contracts for the recommender.

Two inputs, separated by where they come from rather than by what they mean:

* :class:`SkinProfile` — measured by the face-analysis model from one webcam
  frame.  Only axes a camera can actually observe belong here.
* :class:`UserPreferences` — answered by the person.  Sensitivity, allergies and
  budget are not visible in an image, so they never arrive from the model.

Neither class recommends anything.  They reject malformed input at the boundary
so that a wrong recommendation can only ever be a rule-engine bug, never a
silently mis-typed field.

Design rationale: ``docs/04_recommendation_design.md`` section 2.
"""

from __future__ import annotations

from typing import Annotated, Literal

from typing_extensions import Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "1.0"

#: Axes the rule engine reads from :class:`SkinProfile`.
MEASURED_AXES: tuple[str, ...] = (
    "oiliness",
    "acne",
    "pigment",
    "redness",
    "wrinkle",
    "pore",
)

#: The three axes the 27-case matrix enumerates exhaustively.  Adding the
#: optional axes to that cross product would give 729 cases, which nobody can
#: review by hand; they are verified one axis at a time instead.
CORE_AXES: tuple[str, ...] = ("oiliness", "acne", "pigment")

#: Below this, the frame is too poor to trust; ask for a retake instead.
MIN_TRUSTED_IMAGE_QUALITY = 0.6

Unit = Annotated[float, Field(ge=0.0, le=1.0)]
OptionalUnit = Annotated[float | None, Field(default=None, ge=0.0, le=1.0)]

AxisLevel = Literal["low", "mid", "high"]


def bucket(value: float, low: float = 0.34, high: float = 0.67) -> AxisLevel:
    """Collapse a continuous axis into the three levels the rules reason about.

    Webcam capture is too coarse to justify finer granularity, but the wire
    format stays continuous so a better model later loses nothing.
    """

    if value < low:
        return "low"
    return "mid" if value < high else "high"


class SkinProfile(BaseModel):
    """One diagnosis of one face.

    ``oiliness`` is bidirectional: ``0.0`` is very dry, ``0.5`` normal, ``1.0``
    very oily.  Every other axis runs from absent to severe.

    Only ``oiliness`` and ``acne``, the two axes emitted by the approved photo
    producer, are required.  ``pigment``, ``redness``, ``wrinkle`` and ``pore``
    stay optional.  The rule engine reads a missing axis as weight zero rather
    than as zero severity — "not measured" must never be scored as "perfect skin".

    ``redness`` was dropped from the required set on 2026-08-11 because the
    model will not measure it.  The field and its ingredient labels are kept:
    removing them would throw away work that costs nothing to hold, and the
    survey's ``sensitivity`` axis already rewards the same soothing actives.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    model_version: Annotated[str, Field(min_length=1)]
    captured_at: AwareDatetime

    image_quality: Unit

    oiliness: Unit
    acne: Unit
    #: The approved photo producer does not measure pigment.  ``None`` means
    #: "not measured" and therefore contributes zero weight; it must never be
    #: replaced with ``0.0``, which would mean "measured and absent".
    pigment: OptionalUnit

    #: A measured ``wrinkle`` reading is preferred over an age prior: estimating
    #: age from a webcam frame carries ±5-10 years of error, while wrinkling is
    #: observed directly.
    redness: OptionalUnit
    wrinkle: OptionalUnit
    pore: OptionalUnit

    @property
    def is_trusted(self) -> bool:
        """Whether the frame is good enough to recommend from."""

        return self.image_quality >= MIN_TRUSTED_IMAGE_QUALITY

    def level(self, axis: str) -> AxisLevel | None:
        """Three-level bucket for ``axis``, or ``None`` when unmeasured."""

        if axis not in MEASURED_AXES:
            raise KeyError(f"unknown measured axis: {axis}")
        value = getattr(self, axis)
        return None if value is None else bucket(value)

    def case_id(self) -> str:
        """Stable identifier for the 27-case matrix, e.g. ``O3_A3_P1``."""

        order = {"low": 1, "mid": 2, "high": 3}
        missing = [axis for axis in CORE_AXES if getattr(self, axis) is None]
        if missing:
            raise ValueError(
                "case_id requires all synthetic matrix axes: " + ", ".join(missing)
            )
        return "_".join(
            f"{axis[0].upper()}{order[bucket(getattr(self, axis))]}" for axis in CORE_AXES
        )

    def rule_weights(self, age_prior: float = 0.0) -> dict[str, float]:
        """Per-axis weights for scoring.

        ``oiliness`` is remapped to ``-1..+1`` so that a dry reading actively
        penalises oily-skin ingredients instead of merely not rewarding them.
        Unmeasured axes get weight ``0`` and therefore drop out of the sum —
        "unknown" must not be scored as "absent".

        The ingredient ``aging`` axis is driven by a measured ``wrinkle``
        reading when one is available, and falls back to ``age_prior`` only
        when it is not.  That fallback defaults to ``0.0`` for the same reason
        ``redness`` and ``pore`` do: a non-zero prior would rank anti-ageing
        actives for someone whose wrinkles were never measured.  A caller with
        a real age estimate may pass one, but the honest place for it is the
        ``wrinkle`` field itself.

        ``sensitivity`` never comes from an image; the rule engine supplies it
        from :class:`UserPreferences`.
        """

        return {
            "oiliness": self.oiliness * 2.0 - 1.0,
            "acne": self.acne,
            "pigment": self.pigment or 0.0,
            "redness": self.redness or 0.0,
            "pore": self.pore or 0.0,
            "sensitivity": 0.0,
            "aging": self.wrinkle if self.wrinkle is not None else age_prior,
        }


AvoidGroup = Literal["fragrance", "alcohol", "essential_oil", "acid"]


class UserPreferences(BaseModel):
    """Survey answers — what the person tells us that no camera can see.

    The survey never asks about an axis the diagnosis model measures.  Asking
    "are you oily?" alongside a measured ``oiliness`` would force a policy for
    deciding which one to believe; not asking removes the conflict entirely.

    Answers act as **hard filters**, whereas :class:`SkinProfile` supplies
    **weights**.  Cutting the candidate set before scoring is what stops a
    top-ranked product from containing a declared allergen.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["1.0"] = SCHEMA_VERSION

    #: Q1. Reported reaction frequency, not a self-diagnosis: 0.0 / 0.5 / 1.0.
    #: Feeds the ``sensitivity`` ingredient axis, which imaging cannot supply.
    sensitivity: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0

    #: Q2. Ingredient groups to exclude.  Groups rather than raw ingredient
    #: names, because users know "fragrance" but not "리모넨".  The mapping
    #: lives in ``config/survey.yaml`` so new ingredients never change the form.
    avoid_groups: tuple[AvoidGroup, ...] = ()

    #: Q3. Inclusive KRW bounds; ``None`` means unbounded on that side.
    budget_min: Annotated[int | None, Field(default=None, ge=0)] = None
    budget_max: Annotated[int | None, Field(default=None, ge=0)] = None

    #: Q4. Health-adjacent answers.  Used for filtering only — never stored,
    #: never logged, and never relaxed when candidates run short.
    pregnant_or_nursing: bool = False
    under_dermatological_care: bool = False

    #: Restrict to these category keys; empty means all approved categories.
    categories: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _budget_is_ordered(self) -> Self:
        if (
            self.budget_min is not None
            and self.budget_max is not None
            and self.budget_min > self.budget_max
        ):
            raise ValueError("budget_min must not exceed budget_max")
        return self

    def sensitivity_weight(self) -> float:
        """Weight applied to the ingredient ``sensitivity`` axis."""

        return self.sensitivity

    def safety_reasons(self) -> tuple[str, ...]:
        """Safety exclusions that must never be relaxed."""

        reasons: list[str] = []
        if self.pregnant_or_nursing:
            reasons.append("pregnant_or_nursing")
        if self.under_dermatological_care:
            reasons.append("under_dermatological_care")
        return tuple(reasons)
