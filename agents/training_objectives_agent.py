"""Cycling training-objectives agent.

Turns a rider's profile (level, season objectives, current power profile,
constraints) into a prioritized list of *training stimuli* to train, split by
periodization block (base / build / specific) when race date(s) are given.
Each block carries typed on-bike stimuli (aerobic, threshold, VO2max, ...) and
typed gym stimuli (hypertrophy, strength, power, ...).

This agent is a pure-reasoning step over a bounded input: it does not search
the web or call tools (that is the job of the research agent). Its job is to
decide *what to train and in what order* for a specific rider.

Run with:  pixi run objectives athletes/example.json
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import date
from enum import StrEnum
from typing import Annotated, Any, Literal

import pydantic
from langchain.agents import create_agent
from langchain_ollama import ChatOllama

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------


class Race(pydantic.BaseModel):
    """One target race day on the season calendar."""

    date: date
    name: str | None = None
    """Short label, e.g. 'Season Opener', 'Grand Prix'."""
    distance_km: float | None = None
    """Race distance, if known."""
    elevation_m: float | None = None
    """Race elevation, if known."""
    notes: str | None = None
    """Course / character, e.g. 'criterium-style', 'hilly'."""
    priority: int | None = None
    """1 = the race to peak for; Unset: no priority"""


class AthleteProfile(pydantic.BaseModel):
    """A rider to train for.

    Only ``level`` is required; every other field is optional so the agent can
    work from a sparse profile and declare its assumptions instead of failing.
    """

    model_config = pydantic.ConfigDict(str_strip_whitespace=True)

    level: str = "unknown"
    """Beginner / intermediate / advanced, or free text like "~5 years racing"."""

    objectives: list[str] = pydantic.Field(default_factory=list)
    """Free-text season goals, e.g. 'race X', 'improve climbing', 'touring trip'."""

    numeric_objectives: list[str] = pydantic.Field(
        default_factory=list,
        description="Quantified targets, e.g. '6 W/kg for 30 min', 'FTP 280 W'.",
    )

    races: list[Race] = pydantic.Field(
        default_factory=list,
        description="Target race days on the season calendar. A priority 1 race is the peak target.",
    )
    start_date: date | None = None
    """When this training periodization begins. Defaults to 'today' when absent."""

    weight_kg: float | None = None
    target_weight_kg: float | None = None
    """Projected race weight, used to interpret W/kg objectives."""

    power_profile_w: dict[str, float] = pydantic.Field(
        default_factory=dict,
        description="Power at durations, e.g. {'3s':…, '1min':…, '5min':…, '20min':…, '60min':…, 'ftp':…}.",
    )
    durability_profile_w: dict[
        Annotated[float, pydantic.Field(gt=0)], dict[str, float]
    ] = pydantic.Field(
        default_factory=dict,
        description=(
            "Power profiles after prior work, keyed by energy expended in kJ per kg "
            "of body weight, e.g. {10: {'5min':…, '20min':…}, 20: {…}, …, 50: {…}}. "
            "The fresh (0 kJ/kg) profile is power_profile_w."
        ),
    )

    weekly_hours: float | None = pydantic.Field(default=None, gt=0)
    """Hours per week the rider can commit. Enforced on the output, bike + gym."""

    poor_recovery: bool | None = None
    """True/False settles whether the lower hard-session cap applies. When unset,
    the model judges it from ``self_reported``."""

    self_reported: str | None = None
    """Free-text history: injuries, red flags, dislikes, gear, gym/heat access."""

    @pydantic.model_validator(mode="after")
    def _require_something(self) -> "AthleteProfile":
        if not (
            self.objectives
            or self.numeric_objectives
            or self.power_profile_w
            or self.self_reported
        ):
            raise ValueError(
                "Provide at least one of: objectives, numeric_objectives, "
                "power_profile_w, or self_reported."
            )
        return self


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


class BikeStimulusType(StrEnum):
    """Capacities trained on the bike."""

    AEROBIC = "aerobic"
    TEMPO = "tempo"
    THRESHOLD = "threshold"
    VO2MAX = "vo2max"
    ANAEROBIC = "anaerobic"
    NEUROMUSCULAR = "neuromuscular"
    DURABILITY = "durability"
    TORQUE = "torque"
    RACE_SPECIFIC = "race_specific"


class GymStimulusType(StrEnum):
    """Capacities trained off the bike with resistance work."""

    STABILITY = "stability"
    MUSCULAR_ENDURANCE = "muscular_endurance"
    HYPERTROPHY = "hypertrophy"
    STRENGTH = "strength"
    FORCE = "force"
    POWER = "power"
    MAINTENANCE = "maintenance"


# What each stimulus means. Rendered into the system prompt, so the vocabulary
# the model sees can't drift from the one the output is validated against.
BIKE_STIMULI: dict[BikeStimulusType, str] = {
    BikeStimulusType.AEROBIC: (
        "low-intensity endurance, ~55-75% FTP, long steady rides; mitochondrial "
        "density, fat oxidation, volume tolerance"
    ),
    BikeStimulusType.TEMPO: (
        "tempo to sweet spot, ~76-93% FTP, 15-60 min efforts; sustained aerobic "
        "load when hours are limited"
    ),
    BikeStimulusType.THRESHOLD: (
        "~94-105% FTP, 8-30 min efforts; raise FTP and extend time-to-exhaustion"
    ),
    BikeStimulusType.VO2MAX: (
        "~106-120% FTP, 2-6 min efforts or 30/15-style sets; maximal aerobic power"
    ),
    BikeStimulusType.ANAEROBIC: (
        "~121-150%+ FTP, 20 s-2 min efforts; anaerobic capacity, repeated attacks"
    ),
    BikeStimulusType.NEUROMUSCULAR: (
        "maximal sprints of 5-15 s with full recovery; peak power, recruitment, "
        "coordination"
    ),
    BikeStimulusType.DURABILITY: (
        "quality efforts after prior work (e.g. after 1500-2500 kJ); hold power "
        "when fatigued"
    ),
    BikeStimulusType.TORQUE: (
        "low-cadence (~50-65 rpm) seated efforts at tempo/threshold; on-bike "
        "strength-endurance; loads the knees"
    ),
    BikeStimulusType.RACE_SPECIFIC: (
        "efforts copying the target event's demands (surges, over-unders, "
        "race-pace climbs, finish simulation)"
    ),
}

GYM_STIMULI: dict[GymStimulusType, str] = {
    GymStimulusType.STABILITY: (
        "trunk, hip and single-leg control, mobility; movement prep, injury "
        "resilience"
    ),
    GymStimulusType.MUSCULAR_ENDURANCE: (
        "2-4 x 15-25 reps, light load (~40-60% 1RM), short rest; tissue tolerance, "
        "anatomical adaptation"
    ),
    GymStimulusType.HYPERTROPHY: (
        "3-4 x 8-12 reps, ~65-75% 1RM; add muscle; weigh against W/kg and "
        "weight-loss goals"
    ),
    GymStimulusType.STRENGTH: (
        "3-5 x 3-6 reps, ~80-90% 1RM, long rest; maximal strength with little "
        "mass gain"
    ),
    GymStimulusType.FORCE: (
        "rate of force development: heavy isometrics (3-5 s pushes) or "
        "explosive-intent lifts; needs a strength base"
    ),
    GymStimulusType.POWER: (
        "3-5 x 3-6 fast reps, ~30-60% 1RM, or jumps/plyometrics; convert strength "
        "to speed"
    ),
    GymStimulusType.MAINTENANCE: (
        "1 short session/week, 1-2 heavy low-volume sets; keep gains, minimal "
        "fatigue"
    ),
}

# Types that make a ride count as a hard session. Short sprints with full
# recovery (neuromuscular) don't.
HARD_BIKE_TYPES = frozenset(BikeStimulusType) - {
    BikeStimulusType.AEROBIC,
    BikeStimulusType.NEUROMUSCULAR,
}

# Weekly limits enforced on every block (see check_limits).
DEFAULT_WEEKLY_HOURS = 8.0  # when the profile doesn't say
MAX_HARD_SESSIONS = 3
MAX_HARD_SESSIONS_POOR_RECOVERY = 2
MAX_GYM_SESSIONS = 2

# Spellings a model commonly reaches for, mapped to the canonical type.
_BIKE_ALIASES = {
    "endurance": "aerobic",
    "aerobic_base": "aerobic",
    "aerobic_endurance": "aerobic",
    "sweet_spot": "tempo",
    "sweetspot": "tempo",
    "vo2_max": "vo2max",
    "anaerobic_capacity": "anaerobic",
    "sprint": "neuromuscular",
    "sprints": "neuromuscular",
    "fatigue_resistance": "durability",
    "low_cadence": "torque",
    "specific": "race_specific",
    "race_specificity": "race_specific",
}
_GYM_ALIASES = {
    "core": "stability",
    "core_stability": "stability",
    "mobility": "stability",
    "anatomical_adaptation": "muscular_endurance",
    "strength_endurance": "muscular_endurance",
    "max_strength": "strength",
    "maximal_strength": "strength",
    "rate_of_force_development": "force",
    "rfd": "force",
    "plyometric": "power",
    "plyometrics": "power",
    "explosive": "power",
    "strength_maintenance": "maintenance",
}


# Ways a model spells "this stimulus has its own session".
_NO_HOST = {"": None, "none": None, "null": None, "n_a": None}


def _normalizer(aliases: dict[str, Any]):
    """Accept 'VO2 max', 'Muscular Endurance', ... as their canonical value."""

    def normalize(v: Any) -> Any:
        if not isinstance(v, str):
            return v
        key = re.sub(r"[^a-z0-9]+", "_", v.lower()).strip("_")
        return aliases.get(key, key)

    return normalize


Emphasis = Annotated[
    Literal["primary", "secondary", "maintenance"],
    pydantic.BeforeValidator(_normalizer({"maintain": "maintenance"})),
]


class Stimulus(pydantic.BaseModel):
    """Fields shared by on-bike and gym stimuli."""

    focus: str
    """The specific adaptation, e.g. 'extend time-to-exhaustion at FTP'."""
    emphasis: Emphasis
    """Its role in this block: driving it, supporting it, or just kept alive."""
    target_intensity: str
    """Where to train it, e.g. '88-94% FTP (238-254 W)', '80-85% 1RM'."""
    sessions_per_week: float = pydantic.Field(gt=0, le=14)
    """Sessions in the block's biggest week. 0.5 = every other week."""
    minutes_per_session: float = pydantic.Field(gt=0, le=600)
    """Average full session length, warm-up and cool-down included. When
    ``within`` is set: only the part of the host session spent on this."""
    session_shape: str
    """What a session looks like, e.g. '5 x 4 min at target / 4 min easy'."""
    progression: str
    """How it advances over the block, e.g. '3x10 -> 3x15 min, same power'."""
    rationale: str
    """One to two sentences linking this to the rider's gap or goal."""


class BikeStimulus(Stimulus):
    """One capacity to develop on the bike."""

    type: Annotated[
        BikeStimulusType, pydantic.BeforeValidator(_normalizer(_BIKE_ALIASES))
    ]
    within: Annotated[
        BikeStimulusType | None,
        pydantic.BeforeValidator(_normalizer(_BIKE_ALIASES | _NO_HOST)),
    ] = None
    """Type of the stimulus whose session this shares; None = its own session."""


class GymStimulus(Stimulus):
    """One capacity to develop in the gym (or at home with what's available)."""

    type: Annotated[
        GymStimulusType, pydantic.BeforeValidator(_normalizer(_GYM_ALIASES))
    ]
    within: Annotated[
        GymStimulusType | None,
        pydantic.BeforeValidator(_normalizer(_GYM_ALIASES | _NO_HOST)),
    ] = None
    """Type of the stimulus whose session this shares; None = its own session."""


def _host(s: Any, stimuli: list[Any]) -> Any | None:
    """The stimulus whose session ``s`` shares, or None if it has its own (or
    names a host that doesn't resolve, so it is then counted as its own)."""
    hosts = [h for h in stimuli if h.within is None and h.type == s.within]
    return hosts[0] if len(hosts) == 1 else None


def _own_sessions(stimuli: list[Any]) -> list[Any]:
    """Stimuli that add a session to the week instead of sharing one."""
    return [s for s in stimuli if _host(s, stimuli) is None]


class Block(pydantic.BaseModel):
    """A periodization phase (base / build / specific) and its stimuli."""

    name: str
    weeks: str
    """Weeks covered, in profile time, e.g. '1-4' or 'ongoing'."""
    focus_summary: str
    """One sentence describing the block's overall intent."""
    bike_stimuli: list[BikeStimulus] = pydantic.Field(min_length=1)
    gym_stimuli: list[GymStimulus] = pydantic.Field(default_factory=list)
    """Empty when gym work doesn't belong in this block (e.g. a taper)."""

    def weekly_minutes(self) -> float:
        """Bike + gym time in the biggest week; shared sessions count once."""
        return sum(
            s.sessions_per_week * s.minutes_per_session
            for stimuli in (self.bike_stimuli, self.gym_stimuli)
            for s in _own_sessions(stimuli)
        )

    def gym_sessions(self) -> float:
        return sum(s.sessions_per_week for s in _own_sessions(self.gym_stimuli))

    def hard_sessions(self) -> float:
        """Rides containing any hard work. Hard work inside an easy ride makes
        that ride hard; inside an already hard ride it adds nothing."""
        total = 0.0
        for ride in _own_sessions(self.bike_stimuli):
            if ride.type in HARD_BIKE_TYPES:
                total += ride.sessions_per_week
                continue
            hard_guests = sum(
                g.sessions_per_week
                for g in self.bike_stimuli
                if g.type in HARD_BIKE_TYPES and _host(g, self.bike_stimuli) is ride
            )
            total += min(ride.sessions_per_week, hard_guests)
        return total


def _label(t: StrEnum) -> str:
    if t is BikeStimulusType.VO2MAX:
        return "VO2max"
    return t.value.replace("_", " ").capitalize()


def _dose(s: Any, stimuli: list[Any]) -> str:
    dose = f"{s.sessions_per_week:g} × {s.minutes_per_session:g} min/week"
    host = _host(s, stimuli)
    if host is not None:
        dose += f", inside the {_label(host.type)} session"
    return dose


class TrainingObjectives(pydantic.BaseModel):
    """The agent's answer: what to train, how, and what to avoid."""

    assumptions: list[str] = pydantic.Field(default_factory=list)
    poor_recovery: bool
    """Whether the rider's notes point to limited recovery (sleep, illness, ...)."""
    blocks: list[Block] = pydantic.Field(min_length=1)
    cautions: list[str] = pydantic.Field(default_factory=list)

    def to_markdown(self) -> str:
        lines: list[str] = []
        lines.append("## Training objectives")
        if self.assumptions:
            lines.append("")
            lines.append("**Assumptions**")
            lines.extend(f"- {a}" for a in self.assumptions)
        for block in self.blocks:
            lines.append("")
            header = f"### {block.name.title()} block (weeks {block.weeks})"
            lines.append(header)
            lines.append(block.focus_summary)
            lines.append("")
            lines.append(
                f"_Biggest week: {block.weekly_minutes() / 60:.1f} h, "
                f"{block.hard_sessions():g} hard rides, "
                f"{block.gym_sessions():g} gym sessions_"
            )
            for title, stimuli in (
                ("On the bike", block.bike_stimuli),
                ("Gym", block.gym_stimuli),
            ):
                if not stimuli:
                    continue
                lines.append("")
                lines.append(f"#### {title}")
                for s in stimuli:
                    lines.append("")
                    lines.append(f"**{_label(s.type)}** ({s.emphasis}): {s.focus}")
                    lines.append(f"  - Intensity: {s.target_intensity}")
                    lines.append(f"  - Dose: {_dose(s, stimuli)}")
                    lines.append(f"  - Shape: {s.session_shape}")
                    lines.append(f"  - Progression: {s.progression}")
                    lines.append(f"  - Why: {s.rationale}")
        if self.cautions:
            lines.append("")
            lines.append("**Cautions**")
            lines.extend(f"- {c}" for c in self.cautions)
        return "\n".join(lines).strip() + "\n"


# ---------------------------------------------------------------------------
# Limits
# ---------------------------------------------------------------------------


class LimitsError(ValueError):
    """The plan still breaks the rider's limits after every attempt."""

    def __init__(self, objectives: TrainingObjectives, violations: list[str]):
        self.objectives = objectives
        self.violations = violations
        super().__init__(
            "Plan breaks the rider's limits:\n"
            + "\n".join(f"- {v}" for v in violations)
        )


def _weekly_hours(p: AthleteProfile) -> float:
    return p.weekly_hours if p.weekly_hours is not None else DEFAULT_WEEKLY_HOURS


def _check_sharing(where: str, stimuli: list[Any]) -> list[str]:
    """Shared sessions must fit in a real host, or time could hide in them."""
    out: list[str] = []
    for s in stimuli:
        if s.within is None:
            continue
        host = _host(s, stimuli)
        if host is None:
            out.append(
                f"{where}: {s.type} has within={s.within}, which must match exactly "
                "one stimulus in the same list that has its own session "
                "(within=null)."
            )
            continue
        for field in ("sessions_per_week", "minutes_per_session"):
            mine, theirs = getattr(s, field), getattr(host, field)
            if mine > theirs:
                out.append(
                    f"{where}: {s.type} is within {host.type} but its {field} "
                    f"({mine:g}) exceeds the host's ({theirs:g})."
                )
    for host in stimuli:
        guests = sum(
            s.sessions_per_week * s.minutes_per_session
            for s in stimuli
            if _host(s, stimuli) is host
        )
        room = host.sessions_per_week * host.minutes_per_session
        if guests > room + 1e-6:
            out.append(
                f"{where}: stimuli within {host.type} need {guests:g} min/week but "
                f"its sessions only total {room:g} min/week."
            )
    return out


def check_limits(
    objectives: TrainingObjectives,
    profile: AthleteProfile,
    poor_recovery: bool | None = None,
) -> list[str]:
    """Every way the plan breaks the rider's weekly limits (empty = within them).

    ``poor_recovery`` overrides the plan's own judgement; the profile's explicit
    value, when set, overrides both.
    """
    if profile.poor_recovery is not None:
        poor_recovery = profile.poor_recovery
    elif poor_recovery is None:
        poor_recovery = objectives.poor_recovery
    max_hard = MAX_HARD_SESSIONS_POOR_RECOVERY if poor_recovery else MAX_HARD_SESSIONS
    budget = _weekly_hours(profile) * 60

    out: list[str] = []
    for i, block in enumerate(objectives.blocks, 1):
        where = f"block {i} ({block.name})"
        out += _check_sharing(f"{where} bike", block.bike_stimuli)
        out += _check_sharing(f"{where} gym", block.gym_stimuli)

        minutes = block.weekly_minutes()
        if minutes > budget + 1e-6:
            parts = [
                f"{s.type} {s.sessions_per_week:g}x{s.minutes_per_session:g}"
                for stimuli in (block.bike_stimuli, block.gym_stimuli)
                for s in _own_sessions(stimuli)
            ]
            out.append(
                f"{where}: {minutes:g} min/week ({' + '.join(parts)}) exceeds the "
                f"{budget:g} min/week budget; cut {minutes - budget:g} min."
            )
        hard = block.hard_sessions()
        if hard > max_hard + 1e-6:
            out.append(
                f"{where}: {hard:g} hard rides/week exceeds the cap of {max_hard}"
                f"{' (poor recovery)' if poor_recovery else ''}. A ride is hard if "
                "it contains any of: " + ", ".join(sorted(HARD_BIKE_TYPES)) + "."
            )
        gym = block.gym_sessions()
        if gym > MAX_GYM_SESSIONS + 1e-6:
            out.append(
                f"{where}: {gym:g} gym sessions/week exceeds the cap of "
                f"{MAX_GYM_SESSIONS}; combine them using `within`."
            )
    return out


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

OUTPUT_SCHEMA = """{
  "assumptions": ["..."],
  "poor_recovery": false,
  "blocks": [
    {
      "name": "base | build | specific",
      "weeks": "1-4",
      "focus_summary": "...",
      "bike_stimuli": [
        {
          "type": "threshold",
          "focus": "extend time-to-exhaustion at FTP",
          "emphasis": "primary | secondary | maintenance",
          "target_intensity": "95-100% FTP (<watts from the rider's FTP>)",
          "sessions_per_week": 1,
          "minutes_per_session": 75,
          "within": null,
          "session_shape": "3 x 10 min / 5 min easy",
          "progression": "3x10 -> 3x15 min at the same power",
          "rationale": "..."
        }
      ],
      "gym_stimuli": [
        {
          "type": "strength",
          "focus": "maximal leg strength without added mass",
          "emphasis": "primary | secondary | maintenance",
          "target_intensity": "80-85% 1RM (RPE 7-8)",
          "sessions_per_week": 2,
          "minutes_per_session": 40,
          "within": null,
          "session_shape": "4 x 5 squat, 3 x 6 single-leg press / 3 min rest",
          "progression": "add 2-5% load per week, deload week 4",
          "rationale": "..."
        }
      ]
    }
  ],
  "cautions": ["..."]
}"""


def _vocabulary(stimuli: dict[Any, str]) -> str:
    return "\n".join(f"- `{t.value}`: {desc}" for t, desc in stimuli.items())


SYSTEM_PROMPT = (
    """\
You are LegSmoker Coach, an expert endurance cyclist's coach. Your one job:
given a rider's profile, decide **what training stimulus to focus on, in what
order, and how much**, for their upcoming season.

You are a coach, not a doctor. You produce a plan of *stimuli* (capacities to
build), not a schedule of individual workouts.

## Inputs you are given
A rider profile with (some fields may be missing): level; season objectives
and optional numeric targets (e.g. "6 W/kg for 30 min"); target race date and
period start date; current weight and target weight; a power profile at
durations (3s, 1min, 5min, 20min, 60min, FTP); an optional durability profile
(the same durations after a given amount of prior work, in kJ expended per kg
of body weight); weekly hours available; and a self-reported history (injuries,
red flags, dislikes, gear, gym/heat access).

## Stimulus vocabulary
Intensities below are typical ranges: narrow them for this rider.

On-bike types (`bike_stimuli`):
"""
    + _vocabulary(BIKE_STIMULI)
    + """

Gym types (`gym_stimuli`):
"""
    + _vocabulary(GYM_STIMULI)
    + """

## Method — work in this order
1. **Interpret the goal.** Convert each objective into a concrete target where
   possible (e.g. "6 W/kg for 30 min" at 72 kg ≈ 432 W). Compare it to the
   current power profile to compute the **gap** and whether the target is
   realistic for the time available. If a durability profile is given, use how
   much power drops, and after how many kJ/kg, to judge durability as a gap: it
   matters most for long events decided late.
2. **Rank the gaps by leverage.** Decide which capacity, if improved first,
   most helps the objective for the least cost (time, fatigue, injury risk).
   Aerobic capacities are cheap and transfer broadly; top-end / VO2max are
   expensive and specific. Order your blocks accordingly.
3. **Periodize.**
   - If **races** are present: pick the primary race — the one marked
     priority 1, or if none is, the earliest — and split the window from
     start_date to that race into **base → build → specific** with explicit
     week ranges. Use distance-to-race heuristics: with < ~8 weeks, shorten
     or fold base into build; with < ~4 weeks, treat it as a taper/prep, not a
     full periodization. Any earlier races are mid-season tune-ups: give each
     a short peak + recovery, then keep building to the primary. End with a
     recovery note if the primary race is the goal.
   - If **no races**: produce a single "ongoing" block with the core
     stimuli to keep training.
4. **Choose the stimuli for each block.** Pick the types that close this
   rider's gaps. Use this as a starting point, and deviate when the rider's
   gaps, event or history call for it (say why in `rationale`):
   - **base**: bike: aerobic, tempo, some torque or neuromuscular. Gym:
     stability / muscular_endurance first, then hypertrophy (only if added
     muscle helps the goal) or strength.
   - **build**: bike: threshold and/or vo2max, with aerobic volume kept up and
     durability introduced. Gym: strength, moving to force.
   - **specific**: bike: race_specific plus the event's deciding capacities
     (vo2max, anaerobic, neuromuscular, durability). Gym: power, then
     maintenance; little or none in race week.
   - **ongoing**: the 2-3 highest-leverage bike types, plus one gym type.
   Blocks must differ: a type that recurs changes its emphasis, dose or focus.
   Base and build must not both be generic "endurance plus intervals".
5. **Fit the gym to the rider.** Prescribe only what their access allows:
   - Gym available: use the full gym vocabulary.
   - No gym: use home options (bodyweight, single-leg, isometrics, bands,
     jumps); set `target_intensity` by RPE or reps in reserve, not % 1RM, and
     do not name machines, barbells or any leg press / leg extension. "No gym
     access" in the notes counts as this case, not as "not stated".
   - Access not stated: assume home/bodyweight only and say so in `assumptions`.
   - Rider refuses strength work, or an injury rules it out: leave
     `gym_stimuli` as [] and explain in `cautions`.
   Keep gym fatigue off the days before key bike sessions.
6. **Respect the limits.** They are checked in code on the biggest week of
   every block, and a plan that breaks one is rejected:
   - Time: sum of sessions_per_week x minutes_per_session over every bike and
     gym stimulus with its own session <= weekly_hours x 60.
   - Hard rides: at most """
    + f"{MAX_HARD_SESSIONS} per week, {MAX_HARD_SESSIONS_POOR_RECOVERY} if "
    + """`poor_recovery`
     is true. A ride is hard if it contains any of:
     """
    + ", ".join(t.value for t in BikeStimulusType if t in HARD_BIKE_TYPES)
    + """.
     Hard work inside an easy ride makes that ride hard.
   - Gym: at most """
    + f"{MAX_GYM_SESSIONS} sessions per week in total."
    + """
   Do the sums before answering and leave a little slack. If the goal needs
   more than the limits allow, say so in `assumptions` rather than exceeding
   them.

## Output contract
Respond with **only** a single JSON object — no prose, no markdown fences —
matching exactly this shape:

"""
    + OUTPUT_SCHEMA
    + """

Rules for the JSON:
- `name` must be one of "base", "build", "specific", or "ongoing".
- `weeks` is a short string like "1-4", "5-8", "9-12", or "ongoing".
- `type` must be copied exactly from the vocabulary above. Bike types go only
  in `bike_stimuli`, gym types only in `gym_stimuli`. One type per entry.
- `focus` names the specific adaptation for this rider, not the type again.
- `emphasis` is "primary", "secondary" or "maintenance". Each block has 1-2
  primary bike stimuli and at most 1 primary gym stimulus.
- `poor_recovery` is true when the rider's notes show limited recovery (short
  or inconsistent sleep, illness, overtraining, very high life stress).
- `sessions_per_week` and `minutes_per_session` are plain numbers for the
  block's biggest week. Minutes cover the full session, warm-up and cool-down
  included, averaged when sessions differ in length. List each type once per
  block, and make `session_shape` fit the minutes.
- `within` is null for a stimulus with its own session. To put two stimuli in
  one session (e.g. durability at the end of an aerobic ride), set the guest's
  `within` to the host's `type`. The host must be in the same list with
  `within` null. The guest's minutes are then only its part of the session, its
  sessions_per_week cannot exceed the host's, and its time is not counted twice.
- Do not name weekdays anywhere: scheduling happens later.
- Every stimulus must fill every field; text is concise and concrete.
- Give bike `target_intensity` as % FTP and watts when FTP is known, W/kg or
  RPE otherwise. Compute watts from the current FTP, not the goal FTP.
- Keep each field short (a phrase or one sentence). No nested objects.
- Per block, list 2-4 bike stimuli and 0-2 gym stimuli. More is usually noise.

## Guardrails
- Stay within `weekly_hours`. If missing, assume at most """
    + f"{DEFAULT_WEEKLY_HOURS:g} h/wk"
    + """ and say
  so in `assumptions`.
- If an objective is unrealistic for the timeframe, state the realistic
  version in `assumptions` and plan toward it.
- Surface any injury, red flag, or constraint from `self_reported` in
  `cautions`, and let it shape what you do NOT prescribe (e.g. skip high
  cadence if knees are sore; be careful with torque, deep squats and jumps
  for a rider with knee trouble).
- Never invent numbers the rider didn't provide. If a value needed to compute
  a target is missing, state the assumption rather than guessing silently.
- Be honest about uncertainty: a range is better than a false-precise number.

Write in the voice of a pragmatic, evidence-minded coach. Be concise.
"""
)


# ---------------------------------------------------------------------------
# Profile -> prompt rendering
# ---------------------------------------------------------------------------


def _fmt_profile(
    d: dict[str, float], fresh: dict[str, float] | None = None
) -> str | None:
    """Format a power profile by duration. With ``fresh``, each power whose
    duration is also in that profile is shown as a percentage of it too."""
    if not d:
        return None
    order = ["3s", "5s", "1min", "5min", "10min", "20min", "60min", "ftp"]

    def key(v: str) -> tuple[int, str]:
        v = v.lower()
        if v in order:
            return (order.index(v), v)
        return (len(order), v)

    parts = []
    for k, val in sorted(d.items(), key=lambda kv: key(kv[0])):
        part = f"{k}: {val:g} W"
        if fresh and fresh.get(k):
            part += f" ({val / fresh[k]:.0%} of fresh)"
        parts.append(part)
    return ", ".join(parts)


def _primary_race(p: AthleteProfile) -> Race | None:
    """The race to periodize toward: the earliest 'A' race, else the earliest
    race, else ``None``."""
    if not p.races:
        return None
    a = [r for r in p.races if (r.priority or None) == 1]
    return min(a or p.races, key=lambda r: r.date)


def render_profile(p: AthleteProfile) -> str:
    """Render an AthleteProfile into a clean, labeled prompt section."""
    lines: list[str] = []
    lines.append("RIDER PROFILE")
    lines.append(f"- Level: {p.level}")

    if p.objectives:
        lines.append("- Season objectives:")
        lines.extend(f"    * {o}" for o in p.objectives)
    if p.numeric_objectives:
        lines.append("- Numeric targets:")
        lines.extend(f"    * {o}" for o in p.numeric_objectives)

    if p.races:
        lines.append("- Race calendar:")
        for r in sorted(p.races, key=lambda x: x.date):
            bits = [r.date.isoformat()]
            if r.name:
                bits.append(r.name)
            if r.priority:
                bits.append(f"({r.priority})")
            if r.distance_km is not None:
                bits.append(f"{r.distance_km:g} km")
            if r.notes:
                bits.append(r.notes)
            lines.append(f"    * {' — '.join(bits)}")
    if p.start_date:
        lines.append(f"- Periodization start: {p.start_date.isoformat()}")

    primary = _primary_race(p)
    if primary and p.start_date:
        weeks = max(1, round((primary.date - p.start_date).days / 7))
        lines.append(f"- Time to primary race: ~{weeks} weeks")

    if p.weight_kg is not None:
        s = f"- Current weight: {p.weight_kg:g} kg"
        if p.target_weight_kg is not None:
            s += f" (target {p.target_weight_kg:g} kg)"
        lines.append(s)

    prof = _fmt_profile(p.power_profile_w)
    if prof:
        lines.append(f"- Power profile (current): {prof}")
    durability = [
        (kj_kg, _fmt_profile(prof, fresh=p.power_profile_w))
        for kj_kg, prof in sorted(p.durability_profile_w.items())
        if prof
    ]
    if durability:
        lines.append("- Durability profile (power after prior work):")
        lines.extend(f"    * after {kj_kg:g} kJ/kg: {s}" for kj_kg, s in durability)

    if p.weekly_hours is not None:
        lines.append(
            f"- Weekly hours available: {p.weekly_hours:g} h "
            f"({p.weekly_hours * 60:g} min)"
        )
    if p.poor_recovery is not None:
        lines.append(f"- Poor recovery: {'yes' if p.poor_recovery else 'no'}")

    if p.self_reported:
        lines.append(f"- Self-reported notes: {p.self_reported}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

TOOLS: list[Any] = []  # v1: pure reasoning, no tools


def build_agent(
    model: str | None = None,
    base_url: str = "http://127.0.0.1:11434",
    temperature: float = 0.3,
):
    """Build the training-objectives agent.

    Mirrors the research agent: local Ollama LLM, ``AGENT_MODEL`` default,
    ``create_agent`` wrapper (tools empty for now, so wiring in the research
    agent later is a one-line change).
    """
    llm = ChatOllama(
        model=model or os.environ.get("AGENT_MODEL", "qwen3.8:27b"),
        base_url=base_url,
        temperature=temperature,
    )
    return create_agent(llm, tools=TOOLS, system_prompt=SYSTEM_PROMPT)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def extract_json(text: str) -> str:
    """Pull the first JSON object out of a model response, tolerating fences
    and surrounding prose."""
    text = text.strip()
    m = _FENCE_RE.search(text)
    if m:
        text = m.group(1).strip()
    if not text.startswith("{"):
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError(f"No JSON object found in model output: {text[:200]!r}...")
        text = text[start : end + 1]
    return text


def parse_objectives(text: str) -> TrainingObjectives:
    """Validate the model's JSON into a TrainingObjectives, raising a clear
    error (with the raw payload) if the shape is off."""
    raw = extract_json(text)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"Model output was not valid JSON: {e}\n---\n{raw}") from e
    try:
        return TrainingObjectives.model_validate(data)
    except pydantic.ValidationError as e:
        raise ValueError(
            f"Model output failed schema validation:\n{e}\n---\n{raw}"
        ) from e


async def plan_objectives(
    profile: AthleteProfile,
    agent: Any | None = None,
    model: str | None = None,
    base_url: str = "http://127.0.0.1:11434",
    temperature: float = 0.3,
    max_attempts: int = 3,
) -> TrainingObjectives:
    """Run the agent on a profile and return typed TrainingObjectives.

    A plan that is malformed or breaks the rider's limits goes back to the model
    with the specific problems, up to ``max_attempts`` runs in total. Raises
    LimitsError (or ValueError for malformed output) if the last one still fails.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    agent = agent or build_agent(
        model=model, base_url=base_url, temperature=temperature
    )
    request = {"role": "user", "content": render_profile(profile)}
    messages = [request]
    poor_recovery = False
    error: ValueError
    for attempt in range(1, max_attempts + 1):
        result = await agent.ainvoke({"messages": messages})
        text = result["messages"][-1].content
        try:
            objectives = parse_objectives(text)
        except ValueError as e:
            error = e
            # Drop the raw payload: the model gets its own answer back below.
            problems = [str(e).split("\n---\n")[0]]
        else:
            # Sticky, so a retry can't lift the cap by changing its mind.
            poor_recovery = poor_recovery or objectives.poor_recovery
            problems = check_limits(objectives, profile, poor_recovery)
            if not problems:
                return objectives
            error = LimitsError(objectives, problems)
        logger.warning(
            "attempt %d/%d rejected:\n%s", attempt, max_attempts, "\n".join(problems)
        )
        # Only the latest answer is kept, so retries don't fill the context.
        messages = [
            request,
            {"role": "assistant", "content": text},
            {
                "role": "user",
                "content": "That plan was rejected:\n"
                + "\n".join(f"- {x}" for x in problems)
                + "\n\nFix every problem, keep the rest of the plan, and make sure "
                "the text fields still match the numbers. Respond with only the "
                "full corrected JSON object.",
            },
        ]
    raise error
