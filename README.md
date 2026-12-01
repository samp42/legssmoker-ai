# Legssmoker AI

## Objectives

- Produce adaptive training plans based on the latest research.
- Use input from the rider
  - Goals (race, cycling trip, general fitness, etc.)
  - Time commitment
  - Power profile
  - Strengths, weaknesses
  - General comments
  - Available material/willingness to do certain types of training (gym, heat training, etc.)

## Architecture

- Research sub agent (`agents/research_agent.py`) — searches the web and
  peer-reviewed literature for cycling-training evidence. Interactive REPL:
  `pixi run agent`.
- Training objectives agent (`agents/training_objectives_agent.py`) — given a
  rider profile (level, objectives, power profile, constraints), decides which
  on-bike stimuli (aerobic, threshold, VO2max, durability, ...) and gym stimuli
  (hypertrophy, strength, power, ...) to focus on per periodization block. CLI:
  `pixi run objectives athletes/example.json` (`--json` for the raw structure
  a later plan-generation agent will consume).
  Weekly time, hard rides and gym sessions are checked in code; a plan over the
  limits is sent back to the model, and rejected after three attempts. Set
  `poor_recovery` in the profile to fix which hard-ride cap applies.

Rider profiles live in `athletes/*.json` (see `athletes/example.json` for the
expected fields).

## Roadmap

- Plan-generation agent: turn a `TrainingObjectives` result into concrete
  weekly workouts.
- Research grounding: justify each stimulus with evidence from the research
  agent.
