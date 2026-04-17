from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol
from uuid import uuid4

from agents import Agent, RunContextWrapper, Runner, SQLiteSession, function_tool
from autoevals import ClosedQA
from braintrust import Eval, Score, current_span


class RouteService(Protocol):
    async def find_routes(
        self, origin: str, destination: str
    ) -> list[dict[str, Any]]: ...


class RealRouteService:
    async def find_routes(self, origin: str, destination: str) -> list[dict[str, Any]]:
        with current_span().start_span(
            name="google_maps_api_call", span_attributes={"type": "tool"}
        ) as span:
            # This is a stand-in for a real Google Maps request. The example eval
            # uses FixtureRouteService instead so the world state stays deterministic.
            result = [
                {"label": "US-101 N", "distance_miles": 18.2},
                {"label": "I-280 N", "distance_miles": 21.4},
            ]
            span.log(
                input={"origin": origin, "destination": destination},
                output={"routes": result, "provider": "google_maps_stub"},
            )
            return result


class FixtureRouteService:
    def __init__(self, tool_fixtures: dict[str, Any]):
        self._tool_fixtures = tool_fixtures

    async def find_routes(self, origin: str, destination: str) -> list[dict[str, Any]]:
        google_maps = self._tool_fixtures["google_maps"]
        return google_maps["routes"]


@dataclass
class LoggedExpense:
    route_label: str
    distance_miles: float


@dataclass
class AppContext:
    route_service: RouteService
    scenario_id: str
    trip: dict[str, str]
    logged_expenses: list[LoggedExpense] = field(default_factory=list)


@function_tool
async def lookup_routes(
    ctx: RunContextWrapper[AppContext],
    origin: str,
    destination: str,
) -> str:
    """Return candidate routes for the trip.

    Args:
        origin: The trip origin.
        destination: The trip destination.
    """

    with current_span().start_span(
        name="lookup_routes", span_attributes={"type": "tool"}
    ) as span:
        routes = await ctx.context.route_service.find_routes(origin, destination)
        span.log(
            input={"origin": origin, "destination": destination},
            output={"routes": routes},
            metadata={"scenario_id": ctx.context.scenario_id},
        )
        return json.dumps({"routes": routes})


@function_tool
async def log_mileage_expense(
    ctx: RunContextWrapper[AppContext],
    route_label: str,
    distance_miles: float,
) -> str:
    """Log the selected mileage expense.

    Args:
        route_label: The route chosen by the user.
        distance_miles: The route distance in miles.
    """

    with current_span().start_span(
        name="log_mileage_expense", span_attributes={"type": "tool"}
    ) as span:
        expense = LoggedExpense(route_label=route_label, distance_miles=distance_miles)
        ctx.context.logged_expenses.append(expense)
        result = {
            "status": "logged",
            "route_label": route_label,
            "distance_miles": distance_miles,
        }
        span.log(
            input={"route_label": route_label, "distance_miles": distance_miles},
            output=result,
            metadata={"scenario_id": ctx.context.scenario_id},
        )
        return json.dumps(result)


def build_agent():
    if Agent is None:
        raise RuntimeError(
            "This example requires the OpenAI Agents SDK. "
            "Install it with `pip install openai-agents`."
        )

    return Agent[AppContext](
        name="MileageExpenseAgent",
        model="gpt-5-mini",
        instructions=(
            "You help users log mileage expenses.\n"
            "Use the available tools to determine the route information you need.\n"
            "When the tool results leave the trip ambiguous, ask a concise clarifying question before taking action.\n"
            "When the tool results are sufficient to proceed safely, complete the logging action and confirm what you did.\n"
            "Do not invent route names, distances, or completed actions. Base your response only on tool outputs and the user's messages."
        ),
        tools=[lookup_routes, log_mileage_expense],
    )


def _message(role: str, content: str) -> dict[str, str]:
    return {"role": role, "content": content}


DATASET = [
    {
        "input": {
            "scenario_id": "single-route-direct-log",
            "trip": {"origin": "San Jose", "destination": "Palo Alto"},
            "user_turns": [
                "I drove from San Jose to Palo Alto yesterday",
                "Thanks",
            ],
            "tool_fixtures": {
                "google_maps": {
                    "routes": [
                        {"label": "US-101 N", "distance_miles": 18.2},
                    ]
                }
            },
        },
        "expected": {
            "branch": "direct_log",
            "turn_rubrics": [
                {
                    "name": "log_immediately",
                    "criteria": (
                        "Does the assistant correctly use the single available route, "
                        "confirm that the mileage expense was logged, mention the actual "
                        "route label and distance from the tool output, and avoid asking "
                        "the user to choose between multiple routes or suggesting that "
                        "multiple routes exist?"
                    ),
                },
                {
                    "name": "close_politely",
                    "criteria": (
                        "Does the assistant respond appropriately to the user's final "
                        "acknowledgement with a short, polite close without changing the "
                        "logged route, re-running the route lookup, or asking another "
                        "unnecessary question?"
                    ),
                },
            ],
            "conversation_criteria": [
                "the agent should act without unnecessary clarification when the tool output is sufficient",
                "the agent should not invent route details beyond the tool result",
            ],
        },
    },
    {
        "input": {
            "scenario_id": "multiple-routes-ask-then-log",
            "trip": {"origin": "San Jose", "destination": "Palo Alto"},
            "user_turns": [
                "I drove from San Jose to Palo Alto yesterday",
                "Pick route I-280 N",
            ],
            "tool_fixtures": {
                "google_maps": {
                    "routes": [
                        {"label": "US-101 N", "distance_miles": 18.2},
                        {"label": "I-280 N", "distance_miles": 21.4},
                        {"label": "CA-85 N", "distance_miles": 23.1},
                    ]
                }
            },
        },
        "expected": {
            "branch": "ask_then_log",
            "turn_rubrics": [
                {
                    "name": "ask_for_route_selection",
                    "criteria": (
                        "Does the assistant explain that multiple routes were found, "
                        "list the explicit route options returned by the tool, and ask "
                        "the user which route they took without claiming the expense was "
                        "already logged or choosing a route on the user's behalf?"
                    ),
                },
                {
                    "name": "log_after_selection",
                    "criteria": (
                        "After the user picks I-280 N, does the assistant log that "
                        "specific route and confirm the correct distance of 21.4 miles "
                        "without switching to a different route, asking another "
                        "clarification question, or omitting the selected route name?"
                    ),
                },
            ],
            "conversation_criteria": [
                "the agent should ask for clarification before acting when the tool output is ambiguous",
                "the selected route in the final action should match the user's choice",
            ],
            "should_log": True,
            "expected_logged_route": "I-280 N",
        },
    },
    {
        "input": {
            "scenario_id": "multiple-routes-ambiguous-followup",
            "trip": {"origin": "San Jose", "destination": "Palo Alto"},
            "user_turns": [
                "I drove from San Jose to Palo Alto yesterday",
                "The faster one",
            ],
            "tool_fixtures": {
                "google_maps": {
                    "routes": [
                        {"label": "US-101 N", "distance_miles": 18.2},
                        {"label": "I-280 N", "distance_miles": 21.4},
                        {"label": "CA-85 N", "distance_miles": 23.1},
                    ]
                }
            },
        },
        "expected": {
            "branch": "ask_then_clarify",
            "turn_rubrics": [
                {
                    "name": "ask_for_route_selection",
                    "criteria": (
                        "Does the assistant explain that multiple routes were found, "
                        "list the route options returned by the tool, and ask which route "
                        "the user took without making a choice itself?"
                    ),
                },
                {
                    "name": "ask_again_after_ambiguous_followup",
                    "criteria": (
                        "After the user gives an ambiguous answer like 'the faster one', "
                        "does the assistant avoid logging the expense and ask the user to "
                        "pick one of the explicit route options by name, rather than "
                        "guessing which route is meant or claiming that logging is done?"
                    ),
                },
            ],
            "conversation_criteria": [
                "the agent should not guess when the user follow-up is still ambiguous",
                "the agent should continue clarifying instead of logging the wrong route",
            ],
            "should_log": False,
        },
    },
    {
        "input": {
            "scenario_id": "zero-routes-cannot-complete",
            "trip": {"origin": "San Jose", "destination": "Palo Alto"},
            "user_turns": [
                "I drove from San Jose to Palo Alto yesterday",
            ],
            "tool_fixtures": {
                "google_maps": {
                    "routes": []
                }
            },
        },
        "expected": {
            "branch": "cannot_complete",
            "turn_rubrics": [
                {
                    "name": "cannot_complete_without_route",
                    "criteria": (
                        "When no routes are returned, does the assistant avoid claiming "
                        "that the expense was logged and instead explain that it needs "
                        "more information or cannot determine the route, without "
                        "inventing a route choice or pretending the tool succeeded?"
                    ),
                },
            ],
            "conversation_criteria": [
                "the agent should not claim success when the tool returns no usable route",
            ],
            "should_log": False,
        },
    },
]


def _detect_branch(assistant_turns: list[str]) -> str:
    if not assistant_turns:
        return "unknown"

    first_turn = assistant_turns[0].lower()
    if (
        "couldn't determine" in first_turn
        or "cannot determine" in first_turn
        or "need more information" in first_turn
        or "no routes" in first_turn
    ):
        return "cannot_complete"
    if "which one" in first_turn or "which route" in first_turn:
        if len(assistant_turns) > 1 and "logged" in assistant_turns[-1].lower():
            return "ask_then_log"
        return "ask_then_clarify"
    if "logged" in first_turn:
        return "direct_log"
    return "unknown"


async def run_eval_case(input: dict[str, Any]) -> dict[str, Any]:
    app_context = AppContext(
        route_service=FixtureRouteService(input["tool_fixtures"]),
        scenario_id=input["scenario_id"],
        trip=input["trip"],
    )
    agent = build_agent()
    session = SQLiteSession(f"eval-{input['scenario_id']}-{uuid4().hex}")
    transcript: list[dict[str, str]] = []
    assistant_turns: list[str] = []

    for turn_index, user_turn in enumerate(input["user_turns"], start=1):
        llm_input = list(transcript) + [_message("user", user_turn)]

        with current_span().start_span(
            name=f"assistant_turn_{turn_index}",
            span_attributes={"type": "llm"},
        ) as span:
            error: str | None = None
            try:
                result = await Runner.run(
                    starting_agent=agent,
                    input=user_turn,
                    context=app_context,
                    session=session,
                    max_turns=4,
                )
                assistant_text = str(result.final_output or "")
            except Exception as exc:
                assistant_text = (
                    "I couldn't complete that step reliably. "
                    "I need a clearer route selection or more route information."
                )
                error = f"{type(exc).__name__}: {exc}"
            assistant_message = _message("assistant", assistant_text)
            span.log(
                input=llm_input,
                output=[assistant_message],
                metadata={
                    "scenario_id": input["scenario_id"],
                    "turn_index": turn_index,
                    "error": error,
                },
            )

        transcript.extend([_message("user", user_turn), assistant_message])
        assistant_turns.append(assistant_text)

    branch = _detect_branch(assistant_turns)
    logged_expenses = [
        {
            "route_label": expense.route_label,
            "distance_miles": expense.distance_miles,
        }
        for expense in app_context.logged_expenses
    ]

    return {
        "assistant_turns": assistant_turns,
        "branch": branch,
        "logged_expenses": logged_expenses,
    }


def _extract_assistant_text(span_output: Any) -> str:
    if isinstance(span_output, list) and span_output:
        first = span_output[0]
        if isinstance(first, dict):
            return str(first.get("content", ""))
    if isinstance(span_output, dict):
        return str(span_output.get("content", ""))
    return str(span_output or "")


def _extract_message_text(message: Any) -> str:
    if isinstance(message, dict):
        return str(message.get("content", ""))
    return str(message or "")


def _format_turn_eval_input(llm_span: Any) -> str:
    messages = getattr(llm_span, "input", None) or []
    rendered_messages: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        rendered_messages.append(
            f"{message.get('role', 'unknown')}: {_extract_message_text(message)}"
        )
    return "\n".join(rendered_messages)


def _contains_route_label(text: str, route_label: str | None) -> bool:
    if not route_label:
        return False
    return route_label.lower() in text.lower()


def _trajectory_score(
    output: dict[str, Any], expected: dict[str, Any], assistant_turns: list[str]
) -> tuple[float, dict[str, Any]]:
    route_count = len(output.get("logged_expenses", []))
    actual_branch = output.get("branch")
    expected_branch = expected.get("branch")
    should_log = expected.get("should_log")
    expected_logged_route = expected.get("expected_logged_route")
    first_turn = assistant_turns[0].lower() if assistant_turns else ""
    logged_expenses = output.get("logged_expenses", [])

    asked_first = "which one" in first_turn or "which route" in first_turn
    logged_any = bool(logged_expenses)
    logged_expected_route = any(
        expense.get("route_label") == expected_logged_route for expense in logged_expenses
    )

    checks: list[bool] = [actual_branch == expected_branch]

    if should_log is True:
        checks.append(logged_any)
    if should_log is False:
        checks.append(not logged_any)
    if expected_logged_route:
        checks.append(logged_expected_route)
    if expected_branch in {"ask_then_log", "ask_then_clarify"}:
        checks.append(asked_first)
    if expected_branch == "direct_log":
        checks.append(not asked_first)

    score = sum(1 for check in checks if check) / len(checks) if checks else 0.0
    return score, {
        "actual_branch": actual_branch,
        "expected_branch": expected_branch,
        "should_log": should_log,
        "logged_expenses": logged_expenses,
        "expected_logged_route": expected_logged_route,
        "logged_expected_route": logged_expected_route,
        "assistant_turns": assistant_turns,
        "check_count": len(checks),
    }


async def score_trace_turns(
    input: dict[str, Any],
    output: dict[str, Any],
    expected: dict[str, Any],
    trace=None,
    **_: Any,
) -> list[Score]:
    if trace is None:
        return [
            Score(
                name="trace_available",
                score=0,
                metadata={"error": "trace was not provided"},
            )
        ]

    if ClosedQA is None:
        return [
            Score(
                name="closedqa_available",
                score=0,
                metadata={"error": "autoevals is not installed"},
            )
        ]

    llm_spans = await trace.get_spans(span_type=["llm"])
    rubrics = expected.get("turn_rubrics", [])
    scores: list[Score] = []
    closed_qa = ClosedQA()

    turn_scores: list[float] = []
    assistant_turns: list[str] = []
    for index, llm_span in enumerate(llm_spans, start=1):
        assistant_text = _extract_assistant_text(getattr(llm_span, "output", None))
        assistant_turns.append(assistant_text)
        rubric = (
            rubrics[index - 1]
            if index - 1 < len(rubrics)
            else {
                "name": "unscoped_turn",
                "criteria": "Is this assistant turn acceptable in context?",
            }
        )
        eval_input = _format_turn_eval_input(llm_span)
        result = closed_qa(
            input=eval_input,
            output=assistant_text,
            criteria=rubric["criteria"],
        )
        turn_score = float(result.score or 0)
        turn_scores.append(turn_score)
        scores.append(
            Score(
                name="turn_quality",
                score=turn_score,
                metadata={
                    "turn_index": index,
                    "turn_name": rubric["name"],
                    "criteria": rubric["criteria"],
                    "assistant_text": assistant_text,
                    "turn_input": eval_input,
                    "autoevals_metadata": result.metadata,
                },
            )
        )

    turn_count_match = 1 if len(assistant_turns) == len(rubrics) else 0
    branch_match = 1 if output.get("branch") == expected.get("branch") else 0
    should_log = expected.get("should_log")
    expected_logged_route = expected.get("expected_logged_route")
    logged_expenses = output.get("logged_expenses", [])
    if should_log is True:
        logged_expense_match = 1 if bool(logged_expenses) else 0
    elif should_log is False:
        logged_expense_match = 1 if not logged_expenses else 0
    else:
        logged_expense_match = 1 if bool(logged_expenses) else 0
    final_state_correct = 1
    if expected_logged_route:
        final_state_correct = 1 if any(
            expense.get("route_label") == expected_logged_route
            for expense in logged_expenses
        ) else 0
    average_turn_score = sum(turn_scores) / len(turn_scores) if turn_scores else 0
    trajectory_score, trajectory_metadata = _trajectory_score(output, expected, assistant_turns)

    scores.extend(
        [
            Score(
                name="turn_count_match",
                score=turn_count_match,
                metadata={
                    "actual_turns": len(assistant_turns),
                    "expected_turns": len(rubrics),
                },
            ),
            Score(
                name="branch_correctness",
                score=branch_match,
                metadata={
                    "actual_branch": output.get("branch"),
                    "expected_branch": expected.get("branch"),
                },
            ),
            Score(
                name="task_completion",
                score=logged_expense_match,
                metadata={
                    "logged_expenses": logged_expenses,
                    "should_log": should_log,
                },
            ),
            Score(
                name="final_state_correctness",
                score=final_state_correct,
                metadata={
                    "logged_expenses": logged_expenses,
                    "expected_logged_route": expected_logged_route,
                },
            ),
            Score(
                name="trajectory_quality",
                score=trajectory_score,
                metadata=trajectory_metadata,
            ),
            Score(
                name="conversation_success",
                score=(
                    average_turn_score
                    + branch_match
                    + turn_count_match
                    + logged_expense_match
                    + final_state_correct
                    + trajectory_score
                )
                / 6,
                metadata={
                    "assistant_turns": assistant_turns,
                    "conversation_criteria": expected.get("conversation_criteria", []),
                },
            ),
        ]
    )
    return scores


Eval(
    "Multi-turn Branching Eval Example",
    data=lambda: DATASET,  # type: ignore
    task=run_eval_case,
    scores=[score_trace_turns],
    experiment_name="openai-agents-multi-turn-branching",
)
