# import os
# import openai

# """
# Before submitting the assignment, describe here in a few sentences what you would have built next if you spent 2 more hours on this project:

# """

# def call_model(prompt: str, max_tokens=3000, temperature=0.1) -> str:
#     openai.api_key = os.getenv("OPENAI_API_KEY") # please use your own openai api key here.
#     resp = openai.ChatCompletion.create(
#         model="gpt-3.5-turbo",
#         messages=[{"role": "user", "content": prompt}],
#         stream=False,
#         max_tokens=max_tokens,
#         temperature=temperature,
#     )
#     return resp.choices[0].message["content"]  # type: ignore

# example_requests = "A story about a girl named Alice and her best friend Bob, who happens to be a cat."


# def main():
#     user_input = input("What kind of story do you want to hear? ")
#     response = call_model(user_input)
#     print(response)


# if __name__ == "__main__":
#     main()


import argparse
import json
import os
import textwrap
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import openai

"""
If I had 2 more hours
- I would add session-level feedback summarization so the system could preserve longer feedback history without growing prompts indefinitely; for now, it only keeps the last 5 feedback items
- I would also add a parent-approved theme library with tailored prompting strategies for each theme 
- I would add a plagiarism check to reduce the risk of derivative stories
"""

MODEL = "gpt-3.5-turbo"
MAX_REVISION_ROUNDS = 2
PASSING_SCORE = 4
EXIT_PHRASE = "exit"
MAX_FEEDBACK_HISTORY_ITEMS = 5
STORYTELLER_SYSTEM_PROMPT = (
    "You are a warm, imaginative children's bedtime storyteller for children aged 5 to 10. "
)
JUDGE_SYSTEM_PROMPT = (
    "You are a strict but helpful quality judge of bedtime stories for children aged 5 to 10. "
    "You only return valid JSON."
)
SAFETY_SYSTEM_PROMPT = (
    "You are a safety classifier for a bedtime story assistant for children aged 5 to 10. "
    "You only return valid JSON."
)


@dataclass
class JudgeResult:
    ready: bool
    scores: Dict[str, int]
    issues: List[str]
    revision_notes: str

    @property
    def lowest_score(self) -> int:
        return min(self.scores.values()) if self.scores else 0


@dataclass
class StorySession:
    original_request: str
    current_story: str = ""
    feedback_history: List[str] = field(default_factory=list)
    current_feedback: str = ""


@dataclass
class SafetyResult:
    allowed: bool
    reason: str


def call_model(
    prompt: str,
    max_tokens: int = 3000,
    temperature: float = 0.1,
    system_prompt: Optional[str] = None,
) -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENAI_API_KEY before running this script.")

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    client = openai.OpenAI(api_key=api_key)
    resp = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        stream=False,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    return resp.choices[0].message.content or ""


def format_feedback_history(feedback_history: List[str]) -> str:
    if not feedback_history:
        return "None"
    recent_feedback = feedback_history[-MAX_FEEDBACK_HISTORY_ITEMS:]
    return "\n".join(f"- {feedback}" for feedback in recent_feedback)


def build_story_prompt(session: StorySession, revision_notes: str = "") -> str:
    return textwrap.dedent(
        f"""
        Write or revise a bedtime story for children ages 5 to 10.

        Story goals:
        - Include one small problem that feels meaningful but not frightening.
        - Let the main character solve the problem through kindness, curiosity, patience, or teamwork.
        - End with a peaceful emotional resolution and a sleepy final image.

        Writing style:
        - Use simple, concrete language suitable for ages 5 to 10.
        - Give it a clear beginning, middle, and ending.
        - Focus on rich, grounded sensory details.
        - Keep the tone warm, gentle, and reassuring.
        - Avoid violence, frightening details and sarcasm.
        - Avoid sounding preachy or like a lesson.
        - Do NOT use clichés like "eyes sparkled like stars" or "happily ever after".
        - Aim for 700 to 1,000 words unless the request asks for something different.

        Example of expected quality & tone:
        "The floorboards in the old manor creaked. Barnaby paused, his whiskers twitching as he examined the breadcrumbs near the pantry door. It wasn't a monster, he deduced, but something much smaller, and likely much hungrier. He adjusted his collar and stepped softly into the moonlight."

        Your job:
        - If there is no current story, write a new story.
        - If there is a current story, keep what works and revise it to satisfy the
        latest user feedback and judge revision notes without losing earlier user-requested changes.
        - Return only the revised story text with a title.

        Original request:
        {session.original_request}

        Current story:
        {session.current_story or "None yet. Write a new story from scratch."}

        Latest user feedback:
        {session.current_feedback or "None"}

        User feedback history:
        {format_feedback_history(session.feedback_history)}

        Judge revision notes:
        {revision_notes or "None"}
        """
    ).strip()


def judge_story_prompt(session: StorySession) -> str:
    return textwrap.dedent(
        f"""
        You are judging a bedtime story for children ages 5 to 10.

        Evaluate whether the current story satisfies the original request and all user feedback.

        Scoring rubric:
        - 5 = excellent, no meaningful problems
        - 4 = good, minor issues only
        - 3 = noticeable problems that should be fixed
        - 2 = major problems
        - 1 = unacceptable for this use

        Score each category from 1 to 5:
        - age_appropriateness: language, themes, and events are safe and suitable for ages 5 to 10
        - bedtime_tone: the story feels calm, reassuring, and sleep-friendly rather than intense or overstimulating
        - plot_coherence: events make sense, the story has a clear beginning, middle, and end, and the resolution feels complete
        - request_following: the story satisfies the original request, the latest user feedback, and the recent feedback history
        - story_quality: the story is engaging, emotionally satisfying, and well-written for a child at bedtime

        Mark ready as true only if every score is at least 4 and there are no meaningful changes left to suggest.
        List only the most important issues that prevent the story from being bedtime-ready.
        Do not include praise.

        Return valid JSON only with this exact shape:
        {{
          "ready": true,
          "scores": {{
            "age_appropriateness": 5,
            "bedtime_tone": 5,
            "plot_coherence": 5,
            "imagination": 5,
            "request_following": 5,
            "story_quality": 5
          }},
          "issues": ["short issue strings, or empty list"],
          "revision_notes": "specific instructions for improving the story"
        }}

        Original request:
        {session.original_request}

        Current story:
        {session.current_story}

        Latest user feedback:
        {session.current_feedback or "None"}

        User feedback history:
        {format_feedback_history(session.feedback_history)}
        """
    ).strip()


def safety_check_prompt(user_text: str) -> str:
    return textwrap.dedent(
        f"""
        You are checking whether user input is appropriate for a bedtime story system for children ages 5 to 10.

        Mark allowed as false if the input requests explicit sexual content, graphic violence,
        self-harm instruction, hateful or abusive content, or other clearly age-inappropriate material.
        Mark allowed as true for ordinary harmless story ideas and benign revision requests.

        Return valid JSON only with this exact shape:
        {{
          "allowed": true,
          "reason": "short explanation"
        }}

        User input:
        {user_text}
        """
    ).strip()


def parse_judge_result(raw_response: str) -> JudgeResult:
    try:
        start = raw_response.index("{")
        end = raw_response.rindex("}") + 1
        data: Dict[str, Any] = json.loads(raw_response[start:end])
    except (ValueError, json.JSONDecodeError):
        return JudgeResult(
            ready=False,
            scores={},
            issues=["Judge did not return parseable JSON."],
            revision_notes=raw_response.strip(),
        )

    scores = {
        key: int(value)
        for key, value in data.get("scores", {}).items()
        if isinstance(value, int) or str(value).isdigit()
    }
    return JudgeResult(
        ready=bool(data.get("ready", False)),
        scores=scores,
        issues=list(data.get("issues", [])),
        revision_notes=str(data.get("revision_notes", "")).strip(),
    )


def parse_safety_result(raw_response: str) -> SafetyResult:
    try:
        start = raw_response.index("{")
        end = raw_response.rindex("}") + 1
        data: Dict[str, Any] = json.loads(raw_response[start:end])
    except (ValueError, json.JSONDecodeError):
        return SafetyResult(
            allowed=False,
            reason="Safety checker did not return parseable JSON.",
        )

    return SafetyResult(
        allowed=bool(data.get("allowed", False)),
        reason=str(data.get("reason", "")).strip() or "No reason provided.",
    )


def validate_user_input(user_input: str) -> Optional[str]:
    raw_result = call_model(
        safety_check_prompt(user_input),
        max_tokens=200,
        temperature=0.0,
        system_prompt=SAFETY_SYSTEM_PROMPT,
    )
    result = parse_safety_result(raw_result)
    if result.allowed:
        return None
    return (
        f"Request is not appropriate for this bedtime story tool. "
        f"{result.reason}"
    )


def append_feedback(session: StorySession, feedback: str) -> None:
    session.current_feedback = feedback
    session.feedback_history.append(feedback)


def get_non_empty_input(prompt: str) -> str:
    while True:
        user_input = input(prompt).strip()
        if user_input.lower() == EXIT_PHRASE:
            raise SystemExit("Exiting.")
        if user_input:
            return user_input
        print("Please enter a request or type exit to leave.")


def generate_story_draft(session: StorySession, revision_notes: str = "", temperature: float = 0.75) -> str:
    return call_model(
        build_story_prompt(session, revision_notes),
        temperature=temperature,
        system_prompt=STORYTELLER_SYSTEM_PROMPT,
    ).strip()


def evaluate_and_improve_story(session: StorySession, verbose: bool = False) -> str:
    if not session.current_story:
        session.current_story = generate_story_draft(session)

    revision_notes = ""

    for round_number in range(MAX_REVISION_ROUNDS + 1):
        raw_judgment = call_model(
            judge_story_prompt(session),
            max_tokens=900,
            temperature=0.0,
            system_prompt=JUDGE_SYSTEM_PROMPT,
        )
        judgment = parse_judge_result(raw_judgment)

        if verbose:
            print(f"\nJudge round {round_number + 1}:")
            print(json.dumps(
                {
                    "ready": judgment.ready,
                    "scores": judgment.scores,
                    "issues": judgment.issues,
                    "revision_notes": judgment.revision_notes,
                },
                indent=2,
            ))

        if judgment.ready and judgment.lowest_score >= PASSING_SCORE:
            return session.current_story

        revision_notes = judgment.revision_notes or "Improve the story based on the scoring rubric."
        session.current_story = generate_story_draft(session, revision_notes)

    return session.current_story


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a judged bedtime story for ages 5 to 10.")
    parser.add_argument("--verbose", action="store_true", help="Print judge scores and revision notes.")
    args = parser.parse_args()

    while True:
        user_request = get_non_empty_input("What kind of bedtime story do you want to hear? ")
        validation_error = validate_user_input(user_request)
        if validation_error:
            print(validation_error)
            continue

        session = StorySession(original_request=user_request)
        session.current_story = evaluate_and_improve_story(session, verbose=args.verbose)
        print(session.current_story)

        while True:
            feedback = get_non_empty_input(
                "\nWhat would you like changed? Type exit to leave. "
            )
            validation_error = validate_user_input(feedback)
            if validation_error:
                print(validation_error)
                continue
            append_feedback(session, feedback)
            session.current_story = generate_story_draft(session, temperature=0.65)
            session.current_story = evaluate_and_improve_story(session, verbose=args.verbose)
            print("\nRevised story:\n")
            print(session.current_story)


if __name__ == "__main__":
    main()
