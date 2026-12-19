"""Run with python -m examples.harvie_like. All data and tools are local."""

from pydantic import BaseModel

from harness_kit import Approval, InMemoryLookup, Memory, PersonalHarness, ResearchHarness
from harness_kit import SearchHit, Tool


class Meeting(BaseModel):
    recipient: str
    time: str


def model(request):
    match request.stage:
        case "personal.triage":
            return {"mode": "action", "tools": ["invite"], "memory": ["persona"]}
        case "personal.next":
            return {
                "kind": "tool",
                "tool": "invite",
                "arguments": {"recipient": "Alex", "time": "09:00"},
            }
        case "research.plan":
            return {"queries": ["studio hours"]}
        case "research.assess":
            return {
                "claims": [
                    {
                        "text": "The studio opens at 09:00.",
                        "evidence": [{"source_id": "S1", "quote": "Opens at 09:00."}],
                    }
                ],
                "conflicts": [],
                "gaps": [],
            }
        case "research.verify":
            return {"supported": [0], "confirmed_conflicts": []}
        case _:
            raise ValueError(request.stage)


def search(query: str) -> list[SearchHit]:
    return (
        [
            SearchHit(
                url="https://studio.example/hours", title="Studio hours", text="Opens at 09:00."
            )
        ]
        if "studio" in query
        else []
    )


def main() -> None:
    caller = {"user_id": "demo", "session_id": "studio"}
    sent: list[Meeting] = []

    def simulate_invite(meeting: Meeting) -> dict:
        sent.append(meeting)
        return {"simulated": True, "meeting": meeting.model_dump()}

    storage = InMemoryLookup(
        [
            Memory(
                user_id="demo",
                kind="persona",
                text="I prefer morning meetings.",
                provenance="demo profile",
            )
        ]
    )
    assistant = PersonalHarness(
        model,
        memory=storage,
        write_tools=[Tool("invite", "Record a simulated invitation", Meeting, simulate_invite)],
    )
    research = ResearchHarness(model, search)
    report = research.run("When does the studio open?")
    assert report.claims, report.model_dump()
    print(report.answer, report.sources[0].url)
    result = assistant.run("Invite Alex to meet when the studio opens at 09:00.", **caller)
    assert not sent and result.status == "awaiting_approval"
    proposal = result.pending_actions[0]
    print("Review proposal", proposal.arguments)

    # Treat this literal approval as a simulated click by the host application.
    result = assistant.resume(
        result.run_id,
        **caller,
        approval=Approval(action_id=proposal.id, digest=proposal.digest, decision="approve"),
    )
    assert sent and result.completed_actions[0].status == "succeeded"
    print(result.answer, result.completed_actions[0].observation)
    print(result.metrics.model_dump())


if __name__ == "__main__":
    main()
