"""Interactive cycling training research agent.

Usage:  pixi run agent          (or: python main.py)
Types cycling-training questions in, exits with `exit`, `quit`, or Ctrl-D.
"""

import asyncio

from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import AIMessage, AIMessageChunk  # noqa: E402

from agents import research_agent  # noqa: E402

BANNER = """
LegSmoker Research — local cycling-training research agent
Tools: web_search · fetch_article · search_papers · get_paper_details
Type a question, or 'exit' to quit.
"""

PROMPT = "research> "
QUIT = {"exit", "quit", "q"}


def _brief(args: dict, limit: int = 80) -> str:
    return ", ".join(
        f"{k}={v!r}"[:limit] for k, v in args.items() if k != "max_results" and k != "min_year" and k != "full"
    )[:200]


async def run_turn(agent, history: list[dict], question: str) -> str:
    """Run one agent turn with streaming; returns the final assistant text."""
    print()
    reply_parts: list[str] = []
    async for mode, chunk in agent.astream(
        {"messages": history + [{"role": "user", "content": question}]},
        stream_mode=["messages", "updates"],
    ):
        if mode == "updates":
            for _node, update in (chunk or {}).items():
                for msg in update.get("messages", []):
                    tool_calls = getattr(msg, "tool_calls", None)
                    if tool_calls:
                        for tc in tool_calls:
                            print(f"  ⚙ {tc['name']}({_brief(tc.get('args', {}))})", flush=True)
        elif mode == "messages":
            msg, meta = (chunk if isinstance(chunk, tuple) and len(chunk) == 2 else (chunk, {}))
            if isinstance(msg, AIMessageChunk):
                content = msg.content
                if isinstance(content, str) and content and (meta or {}).get("langgraph_node") == "model":
                    print(content, end="", flush=True)
                    reply_parts.append(content)
            # note: plain AIMessage from the 'updates' stream is printed there instead

    # Fallback: if streaming yielded nothing (e.g. node metadata mismatch), run without stream
    if not reply_parts:
        result = await agent.ainvoke({"messages": history + [{"role": "user", "content": question}]})
        for msg in result["messages"]:
            if isinstance(msg, AIMessage) and msg.content:
                if msg.tool_calls:
                    for tc in msg.tool_calls:
                        print(f"  ⚙ {tc['name']}({_brief(tc.get('args', {}))})")
                else:
                    print(msg.content)
        reply_parts = [m.content for m in result["messages"] if isinstance(m, AIMessage) and m.content and not m.tool_calls]

    return "".join(reply_parts).strip()


async def main() -> None:
    print(__doc__)
    print(BANNER)
    agent = research_agent.build_agent()
    history: list[dict] = []
    while True:
        try:
            question = input(PROMPT).strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye.")
            return
        if not question:
            continue
        if question.lower() in QUIT:
            print("bye.")
            return
        try:
            answer = await run_turn(agent, history, question)
        except KeyboardInterrupt:
            print("\n[interrupted]")
            continue
        except Exception as e:  # noqa: BLE001 - surface transport/LLM errors in the REPL
            print(f"error: {type(e).__name__}: {e}")
            continue
        if answer:
            history.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
