import asyncio
import os
from pathlib import Path

from elynt import Agent, AgentRuntime
from elynt.memory import SQLiteMemoryStore
from elynt.models import OpenAICompatibleProvider

DATA_DIR = Path(__file__).resolve().parent / "data"


async def main() -> None:
    memory = SQLiteMemoryStore(DATA_DIR / "elynt.db")
    async with OpenAICompatibleProvider(
        "gpt-4o-mini", api_key=os.environ["OPENAI_API_KEY"]
    ) as provider:
        runtime = AgentRuntime(model=provider, memory_store=memory)
        scope = "demo:project"
        await runtime.remember(
            "The project uses Python 3.12 and uv.",
            {"source": "example"},
            scope=scope,
        )
        agent = Agent(
            name="project-assistant",
            instructions="Answer questions using relevant project context.",
            memory=True,
        )
        result = await runtime.run(
            agent, "Which Python version does the project use?", memory_scope=scope
        )
        print(result.output)


if __name__ == "__main__":
    asyncio.run(main())
