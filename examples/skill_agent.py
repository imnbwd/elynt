import asyncio
import os
from pathlib import Path

from elynt import Agent, AgentRuntime, OpenAICompatibleProvider, SkillRegistry

SKILLS_DIR = Path(__file__).resolve().parent / "skills"


async def main() -> None:
    async with OpenAICompatibleProvider(
        "gpt-4o-mini", api_key=os.environ["OPENAI_API_KEY"]
    ) as provider:
        runtime = AgentRuntime(
            model=provider,
            skill_registry=SkillRegistry([SKILLS_DIR]),
        )
        agent = Agent(
            name="research-assistant",
            instructions="Help the user research topics carefully.",
            skills=["research"],
        )
        result = await runtime.run(agent, "Create a research plan for a new topic.")
        print(result.output)


if __name__ == "__main__":
    asyncio.run(main())
