import asyncio
import os

from elynt import Agent, AgentRuntime, OpenAICompatibleProvider


async def main() -> None:
    async with OpenAICompatibleProvider(
        model="gpt-4o-mini",
        api_key=os.environ["OPENAI_API_KEY"],
    ) as provider:
        runtime = AgentRuntime(model=provider)
        agent = Agent(
            name="assistant",
            instructions="You are a helpful, concise assistant.",
        )
        result = await runtime.run(agent, "Explain what an Agent Runtime does.")
        print(result.output)


if __name__ == "__main__":
    asyncio.run(main())
