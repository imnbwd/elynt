import asyncio
import os

from elynt import Agent, AgentRuntime, OpenAICompatibleProvider, tool


@tool
def multiply(left: int, right: int) -> int:
    """Multiply two integers."""
    return left * right


async def main() -> None:
    async with OpenAICompatibleProvider(
        model="gpt-4o-mini",
        api_key=os.environ["OPENAI_API_KEY"],
    ) as provider:
        runtime = AgentRuntime(model=provider)
        agent = Agent(
            name="calculator",
            instructions="You are a concise assistant. Use tools for arithmetic.",
            tools=[multiply],
        )
        result = await runtime.run(agent, "What is 23 multiplied by 19?")
        print(result.output)


if __name__ == "__main__":
    asyncio.run(main())
