from benchmarks.run import run_suite


async def test_offline_benchmark_scenarios_and_directional_regressions():
    results = await run_suite(repeats=1)
    assert len(results) == 7
    assert all(item["success"] for item in results)
    variants = {(item["scenario"], item["variant"]): item for item in results}
    assert (
        variants["tool_selection", "dynamic"]["estimated_tokens"]
        < variants["tool_selection", "static"]["estimated_tokens"]
    )
    assert (
        variants["long_history", "capped"]["estimated_tokens"]
        < variants["long_history", "uncapped"]["estimated_tokens"]
    )
