"""Example: Using Tree of Thoughts for route optimization.

This example demonstrates how to use the Tree of Thoughts pattern
to explore multiple reasoning paths and find the best route.

Tree of Thoughts is like a chess engine - it considers multiple
strategies simultaneously and picks the best one.
"""

import asyncio
import json
from datetime import datetime

from src.services.llm_agent import AgenticLLM


async def basic_example():
    """Basic example: Compare ToT vs standard optimization."""
    print("=" * 70)
    print("Tree of Thoughts vs Standard Optimization")
    print("=" * 70)

    llm = AgenticLLM()

    origin = "South Arlington, VA"
    destination = "Reston, VA"
    time = datetime(2026, 1, 10, 8, 0)  # Friday morning rush hour

    # Method 1: Standard single-path reasoning
    print("\n📍 Method 1: Standard Optimization (single reasoning path)")
    print("-" * 70)

    standard_result = await llm.optimize_route(origin, destination, time)

    print(f"Recommendation: {standard_result.get('recommendation', {}).get('route_type')}")
    print(f"Method: {standard_result.get('method', 'standard')}")
    print(f"Iterations: {standard_result.get('iterations_used', 'N/A')}")

    # Method 2: Tree of Thoughts (multi-path exploration)
    print("\n🌳 Method 2: Tree of Thoughts (explores 3 reasoning paths)")
    print("-" * 70)

    tot_result = await llm.optimize_route_with_tree_of_thoughts(
        origin=origin,
        destination=destination,
        current_time=time,
        max_paths=3,  # Explore 3 different priorities
        max_depth=4,  # Up to 4 thinking steps per path
        beam_width=2,  # Keep top 2 paths at each level
    )

    print(f"Recommendation: {tot_result.get('recommendation', {}).get('route_type')}")
    print(f"Method: {tot_result.get('method')}")
    print(f"Best Path: {tot_result.get('best_path_id')}")
    print(f"Paths Explored: {tot_result.get('total_paths_explored')}")
    print(f"Path Score: {tot_result.get('path_score', 0):.2f}")

    # Show reasoning chain
    print("\n🧠 Reasoning Chain (Thoughts):")
    for i, thought in enumerate(tot_result.get("thoughts", [])):
        print(f"  {i + 1}. {thought['content']}")
        print(f"     Priority: {thought['priority']} | Score: {thought['score']:.2f}")

    # Show all paths explored
    print("\n📊 All Paths Explored:")
    for path_summary in tot_result.get("all_paths", []):
        print(f"  - {path_summary['path_id']}: {path_summary['status']}")
        print(f"    Priority: {path_summary['priority']}")
        print(
            f"    Thoughts: {path_summary['num_thoughts']} | Score: {path_summary['total_score']:.2f}"
        )

    return standard_result, tot_result


async def rainy_day_example():
    """Example: ToT handles complex trade-offs (rain + delays)."""
    print("\n" + "=" * 70)
    print("Complex Scenario: Rainy Day with Metro Delays")
    print("=" * 70)

    llm = AgenticLLM()

    # Rainy Friday morning with potential metro delays
    time = datetime(2026, 1, 10, 8, 0)

    print("\nScenario:")
    print("  - Time: Friday 8:00 AM (rush hour)")
    print("  - Weather: Rainy (eliminates bike option)")
    print("  - Metro: Potential delays on Silver Line")
    print("  - Traffic: Expected I-66 congestion")

    result = await llm.optimize_route_with_tree_of_thoughts(
        origin="South Arlington, VA",
        destination="Reston, VA",
        current_time=time,
        max_paths=3,
    )

    print(f"\n✅ Best Recommendation: {result['recommendation'].get('route_type')}")
    print(f"Reasoning: {result['recommendation'].get('reasoning')}")
    print(f"Confidence: {result['recommendation'].get('confidence')}")

    print("\n🌳 How ToT Explored Different Priorities:")
    for path in result.get("all_paths", []):
        print(f"\n  Path: {path['path_id']}")
        print(f"    Priority: {path['priority']}")
        print(f"    Status: {path['status']}")
        print(f"    Final Score: {path['total_score']:.2f}")

    return result


async def tuning_example():
    """Example: Tuning ToT parameters for different scenarios."""
    print("\n" + "=" * 70)
    print("Tuning Tree of Thoughts Parameters")
    print("=" * 70)

    llm = AgenticLLM()
    origin = "South Arlington, VA"
    destination = "Reston, VA"
    time = datetime(2026, 1, 10, 8, 0)

    # Configuration 1: Quick decision (fewer paths, less depth)
    print("\n⚡ Configuration 1: Quick Decision")
    print("  max_paths=2, max_depth=2, beam_width=1")

    result_quick = await llm.optimize_route_with_tree_of_thoughts(
        origin=origin,
        destination=destination,
        current_time=time,
        max_paths=2,  # Only 2 initial paths
        max_depth=2,  # Only 2 thinking steps
        beam_width=1,  # Keep only best path
    )

    print(f"  Result: {result_quick['recommendation'].get('route_type')}")
    print(f"  Paths explored: {result_quick['total_paths_explored']}")

    # Configuration 2: Thorough exploration (more paths, more depth)
    print("\n🔍 Configuration 2: Thorough Exploration")
    print("  max_paths=4, max_depth=5, beam_width=3")

    result_thorough = await llm.optimize_route_with_tree_of_thoughts(
        origin=origin,
        destination=destination,
        current_time=time,
        max_paths=4,  # Explore 4 different priorities
        max_depth=5,  # Up to 5 thinking steps
        beam_width=3,  # Keep top 3 paths
    )

    print(f"  Result: {result_thorough['recommendation'].get('route_type')}")
    print(f"  Paths explored: {result_thorough['total_paths_explored']}")

    # Configuration 3: Balanced (default)
    print("\n⚖️  Configuration 3: Balanced (Default)")
    print("  max_paths=3, max_depth=4, beam_width=2")

    result_balanced = await llm.optimize_route_with_tree_of_thoughts(
        origin=origin,
        destination=destination,
        current_time=time,
        # Using defaults
    )

    print(f"  Result: {result_balanced['recommendation'].get('route_type')}")
    print(f"  Paths explored: {result_balanced['total_paths_explored']}")

    print("\n💡 Tuning Guidance:")
    print("  - Quick decisions: Use max_paths=2, max_depth=2 (faster, less thorough)")
    print("  - Important decisions: Use max_paths=4, max_depth=5 (slower, more thorough)")
    print("  - Most cases: Use defaults (good balance)")


async def save_exploration_results():
    """Example: Save ToT exploration results for analysis."""
    print("\n" + "=" * 70)
    print("Saving Tree of Thoughts Exploration Results")
    print("=" * 70)

    llm = AgenticLLM()

    result = await llm.optimize_route_with_tree_of_thoughts(
        origin="South Arlington, VA",
        destination="Reston, VA",
        current_time=datetime(2026, 1, 10, 8, 0),
    )

    # Save full exploration to JSON
    output_file = "tot_exploration_results.json"

    with open(output_file, "w") as f:
        json.dump(result, f, indent=2, default=str)

    print(f"\n✅ Saved exploration results to: {output_file}")
    print("\nResult includes:")
    print("  - Final recommendation")
    print("  - All reasoning paths explored")
    print("  - Thought chains for each path")
    print("  - Tool results gathered")
    print("  - Scores and confidence levels")

    print("\n📊 Quick Stats:")
    print(f"  Best path: {result['best_path_id']}")
    print(f"  Paths explored: {result['total_paths_explored']}")
    print(f"  Thoughts in best path: {len(result['thoughts'])}")
    print(f"  Tools used: {len(result.get('tool_results', {}))}")


async def main():
    """Run all examples."""
    print("\n" + "🌳" * 35)
    print("Tree of Thoughts Examples")
    print("🌳" * 35)

    try:
        # Example 1: Basic comparison
        await basic_example()

        # Example 2: Complex scenario
        await rainy_day_example()

        # Example 3: Parameter tuning
        await tuning_example()

        # Example 4: Save results
        await save_exploration_results()

        print("\n" + "=" * 70)
        print("✅ All examples completed successfully!")
        print("=" * 70)

    except Exception as e:
        print(f"\n❌ Error running examples: {e}")
        print("\nNote: These examples require:")
        print("  1. Ollama running locally (http://localhost:11434)")
        print("  2. A model installed (e.g., llama2)")
        print("  3. Environment variables configured (.env file)")


if __name__ == "__main__":
    asyncio.run(main())
