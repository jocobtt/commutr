"""Example: Using ReAct pattern with structured tracing.

This example demonstrates the polished ReAct implementation with:
- Explicit Observation → Thought → Action format
- Structured trajectory logging
- Analysis and visualization of reasoning chains
"""

import asyncio
import json
from datetime import datetime
from pathlib import Path

from src.services.llm_agent import AgenticLLM
from src.services.react_tracer import analyze_trajectories, load_trajectory


async def basic_react_example():
    """Basic example: ReAct with tracing enabled."""
    print("=" * 70)
    print("ReAct Pattern with Structured Tracing")
    print("=" * 70)

    llm = AgenticLLM()

    origin = "South Arlington, VA"
    destination = "Reston, VA"
    time = datetime(2026, 1, 10, 8, 0)

    print("\n📍 Running route optimization with ReAct tracing...")
    print(f"Route: {origin} → {destination}")
    print(f"Time: {time.strftime('%I:%M %p, %A')}")

    # Run with tracing enabled (default)
    result = await llm.optimize_route(
        origin=origin,
        destination=destination,
        current_time=time,
        enable_tracing=True,  # Enable structured ReAct tracing
    )

    print("\n✅ Recommendation:")
    print(f"  Route: {result['recommendation'].get('route_type')}")
    print(f"  Reasoning: {result['recommendation'].get('reasoning')}")
    print(f"  Confidence: {result['recommendation'].get('confidence')}")

    # Show ReAct trajectory info
    if "react_trajectory" in result:
        traj_info = result["react_trajectory"]
        print("\n🔍 ReAct Trajectory:")
        print(f"  Task ID: {traj_info['task_id']}")
        print(f"  Steps: {traj_info['num_steps']}")
        print(f"  Avg Confidence: {traj_info['avg_confidence']:.2f}")
        print(f"  Saved to: {traj_info['saved_to']}")

        return traj_info["saved_to"]

    return None


async def view_trajectory_details(filepath: str):
    """Load and view detailed trajectory."""
    print("\n" + "=" * 70)
    print("Detailed Trajectory View")
    print("=" * 70)

    if not filepath or not Path(filepath).exists():
        print("❌ Trajectory file not found")
        return

    # Load trajectory
    trajectory = load_trajectory(filepath)

    print(f"\n📋 Task: {trajectory.task_description}")
    print(f"Status: {'✅ Success' if trajectory.success else '❌ Failed'}")
    print(f"Steps: {len(trajectory.steps)}\n")

    # Show each step with Observation → Thought → Action format
    for step in trajectory.steps:
        print("-" * 70)
        print(f"Step {step.step_number}:")
        print(f"  📊 OBSERVATION: {step.observation}")
        print(f"  💭 THOUGHT: {step.thought}")
        print(f"  🎯 ACTION: {step.action or 'CONCLUDE'}")
        if step.reasoning:
            print(f"  📝 REASONING: {step.reasoning}")
        print(f"  ⭐ CONFIDENCE: {step.confidence:.2f}")

    # Show final recommendation
    if trajectory.final_recommendation:
        print("\n" + "=" * 70)
        print("FINAL RECOMMENDATION:")
        print(json.dumps(trajectory.final_recommendation, indent=2))

    # Show reflection if available
    if trajectory.reflection:
        print("\n" + "=" * 70)
        print("REFLECTION:")
        print(json.dumps(trajectory.reflection, indent=2))


async def compare_with_without_tracing():
    """Compare performance with/without tracing."""
    print("\n" + "=" * 70)
    print("Performance Comparison: With vs Without Tracing")
    print("=" * 70)

    llm = AgenticLLM()
    origin = "South Arlington, VA"
    destination = "Reston, VA"
    time = datetime(2026, 1, 10, 8, 0)

    # Without tracing
    print("\n⚡ Running WITHOUT tracing...")
    import time as time_module

    start = time_module.time()

    result_no_trace = await llm.optimize_route(origin, destination, time, enable_tracing=False)

    duration_no_trace = time_module.time() - start
    print(f"  Duration: {duration_no_trace:.2f}s")
    print(f"  Recommendation: {result_no_trace['recommendation'].get('route_type')}")

    # With tracing
    print("\n📊 Running WITH tracing...")
    start = time_module.time()

    result_with_trace = await llm.optimize_route(origin, destination, time, enable_tracing=True)

    duration_with_trace = time_module.time() - start
    print(f"  Duration: {duration_with_trace:.2f}s")
    print(f"  Recommendation: {result_with_trace['recommendation'].get('route_type')}")
    print(f"  Trajectory steps: {result_with_trace['react_trajectory']['num_steps']}")

    # Compare
    overhead = ((duration_with_trace - duration_no_trace) / duration_no_trace) * 100
    print(f"\n📈 Overhead: {overhead:.1f}%")
    print("   (Tracing adds minimal overhead - mostly just JSON serialization)")


async def analyze_multiple_trajectories():
    """Analyze patterns across multiple trajectories."""
    print("\n" + "=" * 70)
    print("Analyzing Multiple Trajectories")
    print("=" * 70)

    llm = AgenticLLM()

    # Generate multiple trajectories with different scenarios
    scenarios = [
        ("Morning Rush", datetime(2026, 1, 10, 8, 0)),
        ("Evening Rush", datetime(2026, 1, 10, 17, 30)),
        ("Off-Peak", datetime(2026, 1, 10, 10, 0)),
        ("Weekend", datetime(2026, 1, 11, 11, 0)),
    ]

    print("\n🔄 Generating trajectories for different scenarios...")
    for name, time in scenarios:
        print(f"  - {name}: {time.strftime('%I:%M %p, %A')}")
        await llm.optimize_route(
            "South Arlington, VA",
            "Reston, VA",
            current_time=time,
            enable_tracing=True,
        )

    # Analyze all trajectories
    print("\n📊 Analyzing all trajectories...")
    analysis = analyze_trajectories()

    if "error" not in analysis:
        print(f"\nTotal trajectories: {analysis['total_trajectories']}")
        print(f"Success rate: {analysis['success_rate']:.1%}")
        print(f"Average steps: {analysis['avg_steps']:.1f}")
        print(f"Average confidence: {analysis['avg_confidence']:.2f}")

        print("\n🎯 Most common actions:")
        for action, count in analysis["most_common_actions"]:
            print(f"  - {action}: {count} times")
    else:
        print(f"❌ {analysis['error']}")


async def custom_tracing_example():
    """Example: Custom tracing with manual control."""
    print("\n" + "=" * 70)
    print("Custom Tracing with Manual Control")
    print("=" * 70)

    from src.services.react_tracer import ReActTracer

    # Create custom tracer
    tracer = ReActTracer(auto_save=True, output_dir="data/custom_trajectories")

    # Start trajectory
    trajectory = tracer.start_trajectory(
        task_id="custom_route_001",
        task_description="Find best route during rain + delays",
        scenario="complex",
        priority="reliability",
    )

    print("\n📝 Manually logging ReAct steps...")

    # Step 1
    tracer.log_step(
        observation="User needs route during morning rush hour",
        thought="Should check weather first - rain affects bike viability",
        action="get_weather",
        reasoning="Weather is critical factor for bike vs metro decision",
        confidence=0.9,
    )

    # Simulate weather check
    print("  Step 1: Check weather → Rainy")

    # Step 2
    tracer.log_step(
        observation="Weather: Heavy rain, 90% precipitation",
        thought="Rain eliminates bike option, should check metro status",
        action="get_transit_delays",
        reasoning="Metro is most likely option in rain",
        confidence=0.85,
    )

    # Simulate metro check
    print("  Step 2: Check metro → Minor delays")

    # Step 3
    tracer.log_step(
        observation="Metro: 10 minute delays on Silver Line",
        thought="Minor delays acceptable, metro still more reliable than driving in rain",
        action=None,  # Conclude
        reasoning="Metro delays < rain driving risk",
        confidence=0.8,
    )

    print("  Step 3: Conclude → Recommend metro")

    # Complete trajectory
    recommendation = {
        "route_type": "metro",
        "reasoning": "Metro is most reliable in rainy conditions despite minor delays",
        "confidence": "high",
    }

    filepath = tracer.complete_trajectory(recommendation=recommendation, success=True)

    print(f"\n✅ Custom trajectory saved to: {filepath}")

    # Print summary
    trajectory.print_summary()


async def main():
    """Run all ReAct tracing examples."""
    print("\n" + "🔄" * 35)
    print("ReAct Pattern - Structured Tracing Examples")
    print("🔄" * 35)

    try:
        # Example 1: Basic ReAct with tracing
        trajectory_file = await basic_react_example()

        # Example 2: View trajectory details
        if trajectory_file:
            await view_trajectory_details(trajectory_file)

        # Example 3: Performance comparison
        await compare_with_without_tracing()

        # Example 4: Analyze multiple trajectories
        await analyze_multiple_trajectories()

        # Example 5: Custom manual tracing
        await custom_tracing_example()

        print("\n" + "=" * 70)
        print("✅ All ReAct tracing examples completed successfully!")
        print("=" * 70)

        print("\n💡 What you can do with trajectories:")
        print("  1. Debug reasoning chains (see Observation → Thought → Action)")
        print("  2. Analyze decision quality (confidence scores)")
        print("  3. Identify patterns (most common actions)")
        print("  4. Train models (use trajectories as examples)")
        print("  5. Visualize reasoning (create flowcharts)")

    except Exception as e:
        print(f"\n❌ Error running examples: {e}")
        print("\nNote: These examples require:")
        print("  1. Ollama running locally (http://localhost:11434)")
        print("  2. A model installed (e.g., llama2)")
        print("  3. Environment variables configured (.env file)")


if __name__ == "__main__":
    asyncio.run(main())
