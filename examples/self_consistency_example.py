"""Example: Using Self-Consistency for robust recommendations.

This example demonstrates the Self-Consistency implementation with:
- Multiple independent reasoning paths
- Majority voting and weighted voting strategies
- Uncertainty quantification
- Comparison with single-shot reasoning
"""

import asyncio
import json
from datetime import datetime
from pathlib import Path

from src.services.llm_agent import AgenticLLM


async def basic_self_consistency_example():
    """Basic example: Self-Consistency with majority voting."""
    print("=" * 70)
    print("Self-Consistency Pattern - Majority Voting")
    print("=" * 70)

    llm = AgenticLLM()

    origin = "South Arlington, VA"
    destination = "Reston, VA"
    time = datetime(2026, 1, 10, 8, 0)

    print("\n📍 Running route optimization with Self-Consistency...")
    print(f"Route: {origin} → {destination}")
    print(f"Time: {time.strftime('%I:%M %p, %A')}")
    print("Strategy: Majority voting")
    print("Samples: 5")

    # Run with self-consistency (majority voting)
    result = await llm.optimize_route_with_self_consistency(
        origin=origin,
        destination=destination,
        current_time=time,
        n_samples=5,
        voting_strategy="majority",
    )

    print("\n✅ Final Recommendation:")
    print(f"  Route: {result['recommendation'].get('route_type')}")
    print(f"  Reasoning: {result['recommendation'].get('reasoning')}")
    print(f"  Confidence: {result['recommendation'].get('confidence')}")

    print("\n📊 Self-Consistency Analysis:")
    print(f"  Samples generated: {result['n_samples']}")
    print(f"  Agreement score: {result['agreement_score']:.1%}")
    print(f"  Uncertainty: {result['uncertainty']}")
    print(f"  Vote distribution: {result['vote_distribution']}")

    print("\n📋 Individual Samples:")
    for i, sample in enumerate(result["samples"], 1):
        print(f"  Sample {i}:")
        print(f"    Route: {sample['route_type']}")
        print(f"    Confidence: {sample['confidence']:.2f}")
        print(f"    Reasoning: {sample['reasoning'][:80]}...")

    return result


async def compare_single_vs_ensemble():
    """Compare single-shot vs ensemble reasoning."""
    print("\n" + "=" * 70)
    print("Comparison: Single-Shot vs Self-Consistency Ensemble")
    print("=" * 70)

    llm = AgenticLLM()
    origin = "South Arlington, VA"
    destination = "Reston, VA"
    time = datetime(2026, 1, 10, 8, 0)

    # Single-shot reasoning
    print("\n🎯 Single-Shot Reasoning:")
    single_result = await llm.optimize_route(origin, destination, time, enable_tracing=False)
    print(f"  Route: {single_result['recommendation'].get('route_type')}")
    print(f"  Confidence: {single_result['recommendation'].get('confidence')}")

    # Self-consistency ensemble (5 samples)
    print("\n🔄 Self-Consistency Ensemble (5 samples):")
    ensemble_result = await llm.optimize_route_with_self_consistency(
        origin, destination, time, n_samples=5, voting_strategy="majority"
    )
    print(f"  Route: {ensemble_result['recommendation'].get('route_type')}")
    print(f"  Agreement: {ensemble_result['agreement_score']:.1%}")
    print(f"  Uncertainty: {ensemble_result['uncertainty']}")
    print(f"  Vote distribution: {ensemble_result['vote_distribution']}")

    # Compare
    print("\n📈 Analysis:")
    if ensemble_result["agreement_score"] >= 0.8:
        print("  ✅ High agreement (≥80%) - ensemble is confident")
    elif ensemble_result["agreement_score"] >= 0.6:
        print("  ⚠️  Medium agreement (60-80%) - some uncertainty")
    else:
        print("  ❌ Low agreement (<60%) - high uncertainty, conflicting evidence")

    print("\n💡 Insight:")
    if ensemble_result["agreement_score"] >= 0.8:
        print("  The ensemble strongly agrees - this is likely the best route.")
    else:
        print("  The ensemble is uncertain - consider checking conditions or user preferences.")


async def compare_voting_strategies():
    """Compare different voting strategies."""
    print("\n" + "=" * 70)
    print("Voting Strategy Comparison")
    print("=" * 70)

    llm = AgenticLLM()
    origin = "South Arlington, VA"
    destination = "Reston, VA"
    time = datetime(2026, 1, 10, 8, 0)

    strategies = ["majority", "highest_confidence", "weighted"]

    print("\n🔄 Generating samples with different voting strategies...")

    results = {}
    for strategy in strategies:
        print(f"\n📊 Strategy: {strategy}")
        result = await llm.optimize_route_with_self_consistency(
            origin, destination, time, n_samples=5, voting_strategy=strategy
        )

        results[strategy] = result

        print(f"  Recommendation: {result['recommendation'].get('route_type')}")
        print(f"  Agreement: {result['agreement_score']:.1%}")
        print(f"  Uncertainty: {result['uncertainty']}")
        print(f"  Vote distribution: {result['vote_distribution']}")

    # Compare results
    print("\n" + "=" * 70)
    print("Strategy Comparison Summary")
    print("=" * 70)

    print("\n1. **Majority Vote**: Simple democracy")
    maj = results["majority"]
    print(f"   → {maj['recommendation'].get('route_type')}")
    print("   → Best when: You trust the crowd wisdom (most common = best)")

    print("\n2. **Highest Confidence**: Trust the most confident sample")
    high = results["highest_confidence"]
    print(f"   → {high['recommendation'].get('route_type')}")
    print("   → Best when: One sample has significantly higher confidence")

    print("\n3. **Weighted Vote**: Balance frequency and confidence")
    weighted = results["weighted"]
    print(f"   → {weighted['recommendation'].get('route_type')}")
    print("   → Best when: You want to weight votes by their confidence scores")

    # Check if they all agree
    routes = [results[s]["recommendation"].get("route_type") for s in strategies]
    if len(set(routes)) == 1:
        print("\n✅ All strategies agree! High confidence in recommendation.")
    else:
        print("\n⚠️  Strategies disagree - uncertainty present, investigate further.")


async def uncertainty_quantification_demo():
    """Demonstrate uncertainty quantification in action."""
    print("\n" + "=" * 70)
    print("Uncertainty Quantification Demo")
    print("=" * 70)

    llm = AgenticLLM()

    # Scenario 1: Clear morning commute (should have high agreement)
    print("\n📍 Scenario 1: Clear Morning Commute")
    print("Expectation: High agreement, low uncertainty")

    result1 = await llm.optimize_route_with_self_consistency(
        "South Arlington, VA",
        "Reston, VA",
        datetime(2026, 1, 10, 8, 0),
        n_samples=5,
    )

    print(f"  Agreement: {result1['agreement_score']:.1%}")
    print(f"  Uncertainty: {result1['uncertainty']}")
    print(f"  Distribution: {result1['vote_distribution']}")

    # Scenario 2: Different time (might have more uncertainty)
    print("\n📍 Scenario 2: Off-Peak Midday")
    print("Expectation: Possibly lower agreement (multiple good options)")

    result2 = await llm.optimize_route_with_self_consistency(
        "South Arlington, VA",
        "Reston, VA",
        datetime(2026, 1, 10, 14, 0),
        n_samples=5,
    )

    print(f"  Agreement: {result2['agreement_score']:.1%}")
    print(f"  Uncertainty: {result2['uncertainty']}")
    print(f"  Distribution: {result2['vote_distribution']}")

    # Interpretation
    print("\n" + "=" * 70)
    print("Interpretation Guide")
    print("=" * 70)

    print("\n🎯 Agreement Score Meanings:")
    print("  • ≥80% (Low uncertainty): Strong consensus, confident recommendation")
    print("  • 60-80% (Medium uncertainty): Moderate consensus, generally reliable")
    print("  • <60% (High uncertainty): Weak consensus, conflicting evidence")

    print("\n💡 What to do with uncertainty:")
    print("  • Low: Trust the recommendation, proceed confidently")
    print("  • Medium: Recommendation is good but check key assumptions")
    print("  • High: Multiple viable options exist, ask user for preferences or gather more data")


async def self_consistency_with_tree_of_thoughts():
    """Combine Self-Consistency with Tree of Thoughts for maximum robustness."""
    print("\n" + "=" * 70)
    print("Self-Consistency + Tree of Thoughts")
    print("=" * 70)

    llm = AgenticLLM()

    origin = "South Arlington, VA"
    destination = "Reston, VA"
    time = datetime(2026, 1, 10, 8, 0)

    print("\n🔄 Running Self-Consistency with Tree of Thoughts enabled...")
    print("This combines:")
    print("  1. Tree of Thoughts: Multi-path reasoning exploration")
    print("  2. Self-Consistency: Ensemble voting across samples")
    print("Result: Maximum robustness and reliability!")

    # Run with both techniques
    result = await llm.optimize_route_with_self_consistency(
        origin=origin,
        destination=destination,
        current_time=time,
        n_samples=3,  # 3 samples (each uses ToT)
        voting_strategy="majority",
        use_tree_of_thoughts=True,  # Enable ToT for each sample
    )

    print("\n✅ Final Recommendation:")
    print(f"  Route: {result['recommendation'].get('route_type')}")
    print(f"  Reasoning: {result['recommendation'].get('reasoning')}")

    print("\n📊 Ensemble Analysis:")
    print(f"  Samples: {result['n_samples']}")
    print(f"  Agreement: {result['agreement_score']:.1%}")
    print(f"  Uncertainty: {result['uncertainty']}")

    print("\n💡 Benefits of Combining:")
    print("  ✅ ToT explores multiple reasoning paths per sample")
    print("  ✅ Self-Consistency aggregates across independent samples")
    print("  ✅ Result: Highly robust recommendations")
    print("  ⚠️  Trade-off: Slower (more LLM calls)")


async def save_and_analyze_results():
    """Generate results and save for analysis."""
    print("\n" + "=" * 70)
    print("Saving and Analyzing Self-Consistency Results")
    print("=" * 70)

    llm = AgenticLLM()

    # Generate multiple self-consistency results
    scenarios = [
        ("Morning Rush", datetime(2026, 1, 10, 8, 0)),
        ("Evening Rush", datetime(2026, 1, 10, 17, 30)),
        ("Off-Peak", datetime(2026, 1, 10, 10, 0)),
        ("Weekend", datetime(2026, 1, 11, 11, 0)),
    ]

    results = []
    print("\n🔄 Generating results for multiple scenarios...")

    for name, time in scenarios:
        print(f"  - {name}: {time.strftime('%I:%M %p, %A')}")
        result = await llm.optimize_route_with_self_consistency(
            "South Arlington, VA",
            "Reston, VA",
            current_time=time,
            n_samples=5,
            voting_strategy="majority",
        )
        results.append({"scenario": name, "time": time.isoformat(), **result})

    # Save to file
    output_dir = Path("data/self_consistency_results")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

    with open(output_file, "w") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\n💾 Saved results to: {output_file}")

    # Analyze
    print("\n📊 Analysis Across Scenarios:")
    avg_agreement = sum(r["agreement_score"] for r in results) / len(results)
    print(f"  Average agreement: {avg_agreement:.1%}")

    uncertainty_dist = {}
    for r in results:
        unc = r["uncertainty"]
        uncertainty_dist[unc] = uncertainty_dist.get(unc, 0) + 1

    print(f"  Uncertainty distribution: {uncertainty_dist}")

    print("\n💡 Insights:")
    if avg_agreement >= 0.8:
        print("  ✅ High average agreement - recommendations are consistently confident")
    elif avg_agreement >= 0.6:
        print("  ⚠️  Moderate agreement - some scenarios have uncertainty")
    else:
        print("  ❌ Low agreement - high uncertainty across multiple scenarios")


async def main():
    """Run all Self-Consistency examples."""
    print("\n" + "🔄" * 35)
    print("Self-Consistency Pattern - Complete Examples")
    print("🔄" * 35)

    try:
        # Example 1: Basic self-consistency
        await basic_self_consistency_example()

        # Example 2: Single vs Ensemble
        await compare_single_vs_ensemble()

        # Example 3: Compare voting strategies
        await compare_voting_strategies()

        # Example 4: Uncertainty quantification
        await uncertainty_quantification_demo()

        # Example 5: Combine with Tree of Thoughts
        await self_consistency_with_tree_of_thoughts()

        # Example 6: Save and analyze
        await save_and_analyze_results()

        print("\n" + "=" * 70)
        print("✅ All Self-Consistency examples completed successfully!")
        print("=" * 70)

        print("\n💡 What you learned:")
        print("  1. Self-Consistency reduces hallucinations via majority voting")
        print("  2. Three voting strategies for different use cases")
        print("  3. Uncertainty quantification helps identify unreliable recommendations")
        print("  4. Combining with ToT gives maximum robustness")
        print("  5. Agreement scores indicate recommendation confidence")

        print("\n📊 When to use Self-Consistency:")
        print("  ✅ When reliability is critical (avoid single-shot errors)")
        print("  ✅ When you need uncertainty estimates")
        print("  ✅ When input data might be ambiguous")
        print("  ❌ When speed is more important than robustness")

    except Exception as e:
        print(f"\n❌ Error running examples: {e}")
        print("\nNote: These examples require:")
        print("  1. Ollama running locally (http://localhost:11434)")
        print("  2. A model installed (e.g., llama2)")
        print("  3. Environment variables configured (.env file)")


if __name__ == "__main__":
    asyncio.run(main())
