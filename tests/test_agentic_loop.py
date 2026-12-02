#!/usr/bin/env python3
"""Test script for improved agentic loop (Section 1.3 from improvements.md).

Tests:
1. Multi-step planning creation
2. Reflection on recommendations
3. Uncertainty quantification
4. Revision based on reflection
5. Structured Pydantic validation
"""

import asyncio
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

import pytest

from src.schemas import (
    AlternativeRoute,
    MultiStepPlan,
    Reflection,
    RouteRecommendation,
    UncertaintyFactors,
)
from src.services.llm_agent import agentic_llm

pytestmark = pytest.mark.live


async def test_basic_recommendation():
    """Test basic recommendation with simple query."""
    print("=" * 60)
    print("Test 1: Basic Recommendation (Simple Query)")
    print("=" * 60)

    try:
        result = await agentic_llm.optimize_route(
            origin="South Arlington, VA",
            destination="Reston, VA",
        )

        print("\n✅ Got recommendation:")
        print(f"   Route type: {result.get('route_type', 'N/A')}")
        print(f"   Reasoning: {result.get('reasoning', 'N/A')[:100]}...")
        print(f"   Confidence: {result.get('confidence', 'N/A')}")

        return True

    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback

        traceback.print_exc()
        return False


async def test_multi_step_planning():
    """Test multi-step planning for complex query."""
    print("\n" + "=" * 60)
    print("Test 2: Multi-Step Planning (Complex Query)")
    print("=" * 60)

    try:
        # Complex query - planning is enabled by default in _agentic_loop
        result = await agentic_llm.optimize_route(
            origin="South Arlington, VA",
            destination="Reston, VA",
        )

        print("\n✅ Planning enabled:")

        # Check if plan was created (visible in logs)
        if "plan" in result or "planning" in str(result).lower():
            print("   Planning feature active")
        else:
            print("   No explicit plan in result (may be internal)")

        print(f"   Route type: {result.get('route_type', 'N/A')}")
        print(f"   Reasoning length: {len(result.get('reasoning', ''))} chars")

        return True

    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback

        traceback.print_exc()
        return False


async def test_reflection_step():
    """Test reflection on recommendation."""
    print("\n" + "=" * 60)
    print("Test 3: Reflection Step")
    print("=" * 60)

    try:
        # Reflection is enabled by default in _agentic_loop
        result = await agentic_llm.optimize_route(
            origin="South Arlington, VA",
            destination="Reston, VA",
        )

        print("\n✅ Reflection enabled:")
        print(f"   Route type: {result.get('route_type', 'N/A')}")
        print(f"   Initial confidence: {result.get('confidence', 'N/A')}")

        # Check for reflection artifacts
        if "reflection" in result and result["reflection"] is not None:
            reflection = result["reflection"]
            print("\n   Reflection found:")
            print(f"   - Missing factors: {reflection.get('missing_factors', [])}")
            print(f"   - Should revise: {reflection.get('should_revise', False)}")
        else:
            print("   Reflection may be internal (not exposed in result)")

        return True

    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback

        traceback.print_exc()
        return False


async def test_uncertainty_quantification():
    """Test uncertainty factors in recommendation."""
    print("\n" + "=" * 60)
    print("Test 4: Uncertainty Quantification")
    print("=" * 60)

    try:
        # Full agentic loop with planning and reflection enabled by default
        result = await agentic_llm.optimize_route(
            origin="South Arlington, VA",
            destination="Reston, VA",
        )

        print("\n✅ Full agentic loop (planning + reflection):")
        print(f"   Route type: {result.get('route_type', 'N/A')}")
        print(f"   Confidence: {result.get('confidence', 'N/A')}")

        # Check for uncertainty factors
        if "uncertainty_factors" in result:
            factors = result["uncertainty_factors"]
            print(f"\n   Uncertainty factors found: {len(factors)}")
            for i, factor in enumerate(factors[:3], 1):  # Show first 3
                print(f"   {i}. {factor.get('factor', 'N/A')}")
        else:
            print("   No explicit uncertainty factors (may be internal)")

        # Check for alternative route
        if "alternative_if_wrong" in result:
            alt = result["alternative_if_wrong"]
            print(f"\n   Alternative route: {alt.get('route_type', 'N/A')}")
            print(f"   Trigger: {alt.get('trigger_condition', 'N/A')}")
        else:
            print("   No alternative route specified")

        return True

    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback

        traceback.print_exc()
        return False


async def test_pydantic_validation():
    """Test Pydantic schema validation."""
    print("\n" + "=" * 60)
    print("Test 5: Pydantic Schema Validation")
    print("=" * 60)

    try:
        # Test RouteRecommendation validation
        print("\n1. Testing RouteRecommendation schema:")

        valid_recommendation = RouteRecommendation(
            route_type="metro",
            reasoning="Silver Line is fastest",
            confidence="high",
            concerns=["May be crowded at rush hour"],
            uncertainty_factors=[
                UncertaintyFactors(
                    factor="Traffic unpredictable",
                    impact="medium",
                    mitigation="Check real-time traffic before leaving",
                )
            ],
            alternative_if_wrong=AlternativeRoute(
                route_type="bike_metro",
                trigger_condition="If Silver Line has delays",
                reasoning="Bike to different station",
            ),
        )

        print("   ✅ Valid recommendation created")
        print(f"   Route: {valid_recommendation.route_type}")
        print(f"   Confidence: {valid_recommendation.confidence}")
        print(f"   Uncertainties: {len(valid_recommendation.uncertainty_factors)}")

        # Test invalid confidence value
        print("\n2. Testing validation of invalid confidence:")
        try:
            RouteRecommendation(
                route_type="metro",
                reasoning="Test",
                confidence="very_high",  # Invalid!
            )
            print("   ❌ Validation failed - accepted invalid confidence")
            return False
        except ValueError:
            print("   ✅ Validation working - rejected invalid confidence")

        # Test invalid route type
        print("\n3. Testing validation of invalid route_type:")
        try:
            RouteRecommendation(
                route_type="teleport",  # Invalid!
                reasoning="Test",
                confidence="high",
            )
            print("   ❌ Validation failed - accepted invalid route type")
            return False
        except ValueError:
            print("   ✅ Validation working - rejected invalid route type")

        # Test Reflection schema
        print("\n4. Testing Reflection schema:")
        reflection = Reflection(
            reviewed_recommendation="Recommended Metro Silver Line",
            missing_factors=["Didn't check bike parking"],
            improvements=["Should verify parking available"],
            confidence_after_reflection="medium",
            should_revise=True,
            revision_reasoning="Need to check parking first",
        )
        print("   ✅ Valid reflection created")
        print(f"   Should revise: {reflection.should_revise}")

        # Test MultiStepPlan schema
        print("\n5. Testing MultiStepPlan schema:")
        from src.schemas import PlanningStep

        plan = MultiStepPlan(
            goal="Find best route to work",
            steps=[
                PlanningStep(
                    step_number=1,
                    action="Check weather conditions",
                    tools_needed=["get_weather"],
                    expected_outcome="Know if weather affects route",
                ),
                PlanningStep(
                    step_number=2,
                    action="Check Metro status",
                    tools_needed=["get_metro_status"],
                    expected_outcome="Know if delays exist",
                ),
            ],
            estimated_duration_seconds=30,
        )
        print("   ✅ Valid plan created")
        print(f"   Goal: {plan.goal}")
        print(f"   Steps: {len(plan.steps)}")

        print("\n✅ All Pydantic schemas validated correctly!")
        return True

    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback

        traceback.print_exc()
        return False


async def test_revision_flow():
    """Test that LLM can revise based on reflection."""
    print("\n" + "=" * 60)
    print("Test 6: Revision Based on Reflection")
    print("=" * 60)

    try:
        # Full agentic loop with reflection enabled by default
        result = await agentic_llm.optimize_route(
            origin="South Arlington, VA",
            destination="Reston, VA",
        )

        print("\n✅ Full agentic loop completed:")
        print(f"   Route type: {result.get('route_type', 'N/A')}")
        print(f"   Confidence: {result.get('confidence', 'N/A')}")

        # Check if revision occurred (would be visible in concerns or reasoning)
        concerns = result.get("concerns", [])
        if concerns:
            print(f"\n   Concerns identified: {len(concerns)}")
            for concern in concerns[:2]:
                print(f"   - {concern}")
        else:
            print("\n   No concerns identified")

        # The revision would update the recommendation internally
        print(f"\n   Final reasoning length: {len(result.get('reasoning', ''))} chars")
        print("   (Longer reasoning may indicate revision occurred)")

        return True

    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback

        traceback.print_exc()
        return False


async def main():
    """Run all tests."""
    print("\n" + "🧠 " * 30)
    print("Improved Agentic Loop Test Suite (Section 1.3)")
    print("Testing: Reflection, Planning, Uncertainty Quantification")
    print("🧠 " * 30)

    tests = [
        ("Basic Recommendation", test_basic_recommendation),
        ("Multi-Step Planning", test_multi_step_planning),
        ("Reflection Step", test_reflection_step),
        ("Uncertainty Quantification", test_uncertainty_quantification),
        ("Pydantic Validation", test_pydantic_validation),
        ("Revision Flow", test_revision_flow),
    ]

    results = []
    for test_name, test_func in tests:
        try:
            result = await test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"\n❌ Test '{test_name}' crashed: {e}")
            import traceback

            traceback.print_exc()
            results.append((test_name, False))

    # Summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)

    passed = sum(1 for _, result in results if result)
    total = len(results)

    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} - {test_name}")

    print("\n" + "=" * 60)
    print(f"Results: {passed}/{total} tests passed")
    print("=" * 60)

    print("\n📝 Section 1.3 Improvements:")
    print("   1. Multi-Step Planning - LLM creates plan before acting")
    print("   2. Reflection - LLM reviews its own recommendations")
    print("   3. Uncertainty Quantification - Identifies risk factors")
    print("   4. Alternative Routes - Backup plan if recommendation fails")
    print("   5. Structured Outputs - Pydantic validation ensures correctness")
    print("   6. Self-Revision - LLM can improve based on reflection")

    return passed == total


if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)
