#!/usr/bin/env python3
"""
Example showing how to use enhanced prompts with CoT, few-shot, and role prompting.

This demonstrates how to replace the basic prompts in llm_agent.py with the
enhanced versions that include:
- Chain-of-Thought reasoning
- Few-shot examples
- Deep role prompting
- Contextual awareness
"""

import asyncio
from datetime import datetime

from src.services.enhanced_prompts import (
    get_contextual_user_prompt,
    get_enhanced_system_prompt,
)


def compare_prompts():
    """Compare old vs new prompts side-by-side."""
    print("=" * 80)
    print("PROMPT COMPARISON: Old vs New")
    print("=" * 80)

    # Old basic prompt
    old_system = """You are an expert transit routing agent for the Washington DC area, specializing in the South Arlington to Reston commute.

Your task: Find the best commute route. Think step-by-step:
1. What specific information do I need?
2. Which SPECIFIC tools will give me that info?
3. Call the most relevant tools
4. Synthesize data into recommendation"""

    # New enhanced prompt
    new_system = get_enhanced_system_prompt()

    print("\n--- OLD PROMPT (Basic) ---")
    print(f"Length: {len(old_system)} chars")
    print(f"Preview:\n{old_system[:200]}...\n")

    print("\n--- NEW PROMPT (Enhanced) ---")
    print(f"Length: {len(new_system)} chars")
    print("Features:")
    print("  ✓ 10-year expert persona (not just 'agent')")
    print("  ✓ 5-step Chain-of-Thought reasoning process")
    print("  ✓ 3 few-shot examples with full reasoning")
    print("  ✓ Explicit trade-off analysis framework")
    print("  ✓ Confidence/uncertainty guidance")
    print(f"\nPreview:\n{new_system[:300]}...\n")


def show_contextual_prompts():
    """Show how prompts adapt to different times of day."""
    print("\n" + "=" * 80)
    print("CONTEXTUAL AWARENESS: How prompts change by time of day")
    print("=" * 80)

    scenarios = [
        ("Morning Rush", datetime(2026, 1, 10, 8, 0)),  # 8 AM
        ("Evening Rush", datetime(2026, 1, 10, 17, 30)),  # 5:30 PM
        ("Off-Peak", datetime(2026, 1, 10, 10, 0)),  # 10 AM
    ]

    for name, time in scenarios:
        prompt = get_contextual_user_prompt(
            origin="South Arlington, VA",
            destination="Reston, VA",
            current_time=time,
            preferred_modes=["metro", "bike_metro"],
            max_commute_time=60,
        )

        print(f"\n--- {name} ({time.strftime('%I:%M %p')}) ---")
        # Extract just the context note
        if "CONTEXT:" in prompt:
            context_section = prompt.split("CONTEXT:")[1].split("SEASONAL")[0]
            print(context_section.strip())


async def example_usage():
    """Show how to use enhanced prompts in your code."""
    print("\n" + "=" * 80)
    print("USAGE EXAMPLE: How to integrate into your code")
    print("=" * 80)

    print("""
# Option 1: Replace prompts in llm_agent.py
# ---------------------------------------------
# In src/services/llm_agent.py, line ~90:

# OLD:
system_prompt = "You are an expert transit routing agent..."

# NEW:
from src.services.enhanced_prompts import get_enhanced_system_prompt, get_contextual_user_prompt

system_prompt = get_enhanced_system_prompt()

user_prompt = get_contextual_user_prompt(
    origin=origin,
    destination=destination,
    current_time=current_time,
    preferred_modes=settings.preferred_modes,
    max_commute_time=settings.max_commute_time_minutes,
)

# Then use these prompts in your agentic loop as before
result = await self._agentic_loop(system_prompt, user_prompt)
    """)

    print("""
# Option 2: Use enhanced prompts for specific scenarios
# -------------------------------------------------------
# Create specialized versions for different use cases:

from src.services.enhanced_prompts import get_enhanced_system_prompt

# For time-critical morning commute
system_prompt = get_enhanced_system_prompt()
user_prompt = "URGENT: Need to arrive by 9 AM for important meeting. Prioritize reliability."

# For exploratory routing
user_prompt = "I have 2 hours. What's the most interesting route? Weather is perfect."

# For bad weather
user_prompt = "Heavy rain and wind. What's the safest route?"
    """)


def show_benefits():
    """Explain the benefits of enhanced prompting."""
    print("\n" + "=" * 80)
    print("WHY THIS MATTERS: Benefits of Enhanced Prompting")
    print("=" * 80)

    benefits = {
        "Chain-of-Thought": [
            "LLM shows its reasoning step-by-step",
            "Easier to debug when recommendations are wrong",
            "More consistent decision-making process",
            "User can see WHY a route was chosen",
        ],
        "Few-Shot Examples": [
            "LLM learns what 'good reasoning' looks like",
            "Provides templates for handling edge cases",
            "Demonstrates how to handle ambiguity",
            "Shows how to balance trade-offs",
        ],
        "Role Prompting": [
            "LLM takes on 10 years of expertise",
            "Knows specific route quirks (Pentagon City crowding)",
            "Understands local patterns (I-66 traffic timing)",
            "More realistic recommendations",
        ],
        "Contextual Awareness": [
            "Morning commute: Emphasizes reliability (can't be late)",
            "Evening commute: More flexibility, comfort matters",
            "Off-peak: Cost-optimized, can experiment",
            "Seasonal: Winter = avoid ice, Summer = avoid heat",
        ],
    }

    for technique, benefit_list in benefits.items():
        print(f"\n{technique}:")
        for benefit in benefit_list:
            print(f"  ✓ {benefit}")


def main():
    """Run all examples."""
    print("\n" + "=" * 80)
    print("ENHANCED PROMPTING STRATEGIES")
    print("Demonstrating CoT, Few-Shot, and Role Prompting")
    print("=" * 80)

    # Show comparisons
    compare_prompts()

    # Show contextual adaptation
    show_contextual_prompts()

    # Show usage
    asyncio.run(example_usage())

    # Show benefits
    show_benefits()

    print("\n" + "=" * 80)
    print("NEXT STEPS")
    print("=" * 80)
    print("""
1. Review the prompts:
   - src/services/enhanced_prompts.py
   - prompts/route_optimization_v2.yaml

2. Test the enhanced prompts:
   - Run: python examples/enhanced_prompting_example.py
   - Compare LLM output quality

3. Integrate into llm_agent.py:
   - Replace system_prompt with get_enhanced_system_prompt()
   - Replace user_prompt with get_contextual_user_prompt()

4. Measure improvement:
   - Track recommendation quality
   - Monitor reasoning depth
   - Check tool usage efficiency

5. Iterate:
   - Add more few-shot examples as you encounter edge cases
   - Refine role knowledge based on real data
   - Adjust confidence thresholds
    """)


if __name__ == "__main__":
    main()
