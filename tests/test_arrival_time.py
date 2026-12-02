#!/usr/bin/env python3
"""Test script for arrival time-based scheduling."""

import asyncio
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.services.arrival_time import arrival_time_calculator


async def test_basic_calculation():
    """Test basic departure time calculation."""
    print("=" * 60)
    print("Testing: Basic Departure Time Calculation")
    print("=" * 60)

    try:
        result = await arrival_time_calculator.calculate_departure_time(
            origin="South Arlington, VA",
            destination="Reston, VA",
            desired_arrival_time="09:00",  # Arrive at work by 9:00 AM
            route_type="metro",
            include_buffer=True,
        )

        print("\n✅ Calculated departure time:")
        print(f"   Desired arrival: {result['desired_arrival_time']}")
        print(f"   Recommended departure: {result['recommended_departure_time']}")
        print(f"   Travel time: {result['total_travel_time_minutes']} minutes")
        print(f"   Buffer: {result['buffer_minutes']} minutes")
        print(f"   Route type: {result['route_type']}")
        print(f"   Confidence: {result['confidence']}")
        print("\n   💡 Reasoning:")
        print(f"      {result['reasoning']}")

        return True

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback

        traceback.print_exc()
        return False


async def test_multiple_route_options():
    """Test calculating departure times for all route types."""
    print("\n" + "=" * 60)
    print("Testing: Multiple Route Options")
    print("=" * 60)

    try:
        result = await arrival_time_calculator.calculate_multiple_departure_options(
            origin="South Arlington, VA",
            destination="Reston, VA",
            desired_arrival_time="09:00",
        )

        print(f"\n✅ Calculated options for arrival at {result['desired_arrival_time']}:")

        for i, option in enumerate(result["options"], 1):
            print(f"\n   Option {i}: {option['route_type'].upper()}")
            print(f"      Leave by: {option['recommended_departure_time']}")
            print(f"      Travel time: {option['total_travel_time_minutes']} min")
            print(f"      Confidence: {option['confidence']}")

        if result.get("recommended_option"):
            rec = result["recommended_option"]
            print(f"\n   ⭐ Recommended: {rec['route_type'].upper()}")
            print(f"      Leave by: {rec['recommended_departure_time']}")

        return True

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback

        traceback.print_exc()
        return False


async def test_evening_commute():
    """Test evening commute (work to home)."""
    print("\n" + "=" * 60)
    print("Testing: Evening Commute (Work → Home)")
    print("=" * 60)

    try:
        result = await arrival_time_calculator.calculate_departure_time(
            origin="Reston, VA",
            destination="South Arlington, VA",
            desired_arrival_time="18:00",  # Arrive home by 6:00 PM
            include_buffer=True,
        )

        print("\n✅ Evening commute calculation:")
        print(f"   Desired arrival: {result['desired_arrival_time']}")
        print(f"   Recommended departure: {result['recommended_departure_time']}")
        print(f"   Travel time: {result['total_travel_time_minutes']} minutes")
        print(f"   Route type: {result['route_type']}")

        # Check weather impact
        weather = result.get("weather_impact", {})
        if weather:
            print("\n   🌤️  Weather:")
            print(f"      Condition: {weather.get('current_condition', 'unknown')}")
            print(f"      Temperature: {weather.get('temperature_f', 0):.0f}°F")

            bike_impact = weather.get("bike_impact", {})
            if bike_impact:
                print(f"      Bike suitability: {bike_impact.get('status', 'unknown')}")

        print(f"\n   💡 {result['reasoning']}")

        return True

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback

        traceback.print_exc()
        return False


async def test_with_buffer_vs_without():
    """Test calculation with and without buffer time."""
    print("\n" + "=" * 60)
    print("Testing: Buffer Time Impact")
    print("=" * 60)

    try:
        # With buffer
        with_buffer = await arrival_time_calculator.calculate_departure_time(
            origin="South Arlington, VA",
            destination="Reston, VA",
            desired_arrival_time="09:00",
            route_type="metro",
            include_buffer=True,
        )

        # Without buffer
        without_buffer = await arrival_time_calculator.calculate_departure_time(
            origin="South Arlington, VA",
            destination="Reston, VA",
            desired_arrival_time="09:00",
            route_type="metro",
            include_buffer=False,
        )

        print("\n✅ Buffer comparison:")
        print(f"\n   WITH buffer ({with_buffer['buffer_minutes']} min):")
        print(f"      Departure: {with_buffer['recommended_departure_time']}")
        print(f"      Total time: {with_buffer['total_time_with_buffer']} min")

        print("\n   WITHOUT buffer:")
        print(f"      Departure: {without_buffer['recommended_departure_time']}")
        print(f"      Total time: {without_buffer['total_time_with_buffer']} min")

        print(f"\n   ⏱️  Difference: {with_buffer['buffer_minutes']} minutes earlier with buffer")

        return True

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback

        traceback.print_exc()
        return False


async def test_notification_message_formatting():
    """Test the notification message formatting."""
    print("\n" + "=" * 60)
    print("Testing: Notification Message Formatting")
    print("=" * 60)

    try:
        from src.services.scheduler import commute_scheduler

        # Get a departure calculation
        result = await arrival_time_calculator.calculate_departure_time(
            origin="South Arlington, VA",
            destination="Reston, VA",
            desired_arrival_time="09:00",
            include_buffer=True,
        )

        # Format as morning message
        message = commute_scheduler._format_morning_message_with_departure(result)

        print("\n✅ Example morning notification:\n")
        print("─" * 50)
        print(message)
        print("─" * 50)

        # Evening commute
        evening_result = await arrival_time_calculator.calculate_departure_time(
            origin="Reston, VA",
            destination="South Arlington, VA",
            desired_arrival_time="18:00",
            include_buffer=True,
        )

        evening_message = commute_scheduler._format_evening_message_with_departure(evening_result)

        print("\n✅ Example evening notification:\n")
        print("─" * 50)
        print(evening_message)
        print("─" * 50)

        return True

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback

        traceback.print_exc()
        return False


async def main():
    """Run all tests."""
    print("\n" + "⏰ " * 30)
    print("Arrival Time-Based Scheduling Test Suite")
    print("South Arlington ↔ Reston Commute")
    print("⏰ " * 30)

    tests = [
        ("Basic Calculation", test_basic_calculation),
        ("Multiple Route Options", test_multiple_route_options),
        ("Evening Commute", test_evening_commute),
        ("Buffer Time Impact", test_with_buffer_vs_without),
        ("Notification Messages", test_notification_message_formatting),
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

    return passed == total


if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)
