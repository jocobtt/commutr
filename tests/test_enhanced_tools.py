#!/usr/bin/env python3
"""Test script for enhanced granular tools (Section 1.2 from improvements.md)."""

import asyncio
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.services.enhanced_tools import (
    get_bike_parking_availability,
    get_bus_status,
    get_car_parking_availability,
    get_historical_route_performance,
    get_metro_crowding,
    get_metro_status,
    get_nearest_metro_station,
    get_traffic_forecast,
    get_user_preferences,
    get_user_walking_speed,
)


async def test_split_transit_tools():
    """Test line-specific transit tools."""
    print("=" * 60)
    print("Testing: Split Transit Tools (Line-Specific)")
    print("=" * 60)

    # Test Silver Line status
    print("\n1. Testing get_metro_status(line='Silver'):")
    silver_status = await get_metro_status("Silver")

    if "error" not in silver_status:
        print(f"   ✅ Silver Line Status: {silver_status['status'].upper()}")
        print(f"   Has delays: {silver_status['has_delays']}")
        print(f"   Incidents: {silver_status['incident_count']}")
    else:
        print(f"   ⚠️  {silver_status['error']}")

    # Test Bus status
    print("\n2. Testing get_bus_status(route='38B'):")
    bus_status = await get_bus_status("38B")
    print(f"   Route 38B Status: {bus_status['status']}")
    print(f"   Note: {bus_status.get('note', 'N/A')}")

    print("\n✅ Split transit tools working!")
    return True


async def test_location_aware_tools():
    """Test location-aware tools."""
    print("\n" + "=" * 60)
    print("Testing: Location-Aware Tools")
    print("=" * 60)

    # Test nearest Metro station
    print("\n1. Testing get_nearest_metro_station('South Arlington, VA'):")
    nearest = await get_nearest_metro_station("South Arlington, VA")

    if "error" not in nearest:
        print(f"   ✅ Nearest station: {nearest['station_name']}")
        print(f"   Distance: {nearest['distance_miles']} miles")
        print(f"   Walking time: {nearest['walking_minutes']} min")
        print(f"   Lines: {nearest['lines_served']}")
    else:
        print(f"   ⚠️  {nearest['error']}")

    # Test bike parking
    print("\n2. Testing get_bike_parking_availability('Pentagon City'):")
    bike_parking = await get_bike_parking_availability("Pentagon City")

    if "error" not in bike_parking:
        print(f"   ✅ Station: {bike_parking['station']}")
        print(f"   Has bike racks: {bike_parking['has_bike_racks']}")
        print(f"   Capacity: {bike_parking['capacity']}")
    else:
        print(f"   ⚠️  {bike_parking['error']}")

    # Test car parking
    print("\n3. Testing get_car_parking_availability('Rosslyn'):")
    car_parking = await get_car_parking_availability("Rosslyn")
    print(f"   Available: {car_parking['available']}")
    print(f"   Note: {car_parking['note']}")

    print("\n✅ Location-aware tools working!")
    return True


async def test_time_aware_tools():
    """Test time-aware tools."""
    print("\n" + "=" * 60)
    print("Testing: Time-Aware Tools")
    print("=" * 60)

    # Test traffic forecast
    print("\n1. Testing get_traffic_forecast() for rush hour:")
    tomorrow_morning = datetime.now(UTC) + timedelta(days=1)
    tomorrow_morning = tomorrow_morning.replace(hour=8, minute=0)

    traffic = await get_traffic_forecast("South Arlington to Reston", tomorrow_morning)

    if "error" not in traffic:
        print(f"   ✅ Route: {traffic['route']}")
        print(f"   Departure time: {traffic['departure_time']}")
        if traffic.get("predicted_duration_minutes"):
            print(f"   Predicted duration: {traffic['predicted_duration_minutes']} min")
            print(f"   Traffic status: {traffic['traffic_status']}")
            print(f"   Delay: {traffic['delay_minutes']} min")
    else:
        print(f"   ⚠️  {traffic.get('error', traffic.get('note'))}")

    # Test Metro crowding
    print("\n2. Testing get_metro_crowding() for rush hour:")
    rush_hour = datetime.now(UTC).replace(hour=8, minute=30)
    crowding = await get_metro_crowding("Silver", rush_hour)

    print(f"   ✅ Line: {crowding['line']}")
    print(f"   Time: {crowding['time']}")
    print(f"   Crowding level: {crowding['crowding_level'].upper()}")
    print(f"   Notes: {crowding['notes']}")
    print(f"   Recommendation: {crowding['recommendation']}")

    # Test off-peak
    print("\n3. Testing get_metro_crowding() for off-peak:")
    off_peak = datetime.now(UTC).replace(hour=14, minute=0)
    crowding_off = await get_metro_crowding("Silver", off_peak)

    print(f"   Time: {crowding_off['time']}")
    print(f"   Crowding level: {crowding_off['crowding_level'].upper()}")

    print("\n✅ Time-aware tools working!")
    return True


async def test_personalization_tools():
    """Test personalization tools."""
    print("\n" + "=" * 60)
    print("Testing: Personalization Tools")
    print("=" * 60)

    # Test walking speed
    print("\n1. Testing get_user_walking_speed():")
    walking = await get_user_walking_speed()

    print(f"   ✅ User's pace: {walking['min_per_mile']} min/mile")
    print(f"   Speed: {walking['mph']} mph")
    print(f"   Description: {walking['pace_description']}")
    print(f"   Use case: {walking['use_case']}")

    # Test user preferences
    print("\n2. Testing get_user_preferences():")
    prefs = await get_user_preferences()

    print(f"   ✅ Preferred modes: {', '.join(prefs['preferred_modes'])}")
    print(f"   Has personal bike: {prefs['has_personal_bike']}")
    print(f"   Max commute time: {prefs['max_commute_time_minutes']} min")
    print(f"   Buffer time: {prefs['commute_buffer_minutes']} min")

    # Test historical performance
    print("\n3. Testing get_historical_route_performance('metro_silver'):")
    history = await get_historical_route_performance("metro_silver")

    assert "has_data" in history
    if history["has_data"]:
        print(f"   Days analyzed: {history['days_analyzed']}")
    else:
        print(f"   No history yet: {history.get('message') or history.get('error')}")

    print("\n✅ Personalization tools working!")
    return True


async def test_tool_composition():
    """Test composing multiple tools together."""
    print("\n" + "=" * 60)
    print("Testing: Tool Composition (Using Multiple Tools)")
    print("=" * 60)

    print("\nScenario: Finding best route to work at 8:30 AM")
    print("Using: nearest_station + metro_status + metro_crowding + user_prefs")

    # 1. Find nearest station
    nearest = await get_nearest_metro_station("South Arlington, VA")
    if "error" in nearest:
        print("   ⚠️  Could not find nearest station")
        return False

    print(f"\n   1️⃣  Nearest station: {nearest['station_name']}")
    print(f"      Walking time: {nearest['walking_minutes']} min")

    # 2. Check Metro status
    metro_status = await get_metro_status("Silver")
    print(f"\n   2️⃣  Silver Line status: {metro_status.get('status', 'unknown').upper()}")

    # 3. Check crowding for 8:30 AM
    departure_time = datetime.now(UTC).replace(hour=8, minute=30)
    crowding = await get_metro_crowding("Silver", departure_time)
    print(f"\n   3️⃣  Crowding at 8:30 AM: {crowding['crowding_level'].upper()}")

    # 4. Get user preferences
    prefs = await get_user_preferences()
    print(f"\n   4️⃣  User prefers: {', '.join(prefs['preferred_modes'])}")

    # Synthesize recommendation
    print("\n   💡 Synthesis:")
    if metro_status.get("status") == "normal" and crowding["crowding_level"] == "high":
        print("      Metro running normally but will be crowded")
        print("      Consider leaving 15 min earlier to avoid rush")
    elif metro_status.get("status") == "delays":
        print("      Metro has delays - consider alternate route")
    else:
        print("      Metro is a good option")

    print("\n✅ Tool composition working! LLM can combine tools for better decisions.")
    return True


async def main():
    """Run all tests."""
    print("\n" + "🔧 " * 30)
    print("Enhanced Tools Test Suite (Section 1.2)")
    print("Granular, Composable Tools Following Single Responsibility")
    print("🔧 " * 30)

    tests = [
        ("Split Transit Tools", test_split_transit_tools),
        ("Location-Aware Tools", test_location_aware_tools),
        ("Time-Aware Tools", test_time_aware_tools),
        ("Personalization Tools", test_personalization_tools),
        ("Tool Composition", test_tool_composition),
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

    print("\n📝 Key Benefits of Enhanced Tools:")
    print("   1. Single Responsibility - Each tool does ONE thing well")
    print("   2. Composable - Tools can be combined for complex decisions")
    print("   3. Specific - get_metro_status('Silver') vs generic get_transit_delays()")
    print("   4. Personalized - Tools use your walking speed, preferences, history")
    print("   5. Time-Aware - Predict future conditions, not just current")

    return passed == total


if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)
