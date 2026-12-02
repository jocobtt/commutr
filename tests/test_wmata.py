#!/usr/bin/env python3
"""Test script for WMATA API integration."""

import asyncio
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.services.wmata import LINE_CODES, STATION_CODES, wmata_client
from src.services.wmata_helpers import arlington_reston_helper


async def test_api_connection():
    """Test basic API connectivity."""
    print("=" * 60)
    print("Testing WMATA API Connection")
    print("=" * 60)

    is_healthy = await wmata_client.health_check()
    if is_healthy:
        print("✅ WMATA API is accessible!")
    else:
        print("❌ WMATA API connection failed!")
        return False

    return True


async def test_get_stations():
    """Test fetching all stations."""
    print("\n" + "=" * 60)
    print("Testing: Get All Stations")
    print("=" * 60)

    try:
        stations_data = await wmata_client.get_all_stations()
        stations = stations_data.get("Stations", [])
        print(f"✅ Found {len(stations)} Metro stations")

        # Show a few examples
        print("\nSample stations:")
        for station in stations[:5]:
            print(f"  - {station.get('Name')} ({station.get('Code')})")

        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


async def test_rail_predictions():
    """Test getting real-time train predictions."""
    print("\n" + "=" * 60)
    print("Testing: Real-Time Train Predictions")
    print("=" * 60)

    station_name = "Pentagon City"
    station_code = STATION_CODES["pentagon_city"]

    print(f"\nGetting predictions for {station_name} ({station_code})...")

    try:
        predictions = await wmata_client.get_rail_predictions(station_code)
        trains = predictions.get("Trains", [])

        if not trains:
            print(f"INFO: No trains currently predicted at {station_name}")
            return True

        print(f"✅ Found {len(trains)} upcoming trains:")
        for i, train in enumerate(trains[:5], 1):
            line = train.get("Line", "??")
            dest = train.get("DestinationName", "Unknown")
            minutes = train.get("Min", "??")
            cars = train.get("Car", "?")

            print(f"  {i}. {line} Line → {dest}")
            print(f"     Arrives in: {minutes} min | Cars: {cars}")

        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


async def test_rail_incidents():
    """Test fetching rail incidents."""
    print("\n" + "=" * 60)
    print("Testing: Rail Incidents")
    print("=" * 60)

    try:
        incidents_data = await wmata_client.get_rail_incidents()
        incidents = incidents_data.get("Incidents", [])

        if not incidents:
            print("✅ No current incidents - all lines operating normally!")
            return True

        print(f"⚠️  Found {len(incidents)} incident(s):")
        for i, incident in enumerate(incidents, 1):
            desc = incident.get("Description", "No description")
            lines = incident.get("LinesAffected", "Unknown lines")
            print(f"  {i}. Lines: {lines}")
            print(f"     {desc}")

        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


async def test_silver_line_status():
    """Test Silver Line specific status."""
    print("\n" + "=" * 60)
    print("Testing: Silver Line Status")
    print("=" * 60)

    try:
        status = await wmata_client.check_line_status(LINE_CODES["silver"])

        print(f"Line Status: {status.get('status', 'unknown').upper()}")
        print(f"Incidents: {status.get('incident_count', 0)}")

        if status.get("incidents"):
            print("\nIncident details:")
            for inc in status.get("incidents", []):
                print(f"  - {inc.get('description')}")
        else:
            print("✅ No delays on Silver Line!")

        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


async def test_south_arlington_to_reston():
    """Test South Arlington to Reston specific helper."""
    print("\n" + "=" * 60)
    print("Testing: South Arlington → Reston Helper")
    print("=" * 60)

    try:
        summary = await arlington_reston_helper.get_commute_summary()

        print("\n📍 Commute Status:")
        print(f"  Line Status: {summary.get('line_status', 'unknown')}")

        delays = summary.get("delays", {})
        if delays.get("has_delays"):
            print(f"  ⚠️  Delays: {delays.get('message')}")
        else:
            print(f"  ✅ {delays.get('message', 'Normal service')}")

        print("\n🚇 Next Trains:")
        next_trains = summary.get("next_trains", {})
        for station, trains in next_trains.items():
            print(f"  {station}:")
            if trains:
                for train in trains[:2]:
                    print(f"    → {train.get('destination')}: {train.get('minutes')} min")
            else:
                print("    No predictions available")

        print("\n💡 Recommendation:")
        print(f"  {summary.get('recommendation', 'Check station displays')}")

        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


async def test_path_between_stations():
    """Test getting path between stations."""
    print("\n" + "=" * 60)
    print("Testing: Route Path (Pentagon City → Wiehle-Reston East)")
    print("=" * 60)

    try:
        path_data = await wmata_client.get_path_between_stations(
            STATION_CODES["pentagon_city"], STATION_CODES["wiehle_reston_east"]
        )

        path = path_data.get("Path", [])

        if not path:
            print("❌ No path found")
            return False

        print(f"✅ Route has {len(path)} stops:")
        for i, stop in enumerate(path, 1):
            name = stop.get("StationName", "Unknown")
            line = stop.get("LineCode", "??")
            print(f"  {i}. {name} ({line} Line)")

        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


async def main():
    """Run all tests."""
    print("\n" + "🚇" * 30)
    print("WMATA API Integration Test Suite")
    print("South Arlington → Reston Commute")
    print("🚇" * 30)

    tests = [
        ("API Connection", test_api_connection),
        ("Get Stations", test_get_stations),
        ("Rail Predictions", test_rail_predictions),
        ("Rail Incidents", test_rail_incidents),
        ("Silver Line Status", test_silver_line_status),
        ("Route Path", test_path_between_stations),
        ("Commute Helper", test_south_arlington_to_reston),
    ]

    results = []
    for test_name, test_func in tests:
        try:
            result = await test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"\n❌ Test '{test_name}' crashed: {e}")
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

    # Close the client
    await wmata_client.close()

    return passed == total


if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)
