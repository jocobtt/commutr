#!/usr/bin/env python3
"""Test script for Mapbox API integration."""

import asyncio
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.services.mapping import TravelMode, mapping_client


async def test_api_connection():
    """Test basic API connectivity."""
    print("=" * 60)
    print("Testing Mapbox API Connection")
    print("=" * 60)

    is_healthy = await mapping_client.health_check()
    if is_healthy:
        print("✅ Mapbox API is accessible!")
    else:
        print("❌ Mapbox API connection failed!")
        print("   Make sure MAPS_API_KEY is set in .env and MAPS_PROVIDER=mapbox")
        return False

    return True


async def test_geocoding():
    """Test geocoding addresses."""
    print("\n" + "=" * 60)
    print("Testing: Geocoding")
    print("=" * 60)

    addresses = [
        "South Arlington, VA",
        "Reston, VA",
        "Pentagon City Station, Arlington, VA",
    ]

    for address in addresses:
        coords = await mapping_client.geocode(address)
        if coords:
            print(f"✅ {address}")
            print(f"   → Coordinates: {coords[0]:.6f}, {coords[1]:.6f}")
        else:
            print(f"❌ Failed to geocode: {address}")
            return False

    return True


async def test_bike_route():
    """Test getting bike route."""
    print("\n" + "=" * 60)
    print("Testing: Bike Route (Personal Bike)")
    print("=" * 60)

    try:
        route = await mapping_client.get_directions(
            origin="South Arlington, VA",
            destination="Reston, VA",
            mode=TravelMode.BICYCLING,
        )

        print("✅ Bike route calculated")
        print(f"   Distance: {route['distance_miles']:.2f} miles")
        print(f"   Duration: {route['duration_minutes']:.1f} minutes")

        if route.get("alternatives"):
            print(f"   Alternatives: {len(route['alternatives'])} route(s)")
            for i, alt in enumerate(route["alternatives"][:2], 1):
                print(
                    f"     {i}. {alt['distance_miles']:.2f} mi, {alt['duration_minutes']:.1f} min"
                )

        return True

    except Exception as e:
        print(f"❌ Error: {e}")
        return False


async def test_driving_route():
    """Test getting driving route with traffic."""
    print("\n" + "=" * 60)
    print("Testing: Driving Route with Real-Time Traffic")
    print("=" * 60)

    try:
        route = await mapping_client.get_directions(
            origin="South Arlington, VA",
            destination="Reston, VA",
            mode=TravelMode.DRIVING,
        )

        print("✅ Driving route calculated")
        print(f"   Distance: {route['distance_miles']:.2f} miles")
        print(f"   Duration: {route['duration_minutes']:.1f} minutes")

        if route.get("duration_in_traffic_minutes"):
            print(f"   With traffic: {route['duration_in_traffic_minutes']:.1f} minutes")

        traffic = route.get("traffic")
        if traffic:
            print(f"   Traffic status: {traffic.get('status', 'unknown').upper()}")
            details = traffic.get("details", {})
            if details:
                print("   Congestion breakdown:")
                print(f"     • Low: {details.get('low_percent', 0):.1f}%")
                print(f"     • Moderate: {details.get('moderate_percent', 0):.1f}%")
                print(f"     • Heavy: {details.get('heavy_percent', 0):.1f}%")
                print(f"     • Severe: {details.get('severe_percent', 0):.1f}%")

        if route.get("alternatives"):
            print(f"   Alternatives: {len(route['alternatives'])} route(s)")

        return True

    except Exception as e:
        print(f"❌ Error: {e}")
        return False


async def test_walking_route():
    """Test walking route with custom speed adjustment."""
    print("\n" + "=" * 60)
    print("Testing: Walking Route (Custom Speed: 14-17 min/mile)")
    print("=" * 60)

    try:
        route = await mapping_client.get_directions(
            origin="Pentagon City Station, Arlington, VA",
            destination="Crystal City Station, Arlington, VA",
            mode=TravelMode.WALKING,
        )

        print("✅ Walking route calculated")
        print(f"   Distance: {route['distance_miles']:.2f} miles")
        print(f"   Duration: {route['duration_minutes']:.1f} minutes")

        if route.get("walking_speed_adjusted"):
            print("   ⚡ Speed adjustment applied!")
            if route.get("original_duration_minutes"):
                print(
                    f"   Original (default speed): {route['original_duration_minutes']:.1f} minutes"
                )
                saved = route["original_duration_minutes"] - route["duration_minutes"]
                print(f"   Time saved: {saved:.1f} minutes (walking faster!)")

        return True

    except Exception as e:
        print(f"❌ Error: {e}")
        return False


async def test_matrix_api():
    """Test Matrix API for multi-point routing."""
    print("\n" + "=" * 60)
    print("Testing: Matrix API (Multi-Point Routing)")
    print("=" * 60)

    try:
        # Geocode locations first
        pentagon_city = await mapping_client.geocode("Pentagon City, Arlington, VA")
        rosslyn = await mapping_client.geocode("Rosslyn, VA")
        reston = await mapping_client.geocode("Reston, VA")
        herndon = await mapping_client.geocode("Herndon, VA")

        if not all([pentagon_city, rosslyn, reston, herndon]):
            print("❌ Could not geocode all locations")
            return False

        # Calculate matrix: Pentagon City & Rosslyn → Reston & Herndon
        matrix = await mapping_client.get_matrix(
            sources=[pentagon_city, rosslyn],
            destinations=[reston, herndon],
            mode=TravelMode.DRIVING,
        )

        if "error" in matrix:
            print(f"❌ Matrix API error: {matrix['error']}")
            return False

        print("✅ Matrix calculated for 2 sources x 2 destinations")
        print("\nDurations (minutes):")

        source_names = ["Pentagon City", "Rosslyn"]
        dest_names = ["Reston", "Herndon"]

        durations = matrix["durations_minutes"]

        for i, source in enumerate(source_names):
            for j, dest in enumerate(dest_names):
                duration = durations[i][j]
                if duration:
                    print(f"   {source} → {dest}: {duration:.1f} min")
                else:
                    print(f"   {source} → {dest}: N/A")

        return True

    except Exception as e:
        print(f"❌ Error: {e}")
        return False


async def main():
    """Run all tests."""
    print("\n" + "🗺️ " * 30)
    print("Mapbox API Integration Test Suite")
    print("South Arlington ↔ Reston Commute")
    print("🗺️ " * 30)

    tests = [
        ("API Connection", test_api_connection),
        ("Geocoding", test_geocoding),
        ("Bike Route", test_bike_route),
        ("Driving Route", test_driving_route),
        ("Walking Route", test_walking_route),
        ("Matrix API", test_matrix_api),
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
    await mapping_client.close()

    return passed == total


if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)
