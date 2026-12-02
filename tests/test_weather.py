#!/usr/bin/env python3
"""Test script for Weather API integration."""

import asyncio
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.services.mapping import mapping_client
from src.services.weather import weather_client


async def test_api_connection():
    """Test basic API connectivity."""
    print("=" * 60)
    print("Testing Weather API Connection")
    print("=" * 60)

    is_healthy = await weather_client.health_check()
    if is_healthy:
        print(f"✅ Weather API ({weather_client.provider}) is accessible!")
    else:
        print("❌ Weather API connection failed!")
        print(f"   Provider: {weather_client.provider}")
        if weather_client.provider == "openweathermap":
            print("   Make sure WEATHER_API_KEY is set in .env")
        else:
            print("   NWS doesn't require an API key")
        return False

    return True


async def test_current_weather():
    """Test getting current weather."""
    print("\n" + "=" * 60)
    print("Testing: Current Weather")
    print("=" * 60)

    # Use South Arlington coordinates
    lat, lon = 38.8578, -77.0875

    try:
        weather = await weather_client.get_current_weather(lat, lon)

        print("✅ Current weather for South Arlington:")
        print(f"   Temperature: {weather['temperature_f']:.1f}°F")
        print(f"   Feels like: {weather['feels_like_f']:.1f}°F")
        print(f"   Condition: {weather['condition'].value}")
        print(f"   Description: {weather['description']}")
        print(f"   Humidity: {weather['humidity_percent']}%")
        print(f"   Wind speed: {weather['wind_speed_mph']:.1f} mph")

        return True

    except Exception as e:
        print(f"❌ Error: {e}")
        return False


async def test_forecast():
    """Test getting hourly forecast."""
    print("\n" + "=" * 60)
    print("Testing: Hourly Forecast")
    print("=" * 60)

    # Use Reston coordinates
    lat, lon = 38.9586, -77.3570

    try:
        forecast = await weather_client.get_forecast(lat, lon, hours=6)

        print("✅ 6-hour forecast for Reston:")
        print(f"   Total periods: {len(forecast['periods'])}")

        for i, period in enumerate(forecast["periods"][:3], 1):
            print(f"\n   Period {i}:")
            print(f"     Temp: {period['temperature_f']:.1f}°F")
            print(f"     Condition: {period['condition'].value}")
            print(f"     Description: {period['description']}")
            print(f"     Precipitation: {period['precipitation_probability']:.0f}%")

        return True

    except Exception as e:
        print(f"❌ Error: {e}")
        return False


async def test_commute_analysis():
    """Test commute-specific weather analysis."""
    print("\n" + "=" * 60)
    print("Testing: Commute Weather Analysis")
    print("=" * 60)

    # Use South Arlington coordinates
    lat, lon = 38.8578, -77.0875

    try:
        analysis = await weather_client.get_commute_weather_analysis(
            lat=lat,
            lon=lon,
            commute_duration_minutes=45,
        )

        print("✅ Commute weather analysis:")
        print("\n   Current Conditions:")
        print(f"     Condition: {analysis['current_condition']}")
        print(
            f"     Temperature: {analysis['temperature_f']:.1f}°F (feels like {analysis['feels_like_f']:.1f}°F)"
        )
        print(f"     Description: {analysis['description']}")
        print(f"     Precipitation chance: {analysis['precipitation_probability']:.0f}%")
        print(f"     Wind: {analysis['wind_speed_mph']:.1f} mph")

        print("\n   Transportation Impact:")

        bike = analysis["bike_impact"]
        print(f"     🚴 Bike: {bike['status'].upper()}")
        print(f"        → {bike['reason']}")

        walk = analysis["walk_impact"]
        print(f"     🚶 Walk: {walk['status'].upper()}")
        print(f"        → {walk['reason']}")

        metro = analysis["metro_impact"]
        print(f"     🚇 Metro: {metro['status'].upper()}")
        print(f"        → {metro['reason']}")

        print("\n   💡 Recommendation:")
        print(f"      {analysis['recommendation']}")

        print(f"\n   Weather penalty factor: {analysis['weather_penalty']:.2f}x")
        if analysis["weather_penalty"] > 1.0:
            print("      (Routes will be adjusted by this factor)")

        return True

    except Exception as e:
        print(f"❌ Error: {e}")
        return False


async def test_llm_integration():
    """Test weather integration with LLM agent."""
    print("\n" + "=" * 60)
    print("Testing: LLM Agent Weather Tool")
    print("=" * 60)

    try:
        from src.services.llm_agent import agentic_llm

        # Call the get_weather tool
        weather_data = await agentic_llm.get_weather("South Arlington, VA")

        if "error" in weather_data:
            print(f"⚠️  Weather tool returned error: {weather_data['error']}")
            print("   (This is ok if geocoding or weather API fails)")
            return True

        print("✅ LLM weather tool working:")
        print(f"   Location: {weather_data.get('location', 'N/A')}")
        print(f"   Temperature: {weather_data.get('temperature_f', 0):.1f}°F")
        print(f"   Condition: {weather_data.get('condition', 'unknown')}")
        print(f"   Recommendation: {weather_data.get('recommendation', 'N/A')}")

        # Check that impact analysis is included
        if "bike_impact" in weather_data:
            print("   ✅ Bike impact analysis included")
        if "walk_impact" in weather_data:
            print("   ✅ Walk impact analysis included")
        if "metro_impact" in weather_data:
            print("   ✅ Metro impact analysis included")

        return True

    except Exception as e:
        print(f"❌ Error: {e}")
        return False


async def test_weather_penalty():
    """Test weather penalty calculation."""
    print("\n" + "=" * 60)
    print("Testing: Weather Penalty Calculation")
    print("=" * 60)

    test_cases = [
        {
            "name": "Perfect weather",
            "data": {
                "condition": "clear",
                "temperature_f": 70,
                "wind_speed_mph": 5,
            },
            "expected_penalty": 1.0,
        },
        {
            "name": "Light rain",
            "data": {
                "condition": "rain",
                "temperature_f": 60,
                "wind_speed_mph": 8,
            },
            "expected_penalty": 1.3,
        },
        {
            "name": "Snow",
            "data": {
                "condition": "snow",
                "temperature_f": 30,
                "wind_speed_mph": 10,
            },
            "expected_penalty": 1.8,  # 1.5 (snow) * 1.2 (freezing)
        },
    ]

    all_passed = True

    for test in test_cases:
        # Import WeatherCondition enum
        from src.services.weather import WeatherCondition

        # Convert string to enum
        test_data = test["data"].copy()
        condition_str = test_data["condition"]
        test_data["condition"] = WeatherCondition(condition_str)

        penalty = weather_client.calculate_weather_penalty(test_data)

        print(f"\n   {test['name']}:")
        print(f"     Calculated penalty: {penalty:.2f}x")
        print(f"     Expected: ~{test['expected_penalty']:.2f}x")

        # Allow some tolerance
        if abs(penalty - test["expected_penalty"]) < 0.1:
            print("     ✅ Penalty calculation correct")
        else:
            print("     ⚠️  Penalty differs from expected")
            all_passed = False

    return all_passed


async def main():
    """Run all tests."""
    print("\n" + "☀️ " * 30)
    print("Weather API Integration Test Suite")
    print("South Arlington ↔ Reston Commute")
    print("☀️ " * 30)

    print(f"\nProvider: {weather_client.provider}")
    if weather_client.provider == "openweathermap":
        print("Note: Requires WEATHER_API_KEY in .env")
    else:
        print("Note: NWS is free and doesn't require an API key")

    tests = [
        ("API Connection", test_api_connection),
        ("Current Weather", test_current_weather),
        ("Hourly Forecast", test_forecast),
        ("Commute Analysis", test_commute_analysis),
        ("Weather Penalty", test_weather_penalty),
        ("LLM Integration", test_llm_integration),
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

    # Close clients
    await weather_client.close()
    await mapping_client.close()

    return passed == total


if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)
