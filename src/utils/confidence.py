"""Probabilistic confidence scoring for route reliability estimation.

This module provides a Bayesian-inspired confidence system that:
1. Models uncertainty explicitly (not just a single score)
2. Can be calibrated from historical data
3. Provides interpretable probability distributions
4. Aligns with LLM reasoning patterns (uncertainty quantification)

Confidence represents P(arrival_within_window | route_features), the probability
that you'll arrive within the estimated time window given route characteristics.
"""

import logging
import math
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class ConfidenceLevel(str, Enum):
    """Confidence level categories based on probability."""

    VERY_HIGH = "very_high"  # P >= 0.90
    HIGH = "high"  # 0.80 <= P < 0.90
    MODERATE = "moderate"  # 0.70 <= P < 0.80
    LOW = "low"  # 0.60 <= P < 0.70
    VERY_LOW = "very_low"  # P < 0.60


@dataclass
class RouteFeatures:
    """Features that affect route reliability."""

    # Mode characteristics
    mode: str  # "metro", "bus", "bike", "drive"
    num_transfers: int = 0
    num_segments: int = 1

    # Time features
    is_rush_hour: bool = False
    hour_of_day: int = 12
    day_of_week: int = 2  # 0=Monday, 6=Sunday

    # Service conditions
    has_delays: bool = False
    wait_time_minutes: float = 5.0

    # Traffic/Weather
    traffic_level: str = "low"  # low, moderate, heavy, severe
    temperature_f: float = 70.0
    is_raining: bool = False
    wind_mph: float = 0.0

    # Route complexity
    distance_miles: float = 5.0
    route_type: str = "highway"  # highway, local, mixed


@dataclass
class ProbabilisticPrediction:
    """A probabilistic prediction with uncertainty quantification."""

    # Point estimate (most likely arrival time)
    mean_duration_minutes: float

    # Uncertainty (standard deviation of arrival time)
    std_duration_minutes: float

    # Confidence intervals
    p10: float  # 10th percentile (optimistic)
    p50: float  # 50th percentile (median)
    p90: float  # 90th percentile (pessimistic)

    # Probability of arriving within time window
    prob_on_time: float  # P(arrival within ±5 min of estimate)

    @property
    def confidence(self) -> float:
        """Confidence score (probability of on-time arrival)."""
        return self.prob_on_time

    @property
    def variance(self) -> float:
        """Variance in arrival time."""
        return self.std_duration_minutes**2


class ProbabilisticConfidenceModel:
    """Probabilistic model for route confidence using Bayesian principles.

    This model treats arrival time as a random variable with a distribution,
    not a single point estimate. Confidence is the probability of arriving
    within an acceptable window.

    The model can be:
    1. Initialized with prior parameters (from domain knowledge)
    2. Calibrated from historical data (Bayesian updating)
    3. Fine-tuned by LLM reasoning (via tool use)

    Example:
        >>> features = RouteFeatures(
        ...     mode="metro", num_transfers=1, is_rush_hour=True, has_delays=True
        ... )
        >>> model = ProbabilisticConfidenceModel()
        >>> prediction = model.predict(features, base_duration=35.0)
        >>> prediction.confidence
        0.73
        >>> prediction.p90 - prediction.p10  # 80% prediction interval
        12.5
    """

    def __init__(self):
        """Initialize with prior parameters."""
        # Base variance by mode (minutes²)
        # These represent inherent unpredictability of each mode
        self.mode_base_variance = {
            "walk": 1.0,  # Very predictable
            "metro": 4.0,  # Generally reliable
            "bike": 6.0,  # Weather/fitness dependent
            "bus": 16.0,  # Traffic dependent
            "drive": 25.0,  # Highly traffic dependent
        }

        # Learned parameters (will be updated from historical data)
        self.parameters = {
            # Format: (feature_name, effect_on_variance)
            "rush_hour_multiplier": 1.5,  # Rush hour increases variance 50%
            "transfer_variance_add": 3.0,  # Each transfer adds 3 min² variance
            "delay_variance_mult": 2.0,  # Delays double the variance
            "rain_bike_variance_mult": 1.3,  # Rain adds 30% variance to biking
            "heavy_traffic_mult": 2.5,  # Heavy traffic 2.5x variance
            "severe_traffic_mult": 4.0,  # Severe traffic 4x variance
        }

    def predict(
        self,
        features: RouteFeatures,
        base_duration: float,
        acceptable_window_minutes: float = 5.0,
    ) -> ProbabilisticPrediction:
        """Predict arrival time distribution and confidence.

        Args:
            features: Route characteristics
            base_duration: Base travel time estimate (minutes)
            acceptable_window_minutes: What counts as "on time" (±N minutes)

        Returns:
            Probabilistic prediction with confidence intervals
        """
        # Step 1: Calculate variance (uncertainty) based on features
        variance = self._calculate_variance(features, base_duration)
        std = math.sqrt(variance)

        # Step 2: Adjust mean (may shift based on certain conditions)
        mean = self._adjust_mean(features, base_duration)

        # Step 3: Calculate percentiles (assuming normal distribution)
        # In practice, could use different distributions (log-normal, etc.)
        p10 = mean - 1.28 * std  # 10th percentile
        p50 = mean  # 50th percentile (median)
        p90 = mean + 1.28 * std  # 90th percentile

        # Step 4: Calculate probability of being on-time
        # P(|arrival - mean| <= window)
        # For normal distribution: P(|X - mu| <= w) = erf(w / (std*sqrt(2)))
        z_score = acceptable_window_minutes / (std * math.sqrt(2))
        prob_on_time = self._erf(z_score)

        return ProbabilisticPrediction(
            mean_duration_minutes=mean,
            std_duration_minutes=std,
            p10=max(0, p10),
            p50=p50,
            p90=p90,
            prob_on_time=max(0.5, min(0.99, prob_on_time)),
        )

    def _calculate_variance(self, features: RouteFeatures, base_duration: float) -> float:
        """Calculate variance (uncertainty²) based on route features.

        Higher variance = less predictable arrival time.
        """
        # Start with mode baseline
        variance = self.mode_base_variance.get(features.mode, 10.0)

        # Scale by route length (longer routes have more uncertainty)
        length_factor = 1.0 + (features.distance_miles / 20.0)  # +5% per mile
        variance *= length_factor

        # Add transfer uncertainty
        variance += features.num_transfers * self.parameters["transfer_variance_add"]

        # Rush hour multiplier
        if features.is_rush_hour:
            variance *= self.parameters["rush_hour_multiplier"]

        # Service delays
        if features.has_delays:
            variance *= self.parameters["delay_variance_mult"]

        # Traffic (for driving/bus)
        if features.mode in ["drive", "bus"]:
            if features.traffic_level == "severe":
                variance *= self.parameters["severe_traffic_mult"]
            elif features.traffic_level == "heavy":
                variance *= self.parameters["heavy_traffic_mult"]
            elif features.traffic_level == "moderate":
                variance *= 1.3

        # Weather effects on bike
        if features.mode == "bike":
            if features.is_raining:
                variance *= self.parameters["rain_bike_variance_mult"]
            if features.temperature_f < 32 or features.temperature_f > 95:
                variance *= 1.4  # Extreme temps
            if features.wind_mph > 15:
                variance *= 1.2  # Strong winds

        # Long waits add uncertainty
        if features.wait_time_minutes > 10:
            variance += (features.wait_time_minutes - 10) * 0.5

        return variance

    def _adjust_mean(self, features: RouteFeatures, base_duration: float) -> float:
        """Adjust mean estimate based on conditions that shift average time.

        This is different from variance - these factors change the expected time,
        not just the uncertainty.
        """
        mean = base_duration

        # Rush hour may add systematic delay (not just variance)
        if features.is_rush_hour and features.mode in ["drive", "bus"]:
            mean *= 1.15  # 15% slower on average

        # Heavy traffic adds time (already in traffic-aware routing, but just in case)
        if features.mode == "drive" and features.traffic_level == "severe":
            mean *= 1.2  # 20% longer

        # Rain slows biking
        if features.mode == "bike" and features.is_raining:
            mean *= 1.1  # 10% slower

        return mean

    def _erf(self, x: float) -> float:
        """Approximate error function for normal CDF calculation.

        erf(x) approximates the probability P(|Z| <= x) for standard normal Z.
        Using Abramowitz and Stegun approximation.
        """
        # Constants for approximation
        a1 = 0.254829592
        a2 = -0.284496736
        a3 = 1.421413741
        a4 = -1.453152027
        a5 = 1.061405429
        p = 0.3275911

        # Save the sign of x
        sign = 1 if x >= 0 else -1
        x = abs(x)

        # A&S formula 7.1.26
        t = 1.0 / (1.0 + p * x)
        y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * math.exp(-(x**2))

        return sign * y

    def update_from_feedback(
        self,
        features: RouteFeatures,
        predicted_duration: float,
        actual_duration: float,
    ):
        """Update model parameters based on observed outcome (Bayesian update).

        This is where the model learns from experience.

        Args:
            features: Features of the route that was taken
            predicted_duration: What we predicted
            actual_duration: What actually happened
        """
        error = actual_duration - predicted_duration

        # Simple online update (in practice, use proper Bayesian updating)
        # This is a placeholder for more sophisticated learning

        logger.info(
            f"Prediction error: {error:.1f} min for {features.mode} "
            f"(predicted={predicted_duration:.1f}, actual={actual_duration:.1f})"
        )

        alpha = 0.1  # EMA learning rate

        mode = features.mode
        current_variance = self.mode_base_variance.get(mode, 10.0)
        observed_variance = error**2
        self.mode_base_variance[mode] = (1 - alpha) * current_variance + alpha * observed_variance

        logger.info(
            f"Updated {mode} variance: {current_variance:.2f} -> {self.mode_base_variance[mode]:.2f} "
            f"(error={error:.1f} min)"
        )

    def calibrate_from_historical_data(self, historical_records: list[dict]):
        """Calibrate model from historical trip data.

        Args:
            historical_records: List of dicts with:
                - features: RouteFeatures
                - predicted_duration: float
                - actual_duration: float
        """
        logger.info(f"Calibrating model from {len(historical_records)} historical trips")

        if not historical_records:
            return

        from collections import defaultdict

        errors_by_mode: dict[str, list[float]] = defaultdict(list)
        for record in historical_records:
            feat = record.get("features")
            if not feat:
                continue
            mode = feat.mode if hasattr(feat, "mode") else feat.get("mode", "metro")
            pred = record.get("predicted_duration", 0)
            actual = record.get("actual_duration", 0)
            if pred and actual:
                errors_by_mode[mode].append((actual - pred) ** 2)

        for mode, sq_errors in errors_by_mode.items():
            if sq_errors:
                observed_var = sum(sq_errors) / len(sq_errors)
                self.mode_base_variance[mode] = observed_var
                logger.info(
                    f"Calibrated {mode} base variance to {observed_var:.2f} from {len(sq_errors)} trips"
                )

    def get_interpretation(self, prediction: ProbabilisticPrediction) -> dict:
        """Get human-readable interpretation of prediction.

        Args:
            prediction: Probabilistic prediction

        Returns:
            Dict with interpretation details
        """
        confidence = prediction.confidence
        std = prediction.std_duration_minutes

        # Confidence level
        if confidence >= 0.90:
            level = ConfidenceLevel.VERY_HIGH
            interpretation = (
                f"Very reliable - {int(confidence * 100)}% chance of arriving within ±5 min"
            )
            recommendation = "Plan can rely on this estimate"
        elif confidence >= 0.80:
            level = ConfidenceLevel.HIGH
            interpretation = f"Reliable - {int(confidence * 100)}% chance of on-time arrival"
            recommendation = "Small buffer recommended (+3 min)"
        elif confidence >= 0.70:
            level = ConfidenceLevel.MODERATE
            interpretation = f"Moderate reliability - {int(confidence * 100)}% on-time probability"
            recommendation = "Add 5-10 min buffer for important meetings"
        elif confidence >= 0.60:
            level = ConfidenceLevel.LOW
            interpretation = f"Low reliability - only {int(confidence * 100)}% on-time probability"
            recommendation = "Leave 15 min earlier for important appointments"
        else:
            level = ConfidenceLevel.VERY_LOW
            interpretation = f"Very unpredictable - {int(confidence * 100)}% on-time probability"
            recommendation = "Not recommended unless no alternative"

        return {
            "confidence": round(confidence, 2),
            "confidence_level": level.value,
            "interpretation": interpretation,
            "recommendation": recommendation,
            "prediction_interval": f"{prediction.p10:.0f}-{prediction.p90:.0f} min",
            "best_case": f"{prediction.p10:.0f} min",
            "typical": f"{prediction.p50:.0f} min",
            "worst_case": f"{prediction.p90:.0f} min",
            "uncertainty": f"±{std:.0f} min",
            "stars": self._get_stars(confidence),
        }

    def _get_stars(self, confidence: float) -> str:
        """Get star rating for visualization."""
        if confidence >= 0.90:
            return "⭐⭐⭐⭐⭐"
        if confidence >= 0.80:
            return "⭐⭐⭐⭐"
        if confidence >= 0.70:
            return "⭐⭐⭐"
        if confidence >= 0.60:
            return "⭐⭐"
        return "⭐"


# Convenience function for route confidence calculation


def calculate_route_confidence(
    mode: str,
    base_duration: float,
    distance_miles: float,
    num_transfers: int = 0,
    is_rush_hour: bool = False,
    has_delays: bool = False,
    traffic_level: str = "low",
    weather: dict | None = None,
) -> dict:
    """Calculate confidence for a route.

    Args:
        mode: Transportation mode
        base_duration: Base travel time (minutes)
        distance_miles: Route distance
        num_transfers: Number of transfers
        is_rush_hour: Whether it's rush hour
        has_delays: Whether delays reported
        traffic_level: Traffic conditions
        weather: Weather dict with temp_f, is_raining, wind_mph

    Returns:
        Confidence interpretation dict
    """
    weather = weather or {}

    features = RouteFeatures(
        mode=mode,
        num_transfers=num_transfers,
        is_rush_hour=is_rush_hour,
        has_delays=has_delays,
        traffic_level=traffic_level,
        distance_miles=distance_miles,
        temperature_f=weather.get("temp_f", 70.0),
        is_raining=weather.get("is_raining", False),
        wind_mph=weather.get("wind_mph", 0.0),
    )

    model = ProbabilisticConfidenceModel()
    prediction = model.predict(features, base_duration)

    return model.get_interpretation(prediction)
