// Mirrors src/api/schemas.py in the backend.

export type Mode = 'metro' | 'drive' | 'bike' | 'bike_metro';

export interface RouteSegment {
  mode: string;
  duration_minutes: number;
  distance_miles: number | null;
  instructions: string;
  line: string | null;
  from_station: string | null;
  to_station: string | null;
}

export interface Route {
  id: string;
  duration_minutes: number;
  segments: RouteSegment[];
  weather_impact: string | null;
}

export interface RankedOption {
  mode: Mode;
  minutes: number;
  cost_usd: number;
  probability: number;
  feasible: boolean;
  reason: string;
}

export interface Decision {
  chosen: Mode;
  confidence: number;
  explanation: string;
  ranked: RankedOption[];
}

export interface RoutesResponse {
  routes: Route[];
  method: string | null;
  /** Present when the scoring model decided, absent when a fallback level did. */
  decision: Decision | null;
}

export interface Disruption {
  id: string;
  description: string;
  affected_lines: string[];
}

export type WeatherScenario = 'clear' | 'rain' | 'snow' | 'storm' | 'cold' | 'windy';

export interface Scenario {
  weather: WeatherScenario;
  alerts: boolean;
}
