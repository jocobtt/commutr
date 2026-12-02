import type { Scenario, WeatherScenario } from '../types';

const WEATHER: WeatherScenario[] = ['clear', 'rain', 'snow', 'storm', 'cold', 'windy'];

interface Props {
  scenario: Scenario;
  disabled: boolean;
  onChange: (change: Partial<Scenario>) => void;
}

export const DemoControls = ({ scenario, disabled, onChange }: Props) => (
  <section className="card">
    <h2 className="font-semibold">Demo world</h2>
    <p className="mt-1 text-sm text-gray-600 dark:text-gray-400">
      WMATA, weather and maps are simulated. Change the conditions and watch the decision change.
    </p>

    <fieldset disabled={disabled} className="mt-4 space-y-4 disabled:opacity-50">
      <div className="flex flex-wrap gap-2" role="group" aria-label="Weather">
        {WEATHER.map((weather) => (
          <button
            key={weather}
            type="button"
            aria-pressed={scenario.weather === weather}
            onClick={() => onChange({ weather })}
            className="chip capitalize"
          >
            {weather}
          </button>
        ))}
      </div>
      <label className="flex items-center gap-2 text-sm">
        <input
          type="checkbox"
          checked={scenario.alerts}
          onChange={(e) => onChange({ alerts: e.target.checked })}
        />
        Orange Line delay near Vienna
      </label>
    </fieldset>
  </section>
);
