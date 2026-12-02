import type { RoutesResponse, RouteSegment } from '../types';
import { MODES } from '../modes';

const describe = (s: RouteSegment) =>
  s.line && s.from_station && s.to_station
    ? `${s.line}: ${s.from_station} → ${s.to_station}`
    : s.instructions || s.mode;

export const Result = ({ result }: { result: RoutesResponse }) => {
  const { decision } = result;
  const route = result.routes[0];
  const chosen = decision && MODES[decision.chosen];

  return (
    <>
      <section className="card" aria-live="polite">
        <div className="flex items-baseline justify-between gap-4">
          <h2 className="text-2xl font-bold">
            {chosen ? `${chosen.icon} ${chosen.label}` : 'Recommended route'}
          </h2>
          <span className="text-lg whitespace-nowrap">{route.duration_minutes} min</span>
        </div>
        <p className="mt-2 text-gray-700 dark:text-gray-300">
          {decision?.explanation ?? route.weather_impact}
        </p>
        {!decision && (
          <p className="mt-2 text-sm text-amber-700 dark:text-amber-300">
            The scoring model could not decide, so a fallback answered ({result.method}).
          </p>
        )}
        <ol className="mt-4 space-y-1 border-t border-gray-200 pt-4 text-sm dark:border-gray-700">
          {route.segments
            .filter((s) => s.duration_minutes > 0)
            .map((s, i) => (
              <li key={i} className="flex justify-between gap-4">
                <span>{describe(s)}</span>
                <span className="whitespace-nowrap text-gray-500">{s.duration_minutes} min</span>
              </li>
            ))}
        </ol>
      </section>

      {decision && (
        <section className="card">
          <h2 className="font-semibold">Options compared</h2>
          <ul className="mt-4 space-y-4">
            {decision.ranked.map((option) => {
              const percent = Math.round(option.probability * 100);
              return (
                <li key={option.mode} className={option.feasible ? '' : 'opacity-60'}>
                  <div className="flex justify-between gap-4 text-sm">
                    <span className="font-medium">{MODES[option.mode].label}</span>
                    <span className="text-gray-600 dark:text-gray-400">
                      {Math.round(option.minutes)} min · ${option.cost_usd.toFixed(2)}
                    </span>
                  </div>
                  {option.feasible ? (
                    <div className="mt-1 flex items-center gap-3">
                      <div className="h-2 flex-1 rounded-full bg-gray-200 dark:bg-gray-700">
                        <div
                          className="h-2 rounded-full bg-blue-600"
                          style={{ width: `${percent}%` }}
                        />
                      </div>
                      <span className="w-10 text-right text-sm tabular-nums">{percent}%</span>
                    </div>
                  ) : (
                    <p className="mt-1 text-sm text-red-700 dark:text-red-400">
                      Excluded: {option.reason}
                    </p>
                  )}
                </li>
              );
            })}
          </ul>
        </section>
      )}
    </>
  );
};
