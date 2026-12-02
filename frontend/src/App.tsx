import { useCallback, useEffect, useState, type FormEvent } from 'react';
import { ApiError, getDisruptions, getRoutes, getScenario, setScenario } from './api/client';
import { Alerts } from './components/Alerts';
import { DemoControls } from './components/DemoControls';
import { Result } from './components/Result';
import type { Disruption, RoutesResponse, Scenario } from './types';

const message = (err: unknown) =>
  err instanceof ApiError ? err.message : 'Could not reach the Commutr backend.';

function App() {
  const [origin, setOrigin] = useState('Vienna Metro Station');
  const [destination, setDestination] = useState('Reston Town Center');
  const [result, setResult] = useState<RoutesResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [scenario, setScenarioState] = useState<Scenario | null>(null);
  const [disruptions, setDisruptions] = useState<Disruption[] | null>(null);

  const refreshAlerts = useCallback(
    () =>
      getDisruptions()
        .then(setDisruptions)
        .catch(() => setDisruptions(null)),
    [],
  );

  useEffect(() => {
    getScenario()
      .then(setScenarioState)
      .catch((err) => setError(message(err)));
    refreshAlerts();
  }, [refreshAlerts]);

  const run = async (action: () => Promise<void>) => {
    setLoading(true);
    setError(null);
    try {
      await action();
    } catch (err) {
      setResult(null);
      setError(message(err));
    } finally {
      setLoading(false);
    }
  };

  const plan = async () => setResult(await getRoutes(origin, destination));

  const submit = (e: FormEvent) => {
    e.preventDefault();
    run(plan);
  };

  const changeScenario = (change: Partial<Scenario>) =>
    run(async () => {
      setScenarioState(await setScenario(change));
      await refreshAlerts();
      if (result) await plan();
    });

  return (
    <div className="mx-auto max-w-5xl px-4 py-8">
      <header className="mb-8">
        <h1 className="text-3xl font-bold">🚇 Commutr</h1>
        <p className="mt-1 text-gray-600 dark:text-gray-400">
          A DC commute planner where a small, interpretable cost model makes the decision.
        </p>
      </header>

      <main className="grid gap-6 lg:grid-cols-3">
        <div className="space-y-6 lg:col-span-2">
          <form onSubmit={submit} className="card space-y-4">
            <label className="block text-sm font-medium">
              From
              <input className="field" value={origin} onChange={(e) => setOrigin(e.target.value)} />
            </label>
            <label className="block text-sm font-medium">
              To
              <input
                className="field"
                value={destination}
                onChange={(e) => setDestination(e.target.value)}
              />
            </label>
            <button
              type="submit"
              className="btn-primary"
              disabled={loading || !origin.trim() || !destination.trim()}
            >
              {loading ? 'Working…' : 'Plan my commute'}
            </button>
          </form>

          {error && (
            <p role="alert" className="card text-red-700 dark:text-red-400">
              {error}
            </p>
          )}
          {result && <Result result={result} />}
        </div>

        <aside className="space-y-6">
          {scenario && (
            <DemoControls scenario={scenario} disabled={loading} onChange={changeScenario} />
          )}
          <Alerts disruptions={disruptions} />
        </aside>
      </main>

      <footer className="mt-12 text-sm text-gray-500">
        <a className="underline" href="https://github.com/jocobtt/commutr">
          Source and evaluation write-ups
        </a>
      </footer>
    </div>
  );
}

export default App;
