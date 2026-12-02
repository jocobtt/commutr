import type { Disruption } from '../types';

export const Alerts = ({ disruptions }: { disruptions: Disruption[] | null }) => (
  <section className="card">
    <h2 className="font-semibold">Rail alerts, systemwide</h2>
    {disruptions === null ? (
      <p className="mt-2 text-sm text-gray-500">Unavailable</p>
    ) : disruptions.length === 0 ? (
      <p className="mt-2 text-sm text-gray-500">None reported</p>
    ) : (
      <ul className="mt-2 space-y-2 text-sm">
        {disruptions.map((d) => (
          <li key={d.id}>{d.description}</li>
        ))}
      </ul>
    )}
  </section>
);
