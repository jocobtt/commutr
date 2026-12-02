import type { Mode } from './types';

export const MODES: Record<Mode, { label: string; icon: string }> = {
  metro: { label: 'Metro', icon: '🚇' },
  drive: { label: 'Drive', icon: '🚗' },
  bike: { label: 'Bike', icon: '🚴' },
  bike_metro: { label: 'Bike + Metro', icon: '🚴🚇' },
};
