// High-resolution WGS84 perimeter coordinates [lat, lng] of India mainland + Kashmir/Northeast arc
export const INDIA_COASTLINE_LAT_LNG: Array<[number, number]> = [
  [35.48, 74.35],
  [36.95, 74.85],
  [35.92, 76.95],
  [34.65, 78.95],
  [32.92, 79.12],
  [31.32, 78.95],
  [30.15, 80.52],
  [28.85, 80.12],
  [27.62, 83.25],
  [26.55, 86.95],
  [27.82, 88.25],
  [27.35, 88.92],
  [26.82, 89.85],
  [27.85, 92.45],
  [29.15, 95.85],
  [28.15, 97.25],
  [26.62, 95.35],
  [24.45, 94.65],
  [22.15, 93.15],
  [23.75, 92.25],
  [24.95, 92.22],
  [25.15, 89.95],
  [24.15, 88.75],
  [22.55, 89.05],
  [21.65, 88.45],
  [21.45, 87.05],
  [19.85, 85.95],
  [17.72, 83.35],
  [15.85, 80.95],
  [13.08, 80.28],
  [10.75, 79.85],
  [9.25, 79.35],
  [8.08, 77.55],
  [8.48, 76.92],
  [9.93, 76.26],
  [11.88, 75.36],
  [12.92, 74.85],
  [15.35, 73.92],
  [17.65, 73.12],
  [19.08, 72.82],
  [20.42, 72.85],
  [21.65, 72.52],
  [21.15, 71.15],
  [20.72, 70.35],
  [22.25, 69.08],
  [22.85, 69.35],
  [23.25, 68.45],
  [24.15, 68.92],
  [24.75, 71.08],
  [26.95, 70.05],
  [28.12, 71.85],
  [30.15, 73.85],
  [31.65, 74.55],
  [32.95, 74.15],
  [34.35, 73.85],
];

const MIN_LAT = 6.8;
const MAX_LAT = 37.8;
const MIN_LNG = 67.2;
const MAX_LNG = 98.0;

export function projectIndiaPoint(
  lat: number,
  lng: number,
  width = 520,
  height = 340,
  pad = 18,
): { x: number; y: number } {
  const usableW = width - pad * 2;
  const usableH = height - pad * 2;
  const x = ((lng - MIN_LNG) / (MAX_LNG - MIN_LNG)) * usableW + pad;
  const y = (1 - (lat - MIN_LAT) / (MAX_LAT - MIN_LAT)) * usableH + pad;
  return { x, y };
}

export function buildIndiaSvgPath(width = 520, height = 340, pad = 18): string {
  return (
    INDIA_COASTLINE_LAT_LNG.map(([lat, lng], idx) => {
      const { x, y } = projectIndiaPoint(lat, lng, width, height, pad);
      return `${idx === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ') + ' Z'
  );
}
