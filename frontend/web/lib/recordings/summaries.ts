/**
 * The summary columns (position, net approach, error, rally) default to '{}'
 * until a processing run writes them. An empty or non-object value means the
 * summary was never computed, so the recording page gets null instead of an
 * object missing every field it reads.
 */
export function summaryOrNull<T extends object>(value: unknown): T | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null;
  return Object.keys(value).length > 0 ? (value as T) : null;
}
