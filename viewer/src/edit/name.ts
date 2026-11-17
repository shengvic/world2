// The export's edit name (I5): `viewer-<yyyymmdd>-<hhmm>` in the viewer's local time zone. It always matches the S3
// name pattern (`EditFile.name` in src/world2/proxy/edit.py); a pure function of the instant and the zone.

/** EditFile.name in src/world2/proxy/edit.py. */
export const S3_NAME = /^[a-z0-9][a-z0-9_-]{0,63}$/;

export function exportName(now: Date, timeZone: string): string {
  const parts = new Intl.DateTimeFormat("en-US", {
    timeZone,
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hourCycle: "h23",
  }).formatToParts(now);
  const part = (type: Intl.DateTimeFormatPartTypes): string => {
    const p = parts.find((x) => x.type === type);
    if (p === undefined) throw new Error(`exportName: no ${type} in the formatted date`);
    return p.value;
  };
  const name = `viewer-${part("year")}${part("month")}${part("day")}-${part("hour")}${part("minute")}`;
  if (!/^viewer-\d{8}-\d{4}$/.test(name) || !S3_NAME.test(name)) throw new Error(`exportName: bad name ${name}`);
  return name;
}
