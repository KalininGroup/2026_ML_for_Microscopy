// Names and units for scores and parameters. Units are written in square brackets: "height rms [nm]".
// The unit comes from the end of the key (height_rms_nm, time_s, window_px). Keys without a unit suffix get none.
const UNIT_SUFFIX = { nm: "nm", um: "um", mm: "mm", m: "m", s: "s", ms: "ms", px: "px", deg: "deg", kv: "kV", pa: "Pa" };

export function splitKey(key) {
  const parts = String(key).split("_");
  const last = parts[parts.length - 1].toLowerCase();
  if (parts.length > 1 && UNIT_SUFFIX[last]) {
    return { name: parts.slice(0, -1).join(" "), unit: UNIT_SUFFIX[last] };
  }
  return { name: parts.join(" "), unit: "" };
}

// "height rms [nm]"
export function labelOf(key) {
  const { name, unit } = splitKey(key);
  return unit ? `${name} [${unit}]` : name;
}
