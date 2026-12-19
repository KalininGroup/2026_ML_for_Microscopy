// Date and time of a run, in the viewer's own time zone: "15 Dec, 14:13". The full ISO time is in the tooltip.
export function when(iso) {
  const d = new Date(iso);
  if (isNaN(d)) return "";
  return d.toLocaleString("en-GB", { day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit", hour12: false });
}

export function took(seconds) {
  if (seconds == null) return "";
  return seconds < 90 ? Math.round(seconds) + " s" : (seconds / 60).toFixed(1) + " min";
}
