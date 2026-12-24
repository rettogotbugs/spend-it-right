const inrFormatter = new Intl.NumberFormat("en-IN", {
  style: "currency",
  currency: "INR",
  maximumFractionDigits: 0,
});

const intFormatter = new Intl.NumberFormat("en-IN", {
  maximumFractionDigits: 0,
});

export function formatInr(amount: number): string {
  if (!Number.isFinite(amount)) return "₹0";
  return inrFormatter.format(Math.round(amount));
}

export function formatInrShort(amount: number): string {
  if (!Number.isFinite(amount)) return "₹0";
  if (Math.abs(amount) >= 10_000_000) {
    return `₹${(amount / 10_000_000).toFixed(2)} Cr`;
  }
  if (Math.abs(amount) >= 100_000) {
    return `₹${(amount / 100_000).toFixed(2)} L`;
  }
  return formatInr(amount);
}

export function formatViews(views: number): string {
  if (!Number.isFinite(views)) return "0";
  return intFormatter.format(Math.round(views));
}

export function formatViewsCompact(views: number): string {
  if (!Number.isFinite(views)) return "0";
  if (views >= 10_000_000) return `${(views / 10_000_000).toFixed(2)} Cr`;
  if (views >= 1_000_000) return `${(views / 1_000_000).toFixed(2)}M`;
  if (views >= 1_000) return `${(views / 1_000).toFixed(1)}K`;
  return formatViews(views);
}

export function formatPct(fraction: number, digits = 1): string {
  if (!Number.isFinite(fraction)) return "0.0%";
  return `${(fraction * 100).toFixed(digits)}%`;
}
