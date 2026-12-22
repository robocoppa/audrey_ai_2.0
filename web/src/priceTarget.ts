import type { PublicWatch } from "./api";

const usd = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" });

export function dollars(cents: number) {
  return usd.format(cents / 100);
}

// Convert decimal input without rounding a floating-point value across the strict threshold.
export function priceLimitCents(input: string) {
  const match = /^\$?(\d*)(?:\.(\d{1,2}))?$/u.exec(input.trim());
  if (!match) return null;
  const cents = Number(match[1]) * 100 + Number((match[2] ?? "").padEnd(2, "0"));
  return cents >= 1 && cents <= 100_000_000 ? cents : null;
}

export function publicPriceTarget(watch?: Pick<PublicWatch, "price_target" | "source_kind" | "private_required" | "project">) {
  if (watch?.source_kind === "project_files" || watch?.private_required || watch?.project?.private_required) return;
  return watch?.price_target;
}
