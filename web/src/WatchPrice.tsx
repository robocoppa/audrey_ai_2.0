import type { WatchPriceSummary, WatchPriceTarget, WatchRun } from "./api";
import { dollars } from "./priceTarget";

type Timestamp = (value: string | null) => string;

export function PriceGoal({ target, summary, timestamp }: {
  target: WatchPriceTarget;
  summary?: WatchPriceSummary;
  timestamp: Timestamp;
}) {
  return <>
    <h3>Price target</h3>
    <p className="watch-price-goal">{target.product} · Under <strong>{dollars(target.under_cents)}</strong> with shipping</p>
    <p className="watch-help">New, in stock · USD · {target.duration_days} {target.duration_days === 1 ? "day" : "days"}</p>
    {summary && <>
      <p className="watch-help">{summary.expired ? "Ended" : "Ends"} <time dateTime={summary.ends_at}>{timestamp(summary.ends_at)}</time></p>
      <p className="watch-price-counts">{summary.checks} {summary.checks === 1 ? "check" : "checks"} · {summary.missed_checks} missed · {summary.alerts} {summary.alerts === 1 ? "alert" : "alerts"}</p>
    </>}
  </>;
}

export function PriceStores({ urls, summary, timestamp }: {
  urls: string[];
  summary?: WatchPriceSummary;
  timestamp: Timestamp;
}) {
  return <>
    <h3>Last confirmed totals</h3>
    <ul className="watch-price-stores">{urls.map((url) => {
      const store = summary?.stores.find((item) => item.url === url);
      return <li key={url}>
        <div className="watch-price-row">
          <a href={url} title={store?.product ? `${store.product} · ${url}` : url} target="_blank" rel="noopener noreferrer">{url}</a>
          {store?.last_price_cents != null ? <strong>{dollars(store.last_price_cents)}</strong> : <span>Unconfirmed</span>}
          {store?.last_success_at && <time dateTime={store.last_success_at}>{timestamp(store.last_success_at)}</time>}
          {store?.best_offer_cents != null && (store.best_offer_at || store.best_offer_report
            ? <details className="watch-price-best">
              <summary>Best {dollars(store.best_offer_cents)}</summary>
              {store.best_offer_at && <time dateTime={store.best_offer_at}>{timestamp(store.best_offer_at)}</time>}
              {store.best_offer_report && <p className="watch-plain-text">{store.best_offer_report}</p>}
            </details>
            : <span>Best {dollars(store.best_offer_cents)}</span>)}
        </div>
        {store && (store.gaps > 0 || store.reason) ? <p className="watch-help">
          {store.gaps > 0 && <span>{store.gaps} {store.gaps === 1 ? "gap" : "gaps"}</span>}
          {store.reason && <span>{store.reason}</span>}
        </p> : null}
      </li>;
    })}</ul>
    <p className="watch-help">Alerts appear in Updates. Audrey never makes purchases.</p>
  </>;
}

export function PriceReport({ run }: { run: WatchRun }) {
  const urls = run.definition?.url ? [run.definition.url, ...(run.definition.additional_urls ?? [])] : [];
  const sources = run.source_results?.filter((result, index) =>
    result.url === urls[index] && result.report && result.report !== run.report);
  return <>
    {run.report && <section><h4>Price check</h4><p className="watch-plain-text">{run.report}</p></section>}
    {sources?.length ? <details className="watch-saved-inputs">
      <summary>Store results ({sources.length})</summary>
      <dl>{sources.map((result) => <div key={result.url}>
        <dt>{result.url}</dt>
        <dd className="watch-plain-text">{result.report}</dd>
      </div>)}</dl>
    </details> : null}
  </>;
}
