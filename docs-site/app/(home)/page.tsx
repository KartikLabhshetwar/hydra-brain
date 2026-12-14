import Link from 'next/link';

export default function HomePage() {
  return (
    <main className="flex flex-1 flex-col items-center justify-center px-6 py-20 text-center">
      <div className="mb-4 inline-flex items-center rounded-full border border-fd-border bg-fd-secondary px-3 py-1 text-xs font-medium text-fd-muted-foreground">
        HydraDB v0.5.0 + SelfGraph v0.3.0 · Salesforce/HERB Benchmark
      </div>
      <h1 className="max-w-3xl text-4xl font-bold tracking-tight sm:text-5xl">
        HydraBrain — Verifiable, Bitemporal Company Brain
      </h1>
      <p className="mt-4 max-w-2xl text-base text-fd-muted-foreground sm:text-lg">
        Turn Slack threads, GitHub PRs, versioned specs, meeting transcripts, and customer records into an auditable knowledge graph. Every answer returns its traversal path, source record IDs, and temporal validity—beating Vector RAG by 2.67× on 1,197 unseen Salesforce/HERB questions at 41.8% fewer tokens.
      </p>
      <div className="mt-8 flex flex-wrap justify-center gap-3">
        <Link
          href="/docs"
          className="rounded-lg bg-fd-primary px-5 py-2.5 text-sm font-semibold text-fd-primary-foreground transition hover:opacity-90"
        >
          Read the Docs
        </Link>
        <Link
          href="/docs/benchmarks"
          className="rounded-lg border border-fd-border bg-fd-card px-5 py-2.5 text-sm font-semibold text-fd-foreground transition hover:bg-fd-accent"
        >
          View 1,514-Question Benchmark
        </Link>
        <Link
          href="/docs/quickstart"
          className="rounded-lg border border-fd-border bg-fd-card px-5 py-2.5 text-sm font-semibold text-fd-foreground transition hover:bg-fd-accent"
        >
          Quickstart (make eval)
        </Link>
      </div>
      <div className="mt-14 grid w-full max-w-4xl grid-cols-2 gap-4 sm:grid-cols-4">
        <div className="rounded-xl border border-fd-border bg-fd-card p-4 text-left">
          <div className="text-xs uppercase tracking-wider text-fd-muted-foreground">Held-Out Lift</div>
          <div className="mt-1 text-2xl font-bold">2.67×</div>
          <div className="text-xs text-fd-muted-foreground">26.2% vs 9.8% Vector RAG</div>
        </div>
        <div className="rounded-xl border border-fd-border bg-fd-card p-4 text-left">
          <div className="text-xs uppercase tracking-wider text-fd-muted-foreground">Products Won</div>
          <div className="mt-1 text-2xl font-bold">28 / 30</div>
          <div className="text-xs text-fd-muted-foreground">93.3% win rate across HERB</div>
        </div>
        <div className="rounded-xl border border-fd-border bg-fd-card p-4 text-left">
          <div className="text-xs uppercase tracking-wider text-fd-muted-foreground">Token Reduction</div>
          <div className="mt-1 text-2xl font-bold">-41.8%</div>
          <div className="text-xs text-fd-muted-foreground">1,083 vs 1,861 med tokens</div>
        </div>
        <div className="rounded-xl border border-fd-border bg-fd-card p-4 text-left">
          <div className="text-xs uppercase tracking-wider text-fd-muted-foreground">Cost Savings</div>
          <div className="mt-1 text-2xl font-bold">-30.1%</div>
          <div className="text-xs text-fd-muted-foreground">$0.26 vs $0.38 per 1k Qs</div>
        </div>
      </div>
    </main>
  );
}
