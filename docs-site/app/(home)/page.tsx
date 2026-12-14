import Link from 'next/link';

export default function HomePage() {
  return (
    <main className="flex flex-1 flex-col items-center justify-center px-6 py-20 text-center">
      <div className="mb-4 inline-flex items-center rounded-full border border-fd-border bg-fd-secondary px-3 py-1 text-xs font-medium text-fd-muted-foreground">
        HydraDB v0.5.0 + SelfGraph v0.3.0 · 3 Frontier LLMs + 30-Product Salesforce/HERB Benchmark
      </div>
      <h1 className="max-w-3xl text-4xl font-bold tracking-tight sm:text-5xl">
        HydraBrain — Verifiable, Bitemporal Company Brain
      </h1>
      <p className="mt-4 max-w-2xl text-base text-fd-muted-foreground sm:text-lg">
        Turn Slack threads, GitHub PRs, versioned specs, meeting transcripts, and customer records into an auditable knowledge graph. Every answer returns its traversal path, source record IDs, and temporal validity—beating Vector RAG across Gemini 4 Neon, OpenAI GPT-6.3 Astra, Claude Opus 4.5, and all 30/30 Salesforce/HERB products at half the tokens.
      </p>
      <div className="mt-8 flex flex-wrap justify-center gap-3">
        <a
          href="https://hydrabrain-studio.kartik-labhshetwar.workers.dev"
          target="_blank"
          rel="noopener noreferrer"
          className="rounded-lg bg-fd-primary px-5 py-2.5 text-sm font-semibold text-fd-primary-foreground transition hover:opacity-90"
        >
          Open Live Studio
        </a>
        <Link
          href="/docs/benchmarks"
          className="rounded-lg border border-fd-border bg-fd-card px-5 py-2.5 text-sm font-semibold text-fd-foreground transition hover:bg-fd-accent"
        >
          3-Model &amp; 1,514-Q Benchmarks
        </Link>
        <Link
          href="/docs"
          className="rounded-lg border border-fd-border bg-fd-card px-5 py-2.5 text-sm font-semibold text-fd-foreground transition hover:bg-fd-accent"
        >
          Read the Docs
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
          <div className="text-xs uppercase tracking-wider text-fd-muted-foreground">3-Model Answerable Lift</div>
          <div className="mt-1 text-2xl font-bold">2.59×–2.84×</div>
          <div className="text-xs text-fd-muted-foreground">Neon · Astra · Opus 4.5</div>
        </div>
        <div className="rounded-xl border border-fd-border bg-fd-card p-4 text-left">
          <div className="text-xs uppercase tracking-wider text-fd-muted-foreground">HERB Products Won</div>
          <div className="mt-1 text-2xl font-bold">30 / 30</div>
          <div className="text-xs text-fd-muted-foreground">41.19% vs 9.82% (4.19×)</div>
        </div>
        <div className="rounded-xl border border-fd-border bg-fd-card p-4 text-left">
          <div className="text-xs uppercase tracking-wider text-fd-muted-foreground">Token Reduction</div>
          <div className="mt-1 text-2xl font-bold">-52.5%</div>
          <div className="text-xs text-fd-muted-foreground">945 vs 1,991 med LLM tok</div>
        </div>
        <div className="rounded-xl border border-fd-border bg-fd-card p-4 text-left">
          <div className="text-xs uppercase tracking-wider text-fd-muted-foreground">Cost Savings / Q</div>
          <div className="mt-1 text-2xl font-bold">-38% to -43%</div>
          <div className="text-xs text-fd-muted-foreground">Lower cost on every LLM</div>
        </div>
      </div>
    </main>
  );
}
