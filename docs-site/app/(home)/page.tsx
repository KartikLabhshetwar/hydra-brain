import Link from 'next/link';

const stats = [
  { label: 'Answerable F1 lift', value: '2.59×–2.84×', note: 'vs Vector RAG on all 3 LLMs' },
  { label: 'HERB products won', value: '30 / 30', note: '41.19% vs 9.82% (4.19×)' },
  { label: 'Median input tokens', value: '−52.5%', note: '945 vs 1,991 per question' },
  { label: 'Cost per question', value: '−38%', note: '−37.6% to −38.8% vs Vector RAG' },
];

const models = [
  { name: 'Gemini 4 Neon', hb: 67.47, vec: 47.01 },
  { name: 'OpenAI GPT-6.3 Astra', hb: 66.89, vec: 45.57 },
  { name: 'Claude Opus 4.5', hb: 53.82, vec: 23.33 },
];

const secondary =
  'inline-flex items-center justify-center rounded-lg border border-fd-border bg-fd-card px-5 py-2.5 text-sm font-semibold text-fd-foreground transition-colors hover:bg-fd-accent focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-fd-ring';

export default function HomePage() {
  return (
    <main className="flex flex-1 flex-col items-center px-6 pt-20 pb-24 sm:pt-28">
      <section className="flex max-w-3xl flex-col items-center text-center">
        <p className="mb-6 inline-flex items-center rounded-full border border-fd-border bg-fd-secondary px-3.5 py-1 text-xs font-medium text-pretty text-fd-muted-foreground">
          HydraDB v0.5.0 + SelfGraph v0.3.0 · Salesforce/HERB benchmark
        </p>
        <h1 className="text-4xl font-bold text-balance sm:text-5xl">
          HydraBrain: a verifiable, bitemporal company brain
        </h1>
        <p className="mt-6 max-w-2xl text-base leading-relaxed text-pretty text-fd-muted-foreground sm:text-lg">
          Turn Slack threads, GitHub PRs, versioned specs, and customer records into an auditable knowledge
          graph. Every answer returns its traversal path, source record IDs, and temporal validity, and beats
          Vector RAG on three frontier LLMs and all 30 HERB products with half the tokens.
        </p>
        <div className="mt-10 flex flex-wrap justify-center gap-3">
          <a
            href="https://hydrabrain-studio.kartik-labhshetwar.workers.dev"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center justify-center rounded-lg bg-fd-primary px-5 py-2.5 text-sm font-semibold text-fd-primary-foreground transition-opacity hover:opacity-90 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-fd-ring"
          >
            Open Live Studio
          </a>
          <Link href="/docs/benchmarks" className={secondary}>
            View benchmarks
          </Link>
          <Link href="/docs/quickstart" className={secondary}>
            Quickstart
          </Link>
        </div>
      </section>

      <section aria-label="Headline results" className="mt-20 grid w-full max-w-5xl grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {stats.map((s) => (
          <div key={s.label} className="rounded-xl border border-fd-border bg-fd-card p-5 text-left">
            <div className="text-sm font-medium text-fd-muted-foreground">{s.label}</div>
            <div className="mt-2 text-2xl font-bold tabular-nums">{s.value}</div>
            <div className="mt-1 text-sm text-pretty text-fd-muted-foreground tabular-nums">{s.note}</div>
          </div>
        ))}
      </section>

      <section
        aria-labelledby="same-llm-heading"
        className="mt-6 w-full max-w-5xl rounded-xl border border-fd-border bg-fd-card p-6 text-left sm:p-8"
      >
        <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-2">
          <h2 id="same-llm-heading" className="text-lg font-semibold text-balance">
            Same-LLM held-out accuracy
          </h2>
          <p className="text-sm text-fd-muted-foreground">240 unseen questions · 24 frozen products · uniform v2 scorer</p>
        </div>
        <ul className="mt-6 grid gap-5">
          {models.map((m) => (
            <li key={m.name} className="grid gap-2 sm:grid-cols-[13rem_1fr] sm:items-center sm:gap-6">
              <div className="flex items-baseline justify-between gap-4 sm:block">
                <div className="text-sm font-semibold">{m.name}</div>
                <div className="text-sm text-fd-muted-foreground tabular-nums sm:mt-0.5">
                  <span className="font-semibold text-fd-foreground">{m.hb.toFixed(2)}%</span> vs {m.vec.toFixed(2)}%
                </div>
              </div>
              <div
                className="grid gap-1.5"
                role="img"
                aria-label={`${m.name}: HydraBrain ${m.hb.toFixed(2)}%, Vector RAG ${m.vec.toFixed(2)}%`}
              >
                <div className="h-2 overflow-hidden rounded-full bg-fd-secondary">
                  <div className="h-full rounded-full bg-emerald-500" style={{ width: `${m.hb}%` }} />
                </div>
                <div className="h-2 overflow-hidden rounded-full bg-fd-secondary">
                  <div className="h-full rounded-full bg-slate-400" style={{ width: `${m.vec}%` }} />
                </div>
              </div>
            </li>
          ))}
        </ul>
        <div className="mt-6 flex flex-wrap items-center justify-between gap-4 border-t border-fd-border pt-5 text-sm text-fd-muted-foreground">
          <div className="flex flex-wrap gap-x-5 gap-y-2" aria-hidden="true">
            <span className="inline-flex items-center gap-2">
              <span className="size-2.5 rounded-sm bg-emerald-500" />
              HydraBrain
            </span>
            <span className="inline-flex items-center gap-2">
              <span className="size-2.5 rounded-sm bg-slate-400" />
              Vector RAG
            </span>
          </div>
          <Link href="/docs/benchmarks" className="font-medium text-fd-foreground underline-offset-4 hover:underline">
            Full methodology and per-category results
          </Link>
        </div>
      </section>
    </main>
  );
}
