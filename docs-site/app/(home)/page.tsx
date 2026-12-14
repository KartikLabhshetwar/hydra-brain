import Link from 'next/link';

const STUDIO_URL = 'https://hydrabrain-studio.kartik-labhshetwar.workers.dev';

const stats = [
  { label: 'Answerable F1 lift', value: '2.59×–2.84×', note: 'vs Vector RAG on all 3 LLMs' },
  { label: 'HERB products won', value: '30 / 30', note: '41.19% vs 9.82% overall (4.19×)' },
  { label: 'Median input tokens', value: '−52.5%', note: '945 vs 1,991 per question' },
  { label: 'Cost per question', value: '−38%', note: '−37.6% to −38.8% vs Vector RAG' },
];

const models = [
  { name: 'Gemini 4 Neon', hb: 67.47, vec: 47.01 },
  { name: 'OpenAI GPT-6.3 Astra', hb: 66.89, vec: 45.57 },
  { name: 'Claude Opus 4.5', hb: 53.82, vec: 23.33 },
];

const capabilities = [
  {
    title: 'Multi-hop joins',
    body: 'Follows Slack, PRs, bugs, customers, and companies in one verified path instead of hoping the right chunks land in the top 10.',
  },
  {
    title: 'Same-name people',
    body: 'Keys every person by employee ID, so the three Ian Millers in ActionGenie never merge into one answer.',
  },
  {
    title: 'Answers as of a date',
    body: 'Replays which document version was current on any day, and never leaks a later revision into the answer.',
  },
  {
    title: 'Certified abstention',
    body: 'Proves when no evidence path exists and declines to answer, instead of guessing from look-alike text.',
  },
];

const focusRing = 'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-fd-ring';

const secondary = `inline-flex items-center justify-center rounded-full border border-fd-border bg-fd-card px-6 py-3 text-sm font-semibold text-fd-foreground transition-colors hover:bg-fd-accent ${focusRing}`;

export default function HomePage() {
  return (
    <main className="flex flex-1 flex-col items-center px-5 pt-20 pb-28 sm:px-8 sm:pt-28">
      <section className="flex max-w-3xl flex-col items-center text-center">
        <p className="mb-8 inline-flex items-center rounded-full border border-fd-border bg-fd-secondary px-4 py-1.5 text-sm font-medium text-pretty text-fd-muted-foreground">
          Built on HydraDB v0.5.0 and SelfGraph v0.3.0
        </p>
        <h1 className="text-4xl leading-tight font-bold text-balance sm:text-5xl">
          HydraBrain: a verifiable, bitemporal company brain
        </h1>
        <p className="mt-7 max-w-2xl text-base leading-relaxed text-pretty text-fd-muted-foreground sm:text-lg">
          Turn Slack threads, GitHub PRs, versioned specs, and customer records into an auditable knowledge graph.
          Every answer returns its evidence path, source record IDs, and the date it was true.
        </p>
        <div className="mt-10 flex flex-wrap justify-center gap-3">
          <a
            href={STUDIO_URL}
            target="_blank"
            rel="noopener noreferrer"
            className={`inline-flex items-center justify-center rounded-full bg-fd-primary px-6 py-3 text-sm font-semibold text-fd-primary-foreground transition-opacity hover:opacity-90 ${focusRing}`}
          >
            Open live Studio
          </a>
          <Link href="/docs/benchmarks" className={secondary}>
            View benchmarks
          </Link>
          <Link href="/docs/quickstart" className={secondary}>
            Quickstart
          </Link>
        </div>
      </section>

      <section
        aria-label="Headline results"
        className="mt-24 grid w-full max-w-5xl grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-4"
      >
        {stats.map((s) => (
          <div key={s.label} className="rounded-3xl border border-fd-border bg-fd-card p-6 text-left sm:p-7">
            <div className="text-sm font-medium text-fd-muted-foreground">{s.label}</div>
            <div className="mt-3 text-[1.65rem] leading-tight font-bold whitespace-nowrap tabular-nums">{s.value}</div>
            <div className="mt-2 text-sm leading-relaxed text-pretty text-fd-muted-foreground tabular-nums">{s.note}</div>
          </div>
        ))}
      </section>

      <section
        aria-labelledby="same-llm-heading"
        className="mt-8 w-full max-w-5xl rounded-3xl border border-fd-border bg-fd-card p-6 text-left sm:p-10"
      >
        <div className="flex flex-wrap items-baseline justify-between gap-x-8 gap-y-2">
          <h2 id="same-llm-heading" className="text-xl font-semibold text-balance">
            Held-out accuracy on the same LLM
          </h2>
          <p className="text-sm text-fd-muted-foreground">240 unseen questions across 24 frozen products</p>
        </div>
        <ul className="mt-10 grid gap-8">
          {models.map((m) => (
            <li key={m.name} className="grid gap-3 sm:grid-cols-[14rem_1fr] sm:items-center sm:gap-8">
              <div className="flex items-baseline justify-between gap-4 sm:block">
                <div className="font-semibold">{m.name}</div>
                <div className="text-sm text-fd-muted-foreground tabular-nums sm:mt-1">
                  <span className="font-semibold text-emerald-500">{m.hb.toFixed(2)}%</span> vs {m.vec.toFixed(2)}%
                </div>
              </div>
              <div
                className="grid gap-2"
                role="img"
                aria-label={`${m.name}: HydraBrain ${m.hb.toFixed(2)}%, Vector RAG ${m.vec.toFixed(2)}%`}
              >
                <div className="h-2.5 overflow-hidden rounded-full bg-fd-secondary">
                  <div className="h-full rounded-full bg-emerald-500" style={{ width: `${m.hb}%` }} />
                </div>
                <div className="h-2.5 overflow-hidden rounded-full bg-fd-secondary">
                  <div className="h-full rounded-full bg-slate-400" style={{ width: `${m.vec}%` }} />
                </div>
              </div>
            </li>
          ))}
        </ul>
        <div className="mt-10 flex flex-wrap items-center justify-between gap-4 border-t border-fd-border pt-6 text-sm text-fd-muted-foreground">
          <div className="flex flex-wrap gap-x-6 gap-y-2" aria-hidden="true">
            <span className="inline-flex items-center gap-2">
              <span className="size-2.5 rounded-full bg-emerald-500" />
              HydraBrain
            </span>
            <span className="inline-flex items-center gap-2">
              <span className="size-2.5 rounded-full bg-slate-400" />
              Vector RAG
            </span>
          </div>
          <Link
            href="/docs/benchmarks"
            className={`rounded-full font-medium text-fd-foreground underline-offset-4 hover:underline ${focusRing}`}
          >
            Full methodology and per-category results
          </Link>
        </div>
      </section>

      <section aria-labelledby="capabilities-heading" className="mt-24 w-full max-w-5xl">
        <h2 id="capabilities-heading" className="text-2xl font-semibold text-balance">
          What flat vector search cannot do
        </h2>
        <p className="mt-3 max-w-2xl leading-relaxed text-pretty text-fd-muted-foreground">
          Each of these runs live in the Studio with the matching Vector RAG result next to it.
        </p>
        <div className="mt-10 grid grid-cols-1 gap-5 sm:grid-cols-2">
          {capabilities.map((c) => (
            <div key={c.title} className="rounded-3xl border border-fd-border bg-fd-card p-6 sm:p-8">
              <h3 className="text-lg font-semibold">{c.title}</h3>
              <p className="mt-3 leading-relaxed text-pretty text-fd-muted-foreground">{c.body}</p>
            </div>
          ))}
        </div>
      </section>
    </main>
  );
}
