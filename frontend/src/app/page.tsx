"use client";

import { FormEvent, useEffect, useRef, useState } from "react";
import {
  streamObjective,
  type AgentResult,
  type Evidence,
  type RunEvent,
} from "@/lib/api";

const EXAMPLES = [
  "What is the latest news about Jensen Huang? Find the most relevant article and summarize it from that page.",
  "Compare this week's Jensen Huang coverage from Reuters and CNBC. Search, then fetch both articles and summarize the differences.",
  "What are the latest NVIDIA announcements and why do they matter?",
];

type Activity = { id: string; label: string; tone: "neutral" | "ok" | "error" };

function badge(status: AgentResult["status"]) {
  const map = {
    completed: "bg-emerald-50 text-emerald-700 ring-emerald-200",
    partial: "bg-amber-50 text-amber-800 ring-amber-200",
    blocked: "bg-orange-50 text-orange-800 ring-orange-200",
    failed: "bg-rose-50 text-rose-700 ring-rose-200",
  } as const;
  return map[status];
}

function confTone(c: Evidence["confidence"]) {
  return c === "high"
    ? "text-emerald-700 bg-emerald-50 ring-emerald-200"
    : c === "medium"
      ? "text-amber-700 bg-amber-50 ring-amber-200"
      : "text-rose-700 bg-rose-50 ring-rose-200";
}

function Source({ value }: { value: string }) {
  if (/^https?:\/\//i.test(value)) {
    return (
      <a
        href={value}
        target="_blank"
        rel="noreferrer"
        className="break-all text-[13px] text-blue-700 underline decoration-blue-200 underline-offset-2 hover:text-blue-900"
      >
        {value}
      </a>
    );
  }
  return <span className="break-all text-[13px] text-slate-600">{value}</span>;
}

function Panel({
  title,
  children,
  className = "",
}: {
  title: string;
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <section
      className={`rounded-2xl border border-slate-200/80 bg-white/80 shadow-[0_1px_2px_rgba(15,23,42,0.04)] backdrop-blur ${className}`}
    >
      <div className="border-b border-slate-100 px-5 py-4">
        <h2 className="text-sm font-semibold tracking-tight text-slate-900">
          {title}
        </h2>
      </div>
      <div className="px-5 py-4">{children}</div>
    </section>
  );
}

function Empty({ text }: { text: string }) {
  return <p className="text-sm leading-6 text-slate-500">{text}</p>;
}

function eventLabel(event: RunEvent): Activity | null {
  const id = `${Date.now()}-${Math.random()}`;
  switch (event.type) {
    case "started":
      return {
        id,
        label: `Started${event.model ? ` · ${event.model}` : ""}`,
        tone: "neutral",
      };
    case "status":
      return {
        id,
        label: event.message === "thinking" ? "Thinking..." : event.message,
        tone: "neutral",
      };
    case "tool_call":
      return { id, label: `Calling ${event.name}`, tone: "neutral" };
    case "tool_result":
      return {
        id,
        label: event.ok
          ? `${event.name} completed${event.duration_ms ? ` · ${event.duration_ms}ms` : ""}`
          : `${event.name} failed`,
        tone: event.ok ? "ok" : "error",
      };
    case "tool_error":
      return { id, label: `Tool error: ${event.error}`, tone: "error" };
    case "error":
      return { id, label: event.error, tone: "error" };
    default:
      return null;
  }
}

export default function Home() {
  const [objective, setObjective] = useState(EXAMPLES[0]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [executionId, setExecutionId] = useState<string | null>(null);
  const [result, setResult] = useState<AgentResult | null>(null);
  const [liveText, setLiveText] = useState("");
  const [activity, setActivity] = useState<Activity[]>([]);
  const answerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (result)
      answerRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
  }, [result]);

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    const value = objective.trim();
    if (!value || loading) return;
    setLoading(true);
    setError(null);
    setResult(null);
    setExecutionId(null);
    setLiveText("");
    setActivity([]);
    try {
      const response = await streamObjective(value, {
        onEvent: (event) => {
          if (event.type === "started" && event.execution_id)
            setExecutionId(event.execution_id);
          if (event.type === "delta") setLiveText((t) => t + event.text);
          if (event.type === "result") {
            setExecutionId(event.execution_id);
            setResult(event.result);
          }
          const item = eventLabel(event);
          if (item) setActivity((a) => [...a, item]);
        },
      });
      setExecutionId(response.execution_id);
      setResult(response.result);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Something went wrong.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="min-h-screen px-4 py-6 sm:px-6 sm:py-8">
      <div className="mx-auto flex min-h-[calc(100vh-3rem)] w-full max-w-7xl flex-col">
        <header className="mb-6 flex flex-col gap-4 border-b border-slate-200/70 pb-5 sm:flex-row sm:items-end sm:justify-between">
          <div>
            <div className="mb-3 inline-flex items-center gap-2 rounded-full border border-slate-200 bg-white/70 px-3 py-1 text-xs font-medium text-slate-600 shadow-sm">
              <span className="h-1.5 w-1.5 rounded-full bg-blue-500" />
              AgentOS workspace
            </div>
            <h1 className="text-3xl font-semibold tracking-tight text-slate-950 sm:text-4xl">
              Research, with receipts.
            </h1>
            <p className="mt-2 max-w-2xl text-sm leading-6 text-slate-600">
              Run an objective, watch tool activity live, and get a structured
              answer with evidence.
            </p>
          </div>
          <div className="flex items-center gap-3 text-xs text-slate-500">
            {executionId && (
              <span className="max-w-[260px] truncate rounded-full bg-white/70 px-3 py-1.5 font-mono ring-1 ring-slate-200">
                {executionId}
              </span>
            )}
          </div>
        </header>

        <div className="grid min-h-0 flex-1 gap-6 lg:grid-cols-[420px_minmax(0,1fr)]">
          <div className="flex min-h-0 flex-col gap-4">
            <Panel title="Objective" className="min-h-0">
              <form onSubmit={onSubmit} className="flex flex-col gap-4">
                <textarea
                  value={objective}
                  onChange={(e) => setObjective(e.target.value)}
                  onKeyDown={(e) => {
                    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
                      e.preventDefault();
                      e.currentTarget.form?.requestSubmit();
                    }
                  }}
                  rows={8}
                  placeholder="Ask the agent to research something..."
                  className="min-h-[180px] w-full resize-y rounded-xl border border-slate-200 bg-slate-50/70 px-4 py-3 text-sm leading-6 text-slate-900 outline-none transition placeholder:text-slate-400 focus:border-blue-300 focus:bg-white focus:ring-4 focus:ring-blue-100"
                />
                <div className="flex flex-wrap gap-2">
                  {EXAMPLES.map((ex, i) => (
                    <button
                      key={i}
                      type="button"
                      onClick={() => setObjective(ex)}
                      className="rounded-full border border-slate-200 bg-white px-3 py-1.5 text-xs text-slate-600 transition hover:border-slate-300 hover:text-slate-900"
                    >
                      Example {i + 1}
                    </button>
                  ))}
                </div>
                <div className="flex items-center gap-3 pt-1">
                  <button
                    type="submit"
                    disabled={loading || !objective.trim()}
                    className="inline-flex items-center gap-2 rounded-xl bg-slate-900 px-4 py-2.5 text-sm font-medium text-white shadow-sm transition hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    {loading && (
                      <span className="h-3.5 w-3.5 animate-spin rounded-full border-2 border-white/30 border-t-white" />
                    )}
                    {loading ? "Running" : "Run agent"}
                  </button>
                  <p className="text-xs text-slate-500">
                    {loading
                      ? "Live updates will appear on the right."
                      : "Results stream as the agent works."}
                  </p>
                </div>
              </form>
            </Panel>

            <Panel title="Activity">
              {activity.length === 0 && !error ? (
                <Empty text="Tool calls and status updates will show up here." />
              ) : (
                <div className="max-h-72 overflow-y-auto pr-1">
                  <ul className="space-y-2">
                    {activity.map((item) => (
                      <li
                        key={item.id}
                        className="flex items-start gap-2.5 text-sm"
                      >
                        <span
                          className={`mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full ${item.tone === "ok" ? "bg-emerald-500" : item.tone === "error" ? "bg-rose-500" : "bg-blue-500"}`}
                        />
                        <span
                          className={
                            item.tone === "error"
                              ? "text-rose-700"
                              : "text-slate-700"
                          }
                        >
                          {item.label}
                        </span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}
              {error && (
                <div className="mt-4 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">
                  <p className="font-medium">Something went wrong</p>
                  <p className="mt-1 break-words text-rose-700">{error}</p>
                </div>
              )}
            </Panel>
          </div>

          <div className="flex min-h-0 flex-col gap-4">
            <Panel title="Live output" className="min-h-[180px]">
              {liveText ? (
                <pre className="max-h-[260px] overflow-auto whitespace-pre-wrap rounded-xl bg-slate-950 px-4 py-3 font-mono text-[12px] leading-5 text-slate-200">
                  {liveText}
                </pre>
              ) : (
                <div className="flex min-h-[120px] items-center justify-center rounded-xl border border-dashed border-slate-200 bg-slate-50/60 px-6 text-center text-sm text-slate-500">
                  {loading
                    ? "Waiting for model output..."
                    : "The agent's live response stream will appear here."}
                </div>
              )}
            </Panel>

            {result ? (
              <div className="space-y-4">
                <div ref={answerRef} />
                <Panel title="Answer">
                  <div className="mb-4 flex flex-wrap items-center gap-2">
                    <span
                      className={`inline-flex rounded-full px-2.5 py-1 text-xs font-medium ring-1 ring-inset ${badge(result.status)}`}
                    >
                      {result.status}
                    </span>
                    <span className="text-xs text-slate-400">
                      schema {result.schema_version}
                    </span>
                  </div>
                  <p className="whitespace-pre-wrap text-[15px] leading-7 text-slate-800">
                    {result.answer}
                  </p>
                </Panel>

                <Panel title={`Evidence (${result.evidence.length})`}>
                  {result.evidence.length === 0 ? (
                    <Empty text="No evidence provided." />
                  ) : (
                    <div className="max-h-80 space-y-3 overflow-y-auto pr-1">
                      {result.evidence.map((item, i) => (
                        <div
                          key={i}
                          className="rounded-xl border border-slate-100 bg-slate-50/70 p-4"
                        >
                          <div className="flex items-start justify-between gap-3">
                            <p className="text-sm leading-6 text-slate-800">
                              {item.claim}
                            </p>
                            <span
                              className={`shrink-0 rounded-full px-2 py-0.5 text-[11px] font-medium ring-1 ring-inset ${confTone(item.confidence)}`}
                            >
                              {item.confidence}
                            </span>
                          </div>
                          <div className="mt-2">
                            <Source value={item.source} />
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </Panel>

                <div className="grid gap-4 md:grid-cols-2">
                  <Panel title="Assumptions">
                    {result.assumptions.length ? (
                      <ul className="space-y-2">
                        {result.assumptions.map((a, i) => (
                          <li
                            key={i}
                            className="text-sm leading-6 text-slate-700"
                          >
                            {a}
                          </li>
                        ))}
                      </ul>
                    ) : (
                      <Empty text="None." />
                    )}
                  </Panel>
                  <Panel title="Limitations">
                    {result.limitations.length ? (
                      <ul className="space-y-2">
                        {result.limitations.map((a, i) => (
                          <li
                            key={i}
                            className="text-sm leading-6 text-slate-700"
                          >
                            {a}
                          </li>
                        ))}
                      </ul>
                    ) : (
                      <Empty text="None." />
                    )}
                  </Panel>
                </div>

                <Panel title="Next steps">
                  {result.next_steps.length ? (
                    <ul className="space-y-2">
                      {result.next_steps.map((a, i) => (
                        <li
                          key={i}
                          className="flex gap-2 text-sm leading-6 text-slate-700"
                        >
                          <span className="mt-0.5 font-mono text-xs text-slate-400">
                            {i + 1}.
                          </span>
                          <span>{a}</span>
                        </li>
                      ))}
                    </ul>
                  ) : (
                    <Empty text="No next steps." />
                  )}
                </Panel>

                <Panel title="Payload">
                  {result.payload ? (
                    <pre className="overflow-auto rounded-xl bg-slate-950 p-4 font-mono text-[12px] leading-5 text-slate-200">
                      {JSON.stringify(result.payload, null, 2)}
                    </pre>
                  ) : (
                    <Empty text="No payload." />
                  )}
                </Panel>
              </div>
            ) : (
              !loading && (
                <div className="flex min-h-[260px] flex-1 items-center justify-center rounded-2xl border border-dashed border-slate-300 bg-white/50 px-6 text-center">
                  <div>
                    <p className="text-sm font-medium text-slate-700">
                      No result yet
                    </p>
                    <p className="mt-1 text-sm text-slate-500">
                      Your structured answer and evidence will appear here.
                    </p>
                  </div>
                </div>
              )
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
