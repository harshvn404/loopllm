export const API_URL =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "http://localhost:8000";

export type Evidence = {
  claim: string;
  source: string;
  confidence: "high" | "medium" | "low";
};

export type AgentPayload = { type: string; data: Record<string, unknown> } | null;

export type AgentResult = {
  schema_version: string;
  status: "completed" | "partial" | "blocked" | "failed";
  answer: string;
  evidence: Evidence[];
  assumptions: string[];
  limitations: string[];
  next_steps: string[];
  payload: AgentPayload;
};

export type RunResponse = {
  execution_id: string | null;
  result: AgentResult;
};

export type RunEvent =
  | { type: "started"; execution_id?: string | null; model?: string }
  | { type: "status"; step?: number; message: string }
  | { type: "delta"; text: string }
  | { type: "tool_call"; step?: number; name: string; arguments?: Record<string, unknown> }
  | { type: "tool_result"; step?: number; name: string; ok: boolean; error?: string; duration_ms?: number; preview?: string }
  | { type: "tool_error"; step?: number; name?: string; error: string }
  | { type: "result"; execution_id: string | null; result: AgentResult }
  | { type: "error"; error: string; execution_id?: string | null }
  | { type: "completed"; execution_id?: string | null };

type Handlers = {
  onEvent: (event: RunEvent) => void;
};

function parseSseBlock(block: string): { event: string; data: string } | null {
  const lines = block.split(/\r?\n/);
  let event = "message";
  const data: string[] = [];
  for (const line of lines) {
    if (line.startsWith("event:")) event = line.slice(6).trim();
    if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
  }
  if (!data.length) return null;
  return { event, data: data.join("\n") };
}

export async function streamObjective(objective: string, handlers: Handlers, signal?: AbortSignal): Promise<RunResponse> {
  const res = await fetch(`${API_URL}/run/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ objective }),
    signal,
  });

  if (!res.ok || !res.body) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (typeof body?.detail === "string") detail = body.detail;
    } catch {}
    throw new Error(detail);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finalResponse: RunResponse | null = null;

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split(/\r?\n\r?\n/);
    buffer = parts.pop() || "";
    for (const part of parts) {
      const parsed = parseSseBlock(part);
      if (!parsed) continue;
      let data: Record<string, unknown>;
      try {
        data = JSON.parse(parsed.data) as Record<string, unknown>;
      } catch {
        continue;
      }
      const event = { type: parsed.event, ...data } as unknown as RunEvent;
      handlers.onEvent(event);
      if (event.type === "result") finalResponse = { execution_id: event.execution_id, result: event.result };
      if (event.type === "error") throw new Error(event.execution_id ? `${event.error} (execution ${event.execution_id})` : event.error);
    }
  }

  if (!finalResponse) throw new Error("Stream ended before a final result was received.");
  return finalResponse;
}
