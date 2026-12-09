create extension if not exists pgcrypto;

create table if not exists executions (
    id uuid primary key default gen_random_uuid(),
    objective text not null,
    status text not null check (status in ('running', 'completed', 'failed')),
    provider text not null,
    model text not null,
    max_steps integer not null,
    timeout_seconds double precision not null,
    final_result jsonb,
    error text,
    started_at timestamptz not null default now(),
    finished_at timestamptz
);

create table if not exists agent_steps (
    id uuid primary key default gen_random_uuid(),
    execution_id uuid not null references executions(id) on delete cascade,
    seq integer not null,
    step_index integer not null,
    kind text not null,
    decision jsonb not null default '{}'::jsonb,
    observation text,
    error text,
    feedback text,
    created_at timestamptz not null default now(),
    unique (execution_id, seq)
);

create table if not exists tool_executions (
    id uuid primary key default gen_random_uuid(),
    execution_id uuid not null references executions(id) on delete cascade,
    step_id uuid not null references agent_steps(id) on delete cascade,
    tool_name text not null,
    tool_call_id text,
    arguments jsonb not null default '{}'::jsonb,
    status text not null check (status in ('completed', 'failed')),
    result text,
    error text,
    started_at timestamptz not null default now(),
    finished_at timestamptz,
    duration_ms integer
);

create index if not exists idx_executions_started_at on executions (started_at desc);
create index if not exists idx_agent_steps_execution_seq on agent_steps (execution_id, seq);
create index if not exists idx_tool_executions_execution on tool_executions (execution_id);
create index if not exists idx_tool_executions_step on tool_executions (step_id);
