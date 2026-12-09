alter table agent_steps add column if not exists tool_name text;
create index if not exists idx_agent_steps_tool_name on agent_steps (tool_name);
