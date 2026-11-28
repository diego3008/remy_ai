# remy.ai

_Agentic ai for restaurants_

remy is a new use case application for agentic AI that will allow me to explore new ways of building agentic solutions with different niches.

remy.ai will have it's core in langgraph to build its workflows.

## Project structure

```text
claude/
remy_ai/
├── src/
│   ├── graphs/ -> contains the langgraph graphs that will handle workflows
│   ├── models/ -> contains stablished models based in the API for database operations
│   │
│   └── nodes/ -> contains nodes for graph functionalities
├── .gitignore
├── Agents.md
├── langgraph.json
├── .env
└── README.md
```

You will be able to modify whatever is in remy_ai folder with my authorization.

## Context from the Remy brain

Call the `kevin` subagent (a global, read-only agent that reads the hippocamp brain repo) before designing or building when you need:

- the business rule for a feature, or whether a rule has been decided (only Diego decides rules; if there is none, Kevin says so);
- whether `remy_api` already has an endpoint, model or planned work for what you are about to build, for example before adding a tool that calls the API;
- how remy_ai and remy_api connect (thread per chat, `Order.thread_id`, the `langgraph-sdk` client, input and output shapes);
- which docs for this project are stale.

Kevin reports which source each finding came from (docs, live code search, rules, backlog). Backlog items are plans, not proof. Kevin never edits anything; changes to docs, rules or backlogs are made in hippocamp.
