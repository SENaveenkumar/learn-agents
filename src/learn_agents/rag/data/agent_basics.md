# Agent basics

A ReAct agent alternates reasoning and acting. It thinks about what to do next,
calls a tool (action), reads the tool result (observation), then continues until
it can answer the user.

In modern LangChain, `create_agent` runs this loop on LangGraph. The model uses
native tool calling (`tool_calls`) instead of parsing free-form "Action:" text.
