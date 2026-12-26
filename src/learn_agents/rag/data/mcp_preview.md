# MCP preview

MCP (Model Context Protocol) lets an AI app talk to external tools through a
standard server interface. Instead of hard-coding every tool inside the agent,
you run an MCP server that exposes tools (for example weather or a todo list).
The agent connects as a client and calls those tools over the protocol.
