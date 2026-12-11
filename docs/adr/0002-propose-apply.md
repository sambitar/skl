---
status: accepted
---

# Agents propose actions; hosts apply them

SKL agents never execute tools directly. The runtime validates a proposed action against the tool's typed argument contract and returns it in an `ActionPlan`; the host decides whether to call `Tool.call`. This keeps database writes, network calls, and other side effects under the host's own permissions and approval flow. The alternative — letting the runtime execute tools in a loop — is more convenient, but it makes every agent a privileged actor and leaves no seam for human or policy approval.
