"""mapnav_agent: what every harness's agent shares, one copy for all of them (framework/agent/README.md): the
frontier-model gateways, the trip skeleton and its failure policy, the command every harness runs on, the reply
readers, the localizing turn's shared parts and tools, the prompt templates, the pictures for frontier models, the
walkers' printed protocol and the pieces of a trip memory. It sits above the toolkit (mapnav_toolkit), which it
imports; nothing in the toolkit imports it, and it imports no harness and not the runner."""

__version__ = "0.9.0"
