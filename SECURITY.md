# Security policy

Use [private vulnerability reporting](https://github.com/bigbag/k3-llm/security/advisories/new) for security issues in the current experimental release. Do not publish private prompts, credentials, memory dumps or private model files. Include the revision, affected command, impact and a minimal example with public data.

Run the engine as a regular user. Use trusted GGUF files and images. A checksum verifies file identity, not file safety. Physical address diagnostics require elevated access to page information. They are optional. Do not run the entire engine as root.
