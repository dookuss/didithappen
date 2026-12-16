# Local System-1 Harness & BigACR Benchmark

Standalone minimal harness testing whether **1-tool sandboxed `bash` (Code Mode) + `O(log N)` Lossless Tree Memory + Local System 1 (`Laya` / `Jev` / `Decision 2`)** lets small local LLMs (3B–8B) accurately audit massive real-world datasets (50K+ messy construction transactions + 100+ page GMP contract) for `\$0`.

## End-to-End Steps
1. Create project and roadmap
2. Install local small LLM runtime
3. Download public construction datasets
4. Generate ground-truth audit traps
5. Build 3-pillar local harness
6. Run 4-arm ablation benchmarks
7. Test fine-tuned Laya vs zero-shot
8. Package CLI, MCP, and scorecard
