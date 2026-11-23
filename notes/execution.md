# Execution: Devices, Persistence, and Modal

Where a program's tool calls run and when models load. Local runs use a `ToolPool` with warm workers, which restart under certain config changes, and `run(device="modal")` sends GPU calls to Modal. The machinery is documented in proto-tools: `proto-tools/notes/tool-persistence.md` (workers, `persist()`, `reload_on_change`, `ToolPool`), `proto-tools/notes/device-management.md` (GPU placement and eviction), and `proto-tools/notes/modal-deployment.md` (deploying and dispatching to Modal). This note covers how proto-language uses them.

## Local Runs

`Program.run()` and `Program.run_stage()` enter one compute context for the whole run (`Program._enter_compute`, a no-op when a pool is already active). With `Program(compute=None)`, the default, that context is a fresh `ToolPool()` (`Program._resolve_compute`): every visible GPU, plus a CPU fan-out budget of `min(available CPUs, 4)`. Pass `Program(compute=ToolPool(gpus=2))` to choose GPUs. `ToolPool` contexts cannot be nested; when `run()` is called inside one, the program uses it instead of creating its own.

Inside the pool:

- **Workers stay warm for the run.** `ToolPool.__enter__` enters `ToolInstance.persist()`, so each worker loads its model once and serves every later call until `run()` returns. Outside `Program.run()`, for example calling `optimizer.run()` or a constraint function directly, each tool call is one-shot and reloads its model unless you open `ToolInstance.persist()` yourself.
- **List-input calls fan out.** A call to a tool with `iterable_input_fields` and more than one item is partitioned across pool slots, each on its own worker (`<tool_key>-pool-<device>`). Other calls use one worker keyed by toolkit, so a toolkit can hold several warm workers.
- **One worker per GPU by default.** `DeviceManager` evicts the least recently used worker when a GPU is needed and, under the default `RESTART` strategy, the evicted tool reloads on its next call (log: `DeviceManager: Restarting <toolkit> on <device> (LRU eviction, strategy: RESTART)`). A loop that alternates more GPU tools than there are GPUs reloads a model on every switch, for example a generator's language model and a folding constraint on one GPU. Options: more GPUs; `BIO_TOOLS_ALLOW_MULTI_DEVICE=true` to pack workers onto one GPU (you must make sure they fit); or `BIO_TOOLS_OFFLOAD_STRATEGY=cpu` to park evicted weights in RAM (tools that cannot offload still restart). See `proto-tools/notes/device-management.md`.

Component `device` fields are forwarded to the tool config. `"cuda"` lets `DeviceManager` choose a GPU; an explicit `"cuda:N"` is always honored, evicting whatever holds that GPU. A warm worker asked for a different device is moved in-process with `to_device`, and a worker pinned to its GPUs is respawned instead (`_run_persistent` in `proto_tools/utils/tool_instance.py`). Two components that send one toolkit different explicit devices therefore move its worker back and forth on calls the pool does not partition (partitioned calls take their slot's device).

## Restarts on Config Changes

A warm worker records the values of its config's `reload_on_change` fields at each call. When the next call's values differ, `ToolInstance._run_persistent` logs `Config changed (<field>: <old> → <new>) for <toolkit>, restarting worker` at INFO and restarts the worker, reloading the model. A program makes every worker warm, so this happens whenever two components send one toolkit different values of such a field, typically on every iteration. List a config's fields with `ConfigClass.reload_fields()`.

The comparison covers the whole set of tracked fields. Two tools of one toolkit whose configs track different fields therefore restart a shared worker on every switch, even when the shared values agree. ESMFold2 shows both cases (`ESMFold2Config` tracks `model_checkpoint`; the inversion configs, `ESMFold2InversionConfigBase`, track `model_checkpoint` and `lm_dropout`; all three tools dispatch to the `esmfold2` toolkit):

- **Changed values.** Two ESMFold2 constraints with different `model_checkpoint` or `lm_dropout` values restart the worker on every switch. Match the values across constraints to avoid it (as the `lm_dropout` docstring in `esmfold2_inversion_binder_constraint.py` says).
- **Different tracked fields.** Calls that reach the shared toolkit-keyed worker, such as single-item calls, restart when switching between prediction and inversion even when the values match. Pool partitions use per-tool workers instead, which compete for GPUs as above.

OpenDDE marks no field. Its standalone (`OpenDDEModel` in `opendde/standalone/inference.py`) instead rebuilds its runner and reloads weights in-process whenever the checkpoint, `num_samples`, `num_steps`, `num_cycles`, `use_template`, `use_rna_msa`, whether the call carries MSAs, whether full confidence output is needed (`atom_confidence` or `include_pae_matrix`), or CPU vs. GPU changes. This is the in-process exception described in `proto-tools/notes/tool-persistence.md`.

## Beam Search

`BeamSearchOptimizer` with `use_kv_caching=True` wraps its run in its own `ToolInstance.persist()` scope and bypasses pool partitioning for generation calls (`_kv_cache_worker_context` and `_cached_generation_context` in `proto_language/optimizer/beam_search_optimizer.py`). Evo 2 KV-cache handles are local to a worker, so continuations must reach the worker that created them. A nested `persist()` gets a fresh scope, so workers first used inside the stage shut down when the stage ends.

## Modal

`Program.run(device="modal")` or `run_stage(i, device="modal")` routes GPU tool calls to Modal while that call runs (`on_demand_modal_tools` in `proto_language/modal.py`). `None` (local) and `"modal"` are the only accepted values.

- A tool goes to Modal when its spec has `uses_gpu` and is not `local_only`, via one `dispatch_to_modal` execution per call. CPU tools and local-only GPU tools run locally. The routing is process-global but gated by a `ContextVar`, so other threads keep their own path.
- A tool whose app is not deployed is deployed on its first call, under a per-app file lock, and the call is retried. A failed deploy raises and never falls back to local execution. Entering the context is the cost approval, since every deploy ends in a real warmup inference (`proto-tools/notes/modal-deployment.md`, Spending).
- Entering raises if another proto-tools dispatch backend is already configured.
- No local `ToolPool` is created (`Program._resolve_compute` returns a null context while a dispatch backend is configured), so local tools in a Modal run are one-shot unless you pass `compute=` or wrap the run in `ToolInstance.persist()`. Warm GPU containers are governed by Modal's scaledown window (`PROTO_MODAL_SCALEDOWN_WINDOW`), not by local workers.
- Images build from the proto-tools tree the process imports (`proto-tools/notes/modal-deployment.md`), so check which checkout that is (`notes/dev.md`, Which Checkout the Environment Imports).
- Where a component forwards its own `device` field to the tool config, `"modal"` there takes proto-tools' per-call remote-device path instead, which proto-language does not test; prefer `run(device="modal")`.

A Modal run and a local multi-GPU run of the same seeded program can differ for stochastic tools, because the batches are split differently. `device` is not part of the checkpoint fingerprint, so a run may resume on either backend (`notes/seeding.md`).

## Programs That Alternate Tools

- Match `reload_on_change` values across components that share a toolkit, and prefer one tool family per toolkit in a hot loop.
- Give the hot loop at least as many GPUs as distinct GPU tools, or pack or offload as above.
- Keep OpenDDE call settings constant across the components that call it.
- Read the logs: `restarting worker` means a config change, `LRU eviction` means GPU contention. Either one repeating every iteration means every iteration pays a model load.
