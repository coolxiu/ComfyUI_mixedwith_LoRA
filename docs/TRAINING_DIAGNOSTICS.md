# Training diagnostics on 16GB GPUs

The Studio ai-toolkit adapter enables disk latent caching and text embedding caching.
It launches `ai_toolkit_bootstrap.py` with the configured toolkit Python and repository.
The bootstrap limits text-cache forwards to one prompt, disables gradients for caching,
and offloads the text encoder after caching when low-VRAM mode is enabled. These changes
are process-local: they do not rewrite the external toolkit checkout or change training
resolution, rank, learning rate, batch size, or step count.

This safeguard targets cache-stage memory spikes, not a guarantee that every training
configuration fits in 16GB. An unsupported toolkit cache API fails explicitly instead
of silently training without the safeguard.

Training progress is parsed only from the named training tqdm bar with the configured
total step count. Model-loading and dataset-cache percentages never advance it.
100% is reserved for successful process exit and output registration. Existing false
percentages on non-completed ai-toolkit jobs are recalculated from their logs on read.
The UI displays the preparation phase separately; CUDA OOM errors include that phase.

Logs include timestamps, PID, arguments, unbuffered output, carriage-return progress
updates, exit codes, runner exceptions and a 30-second silence heartbeat. A heartbeat
only means the log reader is waiting; it is not evidence that the GPU is making progress.

Backend changes require a Studio restart. Do not restart Studio during an active job:
wait for completion or explicitly cancel the job first. CSS changes only require a
browser refresh. Cached dataset files should be preserved for reuse.
