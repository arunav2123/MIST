#!/bin/bash
# One GPU per MPI rank: rank k of a node takes the k-th GPU that the job has on that node (round robin
# if there are more ranks than GPUs). Use as  mpirun -np P examples/distributed/rank_gpu.sh python ...
# The choice has to be made before JAX starts, which is why it is a wrapper and not Python code.
IFS=, read -ra gpus <<< "${CUDA_VISIBLE_DEVICES:-}"
if [ "${#gpus[@]}" -gt 0 ]; then
    local_rank="${OMPI_COMM_WORLD_LOCAL_RANK:-${SLURM_LOCALID:-0}}"
    export CUDA_VISIBLE_DEVICES="${gpus[$((local_rank % ${#gpus[@]}))]}"
fi
exec "$@"
