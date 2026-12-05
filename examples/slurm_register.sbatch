#!/bin/bash
# Register every section image in a folder with a Slurm job array. Each task registers every N-th file in one
# process (the atlas, the segmentation model and DeepSlice are loaded once per task) and writes <out>/<name>/.
#
#   sbatch --array=0-3 slurm_register.sbatch <input folder> <output folder> [whole|hemi]
#
# Fill in the placeholders for your cluster. A P100 with 8 CPU threads took 7-11 minutes per section; without a
# GPU, drop the --gpus line and plan 9-17 minutes per section on 16 CPU cores.
#SBATCH --job-name=slice2ccf
#SBATCH --partition=<partition with GPUs>
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=slice2ccf_%A_%a.out
set -euo pipefail
IN=$1 OUT=$2 KIND=${3:-whole}
source <path to the environment>/bin/activate        # where slice2ccf is installed
export SLICE2CCF_ATLAS_DIR=<shared atlas cache>       # run `slice2ccf atlas download` once, before the jobs

shopt -s nullglob
FILES=("$IN"/*.czi "$IN"/*.tif "$IN"/*.tiff)          # one section per image
N=${SLURM_ARRAY_TASK_COUNT:-1} T=${SLURM_ARRAY_TASK_ID:-0}
MINE=()
for i in "${!FILES[@]}"; do
    (( i % N == T )) && MINE+=("${FILES[$i]}")
done
(( ${#MINE[@]} )) || { echo "task $T: no images"; exit 0; }
echo "task $T of $N: ${#MINE[@]} images"
slice2ccf register "${MINE[@]}" --kind "$KIND" --channel DAPI --threads "$SLURM_CPUS_PER_TASK" --out-per-image -o "$OUT"
