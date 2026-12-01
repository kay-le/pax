#!/bin/bash
# Unified launcher for W1 IPD welfare shaper att vs Tabular (training)
#
# Usage:
#   bash W1_ipd_welfare_shaper_att.sh <platform> <seed> [experiment]
#
# Platforms:
#   fir        — Fir cluster, 1g.10gb partial H100, 2h wall time
#   tri        — Trillium cluster, 1g.10gb partial H100, 2h wall time
#   tri-debug  — Trillium, 1g.10gb partial H100, 1h, small params, runs twice to test resume
#
# [experiment] is optional and overrides the EXPERIMENT default below, e.g.
#   ipd=welfare_shaper_att_v_tabular                  (cell 8, full method)
#   ipd=welfare_noquad_shaper_att_v_tabular           (cell 6)
#   ipd=selfish_oppIR_noquad_shaper_att_v_tabular     (cell 2)
#
# Examples:
#   bash W1_ipd_welfare_shaper_att.sh fir 0
#   bash W1_ipd_welfare_shaper_att.sh tri 0 ipd=welfare_noquad_shaper_att_v_tabular
#   bash W1_ipd_welfare_shaper_att.sh tri-debug 0

# nvidia_h100_80gb_hbm3_1g.10gb:1 for 5h30m
# h100 for 2h

PLATFORM=${1:-tri}
SEED=${2:-0}

#EXPERIMENT="ipd=welfare_shaper_att_v_tabular"
#EXPERIMENT="ipd=welfare_noquad_shaper_att_v_tabular"         # cell 6
EXPERIMENT="ipd=selfish_oppIR_noquad_shaper_att_v_tabular"   # cell 2
EXPERIMENT=${3:-$EXPERIMENT}
EXP_TAG=${EXPERIMENT#ipd=}

# ──────────────────────────────────────────────────────────────────
# Auto-submit: if not already running under SLURM, sbatch ourselves
# ──────────────────────────────────────────────────────────────────
if [ -z "$SLURM_JOB_ID" ]; then
    case "$PLATFORM" in
        fir)
            sbatch \
                --account=def-jtyao_gpu \
                --job-name=W1_ipd_${EXP_TAG}_s${SEED} \
                --gpus-per-node=nvidia_h100_80gb_hbm3_1g.10gb:1 \
                --exclude=fc10512\
                --cpus-per-task=6 \
                --mem=16G \
                --time=2:00:00 \
                --output=/scratch/lichenqi/output/%x-%N-%j.out \
                "$0" "$PLATFORM" "$SEED" "$EXPERIMENT"
            ;;
        tri)
            sbatch \
                --account=def-jtyao \
                --job-name=W1_ipd_${EXP_TAG}_s${SEED} \
                --gpus=nvidia_h100_80gb_hbm3_1g.10gb:1 \
                --cpus-per-task=6 \
                --mem=16G \
                --time=2:00:00 \
                --output=/scratch/lichenqi/output/%x-%N-%j.out \
                "$0" "$PLATFORM" "$SEED" "$EXPERIMENT"
            ;;
        tri-debug)
            sbatch \
                --account=def-jtyao \
                --job-name=W1_ipd_dbg_${EXP_TAG}_s${SEED} \
                --gpus=nvidia_h100_80gb_hbm3_1g.10gb:1 \
                --cpus-per-task=6 \
                --mem=16G \
                --time=1:00:00 \
                --output=/scratch/lichenqi/debug_output/%x-%N-%j.out \
                "$0" "$PLATFORM" "$SEED" "$EXPERIMENT"
            ;;
        *)
            echo "Unknown platform '$PLATFORM'. Use: fir, tri, or tri-debug"
            ;;
    esac
    exit $?
fi

# ──────────────────────────────────────────────────────────────────
# Actual job (running under SLURM from here)
# ──────────────────────────────────────────────────────────────────
module load StdEnv/2023 gcc/12.3
module load cuda/12.6
module load python/3.11.5
source /project/def-jtyao/lichenqi/pax_env_py3.11.5/bin/activate

export TMPDIR="${SLURM_TMPDIR:-/tmp}"

export MPLCONFIGDIR="$TMPDIR/matplotlib"
mkdir -p "$MPLCONFIGDIR"

export WANDB_API_KEY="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"
mkdir -p "$TMPDIR/wandb" "$TMPDIR/wandb-cache" "$TMPDIR/wandb_config"

export WANDB_DIR="$TMPDIR/wandb"
export WANDB_CACHE_DIR="$TMPDIR/wandb-cache"
export WANDB_CONFIG_DIR="$TMPDIR/wandb_config"
export WANDB_SERVICE_TRANSPORT=tcp
export WANDB__SERVICE_WAIT=180
export WANDB_INIT_TIMEOUT=180
export WANDB_START_METHOD=thread

# One resume dir per (experiment, seed): different ablation cells must never
# resume from each other's checkpoints.
RESUME_DIR="/scratch/lichenqi/resume/W1_ipd_${EXP_TAG}_seed${SEED}"
HYDRA_DIR="$TMPDIR/hydra_output"
# Hydra changes CWD to HYDRA_DIR inside Python, so save_dir ends up here
# (exp/<wandb.group>/...; ablation groups do not start with "welfare-"):
EXP_OUTPUT="$HYDRA_DIR/exp"
mkdir -p "$RESUME_DIR"

start_time=$(date +%s)
echo "=== Platform: $PLATFORM | Seed: $SEED | Experiment: $EXPERIMENT | $(date '+%Y-%m-%d %H:%M:%S') ==="

cd /project/def-jtyao/lichenqi/pax

case "$PLATFORM" in
    fir|tri)
        python -m pax.experiment +experiment/$EXPERIMENT \
            seed=$SEED \
            ++num_devices=1 \
            ++welfare.resume_dir=$RESUME_DIR \
            hydra.run.dir=$HYDRA_DIR
        run_status=$?

        # ──────────────────────────────────────────────────────────────────
        # Copy results to persistent storage
        # ──────────────────────────────────────────────────────────────────
        echo "Copying final results to $RESUME_DIR ..."
        cp -rL "$EXP_OUTPUT"/*/ "$RESUME_DIR/" 2>/dev/null
        mkdir -p /scratch/lichenqi/wandb_saved
        cp -rL "$WANDB_DIR"/wandb/offline-run-* "$HOME/wandb_saved/" 2>/dev/null || true

        end_time=$(date +%s)
        if [ $run_status -ne 0 ]; then
            echo "=== Failed: $PLATFORM seed=$SEED | Elapsed: $((end_time - start_time))s ==="
            exit $run_status
        fi
        echo "=== Done: $PLATFORM seed=$SEED | Elapsed: $((end_time - start_time))s ==="
        ;;
    tri-debug|fir-debug)
        # Debug run — small params, run TWICE to test save/resume
        # Run 1: 6 generations (0-5), saves at 0 and 5
        # Run 2: 11 generations total, resumes from 5, trains 6-10
        echo "=== Debug run 1/2 (gen 0-5) ==="
        python -m pax.experiment +experiment/$EXPERIMENT \
            seed=$SEED \
            ++num_iters=6 \
            ++popsize=40 \
            ++num_outer_steps=20 \
            ++num_inner_steps=80 \
            ++num_devices=1 \
            ++save_interval=5 \
            ++welfare.resume_dir=$RESUME_DIR \
            hydra.run.dir=$HYDRA_DIR

        # Copy checkpoint to resume_dir so second run can find it
        echo "Copying checkpoints from $EXP_OUTPUT to $RESUME_DIR ..."
        mkdir -p "$RESUME_DIR/debug"
        cp -rL "$EXP_OUTPUT"/*/ "$RESUME_DIR/debug" 2>/dev/null
        echo "Resume dir contents:"
        find "$RESUME_DIR" -name "generation_*" | sort

        echo "=== Debug run 2/2 (gen 6-10, testing resume) ==="
        python -m pax.experiment +experiment/$EXPERIMENT \
            seed=$SEED \
            ++num_iters=11 \
            ++popsize=40 \
            ++num_outer_steps=20 \
            ++num_inner_steps=80 \
            ++num_devices=1 \
            ++save_interval=5 \
            ++welfare.resume_dir=$RESUME_DIR \
            hydra.run.dir=$HYDRA_DIR
        ;;
esac
