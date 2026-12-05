salloc --nodes=1 --ntasks=1 --cpus-per-task=64 --gpus=2 --time=01:00:00 --constraint=gpu --account=deepsrch_g --qos=interactive bash -c '
module load python/3.12
source $SCRATCH/coder_env/bin/activate
export HF_HOME="$SCRATCH/hf_cache"
export UV_CACHE_DIR="$SCRATCH/uv_cache"
mkdir -p $HF_HOME

echo "==> Starting vLLM background engine..."
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-Coder-32B-Instruct \
    --tensor-parallel-size 2 \
    --port 8000 \
    --dtype bfloat16 \
    --max-model-len 16384 &

echo "==> Waiting for model server to initialize (approx 45-60s)..."
until curl -s http://localhost:8000/v1/models > /dev/null; do sleep 5; done

echo "==> Model engine ready! Launching Aider..."
cd /path/to/your/git/repo
export OPENAI_API_KEY="placeholder"
aider --model openai/Qwen/Qwen2.5-Coder-32B-Instruct --edit-format whole
'

