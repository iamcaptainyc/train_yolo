#!/usr/bin/env bash
set -eo pipefail
export ROOT=/root/autodl-tmp/capt/code/train_yolo
export W="$ROOT/debris_detection" V="$ROOT/debris_detection/resources/initial" Y="$ROOT/yolo_datasets/lightweight_v2_18" R="$ROOT/debris_detection/runs"
cd "$W"
test -n "${TMUX:-}"
test "$(tmux display-message -t "$TMUX_PANE" -p '#S')" = light_v8n_1217
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/conda_envs/qwen3-llama
test "$CONDA_PREFIX" = /root/autodl-tmp/conda_envs/qwen3-llama
set -u
export TRAIN_YOLO_LOG_ROOT="$R/diagnostics" TMPDIR="$W/tmp" XDG_CACHE_HOME="$W/tmp/cache" MPLCONFIGDIR="$W/tmp/cache/mpl"
mkdir -p "$MPLCONFIGDIR"
export YOLO_CONFIG_DIR="$W/tmp/ultra" YOLO_AUTOINSTALL=false YOLO_OFFLINE=true ULTRALYTICS_OFFLINE=true
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PIP_DISABLE_PIP_VERSION_CHECK=1 OPENCV_FOR_THREADS_NUM=1
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
export WANDB_MODE=disabled COMET_MODE=DISABLED
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
for model in yolo11n yolo26n; do test -s "$ROOT/weights/$model.pt"; done
python - <<'PY'
import os,torch,sys
from pathlib import Path
from ultralytics import YOLO,__version__
from ultralytics.utils import WEIGHTS_DIR,ASSETS,USER_CONFIG_DIR
w=Path(os.environ['W'])
print('Conda:',sys.prefix,'PyTorch:',torch.__version__,'ultralytics:',__version__)
for f in [Path(WEIGHTS_DIR)/'yolo26n.pt',Path(ASSETS)/'bus.jpg',Path(USER_CONFIG_DIR)/'Arial.ttf']:
    print('local resource',f,f.is_file())
    assert f.is_file()
for name in ('yolo11n','yolo26n'):
    m=YOLO(str(Path(os.environ['ROOT'])/'weights'/(name+'.pt')),task='detect')
    assert m.task=='detect'
    print(name,sum(p.numel() for p in m.model.parameters()))
assert torch.cuda.is_available()
print('GPU',torch.cuda.get_device_name(0),'free',round(torch.cuda.mem_get_info()[0]/2**30,2),'GiB')
PY
if [[ "${1:-}" = check ]]; then exit 0; fi

base="$Y"
export version
for version in all; do
    Y="$base"
test -s "$Y/READY" && test -s "$R/audit_$version.json" || { echo 'Waiting for dataset and audit'; exit 1; }
python - <<'PY'
import json,hashlib,os,pathlib,yaml
y=pathlib.Path(os.environ['Y'])
a=json.loads((pathlib.Path(os.environ['R'])/('audit_'+os.environ['version']+'.json')).read_text())
cfg=yaml.safe_load((y/'data.yaml').read_text())
table=[json.loads(l)for l in pathlib.Path('work/joined18/train_ids.jsonl').read_text().splitlines()]
assert cfg['names']=={r['id']:r['name']for r in table}
assert len(table)==cfg['nc']==a['n_classes'] and pathlib.Path(cfg['path'])==y
assert a['n_images']==a['hardlinks'] and a['n_boxes']>=a['n_images']
assert all(a['images'][s]>0 for s in ('train','val','test'))
assert cfg['nc']==18 and cfg['names'][2]=='fluff' and all(min(r['images'].values())>0 for r in a['classes'])
assert a['ok'] and a['n_images']>0 and a['sha']==(y/'READY').read_text().strip()
assert hashlib.sha256((y/'manifest.jsonl').read_bytes()).hexdigest()==a['sha']
print('Audited',a['n_images'],'images')
PY

done
if [[ "${1:-}" = inspect ]]; then exit 0; fi
trap 'echo "Queue stopped at $version ${run:-preflight}"' ERR
for version in all; do
    Y="$base"
    for model in yolo11n yolo26n; do
        run="${model}_full"
    test ! -e "$R/$run" && test ! -e "$R/$run.log" || { echo "existing run $model"; exit 2; }
    tmux rename-window -t "$TMUX_PANE" "$run"
    echo "$model | input $Y/data.yaml | output $R/$run"
    nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv
    cat /sys/fs/cgroup/memory.current /sys/fs/cgroup/memory.max
    date -Is > "$R/$run.started"
    python -u "$ROOT/train.py" --mode train --data "$Y/data.yaml" --model "$ROOT/weights/$model.pt" --project "$R" --name "$run" --epochs 250 --patience 50 --seed 42 --imgsz 960 --batch 64 --eval-batch 32 --device 0 --workers 6 --cache false 2>&1 | tee "$R/$run.log"
    test -s "$R/$run/weights/best.pt"
    python -c "import json,sys,pathlib; p=pathlib.Path(sys.argv[1]); assert all(json.loads((p/(s+'_result.json')).read_text())['status']=='ok' for s in ['train','val','test'])" "$R/$run"
    date -Is > "$R/$run.done"

    done
done
date -Is > "$R/queue.done"
tmux rename-window -t "$TMUX_PANE" done18
