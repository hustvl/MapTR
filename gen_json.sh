#!/usr/bin/env bash
#nohup ./gen_json.sh > output.log 2>&1 &
export CUDA_VISIBLE_DEVICES=2,3,4
          
PROJ_DIR="/home2/lie/xy/MapTR" 
CONFIG="$PROJ_DIR/projects/configs/maptr/maptr_tiny_r50_110e.py"   
CHECKPOINT="$PROJ_DIR/ckpt/maptr_tiny_r50_110e.pth" 
OUT_PATH="$PROJ_DIR/my_results.pkl"

DATA_ROOT="$PROJ_DIR/data/nuscenes"

GPUS=3
PORT=29533

PYTHONPATH="$PROJ_DIR":$PYTHONPATH \
python3 -m torch.distributed.launch --nproc_per_node=$GPUS --master_port=$PORT \
    "$PROJ_DIR/tools/gen_json.py" $CONFIG $CHECKPOINT --launcher pytorch \
    --out $OUT_PATH \
    --cfg-options data.test.data_root=$DATA_ROOT